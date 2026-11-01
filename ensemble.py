"""
ensemble.py
===========
Loads multiple fold checkpoints and produces a final ensemble for:

  1. Batch evaluation  — runs the ensemble over the validation dataset
                         and reports mean cyclic MAE.

  2. Single-image inference — predicts time-of-day for one image using
                              all loaded models and averages their circular mixture
                              outputs before decoding.

  3. Per-image audit — runs the ensemble over the FULL dataset (train + val)
                       and reports per-image cyclic error, sorted worst-first.

Usage
-----
  python ensemble.py --mode eval
  python ensemble.py --mode predict --image path/to/photo.jpg
  python ensemble.py --mode eval --checkpoints checkpoints/best_swin_t_fold0.pt checkpoints/best_swin_t_fold1.pt
"""

import argparse
import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config as cfg
from Main import (
    TimeOfDayModel,
    CyclicMSELoss,
    AngularCosineLoss,
    get_loss_criterion,
    cyclic_mae_minutes,
    load_checkpoint,
)
from TimeOfDayDataLoader import (
    TimeOfDayDataset,
    create_dataloaders,
    decode_time_tensor,
    decode_mixture_tensor,
    extract_exif_data,
    get_transforms,
    get_metadata_dim,
    minutes_to_hhmm,
    MINUTES_PER_DAY,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def discover_checkpoints(ckpt_dir: str) -> List[str]:
    """Auto-discovers best_*fold*.pt files, falling back to last_fold*.pt."""
    ckpt_dir = Path(ckpt_dir)
    paths = sorted(ckpt_dir.glob(f"best_{cfg.MODEL}_fold*.pt"))
    if not paths:
        paths = sorted(ckpt_dir.glob("best_fold*.pt"))
    if not paths:
        paths = sorted(ckpt_dir.glob("last_fold*.pt"))
    if not paths:
        raise FileNotFoundError(
            f"No best_{cfg.MODEL}_fold*.pt, best_fold*.pt, or last_fold*.pt checkpoints found in '{ckpt_dir}'."
        )
    return [str(p) for p in paths]


def load_ensemble(checkpoint_paths: List[str], device: torch.device) -> List[TimeOfDayModel]:
    """Instantiates and loads one model per checkpoint. All set to eval mode."""
    models = []
    metadata_dim = get_metadata_dim()
    for path in checkpoint_paths:
        model = TimeOfDayModel(
            pretrained=False,
            freeze_until=cfg.FREEZE_UNTIL,
            hidden_dim=cfg.HIDDEN_DIM,
            dropout=getattr(cfg, "DROPOUT", 0.0),
            metadata_dim=metadata_dim,
            use_film=cfg.USE_FILM,
            use_mixture_head=cfg.USE_MIXTURE_HEAD,
            num_modes=cfg.NUM_MIXTURE_MODES,
        ).to(device)
        load_checkpoint(path, model, device=device)
        model.eval()
        models.append(model)
        print(f"  Loaded: {path}")
    return models


@torch.no_grad()
def ensemble_predict(
    models:   List[TimeOfDayModel],
    images:   torch.Tensor,
    metadata: torch.Tensor,
) -> torch.Tensor:
    """
    Ensemble prediction aggregation:
    - For 2D (sin, cos): averages vectors and normalizes onto unit circle S^1.
    - For 6D circular mixture: averages router logits, separately computes
      circular mean unit vectors for Mode 1 and Mode 2, and returns combined mixture tensor.
    """
    all_preds = [model(images, metadata) for model in models]
    stacked = torch.stack(all_preds, dim=0)

    if stacked.shape[-1] == 2:
        avg = stacked.mean(dim=0)
        norm = avg.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return avg / norm
    else:
        mean_logits = stacked[:, :, :2].mean(dim=0)
        v1 = torch.nn.functional.normalize(stacked[:, :, 2:4].mean(dim=0), p=2, dim=-1)
        v2 = torch.nn.functional.normalize(stacked[:, :, 4:6].mean(dim=0), p=2, dim=-1)
        return torch.cat([mean_logits, v1, v2], dim=-1)


# ---------------------------------------------------------------------------
# Mode 1: Batch evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_eval(args, device):
    checkpoint_paths = args.checkpoints or discover_checkpoints(cfg.OUTPUT_DIR)
    print(f"\nEnsemble of {len(checkpoint_paths)} checkpoint(s):")
    models = load_ensemble(checkpoint_paths, device)

    dataset = TimeOfDayDataset(
        image_dir=cfg.IMAGE_DIR,
        transform=get_transforms(augment=False),
    )
    _, val_loader = create_dataloaders(
        dataset, dataset,
        fold=cfg.FOLD,
        n_splits=cfg.N_SPLITS,
        batch_size=cfg.BATCH_SIZE,
        num_workers=cfg.NUM_WORKERS,
        val_ratio=cfg.VAL_RATIO,
    )

    criterion = get_loss_criterion(getattr(cfg, "LOSS_FUNCTION", "circular_mixture"), beta_minutes=cfg.BETA_MINUTES)
    total_loss = total_mae = 0.0

    for images, metadata, targets in val_loader:
        images   = images.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True)
        targets  = targets.to(device, non_blocking=True)

        preds = ensemble_predict(models, images, metadata)
        total_loss += criterion(preds, targets).item()
        total_mae  += cyclic_mae_minutes(preds.cpu(), targets.cpu()).item()

    n   = len(val_loader)
    mae = float(total_mae / n)
    print(f"\nEnsemble Evaluation")
    print(f"  Models   : {len(models)}")
    print(f"  Val loss : {total_loss/n:.6f}")
    print(f"  Val MAE  : {mae:.2f} min  ({mae/60:.2f} h)")


# ---------------------------------------------------------------------------
# Mode 2: Single-image prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_predict(args, device):
    from PIL import Image as PILImage
    from TimeOfDayDataLoader import TimeOfDayLabel, ImageFeatureExtractor, compute_astronomy, _day_of_year

    checkpoint_paths = args.checkpoints or discover_checkpoints(cfg.OUTPUT_DIR)
    print(f"\nEnsemble of {len(checkpoint_paths)} checkpoint(s):")
    models = load_ensemble(checkpoint_paths, device)

    transform = get_transforms(augment=False)
    img = PILImage.open(args.image).convert("RGB")
    image_tensor = transform(img).unsqueeze(0).to(device)

    exif = extract_exif_data(args.image)
    day_of_year = 172
    if exif is not None and exif.month is not None and exif.day is not None:
        day_of_year = _day_of_year(exif.month, exif.day, exif.year or 2024)
        print(f"  EXIF date : {exif.year or 2024}-{exif.month:02d}-{exif.day:02d}  (day {day_of_year})")
        if exif.lat is not None:
            print(f"  EXIF GPS  : {exif.lat:.4f}, {exif.lon:.4f}")
    else:
        print("  EXIF date : not found, using default astronomical parameters")

    heuristics = ImageFeatureExtractor.extract(img) if cfg.USE_IMAGE_FEATURES else None
    if getattr(cfg, "USE_PCA_FEATURES", False) and heuristics is not None:
        pca_path = getattr(cfg, "PCA_MODEL_FILE", "dataset_512/heuristics_pca_v2.pt")
        if os.path.exists(pca_path):
            pca_model = torch.load(pca_path, weights_only=False)
            heuristics = pca_model.transform(heuristics.reshape(1, -1))[0]

    label = TimeOfDayLabel(
        time_min=exif.time_min if exif else 720.0,
        month=exif.month if exif else 6,
        day_of_year=day_of_year,
        latitude=exif.lat if exif else None,
        longitude=exif.lon if exif else None,
        day_of_week=exif.day_of_week if (exif and exif.day_of_week is not None) else 0,
        tz_offset=exif.tz_offset if exif else 3.0,
        heading=exif.heading if exif else None,
        altitude=exif.altitude if exif else None,
        ev100=exif.ev100 if exif else None,
        brightness_val=exif.brightness_val if exif else None,
        shutter_speed=exif.shutter_speed if exif else None,
        iso=exif.iso if exif else None,
        f_number=exif.f_number if exif else None,
        exposure_bias=exif.exposure_bias if exif else 0.0,
        fov=exif.fov if exif else None,
        image_features=heuristics,
    )
    meta_tensor = label.to_metadata_tensor().unsqueeze(0).to(device)

    preds = ensemble_predict(models, image_tensor, meta_tensor)
    if preds.shape[-1] > 2:
        primary_min, m1_min, m2_min, probs = decode_mixture_tensor(preds.cpu())
        pred_min = primary_min.item()
        m1 = m1_min.item()
        m2 = m2_min.item()
        p1 = probs[0, 0].item()
        p2 = probs[0, 1].item()
    else:
        pred_min = decode_time_tensor(preds.cpu()).item()
        m1, m2, p1, p2 = pred_min, pred_min, 1.0, 0.0

    print(f"\nImage: {args.image}")
    if exif and exif.time_min is not None:
        diff = abs(pred_min - exif.time_min)
        circ_err = min(diff, MINUTES_PER_DAY - diff)
        print(f"  Ground-Truth EXIF Time:   {minutes_to_hhmm(exif.time_min)} ({exif.time_min:.1f} min)")
        print(f"  Ensemble Predicted Time:  {minutes_to_hhmm(pred_min)} ({pred_min:.1f} min)")
        print(f"  Absolute Angular Error:   {circ_err:.1f} minutes")
    else:
        print(f"  Ensemble Predicted Time:  {minutes_to_hhmm(pred_min)} ({pred_min:.1f} min)")

    if preds.shape[-1] > 2:
        print(f"  Ensemble Mixture Hypotheses:")
        print(f"    Mode 1: {minutes_to_hhmm(m1)} ({m1:.1f}m)  |  Prior prob: {p1*100:.1f}%")
        print(f"    Mode 2: {minutes_to_hhmm(m2)} ({m2:.1f}m)  |  Prior prob: {p2*100:.1f}%")


# ---------------------------------------------------------------------------
# Mode 3: Per-image audit (full dataset scan for cleaning)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_audit(args, device):
    """
    Runs the ensemble over the FULL dataset (train + val) and reports
    per-image cyclic error, sorted worst-first. Use this to find images
    worth removing before retraining — not for benchmarking.
    """
    checkpoint_paths = args.checkpoints or discover_checkpoints(cfg.OUTPUT_DIR)
    print(f"\nAudit mode — scanning full dataset with {len(checkpoint_paths)} model(s).")
    print("NOTE: this includes training images. Use for data cleaning only.\n")
    models = load_ensemble(checkpoint_paths, device)

    dataset = TimeOfDayDataset(
        image_dir=cfg.IMAGE_DIR,
        transform=get_transforms(augment=False),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )

    all_paths, all_errors, all_preds, all_actuals = [], [], [], []
    sample_iter = iter(path for path, _ in dataset.samples)

    for images, metadata, targets in loader:
        images   = images.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True)

        preds   = ensemble_predict(models, images, metadata)
        pred_m  = decode_time_tensor(preds.cpu())
        actual_m = decode_time_tensor(targets.cpu())

        diff = torch.abs(pred_m - actual_m)
        errors = torch.min(diff, MINUTES_PER_DAY - diff)

        all_preds.extend(pred_m.tolist())
        all_actuals.extend(actual_m.tolist())
        all_errors.extend(errors.tolist())
        all_paths.extend(next(sample_iter) for _ in range(images.size(0)))

    rows = sorted(zip(all_errors, all_paths, all_preds, all_actuals), reverse=True)

    print(f"{'Error':>8}  {'Predicted':>9}  {'Actual':>9}  Path")
    print("-" * 80)
    for err, path, pred, actual in rows[:50]:
        print(f"{err:>7.1f}m  {minutes_to_hhmm(pred):>9}  {minutes_to_hhmm(actual):>9}  {path}")

    if args.out:
        import csv
        with open(args.out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["error_min", "predicted", "actual", "path"])
            for err, path, pred, actual in rows:
                writer.writerow([f"{err:.1f}", minutes_to_hhmm(pred), minutes_to_hhmm(actual), path])
        print(f"\nSaved → {args.out}")

    mae = sum(all_errors) / len(all_errors)
    print(f"\nFull-dataset MAE : {mae:.2f} min (not a valid benchmark)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ensemble inference")
    parser.add_argument("--mode", choices=["eval", "predict", "audit"], required=True)
    parser.add_argument("--checkpoints", nargs="+", default=None,
                        help="Explicit checkpoint paths (default: auto-discover from config OUTPUT_DIR).")
    parser.add_argument("--image", default=None, help="Image path for predict mode.")
    parser.add_argument("--out", default=None, help="Output CSV path for audit mode.")
    args = parser.parse_args()

    cfg.load_params_from_json()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")

    if args.mode == "eval":
        run_eval(args, device)
    elif args.mode == "predict":
        if not args.image:
            parser.error("--image is required for predict mode.")
        run_predict(args, device)
    elif args.mode == "audit":
        run_audit(args, device)


if __name__ == "__main__":
    main()