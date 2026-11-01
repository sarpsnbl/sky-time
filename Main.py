"""
main.py
=======
Training and evaluation pipeline for:
    Deep Learning-Based Time-of-Day Estimation
    from Sky Images and EXIF Calendar Dates
"""
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"
import json as _json
import logging
import time
from typing import List, Optional, Tuple
import multiprocessing as mp
import math

import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
import torch._dynamo
torch._dynamo.config.cache_size_limit = 32
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config as cfg
from TimeOfDayDataLoader import (
    TimeOfDayDataset,
    create_dataloaders,
    decode_time_tensor,
    get_metadata_dim,
    get_transforms,
    minutes_to_hhmm,
    tta_predict,
    MINUTES_PER_DAY,
)

try:
    import torchvision.models as models
    from torchvision.models import (
        ConvNeXt_Tiny_Weights,
        ConvNeXt_Small_Weights,
        Swin_T_Weights,
    )
    _TORCHVISION_AVAILABLE = True
except ImportError:
    _TORCHVISION_AVAILABLE = False

try:
    import bitsandbytes as bnb
    _BNB_AVAILABLE = True
except ImportError:
    _BNB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
def setup_logging(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("tod")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-5s  %(message)s",
        datefmt="%H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, "train.log"), mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        fmt="%(asctime)s  %(levelname)-5s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(fh)

    return logger

log = logging.getLogger("tod")


# ---------------------------------------------------------------------------
# Scheduler factory & Optimizers
# ---------------------------------------------------------------------------
def get_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs:    int,
    eta_min:   float,
) -> CosineAnnealingLR:
    return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

def get_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    params = filter(lambda p: p.requires_grad, model.parameters())
    if cfg.USE_8BIT_OPTIM and _BNB_AVAILABLE:
        log.info("Using bitsandbytes 8-bit AdamW")
        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
    else:
        if cfg.USE_8BIT_OPTIM and not _BNB_AVAILABLE:
            log.warning("8-bit AdamW requested but bitsandbytes not installed. Falling back to standard AdamW.")
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class FiLMFusionHead(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) Fusion Head:
    Modulates visual representation via affine scaling gamma(m) and shift beta(m)
    conditioned on rich multi-tier physical and astronomical metadata.
    """
    def __init__(
        self,
        image_feat_dim: int   = 768,
        metadata_dim:   Optional[int] = None,
        hidden_dim:     int   = 256,
        dropout:        float = 0.3,
        use_mixture_head: Optional[bool] = None,
        num_modes:      int   = 2,
    ):
        super().__init__()
        if metadata_dim is None:
            metadata_dim = get_metadata_dim()
        if use_mixture_head is None:
            use_mixture_head = getattr(cfg, "USE_MIXTURE_HEAD", True)
        self.use_mixture_head = use_mixture_head
        self.num_modes = num_modes
        out_dim = (num_modes * 2 + num_modes) if use_mixture_head else 2

        # FiLM generator: predicts per-feature gamma and beta
        self.film_generator = nn.Sequential(
            nn.Linear(metadata_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, image_feat_dim * 2),
        )
        
        # Direct metadata embedding path
        self.meta_proj = nn.Sequential(
            nn.Linear(metadata_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        
        # Visual feature normalization before modulation
        self.img_norm = nn.LayerNorm(image_feat_dim)
        
        # Final prediction head
        combined_dim = image_feat_dim + (hidden_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, image_feats: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        # Generate FiLM parameters
        film_params = self.film_generator(metadata)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        # Bounded scale around 1.0 for training stability
        gamma = 1.0 + torch.tanh(gamma)
        
        # Modulate visual features
        norm_img = self.img_norm(image_feats)
        modulated = gamma * norm_img + beta
        
        # Project metadata directly
        meta_emb = self.meta_proj(metadata)
        
        # Concatenate modulated vision features and metadata embeddings
        combined = torch.cat([modulated, meta_emb], dim=-1)
        return self.head(combined)

class MetadataFusionMLP(nn.Module):
    def __init__(
        self,
        image_feat_dim: int   = 768,
        metadata_dim:   Optional[int] = None,
        hidden_dim:     int   = 256,
        dropout:        float = 0.3,
        use_mixture_head: Optional[bool] = None,
        num_modes:      int   = 2,
    ):
        super().__init__()
        if metadata_dim is None:
            metadata_dim = get_metadata_dim()
        if use_mixture_head is None:
            use_mixture_head = getattr(cfg, "USE_MIXTURE_HEAD", True)
        self.use_mixture_head = use_mixture_head
        self.num_modes = num_modes
        out_dim = (num_modes * 2 + num_modes) if use_mixture_head else 2

        in_dim = image_feat_dim + metadata_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),   
        )

    def forward(self, image_feats: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([image_feats, metadata], dim=1))

class TimeOfDayModel(nn.Module):
    _FEAT_DIM = 768   

    def __init__(
        self,
        pretrained:   bool  = True,
        freeze_until: str   = "features.4",
        hidden_dim:   int   = 256,
        dropout:      float = 0.3,
        metadata_dim: Optional[int] = None,
        use_film:     Optional[bool] = None,
        use_mixture_head: Optional[bool] = None,
        num_modes:    int   = 2,
    ):
        super().__init__()
        if not _TORCHVISION_AVAILABLE:
            raise ImportError("torchvision is required.")

        if metadata_dim is None:
            metadata_dim = get_metadata_dim()

        if use_film is None:
            use_film = getattr(cfg, "USE_FILM", True)

        if use_mixture_head is None:
            use_mixture_head = getattr(cfg, "USE_MIXTURE_HEAD", True)
        self.use_mixture_head = use_mixture_head
        self.num_modes = num_modes

        self._build_encoder(pretrained)
        self._freeze_layers(freeze_until)

        if use_film:
            self.fusion = FiLMFusionHead(
                image_feat_dim=self._FEAT_DIM,
                metadata_dim=metadata_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                use_mixture_head=use_mixture_head,
                num_modes=num_modes,
            )
        else:
            self.fusion = MetadataFusionMLP(
                image_feat_dim=self._FEAT_DIM,
                metadata_dim=metadata_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                use_mixture_head=use_mixture_head,
                num_modes=num_modes,
            )

    def _build_encoder(self, pretrained: bool) -> None:
        name = cfg.MODEL.lower()
        if name == "convnext_tiny":
            weights  = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.convnext_tiny(weights=weights)
        elif name == "convnext_small":
            weights  = ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.convnext_small(weights=weights)
        elif name == "swin_t":
            weights  = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.swin_t(weights=weights)
        else:
            raise ValueError(f"Unsupported model '{cfg.MODEL}'")
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])

    def _freeze_layers(self, freeze_until: str) -> None:
        freeze = True
        for name, param in self.encoder.named_parameters():
            if freeze_until in name:
                freeze = False
            param.requires_grad = not freeze

    def unfreeze_all(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = True

    def forward(self, images: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        x = self.encoder(images).flatten(start_dim=1)
        raw_out = self.fusion(x, metadata)
        if getattr(self, "use_mixture_head", getattr(cfg, "USE_MIXTURE_HEAD", True)):
            # raw_out shape: (B, 6) -> logits: (B, 2), v1: (B, 2), v2: (B, 2)
            logits = raw_out[:, :2]
            v1 = nn.functional.normalize(raw_out[:, 2:4], p=2, dim=-1)
            v2 = nn.functional.normalize(raw_out[:, 4:6], p=2, dim=-1)
            return torch.cat([logits, v1, v2], dim=-1)
        else:
            # Unit-circle projection ensures stable S1 spherical output
            return nn.functional.normalize(raw_out, p=2, dim=-1)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ---------------------------------------------------------------------------
# Loss & metrics
# ---------------------------------------------------------------------------
class CircularSmoothL1Loss(nn.Module):
    """
    Circular Smooth L1 / Huber Loss on S^1.
    Computes exact geodesic angular error:
        delta_theta = arccos(clamp(<y_pred, y_true>, -1 + eps, 1 - eps))
    For delta_theta > beta: provides constant gradient magnitude (+-1.0),
    directly penalizing MAE down to fine thresholds without vanishing.
    For delta_theta <= beta: quadratic smoothing avoids gradient oscillation.
    """
    def __init__(self, beta_minutes: float = 10.0, eps: float = 1e-7):
        super().__init__()
        self.beta = (beta_minutes / MINUTES_PER_DAY) * 2.0 * math.pi
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_norm = nn.functional.normalize(pred, p=2, dim=-1, eps=self.eps)
        t_norm = nn.functional.normalize(target, p=2, dim=-1, eps=self.eps)
        cos_sim = torch.clamp((p_norm * t_norm).sum(dim=-1), -1.0 + self.eps, 1.0 - self.eps)
        delta_rad = torch.acos(cos_sim)
        
        smooth_l1 = torch.where(
            delta_rad < self.beta,
            0.5 * (delta_rad ** 2) / self.beta,
            delta_rad - 0.5 * self.beta
        )
        return smooth_l1.mean()

class CircularMixtureLoss(nn.Module):
    """
    Circular Mixture Geodesic Huber Loss on S^1 (Bimodal Circular MoE).
    Computes geodesic Huber errors for two competing circular hypotheses:
        delta_k = arccos(clamp(<v_k, y_true>, -1 + eps, 1 - eps))
        h_k = Huber(delta_k, beta)
    Likelihood of target under bimodal mixture:
        L = -logsumexp([log(pi_1) - h_1 / tau, log(pi_2) - h_2 / tau])
    Prevents destructive AM/PM cross-contamination by letting modes specialize
    between sunrise and sunset golden hours without penalizing the inactive mode.
    """
    def __init__(self, beta_minutes: float = 10.0, temperature: float = 0.15, entropy_weight: float = 0.0, eps: float = 1e-7):
        super().__init__()
        self.beta = (beta_minutes / MINUTES_PER_DAY) * 2.0 * math.pi
        self.temperature = max(1e-4, temperature)
        self.entropy_weight = entropy_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t_norm = nn.functional.normalize(target, p=2, dim=-1, eps=self.eps)
        if pred.shape[-1] == 2:
            p_norm = nn.functional.normalize(pred, p=2, dim=-1, eps=self.eps)
            cos_sim = torch.clamp((p_norm * t_norm).sum(dim=-1), -1.0 + self.eps, 1.0 - self.eps)
            delta_rad = torch.acos(cos_sim)
            smooth_l1 = torch.where(
                delta_rad < self.beta,
                0.5 * (delta_rad ** 2) / self.beta,
                delta_rad - 0.5 * self.beta
            )
            return smooth_l1.mean()

        logits = pred[:, :2]
        log_pi = nn.functional.log_softmax(logits, dim=-1)

        v1 = nn.functional.normalize(pred[:, 2:4], p=2, dim=-1, eps=self.eps)
        v2 = nn.functional.normalize(pred[:, 4:6], p=2, dim=-1, eps=self.eps)

        cos_sim1 = torch.clamp((v1 * t_norm).sum(dim=-1), -1.0 + self.eps, 1.0 - self.eps)
        cos_sim2 = torch.clamp((v2 * t_norm).sum(dim=-1), -1.0 + self.eps, 1.0 - self.eps)

        delta1 = torch.acos(cos_sim1)
        delta2 = torch.acos(cos_sim2)

        huber1 = torch.where(delta1 < self.beta, 0.5 * (delta1 ** 2) / self.beta, delta1 - 0.5 * self.beta)
        huber2 = torch.where(delta2 < self.beta, 0.5 * (delta2 ** 2) / self.beta, delta2 - 0.5 * self.beta)

        scaled_logits = torch.stack([log_pi[:, 0] - (huber1 / self.temperature),
                                     log_pi[:, 1] - (huber2 / self.temperature)], dim=-1)
        nll = -torch.logsumexp(scaled_logits, dim=-1)
        total_loss = nll.mean()

        if self.entropy_weight > 0.0:
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * log_pi).sum(dim=-1).mean()
            total_loss = total_loss - self.entropy_weight * entropy

        return total_loss

class AngularCosineLoss(nn.Module):
    """
    Cyclic Angular Cosine Loss on the unit circle S^1:
        L(y_pred, y_true) = 1 - <y_pred_norm, y_true_norm> = 1 - cos(theta_pred - theta_true)
    Smoothly and continuously penalizes circular deviation across the 24-hour / midnight boundary.
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_norm   = nn.functional.normalize(pred, p=2, dim=-1, eps=self.eps)
        target_norm = nn.functional.normalize(target, p=2, dim=-1, eps=self.eps)
        cosine_sim  = (pred_norm * target_norm).sum(dim=-1)
        loss = 1.0 - cosine_sim
        return loss.mean()

class CyclicMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.mse(pred, target)

def get_loss_criterion(loss_type: Optional[str] = None, beta_minutes: float = 10.0) -> nn.Module:
    lt = (loss_type or getattr(cfg, "LOSS_FUNCTION", "circular_mixture")).lower()
    if getattr(cfg, "USE_MIXTURE_HEAD", False) or "mix" in lt:
        temp = getattr(cfg, "MIXTURE_TEMPERATURE", 0.15)
        entropy_weight = getattr(cfg, "ENTROPY_WEIGHT", 0.0)
        return CircularMixtureLoss(beta_minutes=beta_minutes, temperature=temp, entropy_weight=entropy_weight)
    elif "smooth_l1" in lt or "huber" in lt or "geodesic" in lt:
        return CircularSmoothL1Loss(beta_minutes=beta_minutes)
    elif "cosine" in lt or "angular" in lt:
        return AngularCosineLoss()
    elif "mse" in lt:
        return CyclicMSELoss()
    return CircularSmoothL1Loss(beta_minutes=beta_minutes)

def cyclic_mae_minutes(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_min   = decode_time_tensor(pred)
    target_min = decode_time_tensor(target)
    diff = torch.abs(pred_min - target_min)
    return torch.min(diff, MINUTES_PER_DAY - diff).mean()

# ---------------------------------------------------------------------------
# Mixup & label noise
# ---------------------------------------------------------------------------
def mixup_batch(
    images:   torch.Tensor,
    metadata: torch.Tensor,
    targets:  torch.Tensor,
    alpha:    float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if alpha <= 0.0:
        return images, metadata, targets
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    idx = torch.randperm(images.size(0), device=images.device)
    mixed_targets = lam * targets + (1 - lam) * targets[idx]
    # Re-normalize onto unit circle S^1 to preserve cyclic coordinate manifold
    mixed_targets = nn.functional.normalize(mixed_targets, p=2, dim=-1)
    return (
        lam * images   + (1 - lam) * images[idx],
        lam * metadata + (1 - lam) * metadata[idx],
        mixed_targets,
    )

def add_label_noise(targets: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    """
    Applies circular angular perturbation (von Mises / wrapped normal)
    directly to angle theta = atan2(sin, cos) in radians, preserving ||y||_2 = 1.
    """
    if std <= 0.0:
        return targets
    theta = torch.atan2(targets[:, 0], targets[:, 1])
    noise_rad = torch.randn_like(theta) * (std * 2.0 * torch.pi)
    noisy_theta = theta + noise_rad
    return torch.stack([torch.sin(noisy_theta), torch.cos(noisy_theta)], dim=-1)


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------
def train_one_epoch(
    model:       TimeOfDayModel,
    loader:      DataLoader,
    optimizer:   torch.optim.Optimizer,
    criterion:   nn.Module,
    device:      torch.device,
    scaler:      Optional[torch.cuda.amp.GradScaler] = None,
    mixup_alpha: float = 0.0,
    label_noise: float = 0.0,
    pbar:        Optional[tqdm] = None,
    accum_steps: int = 1,
) -> Tuple[float, float]:
    model.train()
    total_loss = total_mae = 0.0

    optimizer.zero_grad()

    for idx, (images, metadata, targets) in enumerate(loader):
        # Channels last optimization
        mem_fmt = torch.channels_last if cfg.USE_CHANNELS_LAST else torch.contiguous_format
        images = images.to(device, non_blocking=True, memory_format=mem_fmt)
        metadata = metadata.to(device, non_blocking=True)
        targets  = targets.to(device, non_blocking=True)

        images, metadata, targets = mixup_batch(images, metadata, targets, alpha=mixup_alpha)
        targets = add_label_noise(targets, std=label_noise)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                preds = model(images, metadata)
                loss  = criterion(preds, targets) / accum_steps
            scaler.scale(loss).backward()
            
            if (idx + 1) % accum_steps == 0 or (idx + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            preds = model(images, metadata)
            loss  = criterion(preds, targets) / accum_steps
            loss.backward()
            
            if (idx + 1) % accum_steps == 0 or (idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

        # Re-multiply by accum_steps so logging reflects actual batch loss
        batch_loss = loss.item() * accum_steps
        batch_mae  = cyclic_mae_minutes(preds.detach().cpu(), targets.detach().cpu()).item()
        
        total_loss += batch_loss
        total_mae  += batch_mae

        if pbar is not None:
            pbar.set_postfix(loss=f"{batch_loss:.4f}", mae=f"{batch_mae:.1f}m", refresh=False)
            pbar.update(1)

    n = len(loader)
    return total_loss / n, total_mae / n

@torch.no_grad()
def evaluate(
    model:      TimeOfDayModel,
    loader:     DataLoader,
    criterion:  nn.Module,
    device:     torch.device,
    use_tta:    bool = False,
    tta_passes: int  = 4,
    pbar:       Optional[tqdm] = None,
) -> Tuple[float, float]:
    model.eval()
    total_loss = total_mae = 0.0
    mem_fmt = torch.channels_last if cfg.USE_CHANNELS_LAST else torch.contiguous_format

    for images, metadata, targets in loader:
        images   = images.to(device, non_blocking=True, memory_format=mem_fmt)
        metadata = metadata.to(device, non_blocking=True)
        targets  = targets.to(device, non_blocking=True)

        if cfg.USE_AMP and device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                preds = (
                    tta_predict(model, images, metadata, n_passes=tta_passes)
                    if (use_tta and tta_passes > 1) else
                    model(images, metadata)
                )
                loss = criterion(preds, targets)
        else:
            preds = (
                tta_predict(model, images, metadata, n_passes=tta_passes)
                if (use_tta and tta_passes > 1) else
                model(images, metadata)
            )
            loss = criterion(preds, targets)

        total_loss += loss.item()
        total_mae  += cyclic_mae_minutes(preds.cpu(), targets.cpu()).item()

        if pbar is not None:
            pbar.update(1)

    n = len(loader)
    return total_loss / n, total_mae / n

@torch.no_grad()
def evaluate_with_log(
    model:      TimeOfDayModel,
    loader:     DataLoader,
    criterion:  nn.Module,
    device:     torch.device,
    use_tta:    bool = False,
    tta_passes: int  = 4,
) -> Tuple[float, float, List[str], List[float], List[float]]:
    model.eval()
    total_loss = total_mae = 0.0
    mem_fmt = torch.channels_last if cfg.USE_CHANNELS_LAST else torch.contiguous_format

    all_paths:   List[str]   = []
    all_preds:   List[float] = []
    all_actuals: List[float] = []
    all_m1:      List[float] = []
    all_m2:      List[float] = []
    all_p1:      List[float] = []
    all_p2:      List[float] = []

    subset  = loader.dataset
    dataset = subset.dataset
    path_iter = iter(dataset.samples[i][0] for i in subset.indices)

    for images, metadata, targets in loader:
        images   = images.to(device, non_blocking=True, memory_format=mem_fmt)
        metadata = metadata.to(device, non_blocking=True)
        targets  = targets.to(device, non_blocking=True)

        if cfg.USE_AMP and device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                preds = (
                    tta_predict(model, images, metadata, n_passes=tta_passes)
                    if (use_tta and tta_passes > 1) else
                    model(images, metadata)
                )
                loss = criterion(preds, targets)
        else:
            preds = (
                tta_predict(model, images, metadata, n_passes=tta_passes)
                if (use_tta and tta_passes > 1) else
                model(images, metadata)
            )
            loss = criterion(preds, targets)

        total_loss += loss.item()
        total_mae  += cyclic_mae_minutes(preds.cpu(), targets.cpu()).item()

        if preds.shape[-1] > 2:
            from TimeOfDayDataLoader import decode_mixture_tensor
            best_mins, m1, m2, probs = decode_mixture_tensor(preds.cpu())
            all_preds.extend(best_mins.tolist())
            all_m1.extend(m1.tolist())
            all_m2.extend(m2.tolist())
            all_p1.extend(probs[:, 0].tolist())
            all_p2.extend(probs[:, 1].tolist())
        else:
            all_preds.extend(decode_time_tensor(preds.cpu()).tolist())

        all_actuals.extend(decode_time_tensor(targets.cpu()).tolist())
        all_paths.extend(next(path_iter) for _ in range(images.size(0)))

    n = len(loader)
    has_mix = len(all_m1) > 0
    return total_loss / n, total_mae / n, all_paths, all_preds, all_actuals, (all_m1 if has_mix else None), (all_m2 if has_mix else None), (all_p1 if has_mix else None), (all_p2 if has_mix else None)

# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def save_checkpoint(model, optimizer, scheduler, epoch, val_mae, path):
    torch.save({
        "epoch":     epoch,
        "val_mae":   val_mae,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, path)
    log.info(f"Checkpoint saved -> {path}")

def load_checkpoint(path, model, optimizer=None, scheduler=None,
                    device=torch.device("cpu")) -> int:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    
    state_dict = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.replace("_orig_mod.", "", 1): v for k, v in state_dict.items()}
    
    raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
    raw_model.load_state_dict(state_dict)
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    log.info(f"Loaded checkpoint '{path}'  (epoch {ckpt['epoch']}, "
             f"val MAE {ckpt['val_mae']:.2f} min)")
    return ckpt["epoch"]

# ---------------------------------------------------------------------------
# Training log helpers
# ---------------------------------------------------------------------------
def _log_epoch(log_path, fold, epoch, train_loss, train_mae, val_loss, val_mae):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    record = {
        "type": "epoch", "fold": fold, "epoch": epoch,
        "train_loss": train_loss, "train_mae": float(train_mae),
        "val_loss": val_loss, "val_mae": float(val_mae),
    }
    with open(log_path, "a") as f:
        f.write(_json.dumps(record) + "\n")

def _log_images(log_path, image_paths, pred_mins, actual_mins, mode1_mins=None, mode2_mins=None, p1_vals=None, p2_vals=None):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a") as f:
        for idx, (path, pred, actual) in enumerate(zip(image_paths, pred_mins, actual_mins)):
            rec = {
                "type": "image", "path": path,
                "pred_min": float(pred), "actual_min": float(actual),
            }
            if mode1_mins is not None and idx < len(mode1_mins):
                rec["mode1_min"] = float(mode1_mins[idx])
                rec["mode2_min"] = float(mode2_mins[idx])
                rec["prob1"] = float(p1_vals[idx])
                rec["prob2"] = float(p2_vals[idx])
            f.write(_json.dumps(rec) + "\n")

# ---------------------------------------------------------------------------
# Model Setup Helper
# ---------------------------------------------------------------------------
def build_and_compile_model(device: torch.device, params: dict = None) -> TimeOfDayModel:
    model = TimeOfDayModel(
        pretrained=cfg.PRETRAINED,
        freeze_until=params.get("freeze_until", cfg.FREEZE_UNTIL) if params else cfg.FREEZE_UNTIL,
        hidden_dim=params.get("hidden_dim", cfg.HIDDEN_DIM) if params else cfg.HIDDEN_DIM,
        dropout=params.get("dropout", 0.0) if params else 0.0,
        use_film=getattr(cfg, "USE_FILM", True),
        use_mixture_head=getattr(cfg, "USE_MIXTURE_HEAD", True),
        num_modes=getattr(cfg, "NUM_MIXTURE_MODES", 2),
    ).to(device)
    
    if cfg.USE_CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)
        
    if cfg.USE_COMPILE and int(torch.__version__.split('.')[0]) >= 2:
        log.info("Compiling model with torch.compile() ...")
        model = torch.compile(model)
        
    return model

# ---------------------------------------------------------------------------
# Single-fold training
# ---------------------------------------------------------------------------
def train_fold(fold: int, device: torch.device) -> float:
    # Acquire active parameters (from best_params JSON or CLI overrides)
    params = cfg.PARAMS if cfg.PARAMS else cfg.load_params_from_json()
    
    jsonl_path = os.path.join(cfg.OUTPUT_DIR, f"train_log_{cfg.MODEL}.jsonl")

    aug_mag = params.get("aug_magnitude", getattr(cfg, "AUG_MAGNITUDE", "heavy"))
    train_dataset = TimeOfDayDataset(
        image_dir=cfg.IMAGE_DIR,
        transform=get_transforms(augment=True, magnitude=aug_mag),
    )
    val_dataset = TimeOfDayDataset(
        image_dir=cfg.IMAGE_DIR,
        transform=get_transforms(augment=False),
    )

    batch_size = params.get("batch_size", cfg.BATCH_SIZE)
    accum_steps = params.get("accum_steps", cfg.ACCUM_STEPS)

    train_loader, val_loader = create_dataloaders(
        train_dataset, val_dataset, fold=fold, n_splits=cfg.N_SPLITS,
        batch_size=batch_size, num_workers=cfg.NUM_WORKERS,
        val_ratio=cfg.VAL_RATIO, use_weighted_sampler=cfg.WEIGHTED_SAMPLER,
        split_strategy=getattr(cfg, "SPLIT_STRATEGY", "kfold"),
    )

    model = build_and_compile_model(device, params)
    log.info(f"Fold {fold} | trainable params: {model.count_trainable_params():,}")

    beta_minutes = params.get("beta_minutes", getattr(cfg, "BETA_MINUTES", 10.0))
    criterion = get_loss_criterion(getattr(cfg, "LOSS_FUNCTION", "circular_smooth_l1"), beta_minutes)
    optimizer = get_optimizer(model, params["lr"], params["weight_decay"])
    scheduler = get_scheduler(optimizer, epochs=cfg.EPOCHS, eta_min=params["eta_min"])
    scaler = torch.amp.GradScaler('cuda') if (cfg.USE_AMP and device.type == "cuda") else None

    start_epoch = 0
    if cfg.CHECKPOINT:
        start_epoch = load_checkpoint(cfg.CHECKPOINT, model, optimizer, scheduler, device)

    best_val_mae = float("inf")
    best_epoch   = 0
    epochs_no_improve = 0
    patience     = getattr(cfg, "EARLY_STOPPING_PATIENCE", None)
    best_ckpt    = os.path.join(cfg.OUTPUT_DIR, f"best_{cfg.MODEL}_fold{fold}.pt")

    n_train_batches = len(train_loader)
    n_val_batches   = len(val_loader)
    total_batches   = n_train_batches + n_val_batches

    for epoch in range(start_epoch, cfg.EPOCHS):
        t0 = time.time()

        if cfg.UNFREEZE_EPOCH is not None and epoch == cfg.UNFREEZE_EPOCH:
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            raw_model.unfreeze_all()
            optimizer = get_optimizer(model, params["lr"] * 0.1, params["weight_decay"])
            scheduler = get_scheduler(optimizer, epochs=cfg.EPOCHS - epoch, eta_min=params["eta_min"])
            log.info(f"Backbone unfrozen at epoch {epoch + 1} (LR x 0.1)")

        desc = f"Fold {fold}  Ep {epoch+1:>3}/{cfg.EPOCHS}"
        with tqdm(total=total_batches, desc=desc, unit="batch", leave=False, dynamic_ncols=True, colour="cyan") as pbar:
            pbar.set_description(f"{desc} [train]")
            train_loss, train_mae = train_one_epoch(
                model, train_loader, optimizer, criterion, device, scaler,
                mixup_alpha=params.get("mixup_alpha", cfg.MIXUP_ALPHA),
                label_noise=params.get("label_noise", cfg.LABEL_NOISE_STD),
                pbar=pbar, accum_steps=accum_steps
            )
            pbar.set_description(f"{desc} [val]  ")
            val_loss, val_mae = evaluate(
                model, val_loader, criterion, device,
                use_tta=cfg.TTA_ENABLED, tta_passes=cfg.TTA_FLIPS, pbar=pbar,
            )

        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]
        is_best = val_mae < best_val_mae

        log.info(
            f"Fold {fold}  Ep {epoch+1:>3}/{cfg.EPOCHS}  "
            f"loss {train_loss:.5f}/{val_loss:.5f}  "
            f"MAE {train_mae:6.1f}/{val_mae:6.1f}m  "
            f"lr {lr_now:.2e}  {elapsed:.1f}s"
            + ("  * best" if is_best else "")
        )

        _log_epoch(jsonl_path, fold, epoch + 1, train_loss, train_mae, val_loss, val_mae)

        if is_best:
            best_val_mae = val_mae
            best_epoch   = epoch + 1
            epochs_no_improve = 0
            save_checkpoint(model, optimizer, scheduler, epoch + 1, val_mae, best_ckpt)
        else:
            epochs_no_improve += 1
            if patience is not None and epochs_no_improve >= patience:
                log.info(
                    f"Early stopping triggered at epoch {epoch + 1}: no validation MAE improvement "
                    f"for {epochs_no_improve} consecutive epochs (best was {best_val_mae:.2f}m at Epoch {best_epoch})."
                )
                break

    # Load best checkpoint and log image diagnostics
    load_checkpoint(best_ckpt, model, device=device)
    val_loss, val_mae, image_paths, pred_mins, actual_mins, m1, m2, p1, p2 = evaluate_with_log(
        model, val_loader, criterion, device, use_tta=cfg.TTA_ENABLED, tta_passes=cfg.TTA_FLIPS
    )
    _log_images(jsonl_path, image_paths, pred_mins, actual_mins, m1, m2, p1, p2)
    log.info(f"Per-image diagnostics logged -> {jsonl_path}")

    log.info(f"Fold {fold} complete -- best val MAE: {best_val_mae:.2f} min ")

    del model, optimizer, scheduler, train_loader, val_loader
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_val_mae

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Train Time-of-Day Swin-T Model")
    parser.add_argument("--model", type=str, default="swin_t", help="Model to train (default: swin_t)")
    parser.add_argument("--params-file", type=str, default=None, help="Path to best_params JSON (default: checkpoints/best_params_{model}.json)")
    parser.add_argument("--fold", type=int, default=None, help="Specific cross-validation fold to train (0-4)")
    parser.add_argument("--train-all-folds", action="store_true", default=None, help="Train all 5 cross-validation folds")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--weight-decay", type=float, default=None, help="Weight decay override")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate override")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override")
    parser.add_argument("--accum-steps", type=int, default=None, help="Gradient accumulation steps override")
    parser.add_argument("--aug-magnitude", type=str, choices=["none", "light", "moderate", "heavy"], default=None, help="Augmentation intensity")
    parser.add_argument("--mixup-alpha", type=float, default=None, help="Mixup alpha parameter")
    parser.add_argument("--label-noise", type=float, default=None, help="Label noise std")
    parser.add_argument("--beta-minutes", type=float, default=None, help="Circular Huber threshold beta in minutes")
    parser.add_argument("--loss", dest="loss_function", type=str, choices=["circular_mixture", "circular_smooth_l1", "angular_cosine", "cyclic_mse"], default=None, help="Loss function")
    parser.add_argument("--use-mixture-head", dest="use_mixture_head", action="store_true", default=None, help="Enable bimodal circular mixture head")
    parser.add_argument("--no-mixture-head", dest="use_mixture_head", action="store_false", help="Disable bimodal circular mixture head")
    parser.add_argument("--mixture-temp", dest="mixture_temperature", type=float, default=None, help="Mixture temperature")
    parser.add_argument("--entropy-weight", dest="entropy_weight", type=float, default=None, help="Mixture entropy regularization weight")
    parser.add_argument("--split-strategy", dest="split_strategy", type=str, choices=["kfold", "shufflesplit"], default=None, help="Cross-validation splitting strategy")
    parser.add_argument("--early-stopping", "--patience", dest="early_stopping", type=int, default=None, help="Patience (epochs without improvement) before early stopping")
    parser.add_argument("--eval-only", action="store_true", default=False, help="Run evaluation only")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint for resume or evaluation")
    parser.add_argument("--no-compile", action="store_true", default=False, help="Disable torch.compile")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for checkpoints and logs")
    
    args, unknown = parser.parse_known_args()

    # Automatically resolve params file if not explicitly given
    if args.params_file is None:
        candidate = os.path.join(cfg.OUTPUT_DIR, f"best_params_{args.model}.json")
        if os.path.isfile(candidate):
            args.params_file = candidate

    # Apply JSON params and CLI overrides to Config
    cfg.apply_args(args)

    setup_logging(cfg.OUTPUT_DIR)

    torch.manual_seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    eff_bs = cfg.BATCH_SIZE * cfg.ACCUM_STEPS
    p = cfg.PARAMS
    log.info("=" * 60)
    log.info(f"Time-of-Day Estimation  --  {cfg.MODEL.upper()}")
    log.info(f"Device        : {device}")
    log.info(f"Model         : {cfg.MODEL}")
    log.info(f"Params file   : {cfg.PARAMS_FILE if os.path.isfile(cfg.PARAMS_FILE) else 'Class defaults'}")
    log.info(f"Active Params : lr={p.get('lr', cfg.LR):.2e}, wd={p.get('weight_decay', cfg.WEIGHT_DECAY):.2e}, drop={p.get('dropout', cfg.DROPOUT)}, beta={p.get('beta_minutes', cfg.BETA_MINUTES)}m")
    log.info(f"Image size    : {cfg.IMAGE_SIZE}px")
    log.info(f"Batch Size    : Physical {cfg.BATCH_SIZE} | Effective {eff_bs}")
    log.info(f"Optimizers    : Compile={cfg.USE_COMPILE}, AMP={cfg.USE_AMP}, 8-bit={cfg.USE_8BIT_OPTIM}, NHWC={cfg.USE_CHANNELS_LAST}")
    log.info("=" * 60)

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    if cfg.EVAL_ONLY:
        assert cfg.CHECKPOINT, "EVAL_ONLY requires a CHECKPOINT path."
        dataset = TimeOfDayDataset(image_dir=cfg.IMAGE_DIR, transform=get_transforms(augment=False))
        _, val_loader = create_dataloaders(
            dataset, dataset, fold=cfg.FOLD, n_splits=cfg.N_SPLITS,
            batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS,
        )
        model = build_and_compile_model(device, p)
        load_checkpoint(cfg.CHECKPOINT, model, device=device)
        criterion = get_loss_criterion(getattr(cfg, "LOSS_FUNCTION", "circular_smooth_l1"), getattr(cfg, "BETA_MINUTES", 10.0))
        val_loss, val_mae = evaluate(
            model, val_loader, criterion, device,
            use_tta=cfg.TTA_ENABLED, tta_passes=cfg.TTA_FLIPS,
        )
        log.info(f"Eval -- loss: {val_loss:.6f}  |  MAE: {val_mae:.2f} min")
        return

    if cfg.TRAIN_ALL_FOLDS:
        fold_maes = []
        for fold in range(cfg.N_SPLITS):
            log.info(f"{'='*20}  FOLD {fold + 1}/{cfg.N_SPLITS}  {'='*20}")
            fold_maes.append(train_fold(fold, device))

        log.info("=" * 60)
        log.info("Cross-validation results")
        for i, m in enumerate(fold_maes):
            log.info(f"  Fold {i}: {m:.2f} min")
        log.info(f"  Mean MAE: {sum(fold_maes)/len(fold_maes):.2f} min")
        log.info("=" * 60)
    else:
        log.info(f"Fold: {cfg.FOLD} / {cfg.N_SPLITS}")
        train_fold(cfg.FOLD, device)

if __name__ == "__main__":
    if mp.get_start_method(allow_none=True) != 'spawn':
        mp.set_start_method('spawn', force=True)
    main()