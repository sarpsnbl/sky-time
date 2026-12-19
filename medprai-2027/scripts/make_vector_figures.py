"""Regenerate the PNG figures of the paper as vector PDFs with print-legible text.

Wraps the repo's visualize.py: each figure canvas is resized to its printed size
(LNCS text width 12.2 cm), long in-plot titles are dropped (the captions carry
them), and all text is forced into [MIN_PT, MIN_PT + 1.5] pt.
Usage (from anywhere):
    python medprai-2027/scripts/make_vector_figures.py [--only train eval pca data]
Set FIG_PREVIEW_DIR to also dump PNG previews.
"""
import os
import sys
import argparse
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

try:
    import torch  # noqa: F401
except ImportError:  # log-based figures do not need torch
    sys.modules["torch"] = types.ModuleType("torch")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import visualize as V

TEXTWIDTH_IN = 12.2 / 2.54  # LNCS text width
MIN_PT = 6.3
HEIGHT_BOOST = {"pca_scree_variance": 1.1, "pca_feature_loadings": 1.0, "dataset_temporal": 1.0,
                "cyclic_polar_error": 1.0, "predictions_scatter": 1.12}  # others: 1.12 (small canvases need some extra height)
LINE_SCALE = 0.55
# printed width as a fraction of text width (matches \includegraphics in paper.tex)
PRINT_FRAC = {
    "dataset_temporal": 0.92, "pca_scree_variance": 0.90, "pca_feature_loadings": 0.90,
    "training_convergence": 1.0, "predictions_scatter": 1.0,
    "cyclic_polar_error": 0.68, "error_distribution": 1.0,
}

_orig_savefig = plt.savefig


def _stem_tweaks(stem, fig):
    """Per-figure adjustments (run before font enforcement)."""
    axes = fig.axes
    if stem == "predictions_scatter":
        for ax in axes[:2]:
            ax.set_xticks(range(0, 25, 6))
            ax.set_yticks(range(0, 25, 6))
            ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 6)])
            ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 25, 6)])
            ax.set_xlabel("Ground truth (HH:MM)")
            ax.set_ylabel("Predicted (HH:MM)")
        # compact stat boxes: the other numbers are in Table 2 / the text
        for ax in axes[:2]:
            for tx in ax.texts:
                lines = tx.get_text().split("\n")
                if len(lines) == 4:
                    tx.set_text("\n".join([lines[0], lines[3]]))
    if stem == "training_convergence":
        lg = axes[0].get_legend()
        if lg is not None:
            axes[0].legend(handles=lg.legend_handles, labels=[t.get_text().replace("(Min: ", "(") for t in lg.get_texts()],
                           loc="upper right", ncol=1, fontsize=MIN_PT, framealpha=0.92, columnspacing=0.8,
                           handlelength=1.2, borderpad=0.3)
        axes[0].set_ylim(0, 170)
        axes[0].set_ylabel("MAE (minutes)")
        axes[1].set_ylabel("Mixture loss (softmin NLL)")
    if stem == "error_distribution":
        for ax, loc in zip(axes[:2], ("center right", "lower right")):
            lg = ax.get_legend()
            if lg is not None:
                ax.legend(handles=lg.legend_handles, labels=[t.get_text() for t in lg.get_texts()],
                          loc=loc, fontsize=MIN_PT, framealpha=0.92, handlelength=1.4, borderpad=0.3)


def _post_layout(stem, fig):
    """Adjustments that must follow tight_layout."""
    axes = fig.axes
    if stem == "predictions_scatter":
        fig.subplots_adjust(left=0.11, right=0.86, wspace=0.42)
        if len(axes) > 2:
            p = axes[1].get_position()
            axes[2].set_position([p.x1 + 0.03, p.y0, 0.02, p.height])
    if stem == "cyclic_polar_error" and len(axes) > 1:
        p = axes[1].get_position()
        axes[1].set_position([p.x0 + 0.06, p.y0, p.width, p.height])



def _savefig(path, *a, **k):
    stem = os.path.splitext(os.path.basename(path))[0]
    fig = plt.gcf()
    if stem not in PRINT_FRAC:
        return _orig_savefig(path, *a, **k)
    w, h = fig.get_size_inches()
    pw = PRINT_FRAC[stem] * TEXTWIDTH_IN
    fig.set_size_inches(pw, h * pw / w * HEIGHT_BOOST.get(stem, 1.12))  # canvas == printed size
    for ax in fig.axes:
        t = ax.get_title()
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
        if t[:3] in ("(a)", "(b)"):
            ax.set_title(t[:3], loc="left", fontsize=MIN_PT + 1, fontweight="bold")
        leg = ax.get_legend()
        if leg is not None:
            for lt in leg.get_texts():
                s = lt.get_text()
                for old, new in (("th Percentile", "th pct."), ("Primary Mode", "Primary"),
                                 ("Oracle Disambiguation", "Oracle"), (" min", ""), ("Mean ", "")):
                    s = s.replace(old, new)
                lt.set_text(s)
            leg.set_title(None)
        for ln in ax.get_lines():
            ln.set_linewidth(ln.get_linewidth() * LINE_SCALE)
            ln.set_markersize(ln.get_markersize() * LINE_SCALE)
        for c in ax.collections:
            try:
                c.set_sizes([s * 0.35 for s in c.get_sizes()] or [4])
            except Exception:
                pass
    _stem_tweaks(stem, fig)
    fig.canvas.draw()  # materialise tick labels so they are resized as well
    for ax in fig.axes:
        ax.tick_params(labelsize=MIN_PT)
    for t in fig.findobj(mtext.Text):
        if not t.get_text():
            continue
        if t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
        elif t.get_fontsize() > MIN_PT + 1.0:
            t.set_fontsize(MIN_PT + 1.0)
    try:
        fig.tight_layout(pad=0.4)
    except Exception:
        pass
    _post_layout(stem, fig)
    out = os.path.join(os.path.dirname(path), stem + ".pdf")
    k = dict(k)
    k.pop("dpi", None)
    k.update(format="pdf", bbox_inches="tight", pad_inches=0.02)
    prev = os.environ.get("FIG_PREVIEW_DIR")
    if prev:
        os.makedirs(prev, exist_ok=True)
        _orig_savefig(os.path.join(prev, stem + ".png"), dpi=250, bbox_inches="tight")
    return _orig_savefig(out, *a, **k)


plt.savefig = _savefig

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["train", "eval", "pca", "data"])
    ap.add_argument("--out", default=os.path.join("medprai-2027", "figures"))
    a = ap.parse_args()
    V.setup_style()
    os.makedirs(a.out, exist_ok=True)
    if "train" in a.only:
        V.plot_training_results(a.out)
    if "eval" in a.only:
        V.plot_prediction_diagnostics(a.out)
    if "pca" in a.only:
        V.plot_pca_analysis(a.out)
    if "data" in a.only:
        V.plot_dataset_distribution(a.out)
    stray = os.path.join(a.out, "fold_mae_barchart.png")
    if os.path.exists(stray):  # Fig. 6 comes from generate_fold_mae.py (vector already)
        os.remove(stray)







