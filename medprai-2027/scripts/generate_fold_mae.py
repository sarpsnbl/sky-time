"""Standalone vector PDF generator for Figure 6 (fold_mae_barchart.pdf).

Adapted from plot_training_results() in the repository's visualize.py using the
exact five-fold validation MAE values from Table 1 of the paper. Scaled 1:1 for
Springer LNCS 0.85\\textwidth (10.37 cm = 4.083 in) so all plot lettering renders
at ~7.2-8.5 pt (>= 6 pt Springer minimum) with embedded Type 42 fonts.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_fold_mae_pdf(out_path: Path) -> Path:
    palette = {
        "primary": "#2b5c8f",
        "secondary": "#d95f02",
        "dark": "#212529",
        "muted": "#6c757d",
        "light_gray": "#e9ecef",
        "white": "#ffffff",
    }

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": palette["muted"],
        "axes.linewidth": 0.7,
        "grid.color": palette["light_gray"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "figure.facecolor": palette["white"],
        "axes.facecolor": palette["white"],
    })

    fold_best_maes = [37.83, 39.64, 29.99, 24.58, 31.16]
    fold_names = [f"Fold {i}" for i in range(len(fold_best_maes))]

    # Match visualize.py: population s.d. (ddof=0) -> 32.64 ± 5.48 min
    mean_score = float(np.mean(fold_best_maes))
    std_score = float(np.std(fold_best_maes, ddof=0))

    # 1:1 physical canvas matching 0.85\textwidth in LNCS (0.85 * 4.803 in = 4.083 in)
    fig, ax = plt.subplots(figsize=(4.08, 2.62))

    bars = ax.bar(
        fold_names,
        fold_best_maes,
        color=palette["primary"],
        width=0.52,
        alpha=0.85,
        edgecolor=palette["dark"],
        linewidth=0.8,
    )

    for bar, score in zip(bars, fold_best_maes):
        y_pos = bar.get_height() + 1.2
        if abs(y_pos - mean_score) < 1.8:
            y_pos = mean_score + 1.8
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{score:.1f}m",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=palette["dark"],
            bbox=dict(
                boxstyle="round,pad=0.20",
                facecolor=palette["white"],
                edgecolor="#bdc1c6",
                alpha=0.95,
                linewidth=0.6,
            ),
        )

    ax.axhline(
        mean_score,
        color=palette["secondary"],
        linestyle="--",
        linewidth=1.5,
        label=f"5-Fold Mean MAE: {mean_score:.2f} ± {std_score:.2f} min",
    )
    ax.set_ylabel("Validation MAE (Minutes)", fontsize=7.8, fontweight="bold")
    ax.set_title(
        "Swin-T 5-Fold Cross-Validation Performance",
        fontsize=8.5,
        fontweight="bold",
        pad=7,
    )
    ax.tick_params(axis="both", labelsize=7.5)
    ax.set_ylim(0, max(fold_best_maes) * 1.32)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper right", framealpha=0.95, fontsize=7.2)

    fig.tight_layout(pad=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent.parent / "figures" / "fold_mae_barchart.pdf"
    saved = plot_fold_mae_pdf(default_out)
    print(f"Saved vector PDF: {saved}")
