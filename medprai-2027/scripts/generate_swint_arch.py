"""Standalone vector PDF generator for Figure 4 (swint_arch.pdf).

Adapted from plot_architecture() in the repository's visualize.py, scaled 1:1
for Springer LNCS text width (12.2 cm = 4.803 in) so all diagram text renders
at ~7.4 pt (>= 6 pt Springer minimum, within 7-8 pt target) using true vector
primitives and embedded Type 42 fonts.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def plot_architecture_pdf(out_path: Path) -> Path:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "bf",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    # Exact 1:1 physical canvas matching LNCS \textwidth (12.2 cm = 4.803 in)
    fig_w, fig_h = 4.80, 4.55
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(0.0, fig_h)
    ax.axis("off")

    pad = 0.04
    col_w = 2.24
    full_w = 4.56
    x_left = 1.18
    x_right = 3.62
    x_mid = 2.40

    # (x, y, box_w, box_h, text, facecolor, edgecolor)
    nodes = {
        "img": (
            x_left, 4.29, col_w, 0.36,
            "Sky Image\n(512 × 512 × 3)",
            "#E8F0FE", "#1A73E8",
        ),
        "swin_t": (
            x_left, 3.63, col_w, 0.44,
            "Swin-T Backbone\n(Shifted-Window Attention)",
            "#FCE8E6", "#D93025",
        ),
        "gap": (
            x_left, 2.97, col_w, 0.36,
            "Global Average Pooling\nVisual Embedding (768-D)",
            "#E6F4EA", "#1E8E3E",
        ),
        "meta": (
            x_right, 4.29, col_w, 0.36,
            "Multi-Tier Metadata\n30 Physical + 25 Optical PCA (55-D)",
            "#FEF7E0", "#F9AB00",
        ),
        "film_gen": (
            x_right, 3.63, col_w, 0.44,
            "FiLM Generator MLP\nLinear(55, 384) → LN → GELU\nLinear(384, 1536)",
            "#FEF7E0", "#E37400",
        ),
        "gamma_beta": (
            x_right, 2.97, col_w, 0.36,
            "FiLM Coefficients\n$\\gamma$ (768-D scale),  $\\beta$ (768-D bias)",
            "#FEF7E0", "#F9AB00",
        ),
        "film_mod": (
            x_mid, 2.29, full_w, 0.34,
            "FiLM Feature Modulation\n$\\hat{x} = (1 + \\gamma) \\odot x + \\beta$  (768-D)",
            "#F3E8FD", "#9334E6",
        ),
        "mlp1": (
            x_mid, 1.77, full_w, 0.34,
            "Dense Block 1\nLinear(768, 384) → LN → GELU → Dropout",
            "#E8F0FE", "#1A73E8",
        ),
        "mlp2": (
            x_mid, 1.25, full_w, 0.34,
            "Dense Block 2\nLinear(384, 192) → LN → GELU → Dropout",
            "#E8F0FE", "#1A73E8",
        ),
        "mixture_head": (
            x_mid, 0.73, full_w, 0.34,
            "Bimodal Circular Mixture Head\n$[\\pi_1, \\pi_2] = \\mathbf{Softmax}(\\ell / \\tau)$  |  $\\hat{v}_1, \\hat{v}_2 \\in S^1 \\times S^1$",
            "#E6F4EA", "#1E8E3E",
        ),
        "loss": (
            x_mid, 0.21, full_w, 0.34,
            "Circular Mixture Loss (Softmin NLL)\n$L_{\\mathbf{mix}} = -\\tau \\log \\sum \\pi_k \\exp(-L_{\\mathbf{Huber}}(\\hat{v}_k, y) / \\tau)$",
            "#FCE8E6", "#D93025",
        ),
    }

    for _, (x, y, w, h, text, fcolor, ecolor) in nodes.items():
        box = patches.FancyBboxPatch(
            (x - w / 2.0, y - h / 2.0), w, h,
            boxstyle=f"round,pad={pad},rounding_size=0.08",
            edgecolor=ecolor, facecolor=fcolor, linewidth=1.15, zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            x, y, text, ha="center", va="center",
            fontsize=7.3, fontweight="bold", linespacing=1.22,
            color="#1a1a1a", zorder=3,
        )

    def arrow(src: str, dst: str) -> None:
        sx, sy, _, sh, *_ = nodes[src]
        dx, dy, _, dh, *_ = nodes[dst]
        y1 = sy - sh / 2.0 - pad - 0.008
        y2 = dy + dh / 2.0 + pad + 0.008
        ax.annotate(
            "", xy=(dx, y2), xytext=(sx, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#3c4043", mutation_scale=9.5),
            zorder=1,
        )

    arrow("img", "swin_t")
    arrow("swin_t", "gap")
    arrow("meta", "film_gen")
    arrow("film_gen", "gamma_beta")
    arrow("gap", "film_mod")
    arrow("gamma_beta", "film_mod")
    arrow("film_mod", "mlp1")
    arrow("mlp1", "mlp2")
    arrow("mlp2", "mixture_head")
    arrow("mixture_head", "loss")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent.parent / "figures" / "swint_arch.pdf"
    saved = plot_architecture_pdf(default_out)
    print(f"Saved vector PDF: {saved}")
