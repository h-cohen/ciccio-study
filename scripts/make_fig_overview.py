"""Regenerate ``paper/fig_overview.{pdf,png}``: method-overview diagram for Figure 1.

Pure matplotlib (no new dependencies).  The canvas is laid out in inches on the
7.0 x 2.6 in figure requested for the paper, so every element is positioned
explicitly and no text is auto-wrapped.  The PDF is vector with TrueType
(Type 42) embedded fonts; the PNG is rendered at 300 dpi.

Usage::

    uv run --extra baseline python scripts/make_fig_overview.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper"

# ---------------------------------------------------------------- global style
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ------------------------------------------------------------------- palette
BLUE_EDGE = "#2F5FA8"
BLUE_FILL = "#DCE7F7"
RED_EDGE = "#C0504D"
RED_FILL = "#FBE3E0"
ORANGE_EDGE = "#D9862B"
ORANGE_FILL = "#FCEBD2"
NEUTRAL_EDGE = "#6B6B6B"
NEUTRAL_FILL = "#EFEFEF"
ARROW = "#4A4A4A"

W, H = 7.0, 2.6

fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)


def box(x0, y0, w, h, text, edge, fill, fontsize=8):
    """Rounded box with centred text; returns its geometry."""
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.08",
            linewidth=1.2,
            edgecolor=edge,
            facecolor=fill,
            zorder=2,
        )
    )
    ax.text(
        x0 + w / 2,
        y0 + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.2,
        color="#1B1B1B",
        zorder=3,
    )
    return x0, y0, w, h


def arrow(xa, ya, xb, yb):
    ax.add_patch(
        FancyArrowPatch(
            (xa, ya),
            (xb, yb),
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.1,
            color=ARROW,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


# ------------------------------------------------------------------- geometry
IX, IW = 0.05, 0.75
C1X, C1W = 0.86, 1.28
C2X, C2W = 2.20, 1.06
C3X, C3W = 3.32, 1.06
C4X, C4W = 4.44, 1.14
FX, FW = 5.74, 1.21
BOX_H = 0.60
GY, RY = 1.62, 0.62
GCY, RCY = GY + BOX_H / 2, RY + BOX_H / 2

# ---------------------------------------------------------------------- input
IY, IH = 1.00, 0.72
box(IX, IY, IW, IH, "$x$\n(time series)", NEUTRAL_EDGE, NEUTRAL_FILL, fontsize=8.5)

# ------------------------------------------------------------- Branch G (blue)
box(
    C1X, GY, C1W, BOX_H,
    "whitened channels\n[$x_w$, $|x|$, $\\mathrm{MA}_8(|x|)$]",
    BLUE_EDGE, BLUE_FILL,
)
box(C2X, GY, C2W, BOX_H, "MiniRocket MPV\n(random kernels)", BLUE_EDGE, BLUE_FILL)
box(C3X, GY, C3W, BOX_H, "standardize\n+ PCA-64\n(task 0)", BLUE_EDGE, BLUE_FILL)
box(
    C4X, GY, C4W, BOX_H,
    "per-class GMM\n$K=32$, fitted once",
    BLUE_EDGE, BLUE_FILL,
)
ax.text(
    C4X + C4W / 2, 1.44, "retained:\nGMM parameters",
    ha="center", va="center", fontsize=8, style="italic", color=BLUE_EDGE,
    linespacing=1.2,
)

# ------------------------------------------------------ Branch R (red/salmon)
box(
    C1X, RY, C1W, BOX_H,
    "MiniRocket PPV+MPV\n+ EMG + covariance",
    RED_EDGE, RED_FILL,
)
box(C2X, RY, C2W, BOX_H, "standardize\n(task 0)", RED_EDGE, RED_FILL)
box(
    C3X, RY, C3W, BOX_H,
    "random ReLU lift\nwidth $M$,\nfrom seed",
    RED_EDGE, RED_FILL,
)
box(
    C4X, RY, C4W, BOX_H,
    "recursive ridge\nGram $G$, $C$, GCV $\\lambda$",
    RED_EDGE, RED_FILL,
)
ax.text(
    C4X + C4W / 2, 0.30, "retained: packed Gram,\n$C$, counts",
    ha="center", va="center", fontsize=8, style="italic", color=RED_EDGE,
    linespacing=1.2,
)

# --------------------------------------------------------------- branch labels
ax.text(
    C1X, 2.33, "Branch G (generative)",
    ha="left", va="center", fontsize=8.5, fontweight="bold", color=BLUE_EDGE,
)
ax.text(
    C1X, RY + BOX_H + 0.18, "Branch R (discriminative)",
    ha="left", va="center", fontsize=8.5, fontweight="bold", color=RED_EDGE,
)

# ---------------------------------------------------------------- row arrows
for y in (GCY, RCY):
    arrow(C1X + C1W, y, C2X, y)
    arrow(C2X + C2W, y, C3X, y)
    arrow(C3X + C3W, y, C4X, y)

# ----------------------------------------------------- input -> both branches
arrow(IX + IW, IY + IH / 2 + 0.14, C1X, GCY)
arrow(IX + IW, IY + IH / 2 - 0.14, C1X, RCY)

# --------------------------------------------------------------- fusion column
FY, FH = 1.10, 0.60
box(
    FX, FY, FW, FH,
    "z-score fusion\n$w\\,z(s_G)+(1-w)\\,z(s_R)$",
    ORANGE_EDGE, ORANGE_FILL,
)
PY, PH = 0.30, 0.40
box(FX, PY, FW, PH, "class prediction", NEUTRAL_EDGE, NEUTRAL_FILL, fontsize=8.5)
arrow(FX + FW / 2, FY, FX + FW / 2, PY + PH)

# ------------------------------------------------------- branch scores -> fusion
arrow(C4X + C4W, GCY, FX, FY + FH - 0.10)
arrow(C4X + C4W, RCY, FX, FY + 0.10)
ax.text(
    (C4X + C4W + FX) / 2 + 0.02, GCY - 0.09, "$s_G$",
    ha="center", va="bottom", fontsize=8.5, color=BLUE_EDGE,
)
ax.text(
    (C4X + C4W + FX) / 2 + 0.02, RCY + 0.09, "$s_R$",
    ha="center", va="top", fontsize=8.5, color=RED_EDGE,
)

# ---------------------------------------------------------------------- export
OUT_DIR.mkdir(parents=True, exist_ok=True)
pdf_path = OUT_DIR / "fig_overview.pdf"
png_path = OUT_DIR / "fig_overview.png"
fig.savefig(pdf_path, format="pdf", dpi=300)
fig.savefig(png_path, format="png", dpi=300)
plt.close(fig)
print(f"wrote {pdf_path}")
print(f"wrote {png_path}")
