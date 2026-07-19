"""
Streak Properties — v7 — visually refined, aesthetically elevated
Each panel has a cohesive identity: tinted background, gradient fill,
polished annotations, and a thin colored top accent bar.
"""

import argparse
import os

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.patches import FancyArrowPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--csv", type=Path,
                    default=DATA_ROOT / "derived" / "annotations_with_metrics.csv")
parser.add_argument("--output-dir", type=Path,
                    default=DATA_ROOT / "generated_figures")
args = parser.parse_args()
CSV_PATH = args.csv.resolve()
OUT_DIR = args.output_dir.resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / "streak_properties_final.png"
OUT_PDF = OUT_DIR / "streak_properties_final.pdf"

PT_PANEL = 8
PT_LABEL = 6.5
PT_TICK  = 6.0
PT_ANNOT = 5.5

INK  = "#1A1A2E"
MID  = "#6B7280"
GRID = "#F3F4F6"

# ── Per-panel palettes ─────────────────────────────────────────────────────────
# a  — Indigo / violet
PA = dict(
    bg     = "#F7F5FF",   # panel tint
    accent = "#4338CA",   # top bar / spine
    line   = "#4F46E5",   # KDE line
    fill   = "#C7D2FE",   # full fill
    iqr    = "#818CF8",   # IQR fill
    med    = "#F59E0B",   # median (amber — complementary)
    rug    = "#6366F1",
)

# b  — Emerald / teal
PB = dict(
    bg     = "#F0FDF9",
    accent = "#059669",
    bar    = "#10B981",
    grid   = "#D1FAE5",
)

# c  — Rose / terracotta
PC = dict(
    bg     = "#FFF7F5",
    accent = "#DC2626",
    bar    = "#EF4444",
    fill   = "#FEE2E2",
    med    = "#1D4ED8",   # cobalt — sharp contrast
)

matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Liberation Sans", "DejaVu Sans"],
    "font.size":         PT_LABEL,
    "axes.labelsize":    PT_LABEL,
    "axes.linewidth":    0.5,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size":  2.2,
    "ytick.major.size":  2.2,
    "xtick.labelsize":   PT_TICK,
    "ytick.labelsize":   PT_TICK,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "xtick.color":       MID,
    "ytick.color":       MID,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "savefig.facecolor": "white",
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

# ── DATA ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df["aspect_ratio"]     = (df["length"] / df["fwhm"].replace(0, np.nan)
                          ).replace([np.inf, -np.inf], np.nan)
df["orientation_norm"] = df["orientation"] % 180
agg = df.groupby("transit_id").agg(
    frame_count=("seq_id", "nunique")
).reset_index()

# ── FIGURE ────────────────────────────────────────────────────────────────────
W_IN = 180 / 25.4
H_IN =  72 / 25.4

fig = plt.figure(figsize=(W_IN, H_IN))
gs  = gridspec.GridSpec(
    1, 3, figure=fig,
    width_ratios=[1.0, 1.30, 1.0],
    wspace=0.46,
    left=0.085, right=0.975,
    top=0.87,   bottom=0.17,
)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1], projection="polar")
ax_c = fig.add_subplot(gs[0, 2])

pos = ax_b.get_position()
ax_b.set_position([pos.x0 - 0.016, pos.y0, pos.width, pos.height])

# ── helper: tinted panel background ───────────────────────────────────────────
def tint_panel(ax, color):
    ax.set_facecolor(color)

# ── helper: thin colored accent bar along top spine ───────────────────────────
def top_accent(ax, color, lw=1.8):
    ax.plot([0, 1], [1, 1], transform=ax.transAxes,
            color=color, linewidth=lw,
            solid_capstyle="butt", clip_on=False, zorder=10)

# ── PANEL a — Aspect ratio KDE (Indigo) ───────────────────────────────────────
tint_panel(ax_a, PA["bg"])

ar = df["aspect_ratio"].dropna().values
p25, p50, p75, p95 = np.percentile(ar, [25, 50, 75, 95])
n_total   = len(ar)
n_clipped = int((ar > p95).sum())

ar_plot = ar[ar <= p95]
kde = gaussian_kde(ar_plot, bw_method="scott")
lo, hi = ar_plot.min(), p95
xs = np.linspace(lo, hi, 500)
ys = kde(xs)
y_top = ys.max()

# Gradient-like layering: light full fill → richer IQR → crisp line
ax_a.fill_between(xs, ys, color=PA["fill"], alpha=0.55, linewidth=0)
mask = (xs >= p25) & (xs <= p75)
ax_a.fill_between(xs, ys, where=mask, color=PA["iqr"], alpha=0.45, linewidth=0)

# Soft IQR boundary verticals
for xv in [p25, p75]:
    yv = float(kde(np.array([xv]))[0])
    ax_a.plot([xv, xv], [0, yv], color=PA["iqr"],
              linewidth=0.7, linestyle=(0, (3, 2)), alpha=0.8)

ax_a.plot(xs, ys, color=PA["line"], linewidth=1.3, zorder=4)
ax_a.axvline(p50, color=PA["med"], linewidth=1.1,
             linestyle="--", zorder=5, alpha=0.95)

# Rug
rug_y = -y_top * 0.048
ax_a.plot(ar_plot, np.full_like(ar_plot, rug_y),
          "|", color=PA["rug"], alpha=0.18,
          markersize=2.8, markeredgewidth=0.4)

ax_a.set_ylim(rug_y * 2.0, y_top * 1.26)
ax_a.set_xlim(lo, hi)
ax_a.set_xlabel("Aspect ratio (length / FWHM)", labelpad=3, color=INK)
ax_a.set_ylabel("Density", labelpad=3, color=INK)
ax_a.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
ax_a.yaxis.set_major_locator(MaxNLocator(nbins=3))
ax_a.tick_params(pad=2, colors=MID)
ax_a.grid(axis="y", color="white", linewidth=0.8, zorder=0)
ax_a.spines["left"].set_color(PA["accent"])
ax_a.spines["bottom"].set_color(PA["accent"])
ax_a.spines["left"].set_alpha(0.4)
ax_a.spines["bottom"].set_alpha(0.4)
top_accent(ax_a, PA["accent"])

handles_a = [
    Patch(facecolor=PA["iqr"], alpha=0.45, edgecolor="none", label="IQR"),
    Line2D([0],[0], color=PA["med"], lw=1.1, linestyle="--",
           label=f"Median = {p50:.1f}"),
]
ax_a.legend(handles=handles_a, loc="upper right", frameon=False,
            fontsize=PT_ANNOT, handlelength=1.5,
            handletextpad=0.4, labelspacing=0.40,
            labelcolor=INK)


ax_a.text(-0.20, 1.11, "a", transform=ax_a.transAxes,
          fontsize=PT_PANEL, fontweight="bold", va="top",
          ha="left", color=PA["accent"])

# ── PANEL b — Orientation rose (Emerald) ─────────────────────────────────────
ax_b.set_facecolor(PB["bg"])

N_BINS  = 24
angles  = np.deg2rad(df["orientation_norm"].dropna())
counts, edges = np.histogram(angles, bins=N_BINS, range=(0, np.pi))
centres = (edges[:-1] + edges[1:]) / 2
width   = np.pi / N_BINS
pk      = np.argmax(counts)
pk_deg  = np.rad2deg(centres[pk])

# Bars colored by height — darker teal at peak bins
norm_c  = counts / counts.max()
bar_colors = [
    matplotlib.colors.to_hex(
        plt.cm.BuGn(0.35 + 0.55 * v)   # maps 0→light, 1→dark teal
    )
    for v in norm_c
]

for i, (c, cnt, col) in enumerate(zip(centres, counts, bar_colors)):
    ax_b.bar(c,       cnt, width=width * 0.88,
             color=col, alpha=0.88, edgecolor="white", linewidth=0.25)
    ax_b.bar(c+np.pi, cnt, width=width * 0.88,
             color=col, alpha=0.88, edgecolor="white", linewidth=0.25)

ax_b.set_theta_zero_location("N")
ax_b.set_theta_direction(-1)
ax_b.spines["polar"].set_edgecolor(PB["accent"])
ax_b.spines["polar"].set_linewidth(0.5)
ax_b.spines["polar"].set_alpha(0.35)
ax_b.grid(color=PB["grid"], linewidth=0.5)
ax_b.set_thetagrids([0, 90, 180, 270],
                    labels=["0°", "90°", "180°", "270°"],
                    fontsize=PT_TICK, color=INK)
ax_b.tick_params(colors=MID, labelsize=PT_TICK, pad=1)

r_max = counts.max()
ax_b.set_yticks([r_max])
ax_b.set_yticklabels([])

ax_b.annotate(
    f"Peak: {pk_deg:.0f}°",
    xy=(centres[pk], counts[pk]),
    xytext=(centres[pk] + 0.52, counts[pk] * 1.28),
    fontsize=PT_ANNOT + 0.3, color=INK, ha="center", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=MID, lw=0.6,
                    shrinkA=1, shrinkB=1),
)

ax_b.text(0.50, -0.13, "Orientation", transform=ax_b.transAxes,
          ha="center", va="top", fontsize=PT_LABEL, color=INK)
ax_b.text(-0.10, 1.08, "b", transform=ax_b.transAxes,
          fontsize=PT_PANEL, fontweight="bold",
          va="top", ha="left", color=PB["accent"])

# ── PANEL c — Frames per transit (Rose/Terracotta) ───────────────────────────
tint_panel(ax_c, PC["bg"])

fc       = agg["frame_count"].dropna().astype(int)
vals     = np.arange(fc.min(), fc.max() + 1)
counts_c = np.array([(fc == v).sum() for v in vals])
med_fc   = float(fc.median())

# Bars colored by height
norm_fc  = counts_c / counts_c.max()
bar_cols_c = [
    matplotlib.colors.to_hex(plt.cm.YlOrRd(0.30 + 0.60 * v))
    for v in norm_fc
]

ax_c.bar(vals, counts_c,
         color=bar_cols_c,
         alpha=0.90, edgecolor="white", linewidth=0.4, width=0.74)

ax_c.axvline(med_fc, color=PC["med"], linewidth=1.1,
             linestyle="--", zorder=5, alpha=0.95)

ax_c.set_xlim(vals[0] - 0.8, vals[-1] + 0.8)
ax_c.set_ylim(0, counts_c.max() * 1.22)
ax_c.set_xlabel("Frames detected per transit", labelpad=3, color=INK)
ax_c.set_ylabel("Number of transits",          labelpad=3, color=INK)
ax_c.xaxis.set_major_locator(MultipleLocator(4))
ax_c.xaxis.set_minor_locator(MultipleLocator(2))
ax_c.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
ax_c.tick_params(pad=2, colors=MID)
ax_c.grid(axis="y", color="white", linewidth=0.8, zorder=0)
ax_c.spines["left"].set_color(PC["accent"])
ax_c.spines["bottom"].set_color(PC["accent"])
ax_c.spines["left"].set_alpha(0.4)
ax_c.spines["bottom"].set_alpha(0.4)
top_accent(ax_c, PC["accent"])

handles_c = [
    Line2D([0],[0], color=PC["med"], lw=1.1, linestyle="--",
           label=f"Median = {med_fc:.0f}"),
]
leg_c = ax_c.legend(
    handles=handles_c, loc="upper right", frameon=False,
    fontsize=PT_ANNOT, handlelength=1.5, handletextpad=0.4,
    title=f"n = {len(fc)} transits", title_fontsize=PT_ANNOT,
    labelcolor=INK,
)
leg_c.get_title().set_color(MID)

ax_c.text(-0.20, 1.11, "c", transform=ax_c.transAxes,
          fontsize=PT_PANEL, fontweight="bold",
          va="top", ha="left", color=PC["accent"])

# ── SAVE ──────────────────────────────────────────────────────────────────────
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"Saved -> {OUT_PNG}")
