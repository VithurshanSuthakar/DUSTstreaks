"""
Temporal occurrence and signal properties across the six study windows.

The original sequence-ID boundaries define approximate local-time windows
(EDT), not independently verified UTC exposure timestamps.
"""

import argparse
import os

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import permutations
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path
from scipy.stats import spearmanr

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
OUT_PNG = OUT_DIR / "temporal_analysis.png"
OUT_PDF = OUT_DIR / "temporal_analysis.pdf"

PT_PANEL = 9
PT_LABEL = 7.5
PT_TICK  = 7.0
PT_ANNOT = 6.5

INK    = "#1A1A2E"
MID    = "#6B7280"
VIOLET = "#5B2D8E"
AMBER  = "#D4940A"
SAGE   = "#2D6A4F"
CORAL  = "#C4442A"
WINE   = "#7B1D3A"


def exact_spearman_test(x, y):
    """Return Spearman rho and its exhaustive two-sided permutation p-value."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    observed_rho = spearmanr(x, y).statistic
    permutation_rhos = np.array([
        spearmanr(x, permuted_y).statistic
        for permuted_y in permutations(y)
    ])
    exact_p = np.mean(
        np.abs(permutation_rhos) >= abs(observed_rho) - 1e-12
    )
    return observed_rho, exact_p

matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Liberation Sans", "DejaVu Sans"],
    "font.size":         PT_LABEL,
    "axes.labelsize":    PT_LABEL,
    "axes.labelweight":  "bold",
    "axes.titleweight":  "bold",
    "axes.linewidth":    0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.edgecolor":    MID,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size":  2.5,
    "ytick.major.size":  2.5,
    "xtick.labelsize":   PT_TICK,
    "ytick.labelsize":   PT_TICK,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "xtick.color":       INK,
    "ytick.color":       INK,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "savefig.facecolor": "white",
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

# ── DATA ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)

bins   = [40030, 45160, 50344, 55501, 60658, 65842, 67057]
labels = ["2:56","3:26","3:56","4:26","4:56","5:26"]
durs   = [30, 30, 30, 30, 30, 7]
x      = np.arange(len(labels))

df["time_bin"] = pd.cut(df["seq_id"], bins=bins, labels=labels, right=True)
if df["time_bin"].isna().any():
    raise ValueError("Annotation outside the study's sequence-ID boundaries")

# Transit first-appearance window (no double-counting)
agg = df.groupby("transit_id").agg(
    seq_first  = ("seq_id", "min"),
    seq_median = ("seq_id", "median"),
).reset_index()
agg["first_bin"]  = pd.cut(agg["seq_first"],  bins=bins, labels=labels, right=True)
agg["median_bin"] = pd.cut(agg["seq_median"], bins=bins, labels=labels, right=True)

# Annotation rate — bounding boxes per window
ann_cnt = df.groupby("time_bin", observed=True).size().reset_index(name="n_ann")
ann_cnt["dur"]         = durs
ann_cnt["ann_per_min"] = ann_cnt["n_ann"] / ann_cnt["dur"]

# Transit rate — first appearance only (FIX: no double-counting)
tr_cnt = agg.groupby("first_bin", observed=True).size().reset_index(name="n_tr")
tr_cnt["dur"]        = durs
tr_cnt["tr_per_min"] = tr_cnt["n_tr"] / tr_cnt["dur"]

# Cumulative transits (new per window + running total)
cum_w = tr_cnt[["first_bin","n_tr"]].copy()
cum_w["cumulative"] = cum_w["n_tr"].cumsum()

# Properties per window ± SEM
props = df.groupby("time_bin", observed=True).agg(
    length_m  = ("length", "mean"),
    length_se = ("length", lambda s: s.std()/np.sqrt(len(s))),
    snr_m     = ("snr",    "mean"),
    snr_se    = ("snr",    lambda s: s.std()/np.sqrt(len(s))),
).reset_index()

# Trend tests use only the five complete 30-minute windows.
full_window_order = np.arange(5)
length_rho, length_p = exact_spearman_test(
    full_window_order,
    props["length_m"].iloc[:5].to_numpy(),
)
snr_rho, snr_p = exact_spearman_test(
    full_window_order,
    props["snr_m"].iloc[:5].to_numpy(),
)

print("=== Exact temporal trend tests ===")
print(f"Length: rho={length_rho:.2f}, exact two-sided p={length_p:.4f}")
print(f"SNR:    rho={snr_rho:.2f}, exact two-sided p={snr_p:.4f}")

props.assign(minutes=durs, annotations=ann_cnt["n_ann"],
             new_transits=tr_cnt["n_tr"], cumulative=cum_w["cumulative"],
             annotations_per_min=ann_cnt["ann_per_min"],
             new_transits_per_min=tr_cnt["tr_per_min"]).to_csv(
                 OUT_DIR / "temporal_windows.csv", index=False)
print("=== Panel a values ===")
for i, lbl in enumerate(labels):
    print(f"  {lbl}: {ann_cnt['ann_per_min'].iloc[i]:.2f} ann/min  "
          f"{tr_cnt['tr_per_min'].iloc[i]:.3f} tr/min  "
          f"(n_tr={int(tr_cnt['n_tr'].iloc[i])})")

# ── LAYOUT ────────────────────────────────────────────────────────────────────
W_IN = 180 / 25.4
H_IN = 115 / 25.4

fig = plt.figure(figsize=(W_IN, H_IN))
gs  = gridspec.GridSpec(
    2, 2, figure=fig,
    hspace=0.52, wspace=0.38,
    left=0.09, right=0.97,
    top=0.93,  bottom=0.11,
)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

# ── HELPERS ───────────────────────────────────────────────────────────────────
EW = dict(ecolor=MID, capsize=2.5, capthick=0.7, elinewidth=0.7)

def style(ax, bg):
    ax.set_facecolor(bg)
    ax.spines["left"].set_color(MID)
    ax.spines["bottom"].set_color(MID)
    ax.grid(axis="y", color="white", linewidth=0.9, zorder=0)
    ax.tick_params(pad=2)

def top_bar(ax, color):
    ax.plot([0,1],[1,1], transform=ax.transAxes,
            color=color, linewidth=1.8,
            solid_capstyle="butt", clip_on=False, zorder=10)

def set_xax(ax, rot=32):
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot, ha="right", fontsize=PT_TICK)
    ax.set_xlim(-0.65, len(labels)-0.35)

def plabel(ax, letter, color):
    ax.text(-0.18, 1.11, letter, transform=ax.transAxes,
            fontsize=PT_PANEL, fontweight="bold",
            va="top", ha="left", color=color)

# ── a  ACTIVITY RATE ──────────────────────────────────────────────────────────
style(ax_a, "#FAF8FF")
top_bar(ax_a, VIOLET)

# FIXED: bars centred at x (no offset)
ax_a.bar(x, ann_cnt["ann_per_min"],
         width=0.62, color=VIOLET, alpha=0.82,
         edgecolor="white", linewidth=0.35, zorder=3)

ax_tw = ax_a.twinx()
ax_tw.spines["top"].set_visible(False)
ax_tw.spines["right"].set_color(AMBER)
ax_tw.spines["left"].set_visible(False)
ax_tw.spines["bottom"].set_visible(False)
# FIXED: transit rate from first-appearance counts
ax_tw.plot(x, tr_cnt["tr_per_min"],
           color=AMBER, linewidth=1.3,
           marker="o", markersize=4,
           markerfacecolor=AMBER, markeredgewidth=0, zorder=4)
ax_tw.set_ylabel("Transits / min", labelpad=3, color=AMBER,
                  fontsize=PT_LABEL, fontweight="bold")
ax_tw.tick_params(colors=AMBER, labelsize=PT_TICK, pad=2)
ax_tw.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax_tw.set_ylim(0)

# FIXED: label clarifies bounding boxes not detections
ax_a.set_ylabel("Annotations / min", labelpad=3, color=VIOLET,
                fontsize=PT_LABEL, fontweight="bold")
ax_a.yaxis.label.set_color(VIOLET)
ax_a.tick_params(axis="y", colors=VIOLET, pad=2)
ax_a.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax_a.set_ylim(0)
ax_a.set_xlabel("Window start time", labelpad=3,
                fontsize=PT_LABEL, fontweight="bold", color=INK)
set_xax(ax_a)

ax_a.text(x[-1], ann_cnt["ann_per_min"].values[-1] + 0.9,
          "7 min\nwindow", ha="center", va="bottom",
          fontsize=PT_ANNOT, color=INK, fontweight="bold",
          style="italic", linespacing=1.3)

h1 = Patch(facecolor=VIOLET, alpha=0.82, edgecolor="none", label="Annotations / min")
h2 = Line2D([0],[0], color=AMBER, lw=1.3, marker="o",
            markersize=3.5, label="Transits / min")
ax_a.legend(handles=[h1,h2], frameon=False, fontsize=PT_ANNOT,
            loc="upper left", handlelength=1.4,
            labelspacing=0.35, labelcolor=INK)
plabel(ax_a, "a", VIOLET)

# ── b  CUMULATIVE TRANSITS ────────────────────────────────────────────────────
style(ax_b, "#F2FAF6")
top_bar(ax_b, SAGE)

ax_b.bar(x, cum_w["n_tr"],
         width=0.62, color=SAGE, alpha=0.55,
         edgecolor="white", linewidth=0.35, zorder=3)

ax_b_r = ax_b.twinx()
ax_b_r.spines["top"].set_visible(False)
ax_b_r.spines["right"].set_color("#1A4A32")
ax_b_r.spines["left"].set_visible(False)
ax_b_r.spines["bottom"].set_visible(False)
ax_b_r.plot(x, cum_w["cumulative"],
            color="#1A4A32", linewidth=1.3,
            marker="D", markersize=3.5,
            markerfacecolor="#1A4A32", markeredgewidth=0, zorder=4)
ax_b_r.set_ylabel("Cumulative transits", labelpad=3,
                  color="#1A4A32", fontsize=PT_LABEL, fontweight="bold")
ax_b_r.tick_params(colors="#1A4A32", labelsize=PT_TICK, pad=2)
ax_b_r.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
ax_b_r.set_ylim(0, 220)

ax_b.set_ylabel("New transits / window", labelpad=3, color=SAGE,
                fontsize=PT_LABEL, fontweight="bold")
ax_b.yaxis.label.set_color(SAGE)
ax_b.tick_params(axis="y", colors=SAGE, pad=2)
ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
ax_b.set_ylim(0)
ax_b.set_xlabel("Window start time", labelpad=3,
                fontsize=PT_LABEL, fontweight="bold", color=INK)
set_xax(ax_b)

h3 = Patch(facecolor=SAGE, alpha=0.55, edgecolor="none", label="New transits")
h4 = Line2D([0],[0], color="#1A4A32", lw=1.3, marker="D",
            markersize=3, label="Cumulative")
ax_b.legend(handles=[h3,h4], frameon=False, fontsize=PT_ANNOT,
            loc="upper left", handlelength=1.4,
            labelspacing=0.35, labelcolor=INK)
plabel(ax_b, "b", SAGE)

# ── c  MEAN STREAK LENGTH ─────────────────────────────────────────────────────
style(ax_c, "#FDF6F3")
top_bar(ax_c, CORAL)

ax_c.bar(x, props["length_m"],
         color=CORAL, alpha=0.78, edgecolor="white",
         linewidth=0.35, width=0.62, zorder=3)
ax_c.errorbar(x, props["length_m"], yerr=props["length_se"],
              fmt="none", **EW, zorder=4)
xs_fit = np.linspace(0, 4, 200)
z = np.polyfit(x[:5], props["length_m"].iloc[:5], 1)
ax_c.plot(xs_fit, np.poly1d(z)(xs_fit),
          color=CORAL, linewidth=1.0, linestyle="--", alpha=0.85, zorder=3)

ax_c.set_xlabel("Window start time", labelpad=3,
                fontsize=PT_LABEL, fontweight="bold", color=INK)
ax_c.set_ylabel("Mean streak length (px)", labelpad=3,
                fontsize=PT_LABEL, fontweight="bold")
ax_c.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax_c.set_ylim(0)
set_xax(ax_c)
plabel(ax_c, "c", CORAL)

# ── d  MEAN SNR ───────────────────────────────────────────────────────────────
style(ax_d, "#FDF2F5")
top_bar(ax_d, WINE)

ax_d.bar(x, props["snr_m"],
         color=WINE, alpha=0.78, edgecolor="white",
         linewidth=0.35, width=0.62, zorder=3)
ax_d.errorbar(x, props["snr_m"], yerr=props["snr_se"],
              fmt="none", **EW, zorder=4)
z2 = np.polyfit(x[:5], props["snr_m"].iloc[:5], 1)
ax_d.plot(xs_fit, np.poly1d(z2)(xs_fit),
          color=WINE, linewidth=1.0, linestyle="--", alpha=0.85, zorder=3)

ax_d.set_xlabel("Window start time", labelpad=3,
                fontsize=PT_LABEL, fontweight="bold", color=INK)
ax_d.set_ylabel("Mean SNR", labelpad=3,
                fontsize=PT_LABEL, fontweight="bold")
ax_d.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax_d.set_ylim(props["snr_m"].min() * 0.92, props["snr_m"].max() * 1.10)
set_xax(ax_d)
plabel(ax_d, "d", WINE)

# ── SAVE ──────────────────────────────────────────────────────────────────────
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"Saved -> {OUT_PNG}")
