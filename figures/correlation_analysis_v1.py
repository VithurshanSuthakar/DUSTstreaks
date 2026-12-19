"""
Spearman correlations at the annotation and transit levels

Outputs:
  1) correlation_analysis_main.png / .pdf
     - 3-panel main-text figure:
       a) Mean FWHM vs Mean SNR
       b) Mean Aspect Ratio vs Mean SNR
       c) Transit Duration vs Mean Streak Length

  2) correlation_matrices_supplement.png / .pdf
     - Full annotation-level and object-level Spearman matrices

Orientation is reduced modulo 180 degrees before comparisons. Transit
orientations are axial means. Rank coefficients involving angles are
descriptive and depend on the choice of angular origin.
"""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
from scipy import stats


# ── PATHS ─────────────────────────────────────────────────────────────────────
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

OUT_MAIN_PNG = OUT_DIR / "correlation_analysis_main.png"
OUT_MAIN_PDF = OUT_DIR / "correlation_analysis_main.pdf"
OUT_SUPP_PNG = OUT_DIR / "correlation_matrices_supplement.png"
OUT_SUPP_PDF = OUT_DIR / "correlation_matrices_supplement.pdf"


# ── STYLE ─────────────────────────────────────────────────────────────────────
PT_PANEL = 9
PT_LABEL = 7.5
PT_TICK  = 7.0
PT_ANNOT = 6.5

INK = "#1A1A2E"
MID = "#6B7280"

BLUE   = "#2D6A9F"
AMBER  = "#D4940A"
VIOLET = "#5B2D8E"

POS  = "#1A6B5A"
NEG  = "#7B1D3A"
NEUT = "#F5F5F5"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": PT_LABEL,
    "axes.labelsize": PT_LABEL,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MID,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.labelsize": PT_TICK,
    "ytick.labelsize": PT_TICK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ── HELPERS ───────────────────────────────────────────────────────────────────
def axial_circular_mean_deg(values):
    """
    Circular mean for axial orientation data in [0, 180) degrees.
    Uses angle doubling, circular mean, then halves the result.
    """
    vals = pd.Series(values).dropna().to_numpy(dtype=float) % 180
    if vals.size == 0:
        return np.nan

    doubled = np.deg2rad(2.0 * vals)
    mean_angle = np.arctan2(np.sin(doubled).mean(), np.cos(doubled).mean())
    return (np.rad2deg(mean_angle) / 2.0) % 180


def spearman_xy(x, y):
    x = pd.Series(x).replace([np.inf, -np.inf], np.nan)
    y = pd.Series(y).replace([np.inf, -np.inf], np.nan)
    valid = x.notna() & y.notna()

    rho, p = stats.spearmanr(x[valid], y[valid])
    return rho, p, int(valid.sum())


def p_text_inline(p):
    if p < 0.001:
        return r"$p < 0.001$"
    return fr"$p = {p:.3f}$"


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def top_bar(ax, color):
    ax.plot(
        [0, 1], [1, 1],
        transform=ax.transAxes,
        color=color,
        linewidth=1.8,
        solid_capstyle="butt",
        clip_on=False,
        zorder=10,
    )


def panel_label(ax, letter, color):
    ax.text(
        -0.18, 1.16, letter,
        transform=ax.transAxes,
        fontsize=PT_PANEL,
        fontweight="bold",
        va="top",
        ha="left",
        color=color,
        clip_on=False,
    )


def style_scatter_axis(ax, bg, color):
    ax.set_facecolor(bg)
    top_bar(ax, color)

    ax.spines["left"].set_color(MID)
    ax.spines["bottom"].set_color(MID)

    ax.grid(axis="both", color="white", linewidth=0.7, zorder=0)
    ax.tick_params(pad=2)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def add_spearman_label(ax, rho, p, n):
    """
    Places statistics above the axes so they do not cover data.
    """
    txt = fr"$\rho = {rho:.2f}$; {p_text_inline(p)}; $n = {n}$"

    ax.text(
        0.98, 1.055, txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=PT_ANNOT,
        color=INK,
        clip_on=False,
    )


def draw_scatter(
    ax,
    x,
    y,
    xlabel,
    ylabel,
    color,
    letter,
    bg,
    log_x=False,
    jitter_x=False,
):
    x = pd.Series(x).replace([np.inf, -np.inf], np.nan)
    y = pd.Series(y).replace([np.inf, -np.inf], np.nan)
    valid = x.notna() & y.notna()

    xv = x[valid].to_numpy(dtype=float)
    yv = y[valid].to_numpy(dtype=float)

    rho, p, n = spearman_xy(xv, yv)

    style_scatter_axis(ax, bg, color)

    # Jitter is visual only; statistics use unjittered data.
    x_plot = xv.copy()
    if jitter_x:
        rng = np.random.default_rng(7)
        x_plot = x_plot + rng.normal(0, 0.055, size=x_plot.size)

    ax.scatter(
        x_plot,
        yv,
        s=13,
        color=color,
        alpha=0.50,
        edgecolors="none",
        linewidths=0,
        rasterized=True,
        zorder=3,
    )

    # Dashed line is a visual OLS guide only.
    if log_x:
        ax.set_xscale("log")
        valid_fit = xv > 0
        xf = np.log10(xv[valid_fit])
        yf = yv[valid_fit]

        m, b = np.polyfit(xf, yf, 1)
        xs = np.geomspace(xv[valid_fit].min(), xv[valid_fit].max(), 200)

        ax.plot(
            xs,
            m * np.log10(xs) + b,
            color=color,
            linewidth=1.0,
            linestyle="--",
            alpha=0.85,
            zorder=4,
        )

        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.xaxis.set_minor_formatter(NullFormatter())

    else:
        m, b = np.polyfit(xv, yv, 1)
        xs = np.linspace(xv.min(), xv.max(), 200)

        ax.plot(
            xs,
            m * xs + b,
            color=color,
            linewidth=1.0,
            linestyle="--",
            alpha=0.85,
            zorder=4,
        )

    ax.set_xlabel(xlabel, labelpad=3)
    ax.set_ylabel(ylabel, labelpad=3)

    add_spearman_label(ax, rho, p, n)
    panel_label(ax, letter, color)

    return rho, p, n


def spearman_matrix(data_frame, columns):
    n = len(columns)
    R = np.full((n, n), np.nan)
    P = np.full((n, n), np.nan)

    for i, ci in enumerate(columns):
        for j, cj in enumerate(columns):
            rho, p, _ = spearman_xy(data_frame[ci], data_frame[cj])
            R[i, j] = rho
            P[i, j] = p

    return R, P


def draw_heatmap(ax, R, P, labels, title, panel_letter, algebraic_pairs=None):
    algebraic_pairs = algebraic_pairs or set()
    n = len(labels)

    cmap = LinearSegmentedColormap.from_list(
        "streak_div",
        [(0.0, NEG), (0.5, NEUT), (1.0, POS)],
        N=256,
    )

    im = ax.imshow(R, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(
                    j, i, labels[i].replace("\n", " "),
                    ha="center",
                    va="center",
                    fontsize=PT_ANNOT,
                    fontweight="bold",
                    color=INK,
                )

            elif i > j:
                rho = R[i, j]
                p = P[i, j]
                dagger = r"$^\dagger$" if (i, j) in algebraic_pairs else ""
                txt = f"{rho:.2f}{sig_stars(p)}" + dagger
                txt_color = "white" if abs(rho) > 0.52 else INK

                ax.text(
                    j, i, txt,
                    ha="center",
                    va="center",
                    fontsize=PT_ANNOT,
                    fontweight="bold",
                    color=txt_color,
                )

    for k in range(n + 1):
        ax.axhline(k - 0.5, color="white", linewidth=0.9)
        ax.axvline(k - 0.5, color="white", linewidth=0.9)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(title, fontsize=PT_LABEL, fontweight="bold", color=INK, pad=6)

    ax.text(
        -0.08, 1.08, panel_letter,
        transform=ax.transAxes,
        fontsize=PT_PANEL,
        fontweight="bold",
        va="top",
        ha="left",
        color=INK,
    )

    cb = plt.colorbar(
        im,
        ax=ax,
        fraction=0.040,
        pad=0.025,
        ticks=[-1, -0.5, 0, 0.5, 1],
    )

    cb.ax.tick_params(labelsize=PT_ANNOT)
    cb.ax.set_ylabel(
        r"Spearman $\rho$",
        fontsize=PT_ANNOT,
        labelpad=3,
        fontweight="bold",
    )
    cb.outline.set_linewidth(0.6)


# ── LOAD AND PREPARE DATA ─────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)

required = {"transit_id", "seq_id", "length", "fwhm", "snr", "orientation"}
missing = required.difference(df.columns)

if missing:
    raise ValueError(f"Missing required columns in {CSV_PATH}: {sorted(missing)}")

df["aspect_ratio"] = (
    df["length"] / df["fwhm"].replace(0, np.nan)
).replace([np.inf, -np.inf], np.nan)

df["orientation_axial"] = df["orientation"] % 180

agg = df.groupby("transit_id").agg(
    length_mean=("length", "mean"),
    fwhm_mean=("fwhm", "mean"),
    snr_mean=("snr", "mean"),
    ar_mean=("aspect_ratio", "mean"),
    orient_mean=("orientation_axial", axial_circular_mean_deg),
    frame_count=("seq_id", "nunique"),
).reset_index()


# ── PRINT NUMERICAL RESULTS ───────────────────────────────────────────────────
pairs = [
    ("Mean FWHM vs Mean SNR", agg["fwhm_mean"], agg["snr_mean"]),
    ("Mean AR vs Mean SNR", agg["ar_mean"], agg["snr_mean"]),
    ("Transit duration vs Mean length", agg["frame_count"], agg["length_mean"]),
]

print("\n=== Object-level Spearman correlations ===")
for name, x, y in pairs:
    rho, p, n = spearman_xy(x, y)
    print(f"{name:35s} rho={rho: .3f}, p={p:.3e}, n={n}")


# ── MAIN FIGURE: 3 OBJECT-LEVEL SCATTER PLOTS ─────────────────────────────────
W_IN = 180 / 25.4
H_IN = 62 / 25.4

fig = plt.figure(figsize=(W_IN, H_IN))

gs = gridspec.GridSpec(
    1, 3,
    figure=fig,
    left=0.075,
    right=0.985,
    bottom=0.22,
    top=0.76,
    wspace=0.42,
)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])

draw_scatter(
    ax_a,
    agg["fwhm_mean"],
    agg["snr_mean"],
    "Mean FWHM (px)",
    "Mean SNR",
    BLUE,
    "a",
    "#F2F7FC",
)

draw_scatter(
    ax_b,
    agg["ar_mean"],
    agg["snr_mean"],
    "Mean aspect ratio",
    "Mean SNR",
    AMBER,
    "b",
    "#FFFBF0",
    log_x=True,
)

draw_scatter(
    ax_c,
    agg["frame_count"],
    agg["length_mean"],
    "Transit duration (frames)",
    "Mean streak length (px)",
    VIOLET,
    "c",
    "#FAF8FF",
    jitter_x=True,
)

fig.savefig(OUT_MAIN_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_MAIN_PDF, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved -> {OUT_MAIN_PNG}")
print(f"Saved -> {OUT_MAIN_PDF}")


# ── SUPPLEMENTARY FIGURE: FULL CORRELATION MATRICES ───────────────────────────
inst_cols = [
    "length",
    "fwhm",
    "snr",
    "aspect_ratio",
    "orientation_axial",
]

inst_labels = [
    "Length",
    "FWHM",
    "SNR",
    "Aspect\nratio",
    "Orient.",
]

obj_cols = [
    "length_mean",
    "fwhm_mean",
    "snr_mean",
    "ar_mean",
    "orient_mean",
    "frame_count",
]

obj_labels = [
    "Length",
    "FWHM",
    "SNR",
    "Aspect\nratio",
    "Orient.",
    "Transit\ndur.",
]

R_inst, P_inst = spearman_matrix(df, inst_cols)
R_obj, P_obj = spearman_matrix(agg, obj_cols)

for name, cols, rho, p in [("annotation", inst_cols, R_inst, P_inst),
                           ("transit", obj_cols, R_obj, P_obj)]:
    for statistic, values in [("rho", rho), ("p", p)]:
        pd.DataFrame(values, index=cols, columns=cols).to_csv(
            OUT_DIR / f"spearman_{name}_{statistic}.csv")

# Algebraic coupling cells in lower triangle:
# index 3 = aspect ratio, index 0 = length, index 1 = FWHM.
inst_alg = {(3, 0), (3, 1)}
obj_alg = {(3, 0), (3, 1)}

W_SUPP = 180 / 25.4
H_SUPP = 82 / 25.4

fig2 = plt.figure(figsize=(W_SUPP, H_SUPP))

gs2 = gridspec.GridSpec(
    1, 2,
    figure=fig2,
    left=0.055,
    right=0.985,
    bottom=0.13,
    top=0.86,
    wspace=0.30,
)

ax_s1 = fig2.add_subplot(gs2[0, 0])
ax_s2 = fig2.add_subplot(gs2[0, 1])

draw_heatmap(
    ax_s1,
    R_inst,
    P_inst,
    inst_labels,
    f"Annotation level (n = {len(df):,})",
    "a",
    algebraic_pairs=inst_alg,
)

draw_heatmap(
    ax_s2,
    R_obj,
    P_obj,
    obj_labels,
    f"Object level (n = {len(agg)} transits)",
    "b",
    algebraic_pairs=obj_alg,
)

fig2.text(
    0.055,
    0.035,
    r"Markers indicate significance: *** $p<0.001$, ** $p<0.01$, * $p<0.05$. "
    r"$^\dagger$ indicates algebraic coupling with aspect ratio = length/FWHM.",
    ha="left",
    va="bottom",
    fontsize=PT_ANNOT,
    color=MID,
)

fig2.savefig(OUT_SUPP_PNG, dpi=300, bbox_inches="tight")
fig2.savefig(OUT_SUPP_PDF, bbox_inches="tight")
plt.close(fig2)

print(f"Saved -> {OUT_SUPP_PNG}")
print(f"Saved -> {OUT_SUPP_PDF}")
