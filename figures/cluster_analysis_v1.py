"""
Transit-level morphological clustering and candidate-k diagnostics

Main figure:
  a) PCA projection of seven standardized clustering features
  b) Mean streak length vs transit duration
  c) Aspect ratio distribution by group
  d) SNR distribution by group

Supplementary figure:
  Full group distributions for length, FWHM, SNR, aspect ratio,
  duration, and axial orientation.

Outputs:
  cluster_analysis_main.png / .pdf
  cluster_analysis_supplement.png / .pdf
  cluster_profiles.csv

  cluster_k_diagnostics.csv
  transit_groups.csv
"""

import argparse
import os
from pathlib import Path

# Keep the original single-worker setup and avoid joblib's hardware probe.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

from threadpoolctl import threadpool_limits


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

OUT_MAIN_PNG = OUT_DIR / "cluster_analysis_main.png"
OUT_MAIN_PDF = OUT_DIR / "cluster_analysis_main.pdf"
OUT_SUPP_PNG = OUT_DIR / "cluster_analysis_supplement.png"
OUT_SUPP_PDF = OUT_DIR / "cluster_analysis_supplement.pdf"
OUT_PROFILE = OUT_DIR / "cluster_profiles.csv"
OUT_K_DIAGNOSTICS = OUT_DIR / "cluster_k_diagnostics.csv"
OUT_K_FIG_PNG = OUT_DIR / "cluster_k_diagnostics.png"
OUT_K_FIG_PDF = OUT_DIR / "cluster_k_diagnostics.pdf"


# ── STYLE ─────────────────────────────────────────────────────────────────────
PT_PANEL = 10
PT_LABEL = 8.2
PT_TICK  = 7.4
PT_ANNOT = 6.8

INK  = "#1A1A2E"
MID  = "#6B7280"
GRID = "#F2F2F2"

# Group colours
G_COLORS = {
    0: "#C0392B",
    1: "#2980B9",
    2: "#27AE60",
    3: "#8E44AD",
    4: "#D68910",
    5: "#117864",
}

G_NAMES = {
    0: "",
    1: "",
    2: "",
    3: "",
    4: "",
    5: "",
}

G_SHORT = {
    0: "I",
    1: "II",
    2: "III",
    3: "IV",
    4: "V",
    5: "VI",
}

GROUP_ORDER = [0, 1, 2, 3, 4, 5]

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": PT_LABEL,
    "axes.labelsize": PT_LABEL,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MID,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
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
    Circular mean for axial data in [0, 180) degrees.
    Orientation is doubled, averaged circularly, then halved.
    """
    vals = pd.Series(values).dropna().to_numpy(dtype=float) % 180
    if vals.size == 0:
        return np.nan

    doubled = np.deg2rad(2.0 * vals)
    mean_angle = np.arctan2(np.sin(doubled).mean(), np.cos(doubled).mean())
    return (np.rad2deg(mean_angle) / 2.0) % 180


def style_axis(ax, bg="white"):
    ax.set_facecolor(bg)
    ax.spines["left"].set_color(MID)
    ax.spines["bottom"].set_color(MID)
    ax.grid(axis="both", color=GRID, linewidth=0.65, zorder=0)
    ax.tick_params(pad=2)


def top_bar(ax, color=INK):
    ax.plot(
        [0, 1], [1, 1],
        transform=ax.transAxes,
        color=color,
        linewidth=2.0,
        solid_capstyle="butt",
        clip_on=False,
        zorder=10,
    )


def panel_label(ax, letter, color=INK):
    ax.text(
        -0.13, 1.10, letter,
        transform=ax.transAxes,
        fontsize=PT_PANEL,
        fontweight="bold",
        va="top",
        ha="left",
        color=color,
        clip_on=False,
    )


def draw_box_strip(ax, data_by_group, ylabel, letter, bg="white", log_y=False):
    """
    Boxplot + jittered transit points.
    Cleaner than violin plots for uneven group sizes.
    """
    style_axis(ax, bg)
    top_bar(ax, INK)

    positions = np.arange(1, len(GROUP_ORDER) + 1)
    colors = [G_COLORS[g] for g in GROUP_ORDER]

    clean_data = []
    for g in GROUP_ORDER:
        arr = np.asarray(data_by_group[g], dtype=float)
        clean_data.append(arr[np.isfinite(arr)])

    bp = ax.boxplot(
        clean_data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=INK, linewidth=1.4),
        whiskerprops=dict(color=MID, linewidth=0.8),
        capprops=dict(color=MID, linewidth=0.8),
        boxprops=dict(color=MID, linewidth=0.8),
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.22)
        patch.set_edgecolor(color)

    rng = np.random.default_rng(42)
    for pos, dat, color in zip(positions, clean_data, colors):
        jitter = rng.normal(0, 0.055, size=len(dat))
        ax.scatter(
            pos + jitter,
            dat,
            s=11,
            color=color,
            alpha=0.48,
            edgecolors="none",
            rasterized=True,
            zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([G_SHORT[g] for g in GROUP_ORDER])
    ax.set_xlabel("Group", labelpad=3)
    ax.set_ylabel(ylabel, labelpad=3)

    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    panel_label(ax, letter)


def group_profile_table(agg):
    """
    Saves group profile medians and IQRs for manuscript/supplement checks.
    """
    rows = []
    features = [
        ("length_mean", "Length (px)"),
        ("fwhm_mean", "FWHM (px)"),
        ("snr_mean", "SNR"),
        ("ar_mean", "Aspect ratio"),
        ("orient_mean", "Orientation (deg)"),
        ("frame_count", "Duration (frames)"),
    ]

    for g in GROUP_ORDER:
        sub = agg[agg["group"] == g]
        for col, label in features:
            q25, med, q75 = np.nanpercentile(sub[col], [25, 50, 75])
            rows.append({
                "group": f"Group {G_SHORT[g]}",
                "name": G_NAMES[g],
                "n": len(sub),
                "feature": label,
                "median": med,
                "p25": q25,
                "p75": q75,
                "formatted": f"{med:.2f} [{q25:.2f}--{q75:.2f}]",
            })

    prof = pd.DataFrame(rows)
    prof.to_csv(OUT_PROFILE, index=False)
    return prof


# ── LOAD DATA ─────────────────────────────────────────────────────────────────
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



# ── CLUSTERING FEATURES ───────────────────────────────────────────────────────
agg["log_length"] = np.log1p(agg["length_mean"])
agg["log_ar"] = np.log1p(agg["ar_mean"])
agg["log_fc"] = np.log1p(agg["frame_count"])
orientation_rad = np.deg2rad(agg["orient_mean"])
agg["orient_sin2"] = np.sin(2.0 * orientation_rad)
agg["orient_cos2"] = np.cos(2.0 * orientation_rad)

features = [
    "log_length",
    "fwhm_mean",
    "snr_mean",
    "log_ar",
    "orient_sin2",
    "orient_cos2",
    "log_fc",
]

X = agg[features].replace([np.inf, -np.inf], np.nan).dropna()
Xs = StandardScaler().fit_transform(X)


# ── K-MEANS ───────────────────────────────────────────────────────────────────
k_rows = []
models = {}
for candidate_k in range(2, 9):
    candidate_model = KMeans(
        n_clusters=candidate_k, random_state=42, n_init=50
    )
    with threadpool_limits(limits=1):
        candidate_labels = candidate_model.fit_predict(Xs)
    models[candidate_k] = candidate_model
    k_rows.append({
        "k": candidate_k,
        "silhouette": silhouette_score(Xs, candidate_labels),
        "davies_bouldin": davies_bouldin_score(Xs, candidate_labels),
        "inertia": candidate_model.inertia_,
    })

k_diagnostics = pd.DataFrame(k_rows)
k_diagnostics.to_csv(OUT_K_DIAGNOSTICS, index=False)
selected_k = int(
    k_diagnostics.loc[k_diagnostics["silhouette"].idxmax(), "k"]
)

if selected_k != len(GROUP_ORDER):
    raise ValueError(f"Selected k={selected_k}; figure layout expects {len(GROUP_ORDER)} groups")
km = models[selected_k]
raw_cluster = km.labels_

agg.loc[X.index, "cluster_raw"] = raw_cluster

sil = silhouette_score(Xs, raw_cluster)
dbi = davies_bouldin_score(Xs, raw_cluster)

# Assign stable group identifiers by increasing median streak length.
length_order = (
    agg.groupby("cluster_raw")["length_mean"]
    .median()
    .sort_values()
    .index
    .tolist()
)

group_map = {old: rank for rank, old in enumerate(length_order)}
agg["group"] = agg["cluster_raw"].map(group_map).astype(int)
membership = agg[["transit_id", "length_mean", "fwhm_mean", "snr_mean",
                  "ar_mean", "orient_mean", "frame_count"]].copy()
membership["group"] = agg["group"].map(G_SHORT)
membership["centroid_distance"] = np.linalg.norm(Xs - km.cluster_centers_[raw_cluster], axis=1)
membership.to_csv(OUT_DIR / "transit_groups.csv", index=False)

print("\n=== Clustering diagnostics ===")
print(k_diagnostics.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"Selected k by maximum silhouette: {selected_k}")
print(f"Silhouette coefficient: {sil:.3f}")
print(f"Davies--Bouldin index: {dbi:.3f}")
print(f"Saved candidate-k diagnostics -> {OUT_K_DIAGNOSTICS}")

fig_k, ax_k1 = plt.subplots(figsize=(88 / 25.4, 58 / 25.4))
ax_k2 = ax_k1.twinx()
ax_k1.plot(k_diagnostics["k"], k_diagnostics["silhouette"],
           marker="o", color="#2980B9", linewidth=1.2, label="Silhouette")
ax_k2.plot(k_diagnostics["k"], k_diagnostics["davies_bouldin"],
           marker="s", color="#C0392B", linewidth=1.2, label="Davies--Bouldin")
ax_k1.axvline(selected_k, color=INK, linestyle="--", linewidth=0.8)
ax_k1.set_xlabel("Number of clusters, $k$")
ax_k1.set_ylabel("Silhouette coefficient", color="#2980B9")
ax_k2.set_ylabel("Davies--Bouldin index", color="#C0392B")
ax_k1.set_xticks(k_diagnostics["k"])
fig_k.tight_layout()
fig_k.savefig(OUT_K_FIG_PNG, dpi=300, bbox_inches="tight")
fig_k.savefig(OUT_K_FIG_PDF, bbox_inches="tight")
plt.close(fig_k)

print("\n=== Group sizes ===")
for g in GROUP_ORDER:
    print(f"Group {G_SHORT[g]}: n = {(agg['group'] == g).sum()}")

profile = group_profile_table(agg)
print(f"\nSaved profile table -> {OUT_PROFILE}")


# ── PCA ───────────────────────────────────────────────────────────────────────
pca = PCA(n_components=2)
coords = pca.fit_transform(Xs)

agg.loc[X.index, "PC1"] = coords[:, 0]
agg.loc[X.index, "PC2"] = coords[:, 1]

ev = pca.explained_variance_ratio_


# ── MAIN FIGURE ───────────────────────────────────────────────────────────────
W_IN = 180 / 25.4
H_IN = 120 / 25.4

fig = plt.figure(figsize=(W_IN, H_IN))

gs = gridspec.GridSpec(
    2, 2,
    figure=fig,
    left=0.085,
    right=0.985,
    bottom=0.17,   # room for bottom legend
    top=0.925,
    hspace=0.46,
    wspace=0.36,
)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])


# ── Panel a: PCA projection ───────────────────────────────────────────────────
style_axis(ax_a, "#FAFAFA")
top_bar(ax_a, INK)

valid = agg.dropna(subset=["PC1", "PC2", "group"])

for g in GROUP_ORDER:
    sub = valid[valid["group"] == g]

    ax_a.scatter(
        sub["PC1"],
        sub["PC2"],
        s=18,
        color=G_COLORS[g],
        alpha=0.70,
        edgecolors="white",
        linewidths=0.35,
        rasterized=True,
        zorder=3,
        label=f"Group {G_SHORT[g]} (n={len(sub)})",
    )

    # Marginal medians of the projected coordinates.
    ax_a.scatter(
        sub["PC1"].median(),
        sub["PC2"].median(),
        s=65,
        facecolors="white",
        edgecolors=G_COLORS[g],
        linewidths=1.2,
        marker="o",
        zorder=5,
    )

ax_a.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% variance)", labelpad=3)
ax_a.set_ylabel(f"PC2 ({ev[1] * 100:.1f}% variance)", labelpad=3)
ax_a.xaxis.set_major_locator(MaxNLocator(nbins=5))
ax_a.yaxis.set_major_locator(MaxNLocator(nbins=5))
panel_label(ax_a, "a")


# External legend for all groups — single row at bottom
handles, labels = ax_a.get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.535, 0.025),
    ncol=3,
    frameon=False,
    fontsize=PT_ANNOT,
    handlelength=0.9,
    columnspacing=1.1,
    handletextpad=0.4,
    labelspacing=0.3,
)

# ── Panel b: mean streak length vs duration ──────────────────────────────────
style_axis(ax_b, "#FAFAFA")
top_bar(ax_b, INK)

valid2 = agg.dropna(subset=["group", "length_mean", "frame_count"])

rng = np.random.default_rng(7)
for g in GROUP_ORDER:
    sub = valid2[valid2["group"] == g]
    xj = sub["frame_count"].to_numpy(dtype=float) + rng.normal(0, 0.055, len(sub))

    ax_b.scatter(
        xj,
        sub["length_mean"],
        s=18,
        color=G_COLORS[g],
        alpha=0.65,
        edgecolors="white",
        linewidths=0.35,
        rasterized=True,
        zorder=3,
    )

    # Open group median marker only; no text label.
    ax_b.scatter(
        sub["frame_count"].median(),
        sub["length_mean"].median(),
        s=65,
        facecolors="white",
        edgecolors=G_COLORS[g],
        linewidths=1.2,
        zorder=5,
    )

ax_b.set_xlabel("Transit duration (frames)", labelpad=3)
ax_b.set_ylabel("Mean streak length (px)", labelpad=3)
ax_b.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
ax_b.yaxis.set_major_locator(MaxNLocator(nbins=5))
panel_label(ax_b, "b")


# ── Panel c: aspect ratio distribution ────────────────────────────────────────
ar_data = {
    g: agg.loc[agg["group"] == g, "ar_mean"].dropna().to_numpy()
    for g in GROUP_ORDER
}

draw_box_strip(
    ax_c,
    ar_data,
    "Mean aspect ratio",
    "c",
    bg="#FFF8F0",
    log_y=True,
)


# ── Panel d: SNR distribution ─────────────────────────────────────────────────
snr_data = {
    g: agg.loc[agg["group"] == g, "snr_mean"].dropna().to_numpy()
    for g in GROUP_ORDER
}

draw_box_strip(
    ax_d,
    snr_data,
    "Mean SNR",
    "d",
    bg="#F5F0FF",
    log_y=False,
)


fig.savefig(OUT_MAIN_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_MAIN_PDF, bbox_inches="tight")
plt.close(fig)

print(f"Saved -> {OUT_MAIN_PNG}")
print(f"Saved -> {OUT_MAIN_PDF}")


# ── SUPPLEMENTARY FIGURE ──────────────────────────────────────────────────────
W_SUPP = 180 / 25.4
H_SUPP = 135 / 25.4

fig2 = plt.figure(figsize=(W_SUPP, H_SUPP))

gs2 = gridspec.GridSpec(
    2, 3,
    figure=fig2,
    left=0.085,
    right=0.985,
    bottom=0.085,
    top=0.925,
    hspace=0.48,
    wspace=0.36,
)

supp_specs = [
    ("length_mean", "Mean length (px)", "a", "#F8FBFF", False),
    ("fwhm_mean", "Mean FWHM (px)", "b", "#F0F8FF", False),
    ("snr_mean", "Mean SNR", "c", "#F5F0FF", False),
    ("ar_mean", "Mean aspect ratio", "d", "#FFF8F0", True),
    ("frame_count", "Transit duration (frames)", "e", "#F7FFF8", False),
    ("orient_mean", "Mean axial orientation (deg)", "f", "#FFF6F6", False),
]

for idx, (col, ylabel, letter, bg, log_y) in enumerate(supp_specs):
    ax = fig2.add_subplot(gs2[idx // 3, idx % 3])

    data = {
        g: agg.loc[agg["group"] == g, col].dropna().to_numpy()
        for g in GROUP_ORDER
    }

    draw_box_strip(
        ax,
        data,
        ylabel,
        letter,
        bg=bg,
        log_y=log_y,
    )

fig2.savefig(OUT_SUPP_PNG, dpi=300, bbox_inches="tight")
fig2.savefig(OUT_SUPP_PDF, bbox_inches="tight")
plt.close(fig2)

print(f"Saved -> {OUT_SUPP_PNG}")
print(f"Saved -> {OUT_SUPP_PDF}")
