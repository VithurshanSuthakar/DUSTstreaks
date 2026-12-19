"""
visualise_kfold_results.py
==========================
Generates three publication-quality figures from the k-fold result JSONs.

    *** FINAL-EPOCH VERSION ***
    Reads from results/results_final_epoch/ (epoch-50 checkpoints) and writes
    to generated_figures/ by default. Only the first chart (PR curves)
    appears in the manuscript, as Figure 7. Other plots show retrospective
    best-F1 diagnostics, not the common confidence threshold in Table 4.

Figure 1 — Precision-Recall curves  (one panel per model, all 5 folds + mean)
Figure 2 — Metric bar chart         (P / R / F1 / mIoU, mean ± std across folds)
Figure 3 — Per-fold F1 heatmap      (models × folds, colour = F1)

Also prints a console summary of precision-recall AUC and retrospective
best-F1 diagnostics for the released folds.

Run from the code-repository root after setting DUSTSTREAK_ROOT to the
extracted Zenodo dataset directory:
    python figures/visualise_kfold_results.py
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

matplotlib.rcParams.update({
    "font.family":     "sans-serif",
    "font.size":       10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":  0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results-dir", type=Path,
                    default=Path(os.environ.get(
                        "DUSTSTREAK_RESULTS_DIR",
                        DATA_ROOT / "results" / "results_final_epoch")))
parser.add_argument("--output-dir", type=Path,
                    default=Path(os.environ.get(
                        "DUSTSTREAK_FIGURE_DIR",
                        DATA_ROOT / "generated_figures")))
args = parser.parse_args()
RESULTS_DIR = args.results_dir.resolve()
OUT_DIR = args.output_dir.resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
MODELS  = [
    ("YOLOX-tiny",   "yolox",       "#4C72B0"),
    ("RetinaNet",    "retinanet",   "#DD8452"),
    ("FCOS",         "fcos",        "#55A868"),
    ("Faster R-CNN", "fasterrcnn",  "#C44E52"),
]
METRICS = ["precision", "recall", "f1", "mean_iou"]
METRIC_LABELS = ["Precision", "Recall", "F$_1$", "Mean IoU"]


# ── Data loading ───────────────────────────────────────────────────────────────
def load_all():
    """Returns dict: model_key → list of fold dicts (best_f1 + pr_curve)."""
    data = {}
    for _, key, _ in MODELS:
        folds = []
        for k in range(N_FOLDS):
            path = RESULTS_DIR / f"{key}_fold_{k}.json"
            with open(path, encoding="utf-8-sig") as f:
                folds.append(json.load(f))
        data[key] = folds
    return data


def interpolate_pr(pr_curve, recall_grid):
    """
    Interpolate precision at evenly-spaced recall values.
    Interpolate the precision envelope for display only. For the
    separate 101-point AP50 use evaluation/summarize_fixed_best_ap50.py.
    """
    recalls    = np.array([p["recall"]    for p in pr_curve])
    precisions = np.array([p["precision"] for p in pr_curve])
    # Sort by recall ascending
    order = np.argsort(recalls)
    recalls, precisions = recalls[order], precisions[order]
    # Monotone max from right
    precisions = np.maximum.accumulate(precisions[::-1])[::-1]
    return np.interp(recall_grid, recalls, precisions, left=1.0, right=0.0)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — PR curves
# ══════════════════════════════════════════════════════════════════════════════
def plot_pr_curves(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.5), sharey=True)
    axes = axes.flatten()
    recall_grid = np.linspace(0, 1, 200)
    auc_summary = {}

    for ax, (name, key, colour) in zip(axes, MODELS):
        fold_curves = []
        for fold_data in data[key]:
            prec_interp = interpolate_pr(fold_data["pr_curve"], recall_grid)
            fold_curves.append(prec_interp)
            ax.plot(recall_grid, prec_interp,
                    color=colour, alpha=0.25, linewidth=0.9, zorder=2)

        mean_curve = np.mean(fold_curves, axis=0)
        std_curve  = np.std(fold_curves,  axis=0, ddof=1)
        auc = np.trapz(mean_curve, recall_grid)
        auc_summary[name] = auc

        ax.plot(recall_grid, mean_curve,
                color=colour, linewidth=2.0, zorder=3,
                label=f"Mean (AUC={auc:.3f})")
        ax.fill_between(recall_grid,
                        mean_curve - std_curve,
                        mean_curve + std_curve,
                        color=colour, alpha=0.15, zorder=1)

        # Best-F1 operating point (mean across folds)
        mean_prec = np.mean([d["best_f1"]["precision"] for d in data[key]])
        mean_rec  = np.mean([d["best_f1"]["recall"]    for d in data[key]])
        ax.scatter(mean_rec, mean_prec, color=colour,
                   s=55, zorder=5, marker="D", edgecolors="white", linewidths=0.8)

        ax.set_title(name, fontsize=10, fontweight="bold", pad=4)
        ax.set_xlim(0, 1);  ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall", fontsize=9)
        ax.set_ylabel("Precision", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="lower left")

        # Iso-F1 contours with stronger styling for visibility
        for f1_val in [0.4, 0.6, 0.8]:
            r_line = np.linspace(f1_val / (2 - f1_val), 1, 100)
            p_line = f1_val * r_line / (2 * r_line - f1_val)
            mask   = (p_line >= 0) & (p_line <= 1)
            ax.plot(r_line[mask], p_line[mask],
                    color="dimgray", linewidth=1.0, linestyle=":", alpha=0.75, zorder=0)
            ax.text(r_line[mask][-1] - 0.02, p_line[mask][-1] + 0.01,
                    f"F₁={f1_val}", fontsize=7, color="black", ha="right")

    fig.tight_layout()
    out = OUT_DIR / "fig1_pr_curves.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)
    return auc_summary


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Metric bar chart with error bars
# ══════════════════════════════════════════════════════════════════════════════
def plot_metric_bars(data):
    n_models  = len(MODELS)
    n_metrics = len(METRICS)
    x         = np.arange(n_metrics)
    width     = 0.18
    offsets   = np.linspace(-(n_models-1)/2, (n_models-1)/2, n_models) * width

    fig, ax = plt.subplots(figsize=(7.0, 3.8))

    for i, (name, key, colour) in enumerate(MODELS):
        means, stds = [], []
        for m in METRICS:
            vals = [d["best_f1"][m] for d in data[key]]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1))

        bars = ax.bar(x + offsets[i], means, width,
                      yerr=stds, capsize=3,
                      color=colour, alpha=0.85,
                      error_kw={"linewidth": 0.8, "ecolor": "black", "capthick": 0.8},
                      label=name, zorder=3)

        # Value labels on top of bars
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + 0.012,
                    f"{mean:.3f}", ha="center", va="bottom",
                    fontsize=6.5, color="black")

    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_LABELS, fontsize=10)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 1.10)
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.yaxis.set_tick_params(labelsize=9)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              ncol=2, columnspacing=1.0)

    fig.tight_layout()
    out = OUT_DIR / "fig2_metric_bars.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Per-fold F1 heatmap
# ══════════════════════════════════════════════════════════════════════════════
def plot_fold_heatmap(data):
    model_names = [name for name, _, _ in MODELS]
    model_keys  = [key  for _, key, _ in MODELS]

    # Build matrix with Mean as a 6th column
    f1_folds = np.zeros((len(MODELS), N_FOLDS))
    for i, key in enumerate(model_keys):
        for k in range(N_FOLDS):
            f1_folds[i, k] = data[key][k]["best_f1"]["f1"]

    means  = f1_folds.mean(axis=1, keepdims=True)
    matrix = np.hstack([f1_folds, means])          # shape (4, 6)
    n_cols = matrix.shape[1]
    col_labels = [f"Fold {k}" for k in range(N_FOLDS)] + ["Mean"]

    fig, ax = plt.subplots(figsize=(7.5, 2.8))

    im = ax.imshow(matrix, cmap="YlGn", vmin=0.70, vmax=0.86, aspect="auto")

    # White divider before Mean column
    ax.axvline(N_FOLDS - 0.5, color="white", linewidth=3.0, zorder=4)

    # Annotate cells
    for i in range(len(MODELS)):
        for j in range(n_cols):
            val    = matrix[i, j]
            colour = "white" if val >= 0.800 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=9, color=colour, fontweight="bold")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.get_xticklabels()[-1].set_fontweight("bold")   # bold "Mean" label
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(model_names, fontsize=9.5)
    ax.tick_params(length=0)

    # Remove spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.022, aspect=22)
    cbar.set_label("F$_1$", fontsize=9, labelpad=4)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_ticks([0.70, 0.74, 0.78, 0.82, 0.86])

    fig.subplots_adjust(left=0.15, right=0.88, top=0.88, bottom=0.15)

    out = OUT_DIR / "fig3_fold_heatmap.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)
    return f1_folds


# ══════════════════════════════════════════════════════════════════════════════
# Console summary — the numbers needed for the manuscript text
# ══════════════════════════════════════════════════════════════════════════════
def print_manuscript_summary(data, auc_summary, f1_folds):
    print(f"\n{'='*68}")
    print("MANUSCRIPT NUMBERS (final-epoch checkpoints)")
    print(f"{'='*68}")

    print("\n-- AUC per model (precision-recall figure) --")
    for name, auc in sorted(auc_summary.items(), key=lambda x: -x[1]):
        print(f"  {name:<14s} AUC = {auc:.3f}")

    print("\n-- Per-fold retrospective best F1 --")
    for i, (name, key, _) in enumerate(MODELS):
        row = f1_folds[i]
        print(f"  {name:<14s} folds = [{', '.join(f'{v:.3f}' for v in row)}]  "
              f"min = {row.min():.3f}  max = {row.max():.3f}  "
              f"range = {row.max() - row.min():.3f}  "
              f"peak fold = {int(np.argmax(row))}")

    print("\n-- Retrospective best-operating-point metrics (mean +/- SD) --")
    for name, key, _ in MODELS:
        cells = []
        for m in METRICS:
            vals = [d["best_f1"][m] for d in data[key]]
            cells.append(
                f"{np.mean(vals):.3f} +/- {np.std(vals, ddof=1):.3f}"
            )
        print(f"  {name:<14s} P={cells[0]}  R={cells[1]}  "
              f"F1={cells[2]}  mIoU={cells[3]}")

    all_f1_min = f1_folds.min()
    print("\n-- Global diagnostic --")
    print(f"  Minimum single-fold retrospective best F1: {all_f1_min:.3f}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading k-fold results (final-epoch) ...")
    data = load_all()

    print("Generating manuscript Figure 7 — PR curves ...")
    auc_summary = plot_pr_curves(data)

    print("Generating retrospective best-F1 metric bars ...")
    plot_metric_bars(data)

    print("Generating retrospective best-F1 fold heatmap ...")
    f1_folds = plot_fold_heatmap(data)

    print_manuscript_summary(data, auc_summary, f1_folds)

    print(f"\nAll figures saved to: {OUT_DIR}")
