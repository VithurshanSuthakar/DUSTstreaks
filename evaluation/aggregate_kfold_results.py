"""
aggregate_kfold_results.py
==========================
Reads per-fold evaluation JSON files produced by evaluate_checkpoint.py
and computes mean ± std across the 5 folds for each model.

Prints a console table and also writes a LaTeX-ready table beside the
input result files.

Usage (from the code-repository root):
    python evaluation/aggregate_kfold_results.py \
        --results-dir <dataset>/reproduced_results/results_final_epoch

Expected file layout is ``<model>_fold_<0--4>.json``.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

if __package__:
    from .summarize_fixed_best_ap50 import percent
else:
    from summarize_fixed_best_ap50 import percent

N_FOLDS     = 5

MODELS = [
    ("YOLOX-tiny",   "yolox"),
    ("RetinaNet",    "retinanet"),
    ("FCOS",         "fcos"),
    ("Faster R-CNN", "fasterrcnn"),
]

# Which operating point to summarise: "best_f1" or "fixed_thr"
OPERATING_POINT = "fixed_thr"

METRICS = ["precision", "recall", "f1", "mean_iou"]
METRIC_LABELS = {
    "precision": "Precision",
    "recall":    "Recall",
    "f1":        "F1",
    "mean_iou":  "Mean IoU",
}


def load_fold_results(model_key: str, results_dir: Path) -> List[Dict]:
    """Load all fold result JSONs for a model; return list of metric dicts."""
    fold_results = []
    for k in range(N_FOLDS):
        path = results_dir / f"{model_key}_fold_{k}.json"
        if not path.exists():
            print(f"  [WARN] Missing: {path}  — fold {k} skipped for {model_key}")
            continue
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        fold_results.append(data[OPERATING_POINT])
    return fold_results

def mean_std(values: List[float]) -> Tuple[float, float]:
    arr = np.array(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def fmt(mean: float, std: float) -> str:
    return f"({percent(mean)} +/- {percent(std)})%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--operating-point", choices=("best_f1", "fixed_thr"),
                        default="fixed_thr")
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    global OPERATING_POINT
    OPERATING_POINT = args.operating_point

    print(f"\nAggregating k-fold results  (operating point: {OPERATING_POINT})\n")
    print(f"{'Model':<16}", end="")
    for m in METRICS:
        print(f"  {METRIC_LABELS[m]:>18}", end="")
    print(f"  {'Folds':>6}")
    print("-" * (16 + len(METRICS) * 20 + 8))

    latex_rows = []

    for model_name, model_key in MODELS:
        fold_results = load_fold_results(model_key, results_dir)
        if not fold_results:
            print(f"  {model_name:<14}  [no results found]")
            continue

        n = len(fold_results)
        stats = {}
        for m in METRICS:
            vals = [r[m] for r in fold_results]
            stats[m] = mean_std(vals)

        # Console row
        print(f"  {model_name:<14}", end="")
        for m in METRICS:
            mean, std = stats[m]
            print(f"  {fmt(mean, std):>18}", end="")
        print(f"  {n:>6}")

        # LaTeX row: bold the best F1 later
        cells = [model_name] + [
            f"$({percent(stats[m][0])} \\pm {percent(stats[m][1])})\\%$"
            for m in METRICS
        ]
        latex_rows.append((stats["f1"][0], cells))

    print()

    # ── LaTeX table ────────────────────────────────────────────────────────────
    if not latex_rows:
        print("No results to write.")
        return

    # Bold the best-F1 row
    best_f1 = max(r[0] for r in latex_rows)
    label = ("fixed confidence 0.5" if OPERATING_POINT == "fixed_thr"
             else "retrospective best-F1 threshold per fold")
    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Five-fold cross-validation results on the RSO streak detection dataset"
        f" (IoU threshold 0.5, {label}). "
        r"Values are mean~$\pm$~std across 5 folds.}",
        r"\label{tab:kfold_results}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Precision & Recall & F$_1$ & Mean IoU \\",
        r"\midrule",
    ]
    for f1_val, cells in latex_rows:
        row = " & ".join(
            f"\\textbf{{{c}}}" if f1_val == best_f1 else c
            for c in cells
        )
        latex_lines.append(row + r" \\")

    latex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    tex_path = results_dir / "kfold_table.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tex_path, "w") as f:
        f.write("\n".join(latex_lines) + "\n")
    print(f"LaTeX table written -> {tex_path}")

    # ── Per-fold breakdown ─────────────────────────────────────────────────────
    print("\n-- Per-fold F1 breakdown ----------------------------------------")
    print(f"{'Model':<16}", end="")
    for k in range(N_FOLDS):
        print(f"  Fold {k:>1}", end="")
    print()
    print("-" * (16 + N_FOLDS * 8))
    for model_name, model_key in MODELS:
        fold_results = load_fold_results(model_key, results_dir)
        if not fold_results:
            continue
        print(f"  {model_name:<14}", end="")
        for r in fold_results:
            print(f"  {percent(r['f1']):>5}% ", end="")
        print()


if __name__ == "__main__":
    main()
