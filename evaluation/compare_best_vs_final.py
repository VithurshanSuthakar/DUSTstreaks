"""
compare_best_vs_final.py
========================
Compares best-mAP-checkpoint results against final-epoch-checkpoint results and
reports the per-model paired difference in F1, precision, recall,
and mean IoU across the 5 folds.

Optional diagnostic only; best-mAP checkpoints are not part of the
release. Output: a console table plus best_vs_final_summary.json.

Usage:
    python evaluation/compare_best_vs_final.py \
        --best-dir <best-results> --final-dir <final-results>
"""

import argparse
import json
from pathlib import Path

import numpy as np

MODELS  = ["yolox", "retinanet", "fcos", "fasterrcnn"]
N_FOLDS = 5
METRICS = ["f1", "precision", "recall", "mean_iou"]

# Fixed operating point for a like-for-like comparison. Comparing the
# two checkpoints at their *own* best-F1 thresholds is also informative
# as a retrospective diagnostic, so both are reported.
COMPARISONS = {
    "best_f1":   "each checkpoint at its own best-F1 threshold (diagnostic)",
    "fixed_thr": "both checkpoints at fixed threshold 0.5",
}


def load(path: Path) -> dict:
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def wilcoxon_signed_rank_note(deltas: np.ndarray) -> str:
    """n=5 paired samples is too small for a meaningful Wilcoxon test
    (minimum two-sided p with n=5 is 0.0625). Report the deltas
    descriptively instead."""
    return (f"mean delta = {deltas.mean():+.4f}, "
            f"per-fold delta = [{', '.join(f'{d:+.3f}' for d in deltas)}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best-dir", type=Path, required=True)
    parser.add_argument("--final-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path("best_vs_final_summary.json"))
    args = parser.parse_args()
    best_dir = args.best_dir.resolve()
    final_dir = args.final_dir.resolve()

    summary = {}
    missing = []

    for model in MODELS:
        summary[model] = {}
        for key in COMPARISONS:
            summary[model][key] = {m: {"best": [], "final": []} for m in METRICS}

        for fold in range(N_FOLDS):
            best_path  = best_dir / f"{model}_fold_{fold}.json"
            final_path = final_dir / f"{model}_fold_{fold}.json"
            if not best_path.exists() or not final_path.exists():
                missing.append((model, fold))
                continue
            best_res, final_res = load(best_path), load(final_path)
            for key in COMPARISONS:
                for m in METRICS:
                    summary[model][key][m]["best"].append(best_res[key][m])
                    summary[model][key][m]["final"].append(final_res[key][m])

    if missing:
        print("[WARN] Missing result files for:", missing)
        print("       Run run_final_epoch_eval.py first (and check results/).\n")

    report = {}
    for key, desc in COMPARISONS.items():
        print(f"\n{'='*72}")
        print(f"COMPARISON: {desc}")
        print(f"{'='*72}")
        header = (f"{'Model':<12} {'Metric':<10} {'Best ckpt':>14} "
                  f"{'Final ckpt':>14} {'delta F1':>18}")
        print(header)
        print("-" * len(header))

        report[key] = {}
        for model in MODELS:
            report[key][model] = {}
            for m in METRICS:
                b = np.array(summary[model][key][m]["best"])
                f = np.array(summary[model][key][m]["final"])
                if len(b) == 0:
                    continue
                d = f - b
                print(f"{model:<12} {m:<10} "
                      f"{b.mean():>7.4f}+/-{b.std():<5.3f} "
                      f"{f.mean():>7.4f}+/-{f.std():<5.3f} "
                      f"{d.mean():>+9.4f}")
                report[key][model][m] = {
                    "best_mean":  round(float(b.mean()), 4),
                    "best_std":   round(float(b.std()),  4),
                    "final_mean": round(float(f.mean()), 4),
                    "final_std":  round(float(f.std()),  4),
                    "delta_mean": round(float(d.mean()), 4),
                    "delta_per_fold": [round(float(x), 4) for x in d],
                }
            print()

    # Retrospective comparison, not used to select the released checkpoint.
    all_f1_deltas = []
    for model in MODELS:
        r = report.get("best_f1", {}).get(model, {}).get("f1")
        if r:
            all_f1_deltas.extend(r["delta_per_fold"])
    if all_f1_deltas:
        arr = np.array(all_f1_deltas)
        max_abs = float(np.max(np.abs(arr)))
        print(f"{'='*72}")
        print("Diagnostic comparison (best F1):")
        print(f"  mean delta F1 (final - best) = {arr.mean():+.4f}")
        print(f"  max |delta F1|               = {max_abs:.4f}")
        report["headline"] = {"mean_delta_f1": round(float(arr.mean()), 4),
                              "max_abs_delta_f1": round(max_abs, 4)}

    out_json = args.output.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSummary saved -> {out_json}")


if __name__ == "__main__":
    main()
