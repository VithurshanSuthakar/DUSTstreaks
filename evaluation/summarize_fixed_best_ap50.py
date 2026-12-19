"""Summarize fixed-threshold F1, retrospective best F1, and AP50.

This script reads the confidence sweeps produced by
``evaluate_checkpoint.py``; it does not rerun inference or training.
AP50 is 101-point interpolated AP at matching IoU=0.5, not COCO AP50:95.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


MODEL_ORDER = ["yolox", "retinanet", "fcos", "fasterrcnn"]
MODEL_LABELS = {
    "yolox": "YOLOX-tiny",
    "retinanet": "RetinaNet",
    "fcos": "FCOS",
    "fasterrcnn": "Faster R-CNN",
}
RESULT_RE = re.compile(
    r"^(yolox|retinanet|fcos|fasterrcnn)_fold_([0-4])\.json$"
)


def fixed_threshold_row(pr_curve: list[dict], confidence: float) -> dict:
    """Return metrics for predictions with score >= confidence."""
    eligible = [
        row for row in pr_curve if float(row["threshold"]) >= confidence
    ]
    if not eligible:
        return {
            "threshold": confidence,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mean_iou": 0.0,
        }
    return min(eligible, key=lambda row: float(row["threshold"]))


def interpolated_ap50(pr_curve: list[dict]) -> float:
    """Calculate 101-point interpolated AP from an IoU=0.5 PR curve."""
    points = [
        (float(row["recall"]), float(row["precision"])) for row in pr_curve
    ]
    if not points:
        return 0.0
    values = []
    for index in range(101):
        recall_level = index / 100.0
        values.append(max((p for r, p in points if r >= recall_level), default=0.0))
    return sum(values) / len(values)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return (
        statistics.fmean(values),
        statistics.stdev(values) if len(values) > 1 else 0.0,
    )


def load_results(results_dir: Path, confidence: float) -> list[dict]:
    rows = []
    seen = set()
    for path in sorted(results_dir.glob("*_fold_*.json")):
        match = RESULT_RE.match(path.name)
        if not match:
            continue
        model, fold_text = match.groups()
        fold = int(fold_text)
        # The released JSON files may contain a UTF-8 byte-order mark.
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        iou_threshold = float(result.get("iou_threshold", math.nan))
        if not math.isclose(iou_threshold, 0.5, abs_tol=1e-9):
            raise ValueError(f"{path} uses IoU={iou_threshold}; AP50 requires 0.5")
        if "best_f1" not in result or "pr_curve" not in result:
            raise ValueError(f"{path} lacks best_f1 or pr_curve data")
        fixed = fixed_threshold_row(result["pr_curve"], confidence)
        best = result["best_f1"]
        rows.append({
            "model_key": model,
            "model": MODEL_LABELS[model],
            "fold": fold,
            "fixed_requested_threshold": confidence,
            "fixed_effective_threshold": float(fixed["threshold"]),
            "fixed_precision": float(fixed["precision"]),
            "fixed_recall": float(fixed["recall"]),
            "fixed_f1": float(fixed["f1"]),
            "fixed_mean_iou": float(fixed["mean_iou"]),
            "best_threshold": float(best["threshold"]),
            "best_f1": float(best["f1"]),
            "ap50": interpolated_ap50(result["pr_curve"]),
            "source": path.name,
        })
        seen.add((model, fold))
    expected = {(model, fold) for model in MODEL_ORDER for fold in range(5)}
    missing = sorted(expected - seen)
    if missing:
        raise FileNotFoundError(f"Missing model/fold results: {missing}")
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    summary = []
    for model in MODEL_ORDER:
        model_rows = sorted(
            (row for row in rows if row["model_key"] == model),
            key=lambda row: row["fold"],
        )
        item = {"model_key": model, "model": MODEL_LABELS[model]}
        for metric in ("fixed_precision", "fixed_recall", "fixed_f1",
                       "fixed_mean_iou", "best_f1", "ap50"):
            mean, sd = mean_sd([row[metric] for row in model_rows])
            item[f"{metric}_mean"] = mean
            item[f"{metric}_sd"] = sd
        summary.append(item)
    return summary


def percent(value: float) -> str:
    """Format a 0–1 score for Table 4 (e.g. 0.8145 becomes 81.5)."""
    return str((Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def write_outputs(output_dir: Path, confidence: float,
                  fold_rows: list[dict], summary: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "fixed_best_ap50_by_fold.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    json_path = output_dir / "fixed_best_ap50_summary.json"
    json_path.write_text(json.dumps({
        "fixed_confidence_threshold": confidence,
        "matching_iou_threshold": 0.5,
        "ap_definition": "101-point interpolated AP at IoU=0.5",
        "summary": summary,
    }, indent=2), encoding="utf-8")
    print(f"Fixed confidence threshold: {confidence:g} | Matching IoU: 0.5")
    print("Detection scores (mean +/- sample SD across five folds)")
    columns = (("fixed_precision", "Precision"), ("fixed_recall", "Recall"),
               ("fixed_f1", "F1 @ fixed"), ("fixed_mean_iou", "Mean IoU"),
               ("best_f1", "Best F1"), ("ap50", "AP50"))
    header = f"{'Model':<15}" + "".join(f"{label:>17}" for _, label in columns)
    print(header)
    print("-" * len(header))
    for row in summary:
        cells = [f"({percent(row[key + '_mean'])} +/- {percent(row[key + '_sd'])})%"
                 for key, _ in columns]
        print(f"{row['model']:<15}" + "".join(f"{cell:>17}" for cell in cells))
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Directory containing the 20 fold-result JSON files")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("fixed_threshold_summary"))
    args = parser.parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    rows = load_results(args.results_dir.resolve(), args.confidence)
    write_outputs(args.output_dir.resolve(), args.confidence, rows, aggregate(rows))


if __name__ == "__main__":
    main()
