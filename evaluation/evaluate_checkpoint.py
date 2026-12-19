"""
evaluate_checkpoint.py
======================
Evaluates a single trained checkpoint on a COCO-format test set and
reports per-image and aggregate detection metrics:

    Precision, Recall, F1  — at the confidence threshold that maximises F1
                           — and at fixed threshold 0.5 for cross-model comparison
    Mean IoU               — mean IoU of true-positive matched boxes
    Full-precision scores and boxes for cached evaluation, plus AP50

Matching rule: greedy, confidence-descending; IoU threshold 0.5 (COCO standard).

Usage (run from the code-repository root, streak_det conda env):
    python evaluation/evaluate_checkpoint.py ^
        --config  configs/yolox_streak.py ^
        --ckpt    weights/yolox/fold_0-<hash>.pth ^
        --ann     annotations/kfold/fold_0_test.json ^
        --img-dir images ^
        --out     reproduced_results/yolox_fold_0.json

Optional flags:
    --img-dir   Path to image directory (the release uses images/)
    --iou-thr   IoU threshold for a match (default: 0.5)
    --device    cpu or cuda:0  (default: cpu)
"""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_fixed_best_ap50 import interpolated_ap50


# ── IoU helper ─────────────────────────────────────────────────────────────────
def iou_xyxy(a, b):
    """Compute IoU between two boxes in [x1,y1,x2,y2] format."""
    xi1 = max(a[0], b[0]);  yi1 = max(a[1], b[1])
    xi2 = min(a[2], b[2]);  yi2 = min(a[3], b[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    if inter == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# ── Per-image matching ─────────────────────────────────────────────────────────
def match_image(pred_boxes, pred_scores, gt_boxes, iou_thr):
    """
    Greedy confidence-descending matching of predictions to ground truth.

    Returns:
        detections : list of (score, is_tp, iou_of_match)
            is_tp = True  → prediction matched a GT box at IoU >= iou_thr
            is_tp = False → false positive
        n_fn : number of unmatched GT boxes (false negatives)
    """
    detections = []
    matched_gt = set()

    # Sort predictions by descending confidence
    order = np.argsort(pred_scores)[::-1]

    for idx in order:
        pb    = pred_boxes[idx]
        score = pred_scores[idx]
        best_iou, best_j = 0.0, -1

        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = iou_xyxy(pb, gb)
            if iou > best_iou:
                best_iou, best_j = iou, j

        if best_iou >= iou_thr:
            matched_gt.add(best_j)
            detections.append((float(score), True,  float(best_iou)))
        else:
            detections.append((float(score), False, 0.0))

    n_fn = len(gt_boxes) - len(matched_gt)
    return detections, n_fn


def score_records(records, iou_thr=0.5, fixed_thr=0.5):
    """Score raw xyxy detections without quantizing their confidence values.

    Match once at full precision. Only the four displayed operating-point
    statistics are rounded to four places before selecting the best F1 and
    calculating AP, as in the reconstructed benchmark.
    """
    total = sum(len(gt) for _, gt, _, _ in records)
    detections = []
    for name, gt, boxes, scores in records:
        if len(boxes) != len(scores) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores for {name}")
        matches, _ = match_image(boxes, scores, gt, iou_thr)
        detections.extend(matches)
    detections.sort(reverse=True)
    curve = []
    hits = []
    for n, (score, tp, iou) in enumerate(detections, 1):
        if tp:
            hits.append(iou)
        if n < len(detections) and score == detections[n][0]:
            continue
        k = len(hits)
        curve.append(dict(threshold=score, precision=round(k/n, 4),
                          recall=round(k/total, 4) if total else 0.0,
                          f1=round(2*k/(n+total), 4),
                          mean_iou=round(float(np.mean(hits)), 4) if hits else 0.0))
    empty = dict(threshold=fixed_thr, precision=0., recall=0., f1=0., mean_iou=0.)
    fixed = next((row for row in reversed(curve) if row["threshold"] >= fixed_thr), empty)
    best = max(curve, key=lambda row: row["f1"], default=empty)
    metrics = dict(iou_threshold=iou_thr, pr_curve=curve, best_f1=best,
                   fixed_thr=dict(fixed, threshold=fixed_thr), total_gt=total)
    if iou_thr == 0.5:
        metrics["ap50"] = interpolated_ap50(curve)
    return metrics


def ground_truth(coco):
    """Preserve COCO annotation order for deterministic IoU ties."""
    names = {row["id"]: row["file_name"] for row in coco["images"]}
    boxes = {name: [] for name in names.values()}
    if len(boxes) != len(coco["images"]):
        raise ValueError("Duplicate image ID or name")
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        boxes[names[ann["image_id"]]].append([x, y, x + w, y + h])
    return boxes


def evaluate(args):
    from mmdet.apis import init_detector, inference_detector

    model = init_detector(args.config, args.ckpt, device=args.device)
    gt = ground_truth(json.loads(Path(args.ann).read_bytes()))
    records = []
    for name, targets in gt.items():
        image = Path(args.img_dir) / name
        if not image.is_file():
            raise FileNotFoundError(image)
        pred = inference_detector(model, str(image)).pred_instances
        records.append([name, targets, pred.bboxes.tolist(), pred.scores.tolist()])
    result = score_records(records, args.iou_thr, args.fixed_thr)
    result["records"] = records
    for field in ("model", "fold", "epoch"):
        if getattr(args, field) is not None:
            result[field] = getattr(args, field)
    for field in ("best_f1", "fixed_thr"):
        print(field, result[field])
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",  required=True, help="Path to mmdet config .py")
    p.add_argument("--ckpt",    required=True, help="Path to model checkpoint .pth")
    p.add_argument("--ann",     required=True, help="COCO annotation JSON (test set)")
    p.add_argument("--out",     required=True, help="Output JSON path for results")
    p.add_argument("--img-dir", default=".", help="Directory containing PNG images")
    p.add_argument("--model")
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--epoch", type=int)
    p.add_argument("--iou-thr", type=float, default=0.5,
                   help="IoU threshold for TP matching (default 0.5)")
    p.add_argument("--fixed-thr", type=float, default=0.5,
                   help="Fixed confidence threshold to report (default 0.5)")
    p.add_argument("--device",  default="cpu",
                   help="Inference device: cpu or cuda:0 (default: cpu)")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
