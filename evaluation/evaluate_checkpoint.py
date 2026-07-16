"""
evaluate_checkpoint.py
======================
Evaluates a single trained checkpoint on a COCO-format test set and
reports per-image and aggregate detection metrics:

    Precision, Recall, F1  — at the confidence threshold that maximises F1
                           — and at fixed threshold 0.5 for cross-model comparison
    Mean IoU               — mean IoU of true-positive matched boxes
    TP / FP / FN counts

Matching rule: greedy, confidence-descending; IoU threshold 0.5 (COCO standard).

Usage (run from streakdetection root, streak_det conda env):
    python kfold/evaluate_checkpoint.py ^
        --config  configs/yolox_streak.py ^
        --ckpt    work_dirs/yolox_streak/best_coco_bbox_mAP_epoch_50.pth ^
        --ann     annotations/kfold/fold_0_test.json ^
        --out     kfold/results/yolox_fold_0.json

Optional flags:
    --img-dir   Path to image directory (default: config value, usually preprocessed_images)
    --iou-thr   IoU threshold for a match (default: 0.5)
    --device    cpu or cuda:0  (default: cpu)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

# ── mmdet imports ──────────────────────────────────────────────────────────────
try:
    from mmdet.apis import init_detector, inference_detector
except ImportError:
    sys.exit("mmdet not found — activate conda env streak_det first.")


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


# ── Threshold sweep ────────────────────────────────────────────────────────────
def compute_metrics_at_threshold(all_detections, total_fn_at_zero, thr):
    """
    Given a flat list of (score, is_tp, iou) and the baseline FN count
    (all GT unmatched when threshold=0), compute P/R/F1/mIoU at `thr`.

    Note: when we raise the threshold, some TPs become FPs (ignored
    predictions) and the corresponding GT boxes become FNs again.
    """
    tp_ious = []
    tp, fp  = 0, 0
    fn = total_fn_at_zero   # start with all GT unmatched at score=0 (before any preds)
    # Actually we need a different approach: filter preds above threshold then recount
    raise NotImplementedError  # not used directly; see sweep_thresholds below


def sweep_thresholds(all_detections_per_image, all_gt_counts, iou_thr):
    """
    all_detections_per_image : list (one per image) of (detections, n_fn) from match_image
    all_gt_counts            : list of n_gt per image

    Returns list of dicts {thr, tp, fp, fn, precision, recall, f1, mean_iou}
    for every unique score threshold observed across all predictions.
    """
    # Collect all unique score thresholds
    all_scores = sorted(
        {d[0] for img_dets, _ in all_detections_per_image for d in img_dets},
        reverse=True
    )
    # Add sentinel 0.0 if not present
    if not all_scores or all_scores[-1] > 0.0:
        all_scores.append(0.0)

    results = []
    for thr in all_scores:
        tp, fp, fn = 0, 0, 0
        iou_scores = []

        for img_dets, n_fn_base in all_detections_per_image:
            # img_dets came from matching with threshold=0 (all predictions submitted)
            # At a higher score threshold, predictions below thr are simply dropped;
            # any GT they matched becomes an FN again.
            img_tp, img_fp, img_fn = 0, 0, n_fn_base
            for score, is_tp, det_iou in img_dets:
                if score >= thr:
                    if is_tp:
                        img_tp  += 1
                        iou_scores.append(det_iou)
                    else:
                        img_fp  += 1
                else:
                    # prediction dropped; if it was a TP, the GT is now a FN
                    if is_tp:
                        img_fn += 1

            tp += img_tp;  fp += img_fp;  fn += img_fn

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        miou = float(np.mean(iou_scores)) if iou_scores else 0.0

        results.append({
            "threshold": round(float(thr), 4),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
            "mean_iou":  round(miou, 4),
        })

    return results


# ── Main evaluation loop ───────────────────────────────────────────────────────
def evaluate(args):
    print(f"\n{'='*60}")
    print(f"Config   : {args.config}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Ann file : {args.ann}")
    print(f"IoU thr  : {args.iou_thr}")
    print(f"{'='*60}\n")

    # Load model
    print("Loading model …")
    model = init_detector(args.config, args.ckpt, device=args.device)

    # Load ground truth
    coco = COCO(args.ann)
    img_ids = coco.getImgIds()
    print(f"Test images : {len(img_ids)}")

    # Determine image directory
    img_dir = Path(args.img_dir) if args.img_dir else None

    all_detections_per_image = []
    all_gt_counts            = []
    skipped = 0

    print("Running inference …")
    for i, img_id in enumerate(img_ids):
        img_info = coco.loadImgs(img_id)[0]
        fname    = img_info["file_name"]

        # Resolve image path
        if img_dir:
            img_path = img_dir / fname
        else:
            # Try to use data_prefix from config (loaded in model)
            img_path = Path(fname)

        if not img_path.exists():
            print(f"  [WARN] Missing image: {img_path} — skipping")
            skipped += 1
            continue

        # Ground truth boxes [x1, y1, x2, y2]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns    = coco.loadAnns(ann_ids)
        gt_boxes = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            gt_boxes.append([x, y, x + w, y + h])

        # Model predictions
        result      = inference_detector(model, str(img_path))
        pred_boxes  = []
        pred_scores = []

        if hasattr(result, "pred_instances"):
            bboxes = result.pred_instances.bboxes.cpu().numpy()
            scores = result.pred_instances.scores.cpu().numpy()
            for bbox, score in zip(bboxes, scores):
                pred_boxes.append(bbox.tolist())
                pred_scores.append(float(score))

        # Match at score threshold = 0 (submit all predictions)
        detections, n_fn = match_image(
            pred_boxes, pred_scores, gt_boxes, args.iou_thr
        )
        all_detections_per_image.append((detections, n_fn))
        all_gt_counts.append(len(gt_boxes))

        if (i + 1) % 25 == 0 or (i + 1) == len(img_ids):
            print(f"  [{i+1:4d}/{len(img_ids)}] done")

    if skipped:
        print(f"\n[WARN] {skipped} images skipped due to missing files.")

    # ── Threshold sweep ────────────────────────────────────────────────────────
    print("\nSweeping confidence thresholds …")
    sweep = sweep_thresholds(all_detections_per_image, all_gt_counts, args.iou_thr)

    # Best-F1 operating point
    best = max(sweep, key=lambda r: r["f1"])

    fixed_thr = args.fixed_thr
    eligible = [r for r in sweep if r["threshold"] >= fixed_thr]
    fixed = (min(eligible, key=lambda r: r["threshold"])
             if eligible else min(sweep, key=lambda r: r["threshold"]))

    # ── Print results ──────────────────────────────────────────────────────────
    def print_row(label, r):
        print(f"  {label:<22s}  "
              f"P={r['precision']:.4f}  R={r['recall']:.4f}  "
              f"F1={r['f1']:.4f}  mIoU={r['mean_iou']:.4f}  "
              f"(TP={r['tp']} FP={r['fp']} FN={r['fn']})  "
              f"@ thr={r['threshold']:.4f}")

    print("\n── Results ────────────────────────────────────────────────────────")
    print_row("Best-F1 threshold",  best)
    print_row(f"Fixed thr ({fixed_thr})", fixed)

    # ── Save output ────────────────────────────────────────────────────────────
    output = {
        "config":     args.config,
        "checkpoint": args.ckpt,
        "ann_file":   args.ann,
        "iou_threshold": args.iou_thr,
        "n_test_images": len(img_ids) - skipped,
        "n_skipped":  skipped,
        "best_f1":    best,
        "fixed_thr":  fixed,
        "pr_curve":   sweep,   # full sweep for plotting if desired
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved → {out_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",  required=True, help="Path to mmdet config .py")
    p.add_argument("--ckpt",    required=True, help="Path to model checkpoint .pth")
    p.add_argument("--ann",     required=True, help="COCO annotation JSON (test set)")
    p.add_argument("--out",     required=True, help="Output JSON path for results")
    p.add_argument("--img-dir", default=None,
                   help="Image directory (default: read from config data_prefix)")
    p.add_argument("--iou-thr", type=float, default=0.5,
                   help="IoU threshold for TP matching (default 0.5)")
    p.add_argument("--fixed-thr", type=float, default=0.5,
                   help="Fixed confidence threshold to report (default 0.5)")
    p.add_argument("--device",  default="cpu",
                   help="Inference device: cpu or cuda:0 (default: cpu)")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
