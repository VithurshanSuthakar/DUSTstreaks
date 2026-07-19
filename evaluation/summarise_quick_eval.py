"""
summarise_quick_eval.py
=======================
Prints a formatted table from the 4 quick-eval result JSONs.
Run automatically at the end of quick_eval_existing.bat.
"""

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results_quick"
MODELS = [
    ("YOLOX-tiny",   "yolox_val.json"),
    ("RetinaNet",    "retinanet_val.json"),
    ("FCOS",         "fcos_val.json"),
    ("Faster R-CNN", "fasterrcnn_val.json"),
]

METRICS = ["precision", "recall", "f1", "mean_iou"]

print("\n" + "="*75)
print("  Quick Evaluation — existing checkpoints on val.json")
print("  (NOTE: optimistic; val used for ckpt selection. K-fold is authoritative.)")
print("="*75)
print(f"\n  {'Model':<16}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  "
      f"{'Mean IoU':>10}  {'@ thr':>7}  {'TP':>5}  {'FP':>5}  {'FN':>5}")
print("  " + "-"*73)

for model_name, fname in MODELS:
    path = RESULTS_DIR / fname
    if not path.exists():
        print(f"  {model_name:<16}  [not found]")
        continue
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    r = data["best_f1"]
    print(f"  {model_name:<16}  {r['precision']:>10.4f}  {r['recall']:>8.4f}  "
          f"{r['f1']:>8.4f}  {r['mean_iou']:>10.4f}  {r['threshold']:>7.3f}  "
          f"{r['tp']:>5}  {r['fp']:>5}  {r['fn']:>5}")

print()
