"""
run_kfold.py
============
Orchestrates 5-fold cross-validation training and evaluation for all
RSO streak detection models.  Replaces run_kfold.bat.

Usage (from the code-repository root, streak_det env activated):
    python evaluation/run_kfold.py --model yolox
    python evaluation/run_kfold.py --model retinanet
    python evaluation/run_kfold.py --model fcos
    python evaluation/run_kfold.py --model fasterrcnn
    python evaluation/run_kfold.py --model all

To run a single specific fold (e.g. for resuming after a crash):
    python evaluation/run_kfold.py --model yolox --fold 2

Set DUSTSTREAK_ROOT to the extracted dataset directory. The code and data
roots are intentionally separate so the Zenodo archive can be used directly.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[1]
DATA_ROOT   = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
MMDET_TRAIN = Path(os.environ.get("MMDET_TRAIN", "tools/train.py")).resolve()
ANNOT_DIR   = Path(os.environ.get(
    "DUSTSTREAK_ANNOTATION_DIR", DATA_ROOT / "annotations")) / "kfold"
IMG_DIR     = Path(os.environ.get(
    "DUSTSTREAK_IMAGE_DIR", DATA_ROOT / "images"))
WORK_ROOT   = Path(os.environ.get(
    "DUSTSTREAK_WORK_DIR", DATA_ROOT / "work_dirs"))
PRETRAIN_ROOT = Path(os.environ.get("DUSTSTREAK_PRETRAIN_DIR", DATA_ROOT))
CONFIG_DIR  = REPO_ROOT / "configs"
EVAL_SCRIPT = REPO_ROOT / "evaluation" / "evaluate_checkpoint.py"
AGG_SCRIPT  = REPO_ROOT / "evaluation" / "aggregate_kfold_results.py"
RESULTS_DIR = Path(os.environ.get(
    "DUSTSTREAK_BEST_RESULTS_DIR",
    DATA_ROOT / "reproduced_results" / "best_checkpoint"))

N_FOLDS = 5

# ── Model definitions ──────────────────────────────────────────────────────────
MODELS = {
    "yolox": {
        "config":   CONFIG_DIR / "yolox_streak.py",
        "pretrain": PRETRAIN_ROOT / "yolox_tiny_pretrained.pth",
    },
    "retinanet": {
        "config":   CONFIG_DIR / "retinanet_streak.py",
        "pretrain": PRETRAIN_ROOT / "retinanet_pretrained.pth",
    },
    "fcos": {
        "config":   CONFIG_DIR / "fcos_streak.py",
        "pretrain": PRETRAIN_ROOT / "fcos_pretrained.pth",
    },
    "fasterrcnn": {
        "config":   CONFIG_DIR / "fasterrcnn_streak.py",
        "pretrain": PRETRAIN_ROOT / "faster_rcnn_r50_fpn_pretrained.pth",
    },
}


def run(cmd: list, label: str):
    """Run a subprocess, printing its output live. Exits on failure."""
    print(f"\n{'-'*64}")
    print(f"  {label}")
    print(f"{'-'*64}")
    print("CMD:", " ".join(str(c) for c in cmd), "\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed (exit code {result.returncode}): {label}")
        sys.exit(result.returncode)


def find_best_checkpoint(fold_work_dir: Path) -> Path:
    """Return the best checkpoint .pth in the fold work directory."""
    ckpts = sorted(fold_work_dir.glob("best_coco_bbox_mAP_epoch_*.pth"))
    if not ckpts:
        raise FileNotFoundError(
            f"No best checkpoint found in {fold_work_dir}. "
            "Training may have failed or checkpoint was not saved."
        )
    # Sort by epoch number descending, take highest (most recent best)
    def epoch_num(p):
        parts = p.stem.split("_")
        try:
            return int(parts[-1])
        except ValueError:
            return -1
    return sorted(ckpts, key=epoch_num)[-1]


def train_fold(model_key: str, fold: int):
    cfg      = MODELS[model_key]["config"]
    pretrain = MODELS[model_key]["pretrain"]

    fold_work  = WORK_ROOT / f"{model_key}_fold_{fold}"
    train_ann  = ANNOT_DIR / f"fold_{fold}_train.json"
    test_ann   = ANNOT_DIR / f"fold_{fold}_test.json"
    result_out = RESULTS_DIR / f"{model_key}_fold_{fold}.json"

    # ── Skip if already evaluated ──────────────────────────────────────────────
    if result_out.exists():
        print(f"[SKIP] {model_key} fold {fold} — result already exists: {result_out}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Verify inputs ──────────────────────────────────────────────────────────
    for p, name in [(cfg, "config"), (pretrain, "pretrain"),
                    (train_ann, "train ann"), (test_ann, "test ann"),
                    (MMDET_TRAIN, "mmdet train.py"), (IMG_DIR, "image dir")]:
        if not p.exists():
            print(f"[ERROR] Missing {name}: {p}")
            sys.exit(1)

    # ── Training ───────────────────────────────────────────────────────────────
    run([
        sys.executable, str(MMDET_TRAIN), str(cfg),
        "--cfg-options",
        f"train_dataloader.dataset.ann_file={train_ann}",
        f"val_dataloader.dataset.ann_file={test_ann}",
        f"val_evaluator.ann_file={test_ann}",
        f"load_from={pretrain}",
        f"work_dir={fold_work}",
    ], label=f"{model_key}  fold {fold}  — TRAINING")

    # ── Find best checkpoint ───────────────────────────────────────────────────
    best_ckpt = find_best_checkpoint(fold_work)
    print(f"\nBest checkpoint: {best_ckpt.name}")

    # ── Evaluation ────────────────────────────────────────────────────────────
    run([
        sys.executable, str(EVAL_SCRIPT),
        "--config",  str(cfg),
        "--ckpt",    str(best_ckpt),
        "--ann",     str(test_ann),
        "--img-dir", str(IMG_DIR),
        "--out",     str(result_out),
    ], label=f"{model_key}  fold {fold}  — EVALUATION")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=list(MODELS.keys()) + ["all"],
                        help="Model to run, or 'all' for all four sequentially")
    parser.add_argument("--fold", type=int, default=None,
                        help="Run only a specific fold (0-4). Default: all 5 folds.")
    args = parser.parse_args()

    models_to_run = list(MODELS.keys()) if args.model == "all" else [args.model]
    folds_to_run  = [args.fold] if args.fold is not None else list(range(N_FOLDS))

    print(f"\nModels : {models_to_run}")
    print(f"Folds  : {folds_to_run}")
    print(f"Results: {RESULTS_DIR}\n")

    for model_key in models_to_run:
        print(f"\n{'='*64}")
        print(f"  MODEL: {model_key.upper()}")
        print(f"{'='*64}")
        for fold in folds_to_run:
            train_fold(model_key, fold)

    # ── Aggregate if all done ─────────────────────────────────────────────────
    if args.model == "all" and args.fold is None:
        if AGG_SCRIPT.exists():
            run([sys.executable, str(AGG_SCRIPT),
                 "--results-dir", str(RESULTS_DIR)],
                label="Aggregating all k-fold results")

    print("\nDone.")


if __name__ == "__main__":
    main()
