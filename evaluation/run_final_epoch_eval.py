"""
run_final_epoch_eval.py
=======================
Evaluates the FINAL-epoch checkpoint (epoch_50.pth, or the highest
epoch_*.pth found) for every model x fold, writing results to
kfold/results_final_epoch/.

Purpose: quantify the optimistic bias introduced by selecting the
best-mAP checkpoint on the test fold. If final-epoch F1 is within
~0.01 of best-checkpoint F1, the selection bias is negligible.

Usage (from streakdetection root, streak_det env activated):
    python kfold\run_final_epoch_eval.py
    python kfold\run_final_epoch_eval.py --model yolox
    python kfold\run_final_epoch_eval.py --model fasterrcnn --fold 2
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# ── Paths (identical to run_kfold.py) ─────────────────────────────────────────
ROOT        = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
ANNOT_DIR   = ROOT / "annotations" / "kfold"
IMG_DIR     = ROOT / "preprocessed_images"
WORK_ROOT   = ROOT / "work_dirs"
KFOLD_DIR   = ROOT / "kfold"
CONFIG_DIR  = ROOT / "configs"
RESULTS_DIR = KFOLD_DIR / "results_final_epoch"   # <-- separate from results/

N_FOLDS = 5

MODELS = {
    "yolox":      CONFIG_DIR / "yolox_streak.py",
    "retinanet":  CONFIG_DIR / "retinanet_streak.py",
    "fcos":       CONFIG_DIR / "fcos_streak.py",
    "fasterrcnn": CONFIG_DIR / "fasterrcnn_streak.py",
}


def run(cmd: list, label: str):
    print(f"\n{'─'*64}\n  {label}\n{'─'*64}")
    print("CMD:", " ".join(str(c) for c in cmd), "\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed (exit code {result.returncode}): {label}")
        sys.exit(result.returncode)


def find_final_checkpoint(fold_work_dir: Path) -> Path:
    """Return epoch_50.pth if present, else the highest-numbered epoch_*.pth.

    Note: 'epoch_N.pth' checkpoints are saved by MMEngine's CheckpointHook
    on a fixed schedule, independent of validation mAP — so unlike the
    'best_coco_bbox_mAP_*' checkpoints, they are untouched by test-fold
    performance and give an unbiased reference point.
    """
    exact = fold_work_dir / "epoch_50.pth"
    if exact.exists():
        return exact

    # Fall back: highest epoch_N.pth (in case max_keep_ckpts pruned some,
    # or training config saved at intervals != 1)
    pattern = re.compile(r"^epoch_(\d+)\.pth$")
    candidates = []
    for p in fold_work_dir.glob("epoch_*.pth"):
        m = pattern.match(p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    if not candidates:
        raise FileNotFoundError(
            f"No epoch_*.pth checkpoints in {fold_work_dir}. "
            "They may have been deleted, or max_keep_ckpts=0 was set. "
            "If so, the final-epoch comparison requires retraining — "
            "consider comparing against the second-best mAP checkpoint instead."
        )
    epoch, ckpt = max(candidates)
    print(f"  [NOTE] epoch_50.pth not found; using {ckpt.name} (epoch {epoch})")
    return ckpt


def eval_fold(model_key: str, fold: int):
    cfg        = MODELS[model_key]
    fold_work  = WORK_ROOT / f"{model_key}_fold_{fold}"
    test_ann   = ANNOT_DIR / f"fold_{fold}_test.json"
    result_out = RESULTS_DIR / f"{model_key}_fold_{fold}.json"

    if result_out.exists():
        print(f"[SKIP] {model_key} fold {fold} — already evaluated: {result_out}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for p, name in [(cfg, "config"), (fold_work, "work dir"),
                    (test_ann, "test ann"), (IMG_DIR, "image dir")]:
        if not p.exists():
            print(f"[ERROR] Missing {name}: {p}")
            sys.exit(1)

    ckpt = find_final_checkpoint(fold_work)
    print(f"Final checkpoint: {ckpt.name}")

    run([
        sys.executable, str(KFOLD_DIR / "evaluate_checkpoint.py"),
        "--config",  str(cfg),
        "--ckpt",    str(ckpt),
        "--ann",     str(test_ann),
        "--img-dir", str(IMG_DIR),
        "--out",     str(result_out),
    ], label=f"{model_key}  fold {fold}  — FINAL-EPOCH EVALUATION")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all",
                        choices=list(MODELS.keys()) + ["all"])
    parser.add_argument("--fold", type=int, default=None,
                        help="Run only a specific fold (0-4). Default: all 5.")
    args = parser.parse_args()

    models = list(MODELS.keys()) if args.model == "all" else [args.model]
    folds  = [args.fold] if args.fold is not None else list(range(N_FOLDS))

    print(f"\nModels : {models}")
    print(f"Folds  : {folds}")
    print(f"Results: {RESULTS_DIR}\n")

    for model_key in models:
        print(f"\n{'═'*64}\n  MODEL: {model_key.upper()}\n{'═'*64}")
        for fold in folds:
            eval_fold(model_key, fold)

    print("\n✓ Done. Now run:  python kfold\\compare_best_vs_final.py")


if __name__ == "__main__":
    main()
