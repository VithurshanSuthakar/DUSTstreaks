"""
run_final_epoch_eval.py
=======================
Evaluates the released final-epoch checkpoint for every model x fold.
The script accepts both original ``work_dirs/<model>_fold_<n>/epoch_50.pth``
files and the stripped release files under ``weights/<model>/``.

Purpose: quantify the optimistic bias introduced by selecting the
best-mAP checkpoint on the test fold. If final-epoch F1 is within
~0.01 of best-checkpoint F1, the selection bias is negligible.

Usage (from the code-repository root, streak_det env activated):
    python evaluation/run_final_epoch_eval.py
    python evaluation/run_final_epoch_eval.py --model yolox
    python evaluation/run_final_epoch_eval.py --model fasterrcnn --fold 2

Set DUSTSTREAK_ROOT to the extracted Zenodo dataset directory. Recomputed
JSON files are written under reproduced_results/ by default, leaving the
released reference JSON files unchanged.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# ── Code and released-data paths ──────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[1]
DATA_ROOT   = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
ANNOT_DIR   = Path(os.environ.get(
    "DUSTSTREAK_ANNOTATION_DIR", DATA_ROOT / "annotations")) / "kfold"
IMG_DIR     = Path(os.environ.get(
    "DUSTSTREAK_IMAGE_DIR", DATA_ROOT / "images"))
WORK_ROOT   = Path(os.environ.get(
    "DUSTSTREAK_WORK_DIR", DATA_ROOT / "work_dirs"))
WEIGHTS_ROOT = Path(os.environ.get(
    "DUSTSTREAK_WEIGHTS_DIR", DATA_ROOT / "weights"))
CONFIG_DIR  = REPO_ROOT / "configs"
EVAL_SCRIPT = REPO_ROOT / "evaluation" / "evaluate_checkpoint.py"
RESULTS_DIR = Path(os.environ.get(
    "DUSTSTREAK_REPRODUCED_RESULTS_DIR",
    DATA_ROOT / "reproduced_results" / "results_final_epoch"))

N_FOLDS = 5

MODELS = {
    "yolox":      CONFIG_DIR / "yolox_streak.py",
    "retinanet":  CONFIG_DIR / "retinanet_streak.py",
    "fcos":       CONFIG_DIR / "fcos_streak.py",
    "fasterrcnn": CONFIG_DIR / "fasterrcnn_streak.py",
}


def run(cmd: list, label: str):
    print(f"\n{'-'*64}\n  {label}\n{'-'*64}")
    print("CMD:", " ".join(str(c) for c in cmd), "\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed (exit code {result.returncode}): {label}")
        sys.exit(result.returncode)


def find_final_checkpoint(model_key: str, fold: int) -> Path:
    """Return an original or released final-epoch checkpoint.

    Note: 'epoch_N.pth' checkpoints are saved by MMEngine's CheckpointHook
    on a fixed schedule, independent of validation mAP — so unlike the
    'best_coco_bbox_mAP_*' checkpoints, they are untouched by test-fold
    performance and provide a fixed final-epoch reference point.
    """
    fold_work_dir = WORK_ROOT / f"{model_key}_fold_{fold}"
    exact = fold_work_dir / "epoch_50.pth"
    if exact.exists():
        return exact

    released = sorted((WEIGHTS_ROOT / model_key).glob(f"fold_{fold}-*.pth"))
    if len(released) == 1:
        return released[0]
    if len(released) > 1:
        raise RuntimeError(
            f"Multiple released checkpoints match {model_key} fold {fold}: "
            f"{released}"
        )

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
            f"No final checkpoint found for {model_key} fold {fold}. Looked in "
            f"{fold_work_dir} and {WEIGHTS_ROOT / model_key}."
        )
    epoch, ckpt = max(candidates)
    print(f"  [NOTE] epoch_50.pth not found; using {ckpt.name} (epoch {epoch})")
    return ckpt


def eval_fold(model_key: str, fold: int):
    cfg        = MODELS[model_key]
    test_ann   = ANNOT_DIR / f"fold_{fold}_test.json"
    result_out = RESULTS_DIR / f"{model_key}_fold_{fold}.json"

    if result_out.exists():
        print(f"[SKIP] {model_key} fold {fold} — already evaluated: {result_out}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for p, name in [(cfg, "config"), (test_ann, "test ann"),
                    (IMG_DIR, "image dir")]:
        if not p.exists():
            print(f"[ERROR] Missing {name}: {p}")
            sys.exit(1)

    ckpt = find_final_checkpoint(model_key, fold)
    print(f"Final checkpoint: {ckpt.name}")

    run([
        sys.executable, str(EVAL_SCRIPT),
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
        print(f"\n{'='*64}\n  MODEL: {model_key.upper()}\n{'='*64}")
        for fold in folds:
            eval_fold(model_key, fold)

    print("\nDone. Recomputed results are in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
