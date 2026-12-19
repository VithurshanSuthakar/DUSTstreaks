"""
run_final_epoch_eval.py
=======================
Evaluates the released final-epoch checkpoint for every model x fold.
The script accepts both original ``work_dirs/<model>_fold_<n>/epoch_50.pth``
files and the stripped release files under ``weights/<model>/``.

Use --use-work-dir to evaluate retrained checkpoints instead of the release.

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


def find_final_checkpoint(model_key: str, fold: int, use_work_dir: bool) -> Path:
    if use_work_dir:
        exact = WORK_ROOT / f"{model_key}_fold_{fold}" / "epoch_50.pth"
        if not exact.is_file():
            raise FileNotFoundError(exact)
        return exact

    released = sorted((WEIGHTS_ROOT / model_key).glob(f"fold_{fold}-*.pth"))
    if len(released) == 1:
        return released[0]
    if len(released) > 1:
        raise RuntimeError(
            f"Multiple released checkpoints match {model_key} fold {fold}: "
            f"{released}"
        )

    raise FileNotFoundError(f"Missing released checkpoint for {model_key} fold {fold}")


def eval_fold(model_key: str, fold: int, use_work_dir: bool):
    cfg        = MODELS[model_key]
    test_ann   = ANNOT_DIR / f"fold_{fold}_test.json"
    output = RESULTS_DIR.parent / "retrained_epoch50" if use_work_dir else RESULTS_DIR
    result_out = output / f"{model_key}_fold_{fold}.json"
    if result_out.resolve() == (DATA_ROOT / "results" / "results_final_epoch" / result_out.name).resolve():
        raise ValueError("Choose a reproduction directory outside the released results")
    output.mkdir(parents=True, exist_ok=True)

    for p, name in [(cfg, "config"), (test_ann, "test ann"),
                    (IMG_DIR, "image dir")]:
        if not p.exists():
            print(f"[ERROR] Missing {name}: {p}")
            sys.exit(1)

    ckpt = find_final_checkpoint(model_key, fold, use_work_dir)
    print(f"Final checkpoint: {ckpt.name}")

    run([
        sys.executable, str(EVAL_SCRIPT),
        "--config", str(cfg), "--model", model_key, "--fold", str(fold), "--epoch", "50",
        "--ckpt",    str(ckpt),
        "--ann",     str(test_ann),
        "--img-dir", str(IMG_DIR),
        "--out",     str(result_out),
    ], label=f"{model_key}  fold {fold}  — FINAL-EPOCH EVALUATION")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all",
                        choices=list(MODELS.keys()) + ["all"])
    parser.add_argument("--use-work-dir", action="store_true", help="Evaluate work_dirs epoch_50.pth")
    parser.add_argument("--fold", type=int, choices=range(5), default=None,
                        help="Run only a specific fold (0-4). Default: all 5.")
    args = parser.parse_args()

    models = list(MODELS.keys()) if args.model == "all" else [args.model]
    folds  = [args.fold] if args.fold is not None else list(range(N_FOLDS))

    print(f"\nModels : {models}")
    print(f"Folds  : {folds}")
    output = RESULTS_DIR.parent / "retrained_epoch50" if args.use_work_dir else RESULTS_DIR
    print(f"Results: {output}\n")

    for model_key in models:
        print(f"\n{'='*64}\n  MODEL: {model_key.upper()}\n{'='*64}")
        for fold in folds:
            eval_fold(model_key, fold, args.use_work_dir)

    print("\nDone. Recomputed results are in:", output)


if __name__ == "__main__":
    main()
