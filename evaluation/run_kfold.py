"""Train DUSTstreaks models on the released folds (one GPU; seed 42).

Each model/fold runs in a fresh process. Evaluate the final checkpoints
separately with run_final_epoch_eval.py --use-work-dir on CPU.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DUSTSTREAK_ROOT", ".")).resolve()
ANNOT = Path(os.environ.get("DUSTSTREAK_ANNOTATION_DIR", ROOT / "annotations")).resolve() / "kfold"
WORK = Path(os.environ.get("DUSTSTREAK_WORK_DIR", ROOT / "work_dirs")).resolve()
MODELS = ("yolox", "retinanet", "fcos", "fasterrcnn")


def build_config(model, fold):
    from mmengine.config import Config

    cfg = Config.fromfile(str(REPO / "configs" / (model + "_streak.py")), lazy_import=False)
    cfg.work_dir = str(WORK / f"{model}_fold_{fold}")
    cfg.randomness = dict(seed=42)
    if model != "yolox":
        # The full COCO checkpoint is loaded via load_from, not torchvision.
        cfg.model.backbone.init_cfg = None
    if "DUSTSTREAK_PRETRAIN_DIR" in os.environ:
        cfg.load_from = str(Path(os.environ["DUSTSTREAK_PRETRAIN_DIR"]).resolve()
                            / Path(cfg.load_from).name)
    train = ANNOT / f"fold_{fold}_train.json"
    test = ANNOT / f"fold_{fold}_test.json"
    cfg.train_dataloader.dataset.ann_file = str(train)
    for phase in ("val", "test"):
        cfg[phase + "_dataloader"].dataset.ann_file = str(test)
        cfg[phase + "_evaluator"].ann_file = str(test)

    seen = set()
    for split, count in [(train, 500), (test, 125)]:
        images = json.loads(split.read_bytes())["images"]
        names = {row["file_name"] for row in images}
        if len(images) != count or len(names) != count or seen & names:
            raise ValueError(f"Invalid image-level split: {split}")
        seen.update(names)
    for name in seen:
        path = Path(cfg.train_dataloader.dataset.data_prefix.img) / name
        if not path.is_file():
            raise FileNotFoundError(path)
    if not Path(cfg.load_from).is_file():
        raise FileNotFoundError(cfg.load_from)
    return cfg


def train(model, fold):
    import torch
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules

    register_all_modules()
    cfg = build_config(model, fold)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-compatible torch/MMCV environment.")
    work = Path(cfg.work_dir)
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"Use a fresh DUSTSTREAK_WORK_DIR: {work} already contains files")
    runner = Runner.from_cfg(cfg)
    if not next(runner.model.parameters()).is_cuda:
        raise RuntimeError("Expected a CUDA model")
    if len(runner.train_dataloader) != 500 or len(runner.val_dataloader) != 125:
        raise ValueError("Expected 500 training and 125 validation batches")
    runner.train()
    if not (work / "epoch_50.pth").is_file():
        raise RuntimeError(f"No final checkpoint for {model}, fold {fold}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--check-only", action="store_true",
                        help="Validate input paths, folds and configurations without training.")
    args = parser.parse_args()
    models = MODELS if args.model == "all" else (args.model,)
    folds = range(5) if args.fold is None else (args.fold,)
    if args.check_only:
        for model in models:
            for fold in folds:
                cfg = build_config(model, fold)
                print(model, fold, cfg.randomness, cfg.work_dir, cfg.load_from)
    elif len(models) == 1 and len(folds) == 1:
        train(models[0], folds[0])
    else:
        for model in models:
            for fold in folds:
                subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--model", model, "--fold", str(fold)], check=True)


if __name__ == "__main__":
    main()
