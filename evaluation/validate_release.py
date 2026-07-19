"""Validate the extracted DUSTstreaks Zenodo release.

The checks link the released images, COCO annotations, image-level folds,
final-epoch evaluation JSON files, and checkpoint manifest. They are designed
to catch missing files or a fold/result mismatch before reproduction begins.

Usage:
    python evaluation/validate_release.py --data-root <data-root>
    python evaluation/validate_release.py --data-root <data-root> --verify-hashes
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


MODELS = ("yolox", "retinanet", "fcos", "fasterrcnn")
N_FOLDS = 5
EXPECTED_IMAGES = 625
EXPECTED_ANNOTATIONS = 1574
EXPECTED_WEIGHTS = 20


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def image_names(coco: dict) -> set:
    return {item["file_name"] for item in coco["images"]}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())),
    )
    parser.add_argument(
        "--verify-hashes", action="store_true",
        help="also recompute image and checkpoint SHA256 values",
    )
    args = parser.parse_args()
    root = args.data_root.resolve()
    errors = []

    def require(path: Path, label: str) -> bool:
        if not path.exists():
            errors.append(f"missing {label}: {path}")
            return False
        return True

    images_dir = root / "images"
    ann_dir = root / "annotations"
    fold_dir = ann_dir / "kfold"
    results_dir = root / "results" / "results_final_epoch"
    manifest_path = root / "weights" / "manifest.csv"
    checksums_path = root / "checksums.txt"

    required = (
        (images_dir, "image directory"),
        (ann_dir / "train.json", "train annotations"),
        (ann_dir / "val.json", "validation annotations"),
        (fold_dir / "pool.json", "pooled annotations"),
        (results_dir, "result directory"),
        (manifest_path, "weight manifest"),
        (checksums_path, "image checksum manifest"),
    )
    if not all(require(path, label) for path, label in required):
        for error in errors:
            print(f"[FAIL] {error}")
        raise SystemExit(1)

    pool = load_json(fold_dir / "pool.json")
    pool_names = image_names(pool)
    disk_names = {path.name for path in images_dir.glob("*.png")}
    if len(pool_names) != EXPECTED_IMAGES:
        errors.append(f"pool contains {len(pool_names)} images, expected 625")
    if len(pool["annotations"]) != EXPECTED_ANNOTATIONS:
        errors.append(
            f"pool contains {len(pool['annotations'])} annotations, expected 1574"
        )
    if disk_names != pool_names:
        errors.append(
            f"image directory/pool mismatch: {len(disk_names - pool_names)} "
            f"unreferenced and {len(pool_names - disk_names)} missing PNG files"
        )

    train = load_json(ann_dir / "train.json")
    val = load_json(ann_dir / "val.json")
    if image_names(train) & image_names(val):
        errors.append("train.json and val.json contain overlapping images")
    if image_names(train) | image_names(val) != pool_names:
        errors.append("train.json and val.json do not partition pool.json")

    test_union = set()
    test_seen = set()
    fold_annotation_counts = {}
    for fold in range(N_FOLDS):
        train_path = fold_dir / f"fold_{fold}_train.json"
        test_path = fold_dir / f"fold_{fold}_test.json"
        if not require(train_path, f"fold {fold} train JSON") or not require(
            test_path, f"fold {fold} test JSON"
        ):
            continue
        fold_train = load_json(train_path)
        fold_test = load_json(test_path)
        train_names = image_names(fold_train)
        test_names = image_names(fold_test)
        if len(test_names) != 125 or len(train_names) != 500:
            errors.append(
                f"fold {fold} has {len(train_names)} train and "
                f"{len(test_names)} test images"
            )
        if train_names & test_names or train_names | test_names != pool_names:
            errors.append(f"fold {fold} does not partition the image pool")
        overlap = test_seen & test_names
        if overlap:
            errors.append(f"fold {fold} repeats {len(overlap)} test images")
        test_seen |= test_names
        test_union |= test_names
        fold_annotation_counts[fold] = len(fold_test["annotations"])
    if test_union != pool_names:
        errors.append("the five test folds do not cover every pooled image once")

    for model in MODELS:
        for fold in range(N_FOLDS):
            path = results_dir / f"{model}_fold_{fold}.json"
            if not require(path, f"{model} fold {fold} result"):
                continue
            result = load_json(path)
            expected_gt = fold_annotation_counts.get(fold)
            for key in ("fixed_thr", "best_f1"):
                metrics = result.get(key)
                if metrics is None:
                    errors.append(f"{path.name} has no {key} metrics")
                    continue
                reported_gt = int(metrics["tp"]) + int(metrics["fn"])
                if expected_gt is not None and reported_gt != expected_gt:
                    errors.append(
                        f"{path.name} {key} evaluates {reported_gt} GT boxes, "
                        f"but fold {fold} contains {expected_gt}"
                    )

    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        manifest = list(csv.DictReader(stream))
    if len(manifest) != EXPECTED_WEIGHTS:
        errors.append(f"weight manifest has {len(manifest)} rows, expected 20")
    for row in manifest:
        checkpoint = root / Path(row["out_file"])
        if not require(checkpoint, "released checkpoint"):
            continue
        if args.verify_hashes and sha256(checkpoint) != row["out_sha256"]:
            errors.append(f"checkpoint hash mismatch: {checkpoint}")

    checksum_rows = {}
    for line in checksums_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        checksum_rows[name.strip()] = digest
    if set(checksum_rows) != disk_names:
        errors.append("checksums.txt does not list exactly the released PNG files")
    if args.verify_hashes:
        for name, digest in checksum_rows.items():
            if sha256(images_dir / name) != digest:
                errors.append(f"image hash mismatch: {name}")

    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        raise SystemExit(1)

    print("[PASS] DUSTstreaks release is internally consistent")
    print(f"  Images       : {len(pool_names)}")
    print(f"  Annotations  : {len(pool['annotations'])}")
    print(f"  Test folds   : {N_FOLDS} x 125 images")
    print(f"  Result JSONs : {len(MODELS) * N_FOLDS}")
    print(f"  Checkpoints  : {len(manifest)}")


if __name__ == "__main__":
    main()
