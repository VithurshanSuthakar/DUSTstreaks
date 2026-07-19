"""Generate five-fold image-level partitions from the base annotations.

This script pools train.json and val.json and partitions the resulting
625 images into five folds. Numeric identifiers extracted from
Image_Sequence_<seq_id>.png are image sequence identifiers, not RSO
transit identifiers. The generated folds therefore separate images but
do not enforce transit-level grouping.

The fold files supplied in the public data deposit are the authoritative
partitions used for the reported detector benchmark. This utility documents
the splitting procedure, but rerunning it is not guaranteed to recreate those
assignments because GroupKFold depends on the pooled image ordering. Generated
folds must not be paired with the released checkpoints or result JSON files.

Outputs (written to ``generated_folds/`` by default):
    fold_0_train.json  fold_0_test.json
    fold_1_train.json  fold_1_test.json
    ...
    fold_4_train.json  fold_4_test.json
    pool.json          (all 625 images, useful for sanity checks)

Run from the DUSTstreaks repository root:
    python training/prepare_kfold_splits.py

Use ``--force`` only when intentionally replacing an existing generated
output directory. The authoritative Zenodo ``annotations/kfold/`` directory
is never the default output location.

Requirements: scikit-learn (pip install scikit-learn)
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
N_FOLDS    = 5

# ── Image-sequence-ID extraction ───────────────────────────────────────────────
# Tries several common filename patterns; falls back to sequential index.
SEQUENCE_PATTERNS = [
    r"transit[_\-]?(\d+)",   # transit_042, transit042, transit-042
    r"t(\d{3,})",             # t042, T0123
    r"^(\d+)[_\-]",          # 042_frame001.png
    r"(\d+)",                 # last resort: first integer found
]

def extract_sequence_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    for pattern in SEQUENCE_PATTERNS:
        m = re.search(pattern, stem)
        if m:
            return m.group(1).lstrip("0") or "0"
    return stem  # use full stem as group key if no digit found


# ── Load & pool ────────────────────────────────────────────────────────────────
def load_coco(path: Path) -> dict:
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def pool_datasets(coco_a: dict, coco_b: dict) -> dict:
    """Merge two COCO dicts, re-assigning image/annotation IDs to avoid collisions."""
    images, annotations = [], []

    img_id_map = {}   # old_id → new_id
    ann_id = 1

    for img in coco_a["images"]:
        new_id = len(images) + 1
        img_id_map[("a", img["id"])] = new_id
        images.append({**img, "id": new_id})

    for ann in coco_a["annotations"]:
        new_img_id = img_id_map[("a", ann["image_id"])]
        annotations.append({**ann, "id": ann_id, "image_id": new_img_id})
        ann_id += 1

    for img in coco_b["images"]:
        new_id = len(images) + 1
        img_id_map[("b", img["id"])] = new_id
        images.append({**img, "id": new_id})

    for ann in coco_b["annotations"]:
        new_img_id = img_id_map[("b", ann["image_id"])]
        annotations.append({**ann, "id": ann_id, "image_id": new_img_id})
        ann_id += 1

    return {
        "info":        coco_a.get("info", {}),
        "licenses":    coco_a.get("licenses", []),
        "categories":  coco_a.get("categories", []),
        "images":      images,
        "annotations": annotations,
    }


def build_fold_json(pool: dict, image_ids: list) -> dict:
    id_set = set(image_ids)
    imgs   = [im for im in pool["images"] if im["id"] in id_set]
    anns   = [an for an in pool["annotations"] if an["image_id"] in id_set]
    return {
        "info":        pool.get("info", {}),
        "licenses":    pool.get("licenses", []),
        "categories":  pool["categories"],
        "images":      imgs,
        "annotations": anns,
    }


def write_json(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)
    n_imgs = len(obj["images"])
    n_anns = len(obj["annotations"])
    print(f"  Written: {path.name}  ({n_imgs} images, {n_anns} annotations)")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations-dir", type=Path, default=ROOT / "annotations",
        help="directory containing train.json and val.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "generated_folds",
        help="directory for newly generated folds",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="allow writing into a non-empty output directory",
    )
    args = parser.parse_args()
    annotation_dir = args.annotations_dir.resolve()
    train_json_path = annotation_dir / "train.json"
    val_json_path = annotation_dir / "val.json"
    out_dir = args.output_dir.resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        sys.exit(
            f"Refusing to write into non-empty directory: {out_dir}\n"
            "Choose a new --output-dir or pass --force intentionally."
        )

    print("Loading annotations …")
    coco_train = load_coco(train_json_path)
    coco_val   = load_coco(val_json_path)

    print(f"  train.json : {len(coco_train['images'])} images, "
          f"{len(coco_train['annotations'])} annotations")
    print(f"  val.json   : {len(coco_val['images'])} images, "
          f"{len(coco_val['annotations'])} annotations")

    print("Pooling datasets …")
    pool = pool_datasets(coco_train, coco_val)
    n_total = len(pool["images"])
    print(f"  Pool       : {n_total} images, {len(pool['annotations'])} annotations")

    # Save full pool for reference
    write_json(pool, out_dir / "pool.json")

    # ── Build image-sequence groups for GroupKFold ─────────────────────────────
    image_ids = [im["id"]           for im in pool["images"]]
    filenames = [im["file_name"]    for im in pool["images"]]
    groups    = [extract_sequence_id(fn) for fn in filenames]

    unique_sequences = set(groups)
    print(f"\nDetected {len(unique_sequences)} unique image-sequence groups.")

    # Report image-sequence group distribution.
    sequence_counts = defaultdict(int)
    for g in groups:
        sequence_counts[g] += 1
    sizes = sorted(sequence_counts.values(), reverse=True)
    print(f"  Image-sequence group sizes: min={min(sizes)}, max={max(sizes)}, "
          f"median={int(np.median(sizes))}")

    # ── GroupKFold split ────────────────────────────────────────────────────────
    gkf       = GroupKFold(n_splits=N_FOLDS)
    X_dummy   = np.zeros(n_total)            # GroupKFold only needs shape
    groups_np = np.array(groups)
    ids_np    = np.array(image_ids)

    print(f"\nCreating {N_FOLDS}-fold splits …")
    fold_summary = []
    for fold, (train_idx, test_idx) in enumerate(
            gkf.split(X_dummy, groups=groups_np)):

        train_ids = ids_np[train_idx].tolist()
        test_ids  = ids_np[test_idx].tolist()

        train_sequences = set(groups_np[train_idx])
        test_sequences  = set(groups_np[test_idx])
        assert len(train_sequences & test_sequences) == 0, \
            f"Fold {fold}: image-group overlap detected!"

        train_json = build_fold_json(pool, train_ids)
        test_json  = build_fold_json(pool, test_ids)

        write_json(train_json, out_dir / f"fold_{fold}_train.json")
        write_json(test_json,  out_dir / f"fold_{fold}_test.json")

        fold_summary.append({
            "fold":          fold,
            "train_images":  len(train_ids),
            "test_images":   len(test_ids),
            "train_sequences": len(train_sequences),
            "test_sequences":  len(test_sequences),
        })

    # ── Summary table ───────────────────────────────────────────────────────────
    print("\nFold summary")
    print("Fold  Train images  Test images  Train sequences  Test sequences")
    for s in fold_summary:
        print(f"{s['fold']:>4}  {s['train_images']:>12}  {s['test_images']:>11}  "
              f"{s['train_sequences']:>15}  {s['test_sequences']:>14}")
    print("\nDone. Generated fold JSONs written to:", out_dir)


if __name__ == "__main__":
    main()
