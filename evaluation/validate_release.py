"""Verify the three DUSTstreaks archives in place or after extraction.

    python evaluation/validate_release.py --data-root <extracted-root> --verify-hashes
    python evaluation/validate_release.py --zip-dir <archive-dir> --verify-hashes

Uses Python and NumPy. No checkpoint deserialization or model inference.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

from evaluate_checkpoint import ground_truth, score_records
from summarize_fixed_best_ap50 import MODEL_ORDER, aggregate


def check(ok, message):
    if not ok:
        raise ValueError(message)


class Files:
    """Read only known relative release paths; never extract archive members."""
    def __init__(self, args, stack):
        self.root = args.data_root
        self.members = {}
        if args.zip_dir is not None:
            self.root = None
            for part in ("dataset", "weights", "mean_FITS"):
                z = stack.enter_context(ZipFile(args.zip_dir / f"DUSTstreaks_{part}.zip"))
                for item in z.infolist():
                    if item.is_dir():
                        continue
                    check(item.filename not in self.members, f"Duplicate entry: {item.filename}")
                    self.members[item.filename] = z

    def names(self, folder, pattern):
        if self.root is not None:
            return {p.name for p in (self.root / folder).glob(pattern) if p.is_file()}
        return {Path(p).name for p in self.members if Path(p).parent.as_posix() == folder
                and Path(p).match(pattern)}

    def open(self, name):
        if self.root is not None:
            return (self.root / name).open("rb")
        return self.members[name].open(name)

    def text(self, name):
        with self.open(name) as stream:
            return stream.read().decode("utf-8-sig")

    def json(self, name):
        return json.loads(self.text(name))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.text(name))))

    def verify(self, name, digest):
        h = hashlib.sha256()
        with self.open(name) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        check(h.hexdigest() == digest, f"SHA256 mismatch: {name}")


def validate(files, hashes):
    pool = ground_truth(files.json("annotations/kfold/pool.json"))
    names = set(pool)
    check(len(pool) == 625 and all(pool.values()), "Expected 625 annotated images")
    check(sum(map(len, pool.values())) == 1574, "Expected 1,574 boxes")
    check(files.names("images", "*.png") == names, "PNG names do not match the pool")
    sums = [s.split(maxsplit=1) for s in files.text("checksums.txt").splitlines() if s.strip()]
    check(len(sums) == 625 and {n for _, n in sums} == names, "Image checksum index mismatch")
    if hashes:
        for digest, name in sums:
            files.verify(f"images/{name}", digest)

    train = ground_truth(files.json("annotations/train.json"))
    val = ground_truth(files.json("annotations/val.json"))
    check(not train.keys() & val.keys() and {**train, **val} == pool, "Base split mismatch")
    check(sum(map(len, train.values())) == 1271, "Base train count mismatch")
    seen = set()
    rows = []
    for fold in range(5):
        train = ground_truth(files.json(f"annotations/kfold/fold_{fold}_train.json"))
        test = ground_truth(files.json(f"annotations/kfold/fold_{fold}_test.json"))
        check(len(train) == 500 and len(test) == 125 and {**train, **test} == pool,
              f"Fold {fold} does not partition the pool and its boxes")
        check(not seen.intersection(test), f"Repeated test images in fold {fold}")
        seen.update(test)
        for model in MODEL_ORDER:
            name = f"results/results_final_epoch/{model}_fold_{fold}.json"
            result = files.json(name)
            check((result["model"], result["fold"], result["epoch"]) == (model, fold, 50),
                  f"Wrong checkpoint metadata: {name}")
            records = result["records"]
            check(len(records) == 125 and {r[0]: r[1] for r in records} == test,
                  f"Wrong held-out examples or ground truth: {name}")
            for key, value in score_records(records).items():
                check(result[key] == value, f"{key} disagrees with cached predictions: {name}")
            rows.append(dict(model_key=model, fold=fold, ap50=result["ap50"],
                             best_f1=result["best_f1"]["f1"],
                             **{"fixed_" + key: result["fixed_thr"][key]
                                for key in ("precision", "recall", "f1", "mean_iou")}))
    check(seen == names, "Incomplete test image coverage")
    summary = files.json("derived/fixed_best_ap50_summary.json")
    check(summary["fixed_confidence_threshold"] == summary["matching_iou_threshold"] == 0.5,
          "Unexpected operating point in detection summary")
    expected_summary = aggregate(rows)
    check(len(summary["summary"]) == len(expected_summary), "Incomplete detection summary")
    for computed, recorded in zip(expected_summary, summary["summary"]):
        for key, value in computed.items():
            same = (math.isclose(value, recorded[key], rel_tol=1e-12, abs_tol=1e-14)
                    if isinstance(value, float) else value == recorded[key])
            check(same, f"Summary mismatch: {computed['model']} {key}")

    weights = files.csv("weights/manifest.csv")
    expected = {(m, f) for m in MODEL_ORDER for f in range(5)}
    check(len(weights) == 20 and {(r["model"], int(r["fold"])) for r in weights} == expected,
          "Invalid model/fold manifest")
    for model in MODEL_ORDER:
        group = [r for r in weights if r["model"] == model]
        folder = f"weights/{model}"
        check(files.names(folder, "*.pth") == {Path(r["out_file"]).name for r in group},
              f"Checkpoint files do not match manifest: {model}")
        for row in group:
            path = f"{folder}/fold_{row['fold']}-{row['out_sha256'][:8]}.pth"
            check(row["out_file"] == path, f"Wrong checkpoint filename: {path}")
            if hashes:
                files.verify(path, row["out_sha256"])

    stacks = files.csv("mean_fits_manifest.csv")
    expected = {Path(n).stem + ".fits" for n in names}
    check(len(stacks) == 625 and files.names("mean_fits", "*.fits") == expected,
          "Mean FITS coverage mismatch")
    check(Counter(int(r["frames"]) for r in stacks) == {27: 621, 3: 1, 5: 1, 21: 1, 23: 1},
          "Unexpected stack sizes")
    check({r["file"] for r in stacks} == {"mean_fits/" + n for n in expected},
          "FITS manifest mismatch")
    wcs = files.names("WCS", "*.fits")
    check(expected - wcs == {f"Image_Sequence_{i}.fits" for i in (48697, 48724, 48859)}
          and len(wcs) == 622, "WCS coverage mismatch")
    for row in stacks:
        n = int(row["frames"])
        filename = f"Image_Sequence_{int(row['seq_id'])}.fits"
        check(row["file"] == "mean_fits/" + filename and
              int(row["last_id"]) == int(row["seq_id"]) + n - 1 and
              float(row["integration_s"]) == n / 10 and row["wcs"] == str(filename in wcs),
              f"FITS metadata mismatch: {filename}")
        if hashes:
            files.verify(row["file"], row["sha256"])

    print("[PASS] 625 PNGs, 625 FITS stacks, 622 WCS files, 1,574 boxes, "
          "five image-level folds, 20 checkpoints and 20 re-scored prediction sets")
    if hashes:
        print("[PASS] SHA256 verified for all PNGs, FITS stacks and checkpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--data-root", type=Path, default=Path(os.environ.get("DUSTSTREAK_ROOT", ".")))
    paths.add_argument("--zip-dir", type=Path, help="Directory containing the three Zenodo ZIPs")
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        validate(Files(args, stack), args.verify_hashes)


if __name__ == "__main__":
    main()
