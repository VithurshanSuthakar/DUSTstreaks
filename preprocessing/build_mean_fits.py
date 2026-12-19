"""Reconstruct the uncalibrated stacks from original TIFF bursts (not released).

This documents the upstream procedure. Public users should start at the
released mean_fits/ directory and run preprocess_images.py instead.

The original archive contains Image_Sequence_<first>/<frame>_*.tif files.
Only sequences named in annotations/kfold/pool.json are processed. FITS WCS
headers, when available, are copied from WCS/ on the same native pixel grid.
"""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from astropy.io import fits


def mean_stack(source, members, first):
    ids = sorted(int(Path(m.filename).stem.split("_")[0]) for m in members)
    if not ids or ids != list(range(first, first + len(ids))):
        raise ValueError(f"Missing or nonconsecutive exposures for {first}")
    total = np.zeros((1024, 1024), dtype=np.float64)
    for member in members:
        raw = np.frombuffer(source.read(member), np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != total.shape or image.dtype != np.uint16:
            raise ValueError(f"Expected a 16-bit monochrome exposure: {member.filename}")
        total += image
    # A 16-bit accumulator would overflow. Four bursts have fewer than 27 frames.
    return (total / len(members)).astype(np.float32)


def stack_header(wcs_path, first, n):
    header = fits.Header()
    present = wcs_path.is_file()
    if present:
        orig = fits.Header.fromstring(wcs_path.read_bytes())
        if (orig["IMAGEW"], orig["IMAGEH"]) != (1024, 1024):
            raise ValueError(f"Incompatible WCS dimensions: {wcs_path}")
        for card in orig.cards:
            if card.keyword not in ("", "SIMPLE", "BITPIX", "NAXIS", "DATE", "DATE-OBS",
                                    "HISTORY", "COMMENT", "CHECKSUM", "DATASUM"):
                header.append(card)
    header["SEQID"] = first
    header["LASTID"] = first + n - 1
    header["NCOMBINE"] = n
    header["STACKMOD"] = "MEAN"
    header["BUNIT"] = "adu"
    header["EXPTIME"] = (0.1, "Nominal exposure per raw frame [s]")
    header["TEXPTIME"] = (n / 10, "Nominal summed integration [s]")
    header["WCSAVAIL"] = present
    header.add_history("Native-grid arithmetic mean of raw TIFFs; float64 sum, float32 output.")
    header.add_history("No bias, flat, registration, intensity stretch or filtering applied.")
    header.add_history("Acquisition UTC not independently verified; omitted.")
    if present:
        header.add_history("WCS copied from released solution on same grid; not refitted.")
    return header


def main():
    root = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-zip", required=True, type=Path)
    parser.add_argument("--pool", type=Path, default=root / "annotations/kfold/pool.json")
    parser.add_argument("--wcs-dir", type=Path, default=root / "WCS")
    parser.add_argument("--output-dir", type=Path, default=root / "reproduced_results/mean_fits")
    args = parser.parse_args()
    if not args.wcs_dir.is_dir():
        parser.error("Provide the directory containing the released astrometric solutions.")
    pool = json.loads(args.pool.read_text(encoding="utf-8-sig"))
    groups = {Path(im["file_name"]).stem: [] for im in pool["images"]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.raw_zip) as source:
        for member in source.infolist():
            stem = member.filename.split("/")[0]
            if stem in groups and member.filename.lower().endswith((".tif", ".tiff")):
                groups[stem].append(member)
        for stem, members in sorted(groups.items()):
            first = int(stem.split("_")[-1])
            image = mean_stack(source, members, first)
            name = stem + ".fits"
            header = stack_header(args.wcs_dir / name, first, len(members))
            fits.PrimaryHDU(image, header=header).writeto(args.output_dir / name)
    print(f"Rebuilt {len(groups)} stacks in {args.output_dir}")


if __name__ == "__main__":
    main()
