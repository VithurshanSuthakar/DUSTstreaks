"""Render benchmark PNGs from uncalibrated native-grid mean FITS stacks.

The release supplies floating-point means, not the individual TIFFs. Use
build_mean_fits.py only if the original flight sequences are available.
This pipeline does not apply bias subtraction or flat-field correction.
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


def percentile_stretch(img, low_pct=1.0, high_pct=99.5):
    """Clip each stack independently and truncate scaled levels to uint8."""
    # Keep interpolated bounds and range subtraction at the same precision
    # as the stack. NumPy versions differ in percentile scalar promotion.
    low, high = np.percentile(img, [low_pct, high_pct]).astype(np.float32)
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("Invalid intensity range in mean stack")
    clipped = np.clip(img, low, high)
    return ((clipped - low) / (high - low) * 255).astype(np.uint8)


def denoise(img_8bit, ksize=3):
    return cv2.medianBlur(img_8bit, ksize)


def to_3channel(img_8bit):
    return np.stack([img_8bit] * 3, axis=-1)


def render_stack(path):
    """Return the three identical benchmark channels, without spatial resizing."""
    data = fits.getdata(path, ext=0)
    if data.shape != (1024, 1024) or data.dtype.kind != 'f' or data.itemsize != 4:
        raise ValueError(f"Expected a 1024 x 1024 float32 FITS image: {path}")
    # FITS data are big-endian. Use native float32 as in the experiment.
    return to_3channel(denoise(percentile_stretch(data.astype(np.float32))))


def main():
    root = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", type=Path, default=root / "mean_fits")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output-dir", type=Path, default=root / "reproduced_results/images")
    dest.add_argument("--verify-against", type=Path, metavar="PNG_DIR",
                      help="Compare every pixel and check image coverage without writing PNGs.")
    args = parser.parse_args()
    stacks = sorted(args.fits_dir.glob("Image_Sequence_*.fits"))
    if not stacks:
        parser.error(f"No stacks found in {args.fits_dir}")
    if args.verify_against:
        images = {p.stem for p in args.verify_against.glob("Image_Sequence_*.png")}
        if images != {p.stem for p in stacks}:
            raise ValueError("FITS and PNG sequence sets differ")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for path in stacks:
        image = render_stack(path)
        name = path.with_suffix(".png").name
        if args.verify_against:
            reference = cv2.imread(str(args.verify_against / name), cv2.IMREAD_UNCHANGED)
            if reference is None or reference.dtype != image.dtype or not np.array_equal(image, reference):
                raise ValueError(f"Pixel mismatch: {name}")
        else:
            ok = cv2.imwrite(str(args.output_dir / name), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError(f"Could not write {name}")
    action = "Verified pixel-for-pixel" if args.verify_against else "Rendered"
    print(f"{action}: {len(stacks)} PNG images")


if __name__ == "__main__":
    main()
