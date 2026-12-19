"""Compute ROI signal quality and robust cross-streak width measurements.

The width measurement uses five profiles perpendicular to each annotated
streak. Profiles span +/-60 pixels on the full image, use bilinear sampling,
and estimate the background at absolute offsets of 45 to 60 pixels. The reported
``fwhm`` is the median contiguous half-maximum width around the central peak.

The released annotation CSV supplies endpoints, sequence and transit IDs.
No precomputed measurements are needed as inputs. Signed atan2 degrees
are stored for compatibility; analyses use orientation modulo 180.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
VECTORS = ROOT / "derived" / "annotations_with_metrics.csv"
IMAGE_DIR = Path(os.environ.get("DUSTSTREAK_IMAGE_DIR", ROOT / "images"))
OUTPUT_CSV = ROOT / "reproduced_results" / "annotations_with_metrics.csv"

ROI_PAD = 5
PROFILE_HALF_WIDTH = 60
PROFILE_FRACTIONS = (0.35, 0.425, 0.50, 0.575, 0.65)


def compute_snr(crop_gray):
    """Return the manuscript's ROI mean-to-standard-deviation ratio."""
    mu = float(np.mean(crop_gray))
    sigma = float(np.std(crop_gray))
    return np.nan if sigma == 0 else mu / sigma


def bilinear_profile(image, cx, cy, px, py, half_width):
    """Sample a cross-streak profile on the full image."""
    height, width = image.shape
    offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)
    profile = np.full(offsets.shape, np.nan, dtype=np.float64)

    for index, offset in enumerate(offsets):
        x = cx + offset * px
        y = cy + offset * py
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        x1, y1 = x0 + 1, y0 + 1
        if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
            continue
        fx, fy = x - x0, y - y0
        profile[index] = (
            image[y0, x0] * (1 - fx) * (1 - fy)
            + image[y0, x1] * fx * (1 - fy)
            + image[y1, x0] * (1 - fx) * fy
            + image[y1, x1] * fx * fy
        )
    return offsets, profile


def profile_half_max_width(offsets, profile, half_width):
    """Return background-corrected FWHM for the component containing the peak."""
    valid = np.isfinite(profile)
    if valid.sum() < max(15, half_width):
        return np.nan, True, np.nan, np.nan

    outer = valid & (np.abs(offsets) >= 0.75 * half_width)
    if outer.sum() < 8:
        return np.nan, True, np.nan, np.nan
    background = float(np.median(profile[outer]))

    central = valid & (np.abs(offsets) <= 0.50 * half_width)
    if not central.any():
        return np.nan, True, background, np.nan
    central_indices = np.flatnonzero(central)
    peak_index = central_indices[np.argmax(profile[central])]
    peak = float(profile[peak_index])
    amplitude = peak - background
    if not np.isfinite(amplitude) or amplitude <= 0:
        return np.nan, True, background, peak
    half_level = background + 0.5 * amplitude

    left = peak_index
    while left > 0 and valid[left - 1] and profile[left - 1] >= half_level:
        left -= 1
    right = peak_index
    while (
        right < len(profile) - 1
        and valid[right + 1]
        and profile[right + 1] >= half_level
    ):
        right += 1

    censored = left == 0 or right == len(profile) - 1
    if left > 0 and not valid[left - 1]:
        censored = True
    if right < len(profile) - 1 and not valid[right + 1]:
        censored = True

    left_cross = float(offsets[left]) - 0.5
    if left > 0 and valid[left - 1] and profile[left] != profile[left - 1]:
        left_cross = float(offsets[left - 1]) + (
            (half_level - profile[left - 1])
            / (profile[left] - profile[left - 1])
        )

    right_cross = float(offsets[right]) + 0.5
    if (
        right < len(profile) - 1
        and valid[right + 1]
        and profile[right + 1] != profile[right]
    ):
        right_cross = float(offsets[right]) + (
            (half_level - profile[right])
            / (profile[right + 1] - profile[right])
        )

    measured_width = right_cross - left_cross
    if measured_width <= 0 or measured_width > 2 * half_width:
        return np.nan, True, background, peak
    return float(measured_width), bool(censored), background, peak


def compute_fwhm(image_gray, x1, y1, x2, y2):
    """Return median width and diagnostics from five cross-streak profiles."""
    dx, dy = x2 - x1, y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 2:
        return np.nan, True, 0, np.nan, np.nan

    px, py = -dy / length, dx / length
    widths, flags, backgrounds, peaks = [], [], [], []

    for fraction in PROFILE_FRACTIONS:
        cx, cy = x1 + fraction * dx, y1 + fraction * dy
        offsets, profile = bilinear_profile(
            image_gray, cx, cy, px, py, PROFILE_HALF_WIDTH
        )
        width, censored, background, peak = profile_half_max_width(
            offsets, profile, PROFILE_HALF_WIDTH
        )
        if np.isfinite(width):
            widths.append(width)
            flags.append(censored)
            backgrounds.append(background)
            peaks.append(peak)

    if not widths:
        return np.nan, True, 0, np.nan, np.nan

    majority_censored = sum(flags) >= int(np.ceil(len(flags) / 2))
    median_width = float(np.median(widths))
    if majority_censored:
        median_width = np.nan
    return (
        median_width,
        bool(majority_censored),
        len(widths),
        float(np.median(backgrounds)),
        float(np.median(peaks)),
    )


def process_row(row, image):
    x1, y1 = float(row["X1(IJ)"]), float(row["Y1(IJ)"])
    x2, y2 = float(row["X2(IJ)"]), float(row["Y2(IJ)"])

    height, width = image.shape
    # Preserve the original manuscript ROI definition for image-based SNR.
    xmin = max(0, int(min(x1, x2)) - ROI_PAD)
    ymin = max(0, int(min(y1, y2)) - ROI_PAD)
    xmax = min(width, int(max(x1, x2)) + ROI_PAD)
    ymax = min(height, int(max(y1, y2)) + ROI_PAD)
    crop = image[ymin:ymax, xmin:xmax]
    if crop.size == 0:
        return np.nan, np.nan, True, 0, np.nan, np.nan

    snr = compute_snr(crop)
    fwhm, censored, profiles_used, background, peak = compute_fwhm(
        image, x1, y1, x2, y2
    )
    return snr, fwhm, censored, profiles_used, background, peak


def load_annotations(path):
    columns = [
        "Label", "seq_id", "transit_id", "source",
        "X1(IJ)", "Y1(IJ)", "X2(IJ)", "Y2(IJ)",
    ]
    rows = pd.read_csv(path, usecols=columns)
    dx = rows["X2(IJ)"] - rows["X1(IJ)"]
    dy = rows["Y2(IJ)"] - rows["Y1(IJ)"]
    rows.insert(4, "length", np.hypot(dx, dy))
    rows.insert(5, "orientation", np.degrees(np.arctan2(dy, dx)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=IMAGE_DIR)
    parser.add_argument("--vectors", "--base-annotations", type=Path, default=VECTORS)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    args = parser.parse_args()
    if args.output.resolve() == args.vectors.resolve():
        parser.error("Choose an output file different from the input CSV")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    combined = load_annotations(args.vectors)
    measurements = [None] * len(combined)
    for seq, group in combined.groupby("seq_id"):
        with Image.open(args.images / f"Image_Sequence_{seq}.png") as loaded:
            image = np.asarray(loaded.convert("L"), dtype=np.float32)
        for index, row in group.iterrows():
            measurements[index] = process_row(row, image)

    columns = [
        "snr", "fwhm", "fwhm_censored", "fwhm_profiles_used",
        "profile_background", "profile_peak",
    ]
    for column_index, column in enumerate(columns):
        combined[column] = [value[column_index] for value in measurements]

    combined.to_csv(args.output, index=False)
    valid = combined["fwhm"].notna()
    censored = combined["fwhm_censored"].astype(bool)
    print("\n" + "=" * 60)
    print(f"Valid SNR:   {combined['snr'].notna().sum()}/{len(combined)}")
    print(f"Valid width: {valid.sum()}/{len(combined)}")
    print(
        "Width: "
        f"mean={combined['fwhm'].mean():.3f}, "
        f"std={combined['fwhm'].std():.3f}, "
        f"min={combined['fwhm'].min():.3f}, "
        f"max={combined['fwhm'].max():.3f}"
    )
    print(
        f"Censored or unavailable: {int(censored.sum())}/{len(combined)} "
        f"({100 * censored.mean():.2f}%)"
    )
    print(f"Saved: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
