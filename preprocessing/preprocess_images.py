"""
Full Calibration + Preprocessing Pipeline for CenterNet Streak Detection
-------------------------------------------------------------------------
Step 1: Build master bias from bias frames
Step 2: Build master flat from flat frames (bias-corrected)
Step 3: Apply calibration to each science image
Step 4: Stretch → Denoise → 3-channel → Save PNG

Fill in the paths in the CONFIG section below.
"""

import argparse
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


# ─────────────────────────────────────────────
# CONFIG — Fill in your paths here
# ─────────────────────────────────────────────
ROOT = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
BIAS_DIR = ROOT / "Bias"
FLAT_DIR = ROOT / "Flats"
SCIENCE_DIR = ROOT / "Total_images"
OUTPUT_DIR = ROOT / "images"
MASTER_DIR = ROOT / "master_frames"
ANNOT_CSV = ROOT / "combined_annotations_V10.csv"

"""
Full Calibration + Preprocessing Pipeline for CenterNet Streak Detection
-------------------------------------------------------------------------
Step 1: Build master bias from bias frames
Step 2: Build master flat from flat frames (bias-corrected)
Step 3: Apply calibration to each science image
Step 4: Stretch → Denoise → 3-channel → Save PNG

Fill in the paths in the CONFIG section below.
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm




# Preprocessing settings
LOW_PERCENTILE  = 1.0    # percentile stretch lower bound
HIGH_PERCENTILE = 99.5   # percentile stretch upper bound
MEDIAN_KSIZE    = 3      # median filter kernel size
# ─────────────────────────────────────────────


SUPPORTED_EXT = {".tif", ".tiff", ".fits", ".fit", ".png"}


# ─────────────────────────────────────────────
# IMAGE I/O
# ─────────────────────────────────────────────

def load_tiff(path: str) -> np.ndarray:
    """Load a 16-bit TIFF as float32."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read: {path}")
    # If loaded as 3-channel (some TIFFs), convert to grayscale
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def get_files(folder: str) -> list:
    """Get all supported image files from a folder."""
    return sorted([
        f for f in Path(folder).iterdir()
        if f.suffix.lower() in SUPPORTED_EXT
    ])


# ─────────────────────────────────────────────
# MASTER CALIBRATION FRAME BUILDERS
# ─────────────────────────────────────────────

def build_master_bias(bias_dir: str, save_dir: str) -> np.ndarray:
    """
    Median-combine all bias frames into a master bias.
    Median is used instead of mean to reject cosmic rays / outlier pixels.
    """
    save_path = os.path.join(save_dir, "master_bias.npy")

    # Load from cache if already computed
    if os.path.exists(save_path):
        print(f"  Loading cached master bias from {save_path}")
        return np.load(save_path)

    files = get_files(bias_dir)
    if not files:
        raise FileNotFoundError(f"No images found in bias directory: {bias_dir}")

    print(f"  Building master bias from {len(files)} frames...")
    stack = np.stack([load_tiff(str(f)) for f in tqdm(files, unit="frame")], axis=0)

    # Median combine — rejects hot pixels and cosmic rays
    master_bias = np.median(stack, axis=0).astype(np.float32)

    os.makedirs(save_dir, exist_ok=True)
    np.save(save_path, master_bias)
    print(f"  Master bias saved -> {save_path}")
    print(f"  Bias stats — min: {master_bias.min():.1f}, "
          f"max: {master_bias.max():.1f}, "
          f"mean: {master_bias.mean():.1f}")
    return master_bias


def build_master_flat(flat_dir: str, master_bias: np.ndarray, save_dir: str) -> np.ndarray:
    """
    Median-combine all flat frames into a master flat.
    Each flat is bias-corrected before stacking.
    The master flat is normalized so dividing by it preserves brightness.
    """
    save_path = os.path.join(save_dir, "master_flat.npy")

    # Load from cache if already computed
    if os.path.exists(save_path):
        print(f"  Loading cached master flat from {save_path}")
        return np.load(save_path)

    files = get_files(flat_dir)
    if not files:
        raise FileNotFoundError(f"No images found in flat directory: {flat_dir}")

    print(f"  Building master flat from {len(files)} frames...")

    # Load one flat to check its shape
    sample_flat  = load_tiff(str(files[0]))
    flat_shape   = sample_flat.shape        # e.g. (1024, 1024)
    bias_shape   = master_bias.shape        # e.g. (2048, 2048)

    # If bias and flat are different sizes, resize bias to match flats
    # This happens when bias and flat frames were taken at different binning/resolution
    if flat_shape != bias_shape:
        print(f"  ⚠️  Shape mismatch — bias: {bias_shape}, flats: {flat_shape}")
        print(f"  Resizing master bias to match flat dimensions {flat_shape}...")
        master_bias = cv2.resize(
            master_bias,
            (flat_shape[1], flat_shape[0]),   # cv2 uses (width, height)
            interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
        print(f"  Master bias resized to {master_bias.shape}")

    bias_corrected_flats = []
    for f in tqdm(files, unit="frame"):
        flat = load_tiff(str(f))
        # Bias-correct each flat before stacking
        flat_corrected = flat - master_bias
        # Clip negatives that can appear from noise
        flat_corrected = np.clip(flat_corrected, 1e-6, None)
        bias_corrected_flats.append(flat_corrected)

    stack = np.stack(bias_corrected_flats, axis=0)
    master_flat = np.median(stack, axis=0).astype(np.float32)

    # Normalize — divide by median so flat values are around 1.0
    # This means dividing science images by the flat won't change overall brightness
    flat_median = np.median(master_flat)
    master_flat /= flat_median

    # Safety — prevent division by zero or near-zero values
    master_flat = np.clip(master_flat, 0.1, None)

    os.makedirs(save_dir, exist_ok=True)
    np.save(save_path, master_flat)
    print(f"  Master flat saved -> {save_path}")
    print(f"  Flat stats — min: {master_flat.min():.4f}, "
          f"max: {master_flat.max():.4f}, "
          f"mean: {master_flat.mean():.4f}")
    return master_flat


# ─────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────

def calibrate(science_img: np.ndarray,
              master_bias: np.ndarray,
              master_flat: np.ndarray) -> np.ndarray:
    """
    Apply bias subtraction and flat-field correction.

    Formula: calibrated = (science - master_bias) / master_flat

    - Bias subtraction removes the electronic offset on every pixel
    - Flat division corrects for:
        * Vignetting (edges appear darker than center)
        * Per-pixel sensitivity variation across the sensor
    """
    sci_shape = science_img.shape

    # Resize bias to match science image if needed
    bias = master_bias
    if bias.shape != sci_shape:
        bias = cv2.resize(bias, (sci_shape[1], sci_shape[0]),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Resize flat to match science image if needed
    flat = master_flat
    if flat.shape != sci_shape:
        flat = cv2.resize(flat, (sci_shape[1], sci_shape[0]),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32)

    calibrated = (science_img - bias) / flat
    # Clip negatives — can occur in very dark regions after bias subtraction
    calibrated = np.clip(calibrated, 0, None)
    return calibrated.astype(np.float32)


# ─────────────────────────────────────────────
# PREPROCESSING (stretch + denoise + 3ch)
# ─────────────────────────────────────────────

def percentile_stretch(img: np.ndarray,
                       low_pct: float = 1.0,
                       high_pct: float = 99.5) -> np.ndarray:
    """Stretch image intensities to 0–255 uint8."""
    low  = np.percentile(img, low_pct)
    high = np.percentile(img, high_pct)

    if high == low:
        return np.zeros_like(img, dtype=np.uint8)

    img_clipped = np.clip(img, low, high)
    img_8bit    = ((img_clipped - low) / (high - low) * 255).astype(np.uint8)
    return img_8bit


def denoise(img_8bit: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter — preserves streak edges better than Gaussian blur."""
    return cv2.medianBlur(img_8bit, ksize)


def to_3channel(img_8bit: np.ndarray) -> np.ndarray:
    """Stack grayscale to 3-channel BGR for ResNet backbone."""
    return np.stack([img_8bit, img_8bit, img_8bit], axis=-1)


def full_pipeline(science_img: np.ndarray,
                  master_bias: np.ndarray,
                  master_flat: np.ndarray) -> np.ndarray:
    """
    Complete pipeline for one image:
    calibrate → stretch → denoise → 3-channel
    """
    calibrated   = calibrate(science_img, master_bias, master_flat)
    img_8bit     = percentile_stretch(calibrated, LOW_PERCENTILE, HIGH_PERCENTILE)
    img_denoised = denoise(img_8bit, MEDIAN_KSIZE)
    img_3ch      = to_3channel(img_denoised)
    return img_3ch


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    global BIAS_DIR, FLAT_DIR, SCIENCE_DIR, OUTPUT_DIR, MASTER_DIR, ANNOT_CSV

    parser = argparse.ArgumentParser(
        description="Calibrate and preprocess DUSTstreaks science images."
    )
    parser.add_argument("--bias-dir", type=Path, default=BIAS_DIR)
    parser.add_argument("--flat-dir", type=Path, default=FLAT_DIR)
    parser.add_argument("--science-dir", type=Path, default=SCIENCE_DIR)
    parser.add_argument("--annotations", type=Path, default=ANNOT_CSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--master-dir", type=Path, default=MASTER_DIR)
    args = parser.parse_args()

    BIAS_DIR = args.bias_dir.resolve()
    FLAT_DIR = args.flat_dir.resolve()
    SCIENCE_DIR = args.science_dir.resolve()
    ANNOT_CSV = args.annotations.resolve()
    OUTPUT_DIR = args.output_dir.resolve()
    MASTER_DIR = args.master_dir.resolve()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MASTER_DIR, exist_ok=True)

    # ── Step 1: Build master calibration frames ──
    print("\n[1/3] Building master calibration frames...")
    master_bias = build_master_bias(BIAS_DIR, MASTER_DIR)
    master_flat = build_master_flat(FLAT_DIR, master_bias, MASTER_DIR)

    # ── Step 2: Load annotations ──
    print(f"\n[2/3] Loading annotations from:\n  {ANNOT_CSV}")
    df = pd.read_csv(ANNOT_CSV)
    annotated_stems = set(Path(lbl).stem for lbl in df["Label"].astype(str))
    print(f"  Annotated images: {len(annotated_stems)}")

    # ── Step 3: Process science images ──
    science_files = get_files(SCIENCE_DIR)
    print(f"\n[3/3] Processing {len(science_files)} science images...\n")

    results = []
    skipped = []

    for img_path in tqdm(science_files, unit="img"):
        stem = img_path.stem

        if stem not in annotated_stems:
            skipped.append(img_path.name)
            continue

        try:
            raw     = load_tiff(str(img_path))
            out_img = full_pipeline(raw, master_bias, master_flat)

            out_name = stem + ".png"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            cv2.imwrite(out_path, out_img)

            h, w = out_img.shape[:2]
            results.append({
                "original_file": img_path.name,
                "saved_as":      out_name,
                "height":        h,
                "width":         w,
                "status":        "ok"
            })

        except Exception as e:
            results.append({
                "original_file": img_path.name,
                "saved_as":      "",
                "height":        0,
                "width":         0,
                "status":        f"ERROR: {e}"
            })

    # ── Summary ──
    df_out = pd.DataFrame(results)
    summary_path = os.path.join(OUTPUT_DIR, "calibration_summary.csv")
    df_out.to_csv(summary_path, index=False)

    ok_count  = (df_out["status"] == "ok").sum()
    err_count = (df_out["status"] != "ok").sum()

    print(f"\n{'-'*50}")
    print(f"  Processed successfully  : {ok_count}")
    print(f"  Errors                  : {err_count}")
    print(f"  Skipped (no annotation) : {len(skipped)}")
    print(f"  Output directory        : {OUTPUT_DIR}")
    print(f"  Master frames saved to  : {MASTER_DIR}")
    print(f"  Summary CSV             : {summary_path}")
    print(f"{'-'*50}\n")

    if err_count > 0:
        print("Images with errors:")
        for _, row in df_out[df_out["status"] != "ok"].iterrows():
            print(f"  {row['original_file']} -> {row['status']}")


# ─────────────────────────────────────────────
# VISUALIZE — Run this on a single image first
# to verify calibration looks correct before
# batch processing everything
# ─────────────────────────────────────────────

def visualize_sample(science_path: str):
    """
    Shows a 4-panel comparison for one image:
    Raw → Calibrated → Stretched → Final (denoised)
    
    Usage:
        visualize_sample("path/to/your/image.tif")
    """
    import matplotlib.pyplot as plt

    print("Building master frames for preview...")
    master_bias = build_master_bias(BIAS_DIR, MASTER_DIR)
    master_flat = build_master_flat(FLAT_DIR, master_bias, MASTER_DIR)

    raw        = load_tiff(science_path)
    calibrated = calibrate(raw, master_bias, master_flat)
    stretched  = percentile_stretch(calibrated, LOW_PERCENTILE, HIGH_PERCENTILE)
    denoised   = denoise(stretched, MEDIAN_KSIZE)

    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    titles = [
        "1. Raw 16-bit",
        "2. After Bias + Flat Calibration",
        "3. After Percentile Stretch → 8-bit",
        "4. After Median Denoise (final)"
    ]
    imgs = [
        np.clip(raw, *np.percentile(raw, [1, 99.5])),
        np.clip(calibrated, *np.percentile(calibrated, [1, 99.5])),
        stretched,
        denoised
    ]

    for ax, title, img in zip(axes, titles, imgs):
        ax.imshow(img, cmap="gray", origin="upper")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.suptitle(f"Calibration Preview: {Path(science_path).name}", fontsize=12)
    plt.tight_layout()
    preview_path = os.path.join(MASTER_DIR, "calibration_preview.png")
    plt.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Preview saved -> {preview_path}")


if __name__ == "__main__":
    # ── Sanity check one image first (recommended) ──
    # Uncomment the line below, set a path, and run to see the 4-panel preview
    # visualize_sample("path/to/one/science_image.tif")

    main()
