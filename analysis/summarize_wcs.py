"""Compute WCS field centres and nominal linear plate scales from mean stacks.

CRVAL is the world coordinate at CRPIX, which varies between solutions.
Evaluate each full WCS, including SIP distortion, at the geometric centre
instead. The ranges describe centres, not the extent of sky coverage.
"""

import argparse
import os
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pandas as pd


def field_centre(header):
    wcs = WCS(header)
    if not wcs.has_celestial:
        raise ValueError(f"Invalid celestial WCS in sequence {header['SEQID']}")
    # FITS pixel centres are one-based. The centre is between the four middle pixels.
    x = (header["NAXIS1"] + 1) / 2
    y = (header["NAXIS2"] + 1) / 2
    ra, dec = wcs.all_pix2world([[x, y]], 1, ra_dec_order=True)[0]
    # Area-equivalent linear scale from the CD matrix. This is not a
    # distortion-corrected local plate scale at every detector position.
    scale = 3600 * np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))
    if not np.isfinite([ra, dec, scale]).all():
        raise ValueError(f"Non-finite coordinates or plate scale: {header['SEQID']}")
    return dict(seq_id=header["SEQID"], ra_deg=ra, dec_deg=dec, arcsec_per_pixel=scale)


def main():
    root = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", type=Path, default=root / "mean_fits")
    parser.add_argument("--output", type=Path, default=root / "reproduced_results/field_centres.csv")
    args = parser.parse_args()
    rows = []
    stacks = sorted(args.fits_dir.glob("Image_Sequence_*.fits"))
    for path in stacks:
        header = fits.getheader(path)
        if header["WCSAVAIL"]:
            rows.append(field_centre(header))
    if not rows:
        parser.error(f"No stacks with WCS found in {args.fits_dir}")
    centres = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    centres.to_csv(args.output, index=False)
    print(f"Plate-solved stacks: {len(rows)}/{len(stacks)}")
    print(centres.drop(columns="seq_id").agg(["min", "median", "max"]).round(6))


if __name__ == "__main__":
    main()
