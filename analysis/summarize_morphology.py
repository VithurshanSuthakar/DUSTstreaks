"""Reproduce Table 3, axial orientation summaries and within-transit variability."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(df):
    # Exclude invalid widths only from statistics involving width.
    df = df.assign(aspect_ratio=df.length / df.fwhm.replace(0, np.nan))
    cols = ["length", "fwhm", "aspect_ratio", "snr"]
    metrics = df[cols]
    table = metrics.describe()
    table.loc["IQR"] = table.loc["75%"] - table.loc["25%"]
    table.loc["skewness"] = metrics.skew()

    by_frame = df.groupby(["transit_id", "seq_id"])[cols].mean()
    by_transit = by_frame.groupby(level="transit_id")
    # Sample SD is undefined with just one valid frame; pandas excludes
    # those NaNs from each column's median and count independently.
    cv = by_transit.std(ddof=1) / by_transit.mean()
    print(f"Multiple boxes per transit-frame: {df.groupby(['transit_id', 'seq_id']).size().gt(1).mean():.1%}")
    print("Within-transit CV:")
    print(cv.agg(["count", "median"]).round(3))
    means = df.groupby("transit_id")[cols].mean()
    print(f"Skewness of transit-mean aspect ratio: {means.aspect_ratio.skew():.2f}")

    # Mean direction and circular standard deviation on the doubled angle.
    resultant = np.exp(2j * np.deg2rad(df.orientation.dropna() % 180)).mean()
    angle = np.angle(resultant, deg=True) / 2 % 180
    sd = np.rad2deg(np.sqrt(-2 * np.log(abs(resultant)))) / 2
    print(f"Axial mean: {angle:.1f} deg; circular SD: {sd:.1f} deg")
    return table, cv


def main():
    root = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=root / "derived/annotations_with_metrics.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "reproduced_results")
    args = parser.parse_args()
    table, cv = summarize(pd.read_csv(args.csv))
    print(table.round(2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "descriptive_statistics.csv")
    cv.to_csv(args.output_dir / "within_transit_cv.csv")


if __name__ == "__main__":
    main()
