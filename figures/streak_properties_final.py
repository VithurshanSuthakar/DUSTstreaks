"""Regenerate Figure 3 from corrected annotation measurements."""
import argparse
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import gaussian_kde

root = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd()))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--csv", type=Path,
                    default=root / "derived" / "annotations_with_metrics.csv")
parser.add_argument("--output-dir", type=Path, default=root / "generated_figures")
args = parser.parse_args()
out = args.output_dir
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(args.csv)
ar = (df.length / df.fwhm).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
q1, med, q3, limit = np.percentile(ar, [25, 50, 75, 95])
angles = df.orientation.dropna().to_numpy() % 180
counts, edges = np.histogram(angles, bins=24, range=(0, 180))
i = counts.argmax()
frames = df.groupby("transit_id").seq_id.nunique()
print(f"Aspect ratio: n={len(ar)}, median={med:.3f}, IQR={q3-q1:.3f}, "
      f"P95={limit:.3f} ({sum(ar > limit)} above)")
print(f"Orientation: n={counts.sum()}, modal bin [{edges[i]}, {edges[i+1]}) "
      f"contains {counts[i]} annotations")
print(f"Transit duration: n={len(frames)}, median={frames.median():g} frames")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#838996", "axes.linewidth": .65,
                     "axes.labelcolor": "black", "text.color": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
fig = plt.figure(figsize=(180/25.4, 76/25.4))
blue, green, red = "#4941BC", "#127754", "#BE5037"
a = fig.add_axes([.089, .182, .243, .565])
b = fig.add_axes([.393, .211, .225, .510], projection="polar")
c = fig.add_axes([.742, .182, .246, .565])
for ax in (a, c):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE3EB", linewidth=.55)
for x, tag, title, n in [
        (.010, "a", "Aspect ratio", len(ar)),
        (.363, "b", "Orientation", len(angles)),
        (.672, "c", "Transit duration", len(frames))]:
    fig.text(x, .935, tag, weight="bold", size=11)
    heading = fig.text(x+.027, .935, title, weight="bold", size=9)
    fig.canvas.draw()
    end = heading.get_window_extent().transformed(fig.transFigure.inverted()).x1
    fig.text(end+.009, .935, f"(n = {n:,})", size=7.5)

x = np.linspace(0, limit, 500)
# Fit the full sample; restrict only the display to the 95th percentile.
density = gaussian_kde(ar, bw_method="scott")(x)
a.axvspan(q1, q3, color=blue, alpha=.16, lw=0, label=f"IQR = {q3-q1:.2f}")
a.plot(x, density, color=blue, lw=1.55)
a.axvline(med, ls="--", color="#243056", lw=1.2, label=f"Median = {med:.2f}")
a.set(xlim=(0, limit), ylim=(0, .085), xticks=[0, 5, 10, 15, 20],
      ylabel="Density", xlabel="Length / FWHM")
legend = dict(frameon=False, fontsize=7.5, handlelength=1.15, handletextpad=.4,
              loc="center", bbox_transform=fig.transFigure, columnspacing=1)
a.legend(ncol=2, bbox_to_anchor=(.18, .852), **legend)

b.set_theta_zero_location("E")
b.set_theta_direction(-1)
b.set_thetagrids([0, 90, 180, 270])
b.tick_params(axis="x", pad=0)
b.set_ylim(0, 200)
b.set_yticks([50, 100, 150, 200])
b.set_yticklabels([])
b.grid(color="#CADBD5", lw=.55)
b.spines["polar"].set_color("#A6BFB6")
# Mirror the same counts on the opposite side for axial orientation.
for offset in (0, 180):
    b.bar(np.deg2rad(edges[:-1]+offset), counts, width=np.deg2rad(7.5),
          align="edge", color=green, edgecolor="white", lw=.5)
for radius in b.get_yticks():
    b.text(np.deg2rad(317), radius, str(int(radius)), ha="center", va="center",
           size=7, bbox=dict(facecolor="white", edgecolor="none", pad=.35))
fig.text(.5055, .852, f"Modal bin: {edges[i]:g}°–{edges[i+1]:g}°",
         ha="center", va="center", size=7.5)
fig.text(.5055, .068, "Annotations per 7.5° bin", ha="center", size=9)

freq = frames.value_counts().sort_index()
c.bar(freq.index, freq, color=red, width=.76)
c.axvline(frames.median(), color="#243056", ls="--", lw=1.2,
          label=f"Median = {frames.median():g}")
c.set(xlim=(.4, frames.max()+.65), ylim=(0, 40), xticks=[1,4,8,12,16,20],
      yticks=[0,10,20,30,40], xlabel="Annotated frames per transit", ylabel="Number of transits")
c.legend(bbox_to_anchor=(.835, .852), **legend)
for ext in ("pdf", "png"):
    fig.savefig(out / ("streak_properties_final." + ext), dpi=350)
plt.close(fig)
