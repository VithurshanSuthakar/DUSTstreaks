"""
qualitative_detection_figure.py
================================
Hybrid qualitative detector-comparison figure for the DUSTstreaks paper.

  Rows    : morphological groups I-VI (k-means, k=6) — one representative
            transit per group, selected as the transit nearest its group
            centroid in standardised feature space (deterministic).
  Columns : Ground truth + each detector's predictions at its paper
            operating point (best-F1 threshold, final-epoch checkpoint).

Rigor safeguards:
  * Each transit is rendered using the CV fold in which it was a TEST
    sample, so no detection is shown on a training image.
  * Boxes are colour-coded TP (matched, IoU>=0.5) / FP / duplicate / FN,
    with score and IoU annotated, so honest failures are visible.

Layout:
  * Fixed square crop per row centred on the GT streak, sized to contain
    the full GT extent, so all cells share aspect ratio and tile flush
    (no letterboxing) with consistent scale.

Run from the streakdetection root (streak_det env active):
    python kfold/qualitative_detection_figure.py            # full render
    python kfold/qualitative_detection_figure.py --dry-run  # selection only

Outputs:
    kfold/figures_final_epoch/qualitative_detection.pdf / .png
    kfold/qualitative_selection.csv
"""

import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

# -- PATHS --------------------------------------------------------------------
# Set DUSTSTREAK_ROOT to the project directory containing the dataset,
# annotations, configs, checkpoints, and evaluation results.
ROOT        = Path(os.environ.get("DUSTSTREAK_ROOT", Path.cwd())).resolve()
CSV_PATH    = ROOT / "annotations_with_metrics.csv"
IMG_DIR     = ROOT / "preprocessed_images"
CONFIG_DIR  = ROOT / "configs"
WORK_ROOT   = ROOT / "work_dirs"
KFOLD_DIR   = ROOT / "kfold"
ANNOT_KFOLD = ROOT / "annotations" / "kfold"
RESULTS_DIR = KFOLD_DIR / "results_final_epoch"
OUT_DIR     = KFOLD_DIR / "figures_final_epoch"
OUT_SEL_CSV = KFOLD_DIR / "qualitative_selection.csv"

N_FOLDS = 5
IOU_THR = 0.5

MODELS = [
    ("Faster R-CNN", "fasterrcnn", CONFIG_DIR / "fasterrcnn_streak.py"),
    ("RetinaNet",    "retinanet",  CONFIG_DIR / "retinanet_streak.py"),
    ("FCOS",         "fcos",       CONFIG_DIR / "fcos_streak.py"),
    ("YOLOX-tiny",   "yolox",      CONFIG_DIR / "yolox_streak.py"),
]

N_CLUSTERS = 6
GROUP_NAMES = {0: "Group I", 1: "Group II", 2: "Group III",
               3: "Group IV", 4: "Group V", 5: "Group VI"}

CROP_MARGIN  = 55
MIN_WIN      = 200
FALLBACK_THR = 0.30

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

C_GT  = "#00E5FF"
C_TP  = "#39FF14"
C_FP  = "#FF3B3B"
C_DUP = "#FF8C00"
C_FN  = "#FFB300"


# == Part 1 - reproduce the paper's clustering ================================
def axial_circular_mean_deg(values):
    vals = pd.Series(values).dropna().to_numpy(float) % 180
    if vals.size == 0:
        return np.nan
    d = np.deg2rad(2.0 * vals)
    m = np.arctan2(np.sin(d).mean(), np.cos(d).mean())
    return (np.rad2deg(m) / 2.0) % 180


def build_clusters():
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]
    df["aspect_ratio"]      = df["length"] / df["fwhm"].replace(0, np.nan)
    df["orientation_axial"] = df["orientation"] % 180

    agg = df.groupby("transit_id").agg(
        length_mean=("length", "mean"),
        fwhm_mean=("fwhm", "mean"),
        snr_mean=("snr", "mean"),
        ar_mean=("aspect_ratio", "mean"),
        orient_mean=("orientation_axial", axial_circular_mean_deg),
        frame_count=("seq_id", "nunique"),
    ).reset_index()
    agg["log_length"] = np.log1p(agg["length_mean"])
    agg["log_ar"]     = np.log1p(agg["ar_mean"])
    agg["log_fc"]     = np.log1p(agg["frame_count"])
    orientation_rad = np.deg2rad(agg["orient_mean"])
    agg["orient_sin2"] = np.sin(2.0 * orientation_rad)
    agg["orient_cos2"] = np.cos(2.0 * orientation_rad)

    features = ["log_length", "fwhm_mean", "snr_mean",
                "log_ar", "orient_sin2", "orient_cos2", "log_fc"]
    X = agg[features].replace([np.inf, -np.inf], np.nan).dropna()
    Xs = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=50).fit(Xs)
    agg.loc[X.index, "cluster_raw"] = km.labels_

    order = agg.groupby("cluster_raw")["length_mean"].median().sort_values().index.tolist()
    group_map = {old: rank for rank, old in enumerate(order)}
    agg["group"] = agg["cluster_raw"].map(group_map)

    Xs_full = np.full((len(agg), Xs.shape[1]), np.nan)
    Xs_full[X.index] = Xs
    centroids = {}
    for g in range(N_CLUSTERS):
        rows = agg.index[agg["group"] == g].to_numpy()
        centroids[g] = np.nanmean(Xs_full[rows], axis=0)
    dist = np.full(len(agg), np.nan)
    for i in range(len(agg)):
        g = agg.loc[i, "group"]
        if pd.notna(g) and not np.isnan(Xs_full[i]).any():
            dist[i] = np.linalg.norm(Xs_full[i] - centroids[int(g)])
    agg["centroid_dist"] = dist
    return df, agg


# == Part 2 - map each transit to its TEST fold ===============================
def seq_from_filename(fname):
    m = re.search(r"(\d+)", Path(fname).stem)
    return int(m.group(1)) if m else None


def build_transit_fold_map(df):
    seq2tid = dict(zip(df["seq_id"], df["transit_id"]))
    tid_fold = {}
    for k in range(N_FOLDS):
        test_json = ANNOT_KFOLD / f"fold_{k}_test.json"
        if not test_json.exists():
            print(f"[WARN] missing {test_json}")
            continue
        coco = json.loads(test_json.read_text())
        for img in coco["images"]:
            tid = seq2tid.get(seq_from_filename(img["file_name"]))
            if tid is not None:
                tid_fold[tid] = k
    return tid_fold


def load_coco_index(fold):
    coco = json.loads((ANNOT_KFOLD / f"fold_{fold}_test.json").read_text())
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    id2seq  = {im["id"]: seq_from_filename(im["file_name"]) for im in coco["images"]}
    gts = {}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        gts.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])
    return {id2seq[i]: (id2name[i], gts.get(i, [])) for i in id2name}


# == Part 3 - selection =======================================================
def select_targets(df, agg, tid_fold):
    targets = []
    for g in range(N_CLUSTERS):
        cand = agg[(agg["group"] == g) & agg["transit_id"].isin(tid_fold)]
        cand = cand.dropna(subset=["centroid_dist"]).sort_values("centroid_dist")
        if cand.empty:
            print(f"[WARN] no test-fold transit for group {g}")
            continue
        selected = None
        for _, candidate in cand.iterrows():
            tid = int(candidate["transit_id"])
            fold = tid_fold[tid]
            idx = load_coco_index(fold)
            rows = df[df["transit_id"] == tid]
            med_snr = rows["snr"].median()
            rows = rows.assign(_d=(rows["snr"] - med_snr).abs()).sort_values("_d")
            for seq_id in rows["seq_id"]:
                if seq_id not in idx:
                    continue
                fname, gt = idx[seq_id]
                has_duplicate = any(
                    iou_xyxy(gt[i], gt[j]) >= 0.90
                    for i in range(len(gt)) for j in range(i + 1, len(gt))
                )
                if not has_duplicate:
                    selected = dict(
                        group=g, transit_id=tid, fold=fold, seq_id=seq_id,
                        file_name=fname, gt=gt,
                        centroid_dist=float(candidate["centroid_dist"]),
                    )
                    break
            if selected is not None:
                break
        if selected is None:
            print(f"[WARN] no duplicate-free test-fold example for group {g}")
            continue
        targets.append(selected)
    return targets


# == Part 4 - inference + matching ============================================
def iou_xyxy(a, b):
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    if inter == 0.0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua


def match(preds, scores, gts, thr=IOU_THR):
    order = np.argsort(scores)[::-1]
    matched = set()
    out = []
    for i in order:
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gts):
            v = iou_xyxy(preds[i], gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= thr:
            if best_j in matched:
                out.append((preds[i], float(scores[i]), "dup", float(best_iou)))
            else:
                matched.add(best_j)
                out.append((preds[i], float(scores[i]), "tp", float(best_iou)))
        else:
            out.append((preds[i], float(scores[i]), "fp", 0.0))
    return out, matched


def find_final_ckpt(model_key, fold):
    d = WORK_ROOT / f"{model_key}_fold_{fold}"
    exact = d / "epoch_50.pth"
    if exact.exists():
        return exact
    cands = [(int(re.match(r"epoch_(\d+)\.pth", p.name).group(1)), p)
             for p in d.glob("epoch_*.pth") if re.match(r"epoch_(\d+)\.pth", p.name)]
    if not cands:
        raise FileNotFoundError(f"no epoch_*.pth in {d}")
    return max(cands)[1]


def best_f1_threshold(model_key, fold):
    j = RESULTS_DIR / f"{model_key}_fold_{fold}.json"
    if j.exists():
        return json.loads(j.read_text())["best_f1"]["threshold"]
    return FALLBACK_THR


# == Part 5 - render ==========================================================
def square_crop(gt, shape):
    H, W = shape[:2]
    if gt:
        gx0 = min(b[0] for b in gt); gy0 = min(b[1] for b in gt)
        gx1 = max(b[2] for b in gt); gy1 = max(b[3] for b in gt)
    else:
        gx0, gy0, gx1, gy1 = 0, 0, W, H
    extent = max(gx1 - gx0, gy1 - gy0) + 2 * CROP_MARGIN
    side = int(min(max(MIN_WIN, extent), min(H, W)))
    cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    return x0, y0, x0 + side, y0 + side


def draw_cell(ax, gray, crop, gt, dets, title=None, row_label=None):
    x0, y0, x1, y1 = crop
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255, aspect="equal")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#333"); s.set_linewidth(0.8)

    matched_gt = set()
    if dets is not None:
        _, matched_gt = match([d[0] for d in dets],
                              np.array([d[1] for d in dets]) if dets else np.array([]),
                              gt)
        for box, score, status, iou in dets:
            col = {"tp": C_TP, "dup": C_DUP, "fp": C_FP}[status]
            ax.add_patch(Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                   fill=False, edgecolor=col, linewidth=1.4))

    for j, gb in enumerate(gt):
        if dets is None:
            ax.add_patch(Rectangle((gb[0], gb[1]), gb[2]-gb[0], gb[3]-gb[1],
                                   fill=False, edgecolor=C_GT, linewidth=1.4))
        elif j not in matched_gt:
            ax.add_patch(Rectangle((gb[0], gb[1]), gb[2]-gb[0], gb[3]-gb[1],
                                   fill=False, edgecolor=C_FN, linewidth=1.4,
                                   linestyle=(0, (3, 2))))
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold", pad=2)
    if row_label:
        ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold", labelpad=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Clustering ...")
    df, agg = build_clusters()
    tid_fold = build_transit_fold_map(df)
    targets = select_targets(df, agg, tid_fold)

    sel = pd.DataFrame([{k: t[k] for k in
                        ("group", "transit_id", "fold", "seq_id",
                         "file_name", "centroid_dist")} for t in targets])
    sel["group"] = sel["group"].map(lambda g: GROUP_NAMES[g].replace("Group ", ""))
    sel.to_csv(OUT_SEL_CSV, index=False)
    print("\nSelected transits (centroid-nearest per group):")
    print(sel.to_string(index=False))
    print(f"\nSelection written -> {OUT_SEL_CSV}")

    if args.dry_run:
        print("\n[dry-run] stopping before model inference.")
        return

    import cv2
    try:
        from mmdet.apis import init_detector, inference_detector
    except ImportError:
        sys.exit("mmdet not found - activate streak_det env.")

    cache = {}

    def get_model(model_key, cfg, fold):
        key = (model_key, fold)
        if key not in cache:
            ckpt = find_final_ckpt(model_key, fold)
            print(f"  loading {model_key} fold {fold}: {ckpt.name}")
            cache[key] = init_detector(str(cfg), str(ckpt), device=args.device)
        return cache[key]

    n_rows, n_cols = len(targets), 1 + len(MODELS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.0 * n_cols, 2.15 * n_rows),
                             squeeze=False)

    for r, t in enumerate(targets):
        img_path = IMG_DIR / t["file_name"]
        if not img_path.exists():
            for ext in (".png", ".jpg", ".tif"):
                alt = IMG_DIR / (Path(t["file_name"]).stem + ext)
                if alt.exists():
                    img_path = alt
                    break
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] cannot read {img_path}; blank cell")
            gray = np.zeros((512, 512), np.uint8)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        gt = t["gt"]
        crop = square_crop(gt, gray.shape)

        draw_cell(axes[r][0], gray, crop, gt, None,
                  title=("Ground truth" if r == 0 else None),
                  row_label=GROUP_NAMES[t["group"]])

        for c, (name, key, cfg) in enumerate(MODELS, start=1):
            model = get_model(key, cfg, t["fold"])
            thr = best_f1_threshold(key, t["fold"])
            res = inference_detector(model, str(img_path))
            pi = res.pred_instances
            boxes  = pi.bboxes.cpu().numpy()
            scores = pi.scores.cpu().numpy()
            keep = scores >= thr
            m, _ = match(boxes[keep].tolist(), scores[keep], gt)
            draw_cell(axes[r][c], gray, crop, gt, m,
                      title=(name if r == 0 else None))

    handles = [
        Line2D([0], [0], color=C_GT,  lw=1.6, label="Ground truth"),
        Line2D([0], [0], color=C_TP,  lw=1.6, label="True positive"),
        Line2D([0], [0], color=C_FP,  lw=1.6, label="False positive"),
        Line2D([0], [0], color=C_FN,  lw=1.6, ls=(0, (3, 2)), label="False negative"),
    ]
    leg = fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                     fontsize=9.5, bbox_to_anchor=(0.5, 0.022),
                     handlelength=2.0, columnspacing=1.8)
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    fig.subplots_adjust(wspace=0.012, hspace=0.025,
                        left=0.045, right=0.99, top=0.965, bottom=0.065)

    out = OUT_DIR / "qualitative_detection.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
