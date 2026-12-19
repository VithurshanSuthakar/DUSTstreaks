# Reproducing the five-fold detection benchmark

Use the corrected **uncalibrated** benchmark PNGs and released image-level
splits, not newly generated folds. All commands below run from the code
repository root, after setting `DUSTSTREAK_ROOT` to the directory containing
`images/`, `annotations/`, `derived/`, `results/` and (for inference) `weights/`.
No retraining is needed to verify the paper's metrics.

## Training inputs

The training run used one NVIDIA Quadro RTX 6000, Python 3.8.13, PyTorch
2.1.0+cu118, TorchVision 0.16.0+cu118, MMCV 2.1.0 (with compiled operators),
MMEngine 0.10.4 and MMDetection 3.3.0. Use CUDA-compatible builds for
training, not CPU-only wheels. Fixing the seed does not guarantee identical
results across hardware, software versions or GPU kernels.

For retraining only, download these COCO initializations from the MMDetection
model zoo, rename them as indicated and place them in `DUSTSTREAK_PRETRAIN_DIR`
(default: `DUSTSTREAK_ROOT`). The supplied hashes identify the exact inputs.
These are not the trained checkpoints in the weights archive.

| Initialization | Local filename |
| --- | --- |
| [YOLOX-tiny](https://download.openmmlab.com/mmdetection/v2.0/yolox/yolox_tiny_8x8_300e_coco/yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth) | `yolox_tiny_pretrained.pth` |
| [RetinaNet](https://download.openmmlab.com/mmdetection/v2.0/retinanet/retinanet_r50_fpn_1x_coco/retinanet_r50_fpn_1x_coco_20200130-c2398f9e.pth) | `retinanet_pretrained.pth` |
| [FCOS](https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth) | `fcos_pretrained.pth` |
| [Faster R-CNN](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth) | `faster_rcnn_r50_fpn_pretrained.pth` |

SHA-256:
```text
b40479060a02f93ea12f872ec984f583f1c2a5e899f3e5c876b78b78d0391a0a  yolox_tiny_pretrained.pth
c2398f9ec0843ed9a29e72d7a788741abbf2b4250e64f8f793092eaecaa0ab4f  retinanet_pretrained.pth
821213aad703a60f243b8da533391459d924eddd2c1a89fa11ff23ddf308b6b0  fcos_pretrained.pth
047c8118fc5ca88ba5ae1fab72f2cd6b070501fe3af2f3cba5cfa9a89b44b03e  faster_rcnn_r50_fpn_pretrained.pth
```

## Run

```text
python evaluation/run_kfold.py --model all --check-only
python evaluation/run_kfold.py --model all
python evaluation/run_final_epoch_eval.py --use-work-dir
```

Use `--model yolox --fold 0` on both launchers to run one combination.
The input check verifies file presence, configuration parsing and split
membership; compare the initialization hashes separately before loading.
The training launcher runs each fold independently with seed 42, batch size
1 and 50 epochs, and disables the extra torchvision backbone initialization
for ResNet models. The COCO checkpoint is loaded through `load_from`; heads
with incompatible dimensions are not transferred. Choose an empty
`DUSTSTREAK_WORK_DIR` (default: `<data-root>/work_dirs`). The fold test set is
used for periodic validation, but evaluation always uses `epoch_50.pth`,
never the checkpoint with maximum validation mAP.

All four pipelines use a fixed resize from 1024 to 640 pixels per side,
with no random multiscale resizing. Training boxes are resized with the
image, and test predictions are returned in original pixel coordinates.
YOLOX-tiny uses base LR 0.01/64, 500 linear warm-up iterations, a cosine
scheduler configured for epochs [5, 40), EMA, HSV augmentation and horizontal
flips, without mosaic or mixup. The FCOS config retains the historical ATSS
entry, but the MMDetection 3.3 FCOS head assigns points using inside-box and
regression-range tests, resolving overlaps by minimum box area.

## Evaluation and figures

CPU inference on released checkpoints is the default:
`python evaluation/run_final_epoch_eval.py`. Results are written under
`reproduced_results/results_final_epoch/`; `--use-work-dir` instead
evaluates the retrained checkpoints into `reproduced_results/retrained_epoch50/`.

The archived JSONs contain per-image `records`:
`[filename, ground_truth_xyxy, predicted_xyxy, scores]`. Score thresholds
use full precision. The release rounds precision, recall, F1 and matched
mean IoU to four decimals per operating point, then selects the highest
threshold attaining the maximum rounded F1 and computes 101-point AP50
from the rounded precision-recall pairs. Fixed-confidence scores use all
predictions with confidence at least 0.5. The CSV's effective threshold
is the minimum retained score, not a tuned cutoff. Summary SD is the
sample standard deviation over five folds.

Use `evaluation/summarize_fixed_best_ap50.py` for Table 4. In Figure 7,
diamonds denote the mean of fold-specific best-F1 operating points;
trapezoidal AUC of the interpolated mean curve is distinct from AP50.
Figure 8 uses the retrospective fold-specific thresholds, not a common 0.5.
The qualitative script reads archived detections by default; use
`--infer` to rerun inference. Small changes near a score threshold can
affect the selected predictions. The six images are pinned in
`figures/qualitative_selection.csv`. With `--reselect`, transits are ordered
by distance to their group centroid and candidate annotations by distance
to the transit's median SNR. Images with any pair of ground-truth boxes
at IoU >= 0.90 are excluded. Metrics in the example CSV count every
annotation in the selected frame, not just the representative transit.
