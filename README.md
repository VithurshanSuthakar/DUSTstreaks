# DUSTstreaks code repository

Code accompanying **"DUSTstreaks: A Stratospheric Star-Tracker Dataset
and Detection Benchmark for Space Situational Awareness"** by Vithurshan Suthakar,
Shane Ackerley, Sourav Saini, and Regina S. K. Lee.

- Dataset, derived measurements, evaluation results, and weights:
  [Zenodo 10.5281/zenodo.21389101](https://doi.org/10.5281/zenodo.21389101)
- Project website:
  [vithurshansuthakar.github.io/DUSTstreaks](https://vithurshansuthakar.github.io/DUSTstreaks/)

This repository contains model configurations and the preprocessing,
analysis, training, evaluation, and figure-generation scripts used in the
paper. Large data products and checkpoints are kept in the Zenodo record.

## Repository structure

```text
configs/        MMDetection configurations for the four detectors
docs/           static project website for GitHub Pages
training/       released image-level fold construction
preprocessing/  calibration, stretching, denoising, and PNG conversion of mean stacks
analysis/       annotation-level morphology calculations
evaluation/     training, inference, aggregation, and AP50 summaries
figures/        manuscript figure-generation scripts
```

## Data layout

All 625 benchmark images contain at least one annotated RSO streak. The
dataset therefore supports detection benchmarking on streak-containing
images. Performance on streak-free images and operational false-alarm
rates remain to be evaluated.

Each 1024 × 1024 PNG represents the mean of 27 exposures of 100 ms each
(2.7 s cumulative integration). The preprocessing script starts with
mean-stacked 16-bit TIFF images and preserves their dimensions. It does
not stack the individual science exposures. The detector pipelines resize
the PNGs to 640 × 640. The 622 FITS files in `WCS/` contain only WCS
headers. They contain neither image arrays nor UTC observation timestamps.

Extract the dataset and weights archives from Zenodo under one directory. The
scripts use the following released paths directly:

```text
<data-root>/
    images/
    annotations/
        train.json
        val.json
        kfold/
    derived/
        annotations_with_metrics.csv
        fixed_best_ap50_summary.json
    results/
        results_final_epoch/
    weights/
        yolox/
        retinanet/
        fcos/
        fasterrcnn/
```

Set `DUSTSTREAK_ROOT` to this extracted data directory. The code repository and
data directory do not need to be combined.

PowerShell:

```powershell
$env:DUSTSTREAK_ROOT = "C:\path\to\DUSTstreaks-data"
```

Windows Command Prompt:

```bat
set DUSTSTREAK_ROOT=C:\path\to\DUSTstreaks-data
```

## Environment

The reported experiments used Python 3.8.20, PyTorch 2.1.0+cpu,
TorchVision 0.16.0+cpu, MMEngine 0.10.4, MMCV 2.1.0, and MMDetection
3.3.0 on an Intel x86-64 CPU with AVX2 support.

Create the environment from the repository root:

```text
conda env create -f environment.yml
conda activate streak_det
```

`requirements.txt` includes the PyTorch CPU-wheel index and pins the packages
recorded from the analysis environment. MMDetection is pinned to the source
commit used for the study.

## Validate the extracted release

Before reproducing results, check that the dataset, folds, result JSON files,
and checkpoint manifest are mutually consistent:

```text
python evaluation/validate_release.py --data-root <data-root>
```

Add `--verify-hashes` to recompute all image and checkpoint SHA256 values.

## Reproduce the reported summary

The released result JSON files contain the prediction-score sweeps used in the
paper. Recompute the fixed-threshold F1, retrospective best F1, and AP50 table
without rerunning inference:

```text
python evaluation/summarize_fixed_best_ap50.py --results-dir <data-root>/results/results_final_epoch --confidence 0.5 --output-dir <data-root>/reproduced_results/fixed_threshold_summary
```

AP50 is the 101-point interpolated average precision at a matching IoU
threshold of 0.5, not COCO AP50:95.

The `fixed_thr` field in the archived evaluation JSON files reflects the
original evaluation configuration (confidence near 0.3). The manuscript's
fixed-confidence results were computed at a confidence threshold of 0.5
from the archived precision–recall sweeps using
`evaluation/summarize_fixed_best_ap50.py`.
The fold-level results are also available in `derived/fixed_best_ap50_by_fold.csv`.

## Re-evaluate the released checkpoints

After setting `DUSTSTREAK_ROOT`, run:

```text
python evaluation/run_final_epoch_eval.py
```

The script resolves the hashed checkpoint names under `weights/<model>/`, uses
the released image-level test folds, and writes new JSON files under
`reproduced_results/results_final_epoch/`. Evaluation is CPU-compatible but can
take considerable time for all 20 model-fold combinations.

To evaluate a single model or fold:

```text
python evaluation/run_final_epoch_eval.py --model fasterrcnn --fold 0
```

## Regenerate manuscript figures

The quantitative figure scripts read
`derived/annotations_with_metrics.csv` or the released final-epoch result JSON
files and write to `generated_figures/` by default:

```text
python figures/streak_properties_final.py
python figures/temporal_analysis.py
python figures/correlation_analysis_v1.py
python figures/cluster_analysis_v1.py
python figures/visualise_kfold_results.py
python figures/qualitative_detection_figure.py --dry-run
```

The full qualitative rendering additionally loads the released checkpoints and
therefore requires a working MMDetection installation.

`figures/qualitative_selection.csv` records the exact images used in the
manuscript figure. Pass `--reselect` to select new centroid-near examples from
the released test folds instead.

Each quantitative script also accepts explicit input/output paths. Run a
script with `--help` for details.

## Retraining

`evaluation/run_kfold.py` retrains all models using the released image-level
folds. Set `MMDET_TRAIN` to MMDetection's `tools/train.py` and place the four
COCO-pretrained initialization checkpoints in `DUSTSTREAK_PRETRAIN_DIR` with
these names:

```text
yolox_tiny_pretrained.pth
retinanet_pretrained.pth
fcos_pretrained.pth
faster_rcnn_r50_fpn_pretrained.pth
```

Then run, for example:

```text
python evaluation/run_kfold.py --model yolox --fold 0
```

The model architecture and training settings are preserved exactly in
`configs/`. Path-related environment variables only change where inputs and
outputs are located.

## Preprocessing and morphology regeneration

```text
python preprocessing/preprocess_images.py --help
python analysis/compute_streak_metrics.py --help
```

These scripts require the raw flight/calibration frames and original vector
annotation tables, which are not included in the public deposit. The released
PNG images and `derived/annotations_with_metrics.csv` are provided so the
benchmark, statistics, and figures can be reproduced without those source
materials.

## Cross-validation limitation

`training/prepare_kfold_splits.py` documents the image-level splitting procedure
using the numeric sequence identifiers in `Image_Sequence_<seq_id>.png`. These
identifiers refer to images, not RSO transits, and the resulting partitions do
not enforce transit-level separation.

Because individual images can contain multiple transits, 98.4% of test images
contain at least one transit represented in the corresponding training
partition, and 98.3% of test annotations belong to a transit represented in
training. The benchmark is therefore a reproducible within-dataset comparison
under common image-level partitions rather than an estimate of generalisation
to previously unseen transits.

Use the fold files supplied on Zenodo to reproduce the paper. Rerunning
`training/prepare_kfold_splits.py` is not guaranteed to reproduce the exact
released assignments because pooling order affects the generated fold files;
the utility therefore writes to `generated_folds/` rather than overwriting the
authoritative release by default.

## Path overrides

The principal optional environment variables are:

| Variable | Purpose |
| --- | --- |
| `DUSTSTREAK_ROOT` | Extracted Zenodo data directory |
| `DUSTSTREAK_IMAGE_DIR` | Override `images/` |
| `DUSTSTREAK_ANNOTATION_DIR` | Override `annotations/` |
| `DUSTSTREAK_WEIGHTS_DIR` | Override `weights/` |
| `DUSTSTREAK_RESULTS_DIR` | Override released result JSON directory |
| `DUSTSTREAK_FIGURE_DIR` | Override generated-figure output directory |
| `DUSTSTREAK_WORK_DIR` | Override training work directory |
| `DUSTSTREAK_PRETRAIN_DIR` | Directory containing COCO initialization weights |
| `MMDET_TRAIN` | Path to MMDetection `tools/train.py` |

## Licence

The code is released under the Creative Commons
Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0). See
`LICENSE`.

## Citation

Please cite the associated paper and the Zenodo dataset record. The final paper
citation will be added after publication.

## Contact

Vithurshan Suthakar - vithurs@my.yorku.ca
