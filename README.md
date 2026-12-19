# DUSTstreaks code repository

Code accompanying **"DUSTstreaks: A Stratospheric Star-Tracker Dataset
and Detection Benchmark for Space Situational Awareness"** by Vithurshan Suthakar,
Shane Ackerley, Sourav Saini, and Regina S. K. Lee.

- [Read the SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7208254) · [BibTeX citations](#citation)
- Dataset, mean FITS stacks, derived measurements, evaluation results, and weights:
  [DUSTstreaks v2 on Zenodo (10.5281/zenodo.25406188)](https://doi.org/10.5281/zenodo.25406188)
- Project website:
  [vithurshansuthakar.github.io/DUSTstreaks](https://vithurshansuthakar.github.io/DUSTstreaks/)

This repository contains model configurations and the preprocessing,
analysis, training, evaluation, and figure-generation scripts used in the
paper. This revision uses reconstructed means, recomputed measurements and
20 retrained epoch-50 checkpoints. Use all three public archives from
**DUSTstreaks v2** together. The earlier two-archive release is not compatible.

## Detection results

Table 4 reports the mean ± sample standard deviation across five
image-level folds. Precision, recall, F₁ and mean IoU use a fixed confidence
threshold of 0.5. All matches require IoU ≥ 0.5.

| Model | Precision (%) | Recall (%) | F₁ at 0.5 (%) | Mean IoU (%) | Best F₁ (%) | AP₅₀ (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOX-tiny | 81.5 ± 7.1 | 70.5 ± 1.9 | 75.4 ± 2.4 | 84.7 ± 0.8 | 77.1 ± 1.4 | 72.1 ± 1.0 |
| RetinaNet | 88.0 ± 1.4 | 70.5 ± 2.1 | 78.3 ± 1.3 | 84.7 ± 0.5 | 79.6 ± 0.6 | 75.6 ± 0.8 |
| FCOS | 91.5 ± 1.3 | 59.8 ± 1.3 | 72.3 ± 1.0 | 84.5 ± 0.3 | 76.8 ± 2.4 | 71.3 ± 2.5 |
| Faster R-CNN | 82.2 ± 2.1 | 75.4 ± 1.9 | 78.6 ± 1.4 | 84.4 ± 0.8 | 80.4 ± 1.3 | 75.2 ± 2.2 |

Best F₁ uses the threshold that maximized F₁ on each test fold retrospectively.
AP₅₀ averages the 101-point interpolated average precision across folds.
Mean IoU includes matched true positives only. See the
[evaluation limitations](#cross-validation-limitation) and
[reproduction instructions](#reproduce-the-reported-summary).

## Repository structure

```text
configs/        MMDetection configurations for the four detectors
docs/           static project website for GitHub Pages
training/       released image-level fold construction
preprocessing/  raw mean stacking, percentile stretch, median filtering and PNG conversion
analysis/       annotation-level morphology calculations
evaluation/     training, inference, aggregation, and AP50 summaries
figures/        manuscript figure-generation scripts
```

## Data layout

All 625 benchmark images contain at least one annotated RSO streak. The
dataset therefore supports detection benchmarking on streak-containing
images. Performance on streak-free images and operational false-alarm
rates remain to be evaluated.

The 625 uncalibrated float32 FITS stacks are native-grid arithmetic means of
16-bit TIFF exposures accumulated in float64. Neither bias subtraction nor
flat-fielding was applied: the available flats were saturated and the bias
could not be verified for the flight configuration. Each exposure lasted
100 ms. 621 stacks contain 27 exposures (2.7 s); four contain 3, 5, 21 and
23 (0.3, 0.5, 2.1 and 2.3 s). Summed exposure is not elapsed time.

The 1024 × 1024 PNGs use a per-stack 1st–99.5th percentile stretch, uint8
conversion, a 3 × 3 median filter and three identical channels. The detector
uses 640 × 640 inputs. The original annotation coordinates are retained.
622 existing WCS solutions are included both as standalone headers and in
the matching FITS stacks. No verified exposure UTC is available.

In `derived/annotations_with_metrics.csv`, `orientation` is the signed
atan2 angle in degrees. Reduce it modulo 180 for axial orientation.
Join by `seq_id`, not the historical TIFF label. The temporal analysis
uses fixed sequence-ID boundaries for nominal observation windows, not
independently verified acquisition times.

Extract DUSTstreaks_dataset.zip, DUSTstreaks_mean_FITS.zip and
DUSTstreaks_weights.zip together under one empty directory:

```text
<data-root>/
    images/
    checksums.txt
    WCS/
    mean_fits/
    mean_fits_manifest.csv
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

Training used one GPU per run, seed 42, batch size 1 and 50 epochs.
Evaluation used the epoch-50 checkpoints on CPU. For GPU training see
[training instructions](training/README.md). The CPU environment below
uses Python 3.8.20, PyTorch 2.1.0+cpu, TorchVision 0.16.0+cpu, MMEngine
0.10.4, MMCV 2.1.0 and MMDetection 3.3.0. Use a matching compiled MMCV
build for inference. For analysis and cached predictions alone, install
`pip install -r requirements-analysis.txt` in a Python 3.8 environment.

Create the CPU environment from the repository root:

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

Add `--verify-hashes` for PNG, FITS and checkpoint SHA-256 checks. To check
the three archives before extraction, use `python evaluation/validate_release.py --zip-dir <archive-directory> --verify-hashes`.

## Reproduce the reported summary

The released result JSON files contain the prediction-score sweeps used in the
paper. Recompute the fixed-threshold F1, retrospective best F1, and AP50 table
without rerunning inference:

```text
python evaluation/summarize_fixed_best_ap50.py --results-dir <data-root>/results/results_final_epoch --confidence 0.5 --output-dir <data-root>/reproduced_results/fixed_threshold_summary
```

AP50 is the 101-point interpolated average precision at a matching IoU
threshold of 0.5, not COCO AP50:95.

In this revision, `fixed_thr` is computed at confidence 0.5. Each JSON
also includes cached per-image boxes and scores in `records`. The lowest
retained score can exceed the requested threshold. Best F1 is selected
retrospectively in each test fold, not on an independent validation set.

The console displays percentages. The CSV and JSON files retain scores on
the 0–1 scale. To reproduce the table, multiply both the mean and the
sample standard deviation by 100 and round to one decimal place.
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
python figures/qualitative_detection_figure.py
```

Qualitative rendering uses cached detections by default. Pass `--infer`
to use the published weights and a working MMDetection installation.

`figures/qualitative_selection.csv` records the exact images used in the
manuscript figure. Pass `--reselect` to select new centroid-near examples from
the released test folds instead.

Each quantitative script also accepts explicit input/output paths. Run a
script with `--help` for details.

## Retraining

`evaluation/run_kfold.py` retrains all models using the released image-level
folds. Place the four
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
python preprocessing/preprocess_images.py --verify-against <data-root>/images
python preprocessing/preprocess_images.py --output-dir <data-root>/reproduced_results/images
python analysis/compute_streak_metrics.py --images <data-root>/images --vectors <data-root>/derived/annotations_with_metrics.csv --output <data-root>/reproduced_results/annotations_with_metrics.csv
python analysis/summarize_morphology.py
python analysis/summarize_wcs.py
```

With `DUSTSTREAK_ROOT` set, the first command checks all PNG pixels against
the archived FITS stacks. The WCS summary evaluates the 622 plate solutions
at the geometric image centre, including SIP distortion; it reports the
range of centre coordinates, not the outer footprint. Only the optional raw stacking step
(`python preprocessing/build_mean_fits.py --raw-zip <flight-zip>`) requires
the original TIFFs, which are not part of the release.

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

## Licence

The code is released under the Creative Commons
Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0). See
`LICENSE`.

## Citation

Please cite the SSRN preprint for the study and the Zenodo record for the
dataset and trained models.

### Paper (SSRN preprint)

DOI: [10.2139/ssrn.7208254](https://doi.org/10.2139/ssrn.7208254)

```bibtex
@misc{suthakar2026duststreaksPreprint,
  title     = {{DUSTstreaks}: A Stratospheric Star-Tracker Dataset and Detection Benchmark for Space Situational Awareness},
  author    = {Suthakar, Vithurshan and Ackerley, Shane and Saini, Sourav and Lee, Regina S. K.},
  year      = {2026},
  note      = {SSRN preprint 7208254},
  doi       = {10.2139/ssrn.7208254},
  url       = {https://ssrn.com/abstract=7208254}
}
```

### Dataset and trained models (Zenodo v2)

DOI: [10.5281/zenodo.25406188](https://doi.org/10.5281/zenodo.25406188)

```bibtex
@dataset{suthakar2026duststreaks,
  title     = {{DUSTstreaks}: A Stratospheric Star-Tracker Dataset and Detection Benchmark for Space Situational Awareness},
  author    = {Suthakar, Vithurshan and Ackerley, Shane and Saini, Sourav and Lee, Regina S. K.},
  year      = {2026},
  version   = {v2},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25406188}
}
```

## Contact

Vithurshan Suthakar - vithurs@my.yorku.ca
