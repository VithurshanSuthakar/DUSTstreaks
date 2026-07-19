# DUSTstreaks — Code Repository

Code accompanying **"Needles in the Image Stack: DUSTstreaks — Dual Use Star
Tracker Resident Space Object Streaks"** (Suthakar, Ackerley, Saini, Lee).

This repository contains the model configurations, training/evaluation
scripts, and figure-generation code used in the paper. The dataset
(images, annotations, cross-validation splits) and trained model weights
are released together on Zenodo; see **Related resources** below.

## Repository structure

```
configs/
    yolox_streak.py, retinanet_streak.py, fcos_streak.py, fasterrcnn_streak.py
        MMDetection configuration files for the four benchmarked
        architectures.

training/
    prepare_kfold_splits.py
        Generates the image-level 5-fold cross-validation splits from
        train.json + val.json. See "Known limitation" below before using
        this script.

preprocessing/
    preprocess_images.py
        Builds master calibration frames and produces the calibrated,
        stretched, denoised three-channel PNG images.

analysis/
    compute_streak_metrics.py
        Computes annotation-level length, axial orientation, operational
        ROI SNR, and cross-streak half-maximum width measurements.

evaluation/
    run_kfold.py               Orchestrates training across all folds/models.
    evaluate_checkpoint.py     Evaluates a single checkpoint against an
                                annotation file; computes precision/recall/F1/
                                mean IoU across confidence operating points.
    run_final_epoch_eval.py    Evaluates final-epoch (epoch 50) checkpoints
                                across all folds.
    compare_best_vs_final.py   Compares best-mAP-checkpoint vs. final-epoch
                                results to quantify checkpoint-selection bias
                                (Section 3.3 of the paper).
    aggregate_kfold_results.py Aggregates per-fold results into the summary
                                table reported in the paper.
    summarize_fixed_best_ap50.py
                                Reproduces fixed-threshold F1, retrospective
                                best F1, and 101-point interpolated AP50.

figures/
    streak_properties_final.py     Figure 3 (aspect ratio, orientation, transit duration)
    temporal_analysis.py           Figure 4 (temporal detection activity)
    correlation_analysis_v1.py     Figure 5 + supplementary correlation matrices
    cluster_analysis_v1.py         Figure 6 (k-means morphological clustering)
    visualise_kfold_results.py     Figure 7 (precision-recall curves)
    qualitative_detection_figure.py Figure 8 (qualitative detection comparison)
```

## Environment

All experiments were run on a CPU-only platform (Intel x86-64, AVX2) with:

- Python 3.8.20
- PyTorch 2.1.0+cpu, TorchVision 0.16.0+cpu
- MMEngine 0.10.4, MMCV 2.1.0, MMDetection 3.3.0 (installed as an editable
  install from commit `44ebd17`; `mmdet.__version__` reports `3.3.0`, so
  this matches the tagged release)
- OpenCV 4.13.0

`requirements.txt` is the authoritative, exact dependency list (verified
against both `pip freeze` and `conda list` from the environment used to
produce the paper's results). `environment.yml` creates a matching conda
environment and installs from it. To reproduce:

```
conda env create -f environment.yml
conda activate streak_det
pip install torch==2.1.0+cpu torchvision==0.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

The PyTorch CPU wheels are installed separately with an explicit index
URL because plain `pip install` does not reliably resolve the `+cpu`
build variant from the default index.

## Usage

1. Download the combined dataset/weights Zenodo deposit (see below).
2. Set `DUSTSTREAK_ROOT` to the project directory containing the dataset,
   checkpoints, and results. If omitted, scripts use the current working
   directory. For training, set `MMDET_TRAIN` to MMDetection's
   `tools/train.py`.
3. Use the cross-validation splits provided in the dataset deposit. To
   construct alternative image-level folds, run
   `python training/prepare_kfold_splits.py`; this is not guaranteed to
   recreate the exact released assignments because the split depends on
   pooled image ordering.
4. Train: `python evaluation/run_kfold.py --model all`
5. Evaluate: `python evaluation/run_final_epoch_eval.py`
6. Reproduce the fixed-threshold/best-F1/AP50 summary:
   `python evaluation/summarize_fixed_best_ap50.py --results-dir <results>`
7. Generate figures: run the individual scripts under `figures/`.

To regenerate the released image products and morphology table from the
unreleased calibration frames and source vector annotations:

```
python preprocessing/preprocess_images.py --help
python analysis/compute_streak_metrics.py --help
```

Both scripts use `DUSTSTREAK_ROOT` (or the current directory) by default and
accept explicit input/output paths as command-line options. The raw flight and
calibration frames are not part of the public deposit.

## Known limitation: image-level cross-validation partitions

`training/prepare_kfold_splits.py` produces the released image-level folds
using the numeric sequence identifiers in `Image_Sequence_<seq_id>.png`.
These identifiers identify images, not RSO transits, so the resulting
partitions do not enforce transit-level separation. Cross-referencing all
transit identifiers against the released folds shows that 98.4% of test
images contain at least one transit represented in the corresponding
training partition, and 98.3% of test annotations belong to a transit
represented in training. This is disclosed in the manuscript's
Limitations section; the reported metrics should be read as a controlled
within-dataset comparison between architectures under a consistent
image-level protocol, not as an estimate of generalisation to unseen
transits.

**Do not re-run `prepare_kfold_splits.py` and expect it to reproduce the
exact fold files released with the dataset** — the split depends on
image ordering during pooling and is not guaranteed to be identical
across runs. Use the fold files provided in the dataset deposit directly
if you need the exact splits used to produce the paper's results.

## Related resources

- Dataset and trained model weights: [Zenodo DOI] — CC BY-NC 4.0.
- Paper: [DOI / venue on publication]

## License

Code released under the Creative Commons Attribution-NonCommercial 4.0
International licence (CC BY-NC 4.0). See `LICENSE`.

## Citation

If you use this code, please cite the associated paper (full citation to
be added on publication).

## Contact

Vithurshan Suthakar — vithurs@my.yorku.ca
