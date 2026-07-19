@echo off
REM ============================================================================
REM  quick_eval_existing.bat
REM  =======================
REM  Evaluates the EXISTING four trained checkpoints (from your original
REM  train/val split) on the current val.json. Gives you precision/recall/F1/
REM  mean-IoU results TODAY while the full k-fold runs over the coming days.
REM
REM  NOTE: Because the best checkpoint was selected based on val mAP, these
REM  metrics are optimistic (val was seen during checkpoint selection).
REM  Treat these as indicative only; the k-fold results are the publishable ones.
REM
REM  Run from the code-repository root (streak_det env activated):
REM      evaluation\quick_eval_existing.bat
REM ============================================================================

setlocal

IF DEFINED DUSTSTREAK_ROOT (SET "ROOT=%DUSTSTREAK_ROOT%") ELSE (SET "ROOT=%CD%")
SET ANNOT=%ROOT%\annotations\val.json
SET IMG_DIR=%ROOT%\images
SET KFOLD=%~dp0
SET WORK=%ROOT%\work_dirs
SET CONFIG_DIR=%~dp0..\configs

REM ── Model configs and checkpoint directories ──────────────────────────────────
REM Adjust checkpoint filenames if yours differ (e.g. epoch_45 instead of epoch_50)
SET CFG_YOLOX=%CONFIG_DIR%\yolox_streak.py
SET CFG_RETINA=%CONFIG_DIR%\retinanet_streak.py
SET CFG_FCOS=%CONFIG_DIR%\fcos_streak.py
SET CFG_FRCNN=%CONFIG_DIR%\fasterrcnn_streak.py

SET CKPT_YOLOX=%WORK%\yolox_streak\best_coco_bbox_mAP_epoch_20.pth
SET CKPT_RETINA=%WORK%\retinanet_streak\best_coco_bbox_mAP_epoch_50.pth
SET CKPT_FCOS=%WORK%\fcos_streak\best_coco_bbox_mAP_epoch_50.pth
SET CKPT_FRCNN=%WORK%\fasterrcnn_streak\best_coco_bbox_mAP_epoch_10.pth

REM ── Verify files exist before starting ───────────────────────────────────────
echo Checking files ...
SET ABORT=0

IF NOT EXIST "%CFG_YOLOX%"   ( echo [MISSING] %CFG_YOLOX%   & SET ABORT=1 )
IF NOT EXIST "%CFG_RETINA%"  ( echo [MISSING] %CFG_RETINA%  & SET ABORT=1 )
IF NOT EXIST "%CFG_FCOS%"    ( echo [MISSING] %CFG_FCOS%    & SET ABORT=1 )
IF NOT EXIST "%CFG_FRCNN%"   ( echo [MISSING] %CFG_FRCNN%   & SET ABORT=1 )

IF NOT EXIST "%CKPT_YOLOX%"  ( echo [MISSING] %CKPT_YOLOX%  & SET ABORT=1 )
IF NOT EXIST "%CKPT_RETINA%" ( echo [MISSING] %CKPT_RETINA% & SET ABORT=1 )
IF NOT EXIST "%CKPT_FCOS%"   ( echo [MISSING] %CKPT_FCOS%   & SET ABORT=1 )
IF NOT EXIST "%CKPT_FRCNN%"  ( echo [MISSING] %CKPT_FRCNN%  & SET ABORT=1 )

IF NOT EXIST "%ANNOT%"       ( echo [MISSING] %ANNOT%        & SET ABORT=1 )
IF NOT EXIST "%IMG_DIR%"     ( echo [MISSING] %IMG_DIR%      & SET ABORT=1 )

IF "%ABORT%"=="1" (
    echo.
    echo Fix the missing files above, then re-run.
    exit /b 1
)
echo All files found. Starting evaluation ...
echo.

mkdir "%KFOLD%\results_quick" 2>nul

echo ── [1/4] YOLOX-tiny  (epoch 20^) ─────────────────────────────────
python "%KFOLD%\evaluate_checkpoint.py" ^
    --config  "%CFG_YOLOX%"  ^
    --ckpt    "%CKPT_YOLOX%" ^
    --ann     "%ANNOT%"      ^
    --img-dir "%IMG_DIR%"    ^
    --out     "%KFOLD%\results_quick\yolox_val.json"
IF ERRORLEVEL 1 ( echo [ERROR] YOLOX evaluation failed. & exit /b 1 )

echo.
echo ── [2/4] RetinaNet  (epoch 50^) ──────────────────────────────────
python "%KFOLD%\evaluate_checkpoint.py" ^
    --config  "%CFG_RETINA%"  ^
    --ckpt    "%CKPT_RETINA%" ^
    --ann     "%ANNOT%"       ^
    --img-dir "%IMG_DIR%"     ^
    --out     "%KFOLD%\results_quick\retinanet_val.json"
IF ERRORLEVEL 1 ( echo [ERROR] RetinaNet evaluation failed. & exit /b 1 )

echo.
echo ── [3/4] FCOS  (epoch 50^) ───────────────────────────────────────
python "%KFOLD%\evaluate_checkpoint.py" ^
    --config  "%CFG_FCOS%"  ^
    --ckpt    "%CKPT_FCOS%" ^
    --ann     "%ANNOT%"     ^
    --img-dir "%IMG_DIR%"   ^
    --out     "%KFOLD%\results_quick\fcos_val.json"
IF ERRORLEVEL 1 ( echo [ERROR] FCOS evaluation failed. & exit /b 1 )

echo.
echo ── [4/4] Faster R-CNN  (epoch 10^) ──────────────────────────────
python "%KFOLD%\evaluate_checkpoint.py" ^
    --config  "%CFG_FRCNN%"  ^
    --ckpt    "%CKPT_FRCNN%" ^
    --ann     "%ANNOT%"      ^
    --img-dir "%IMG_DIR%"    ^
    --out     "%KFOLD%\results_quick\fasterrcnn_val.json"
IF ERRORLEVEL 1 ( echo [ERROR] Faster R-CNN evaluation failed. & exit /b 1 )

echo.
echo ── Summary ───────────────────────────────────────────────────────
python "%KFOLD%\summarise_quick_eval.py"
