# ═══════════════════════════════════════════════════════════════════════════════
# YOLOX-tiny Config — Astronomical Streak Detection
# MMDetection 3.x format
# Tuned for CPU training with small dataset (224 images)
# ═══════════════════════════════════════════════════════════════════════════════

import os

default_scope = 'mmdet'

# ── Paths ──
PROJECT_ROOT = os.path.abspath(os.environ.get('DUSTSTREAK_ROOT', '.'))
ANNOT_DIR = os.path.abspath(os.environ.get(
    'DUSTSTREAK_ANNOTATION_DIR', os.path.join(PROJECT_ROOT, 'annotations')))
IMAGE_DIR = os.path.abspath(os.environ.get(
    'DUSTSTREAK_IMAGE_DIR', os.path.join(PROJECT_ROOT, 'images')))
WORK_ROOT = os.path.abspath(os.environ.get(
    'DUSTSTREAK_WORK_DIR', os.path.join(PROJECT_ROOT, 'work_dirs')))
PRETRAIN = os.path.abspath(os.environ.get(
    'DUSTSTREAK_YOLOX_PRETRAIN',
    os.path.join(PROJECT_ROOT, 'yolox_tiny_pretrained.pth')))
WORK_DIR = os.path.join(WORK_ROOT, 'yolox_streak')

# ── Settings ──
num_classes     = 1
img_scale       = (640, 640)   # reduced from 1024 — manageable on CPU
batch_size      = 1            # must be 1 on CPU
max_epochs      = 50
num_last_epochs = 10
base_lr         = 0.01 / 64   # scaled for batch size 1

# ── Model ──
model = dict(
    type='YOLOX',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        pad_size_divisor=32,
    ),
    backbone=dict(
        type='CSPDarknet',
        deepen_factor=0.33,    # tiny variant
        widen_factor=0.375,    # tiny variant
    ),
    neck=dict(
        type='YOLOXPAFPN',
        in_channels=[96, 192, 384],
        out_channels=96,
        num_csp_blocks=1,
    ),
    bbox_head=dict(
        type='YOLOXHead',
        num_classes=num_classes,
        in_channels=96,
        feat_channels=96,
    ),
    train_cfg=dict(assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
    test_cfg=dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.65)),
)

# ── Train pipeline ──
# Mosaic disabled — distorts streak geometry and is slow on CPU
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', pad_to_square=True,
         pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(4, 4)),
    dict(type='PackDetInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True,
         pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape',
                    'img_shape', 'scale_factor')),
]

# ── Dataloaders ──
dataset_type = 'CocoDataset'
metainfo     = dict(classes=('streak',))

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=0,              # must be 0 on Windows
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        ann_file=ANNOT_DIR + '/train.json',
        data_prefix=dict(img=IMAGE_DIR + '/'),
        pipeline=train_pipeline,
        filter_cfg=dict(filter_empty_gt=False),
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        ann_file=ANNOT_DIR + '/val.json',
        data_prefix=dict(img=IMAGE_DIR + '/'),
        pipeline=val_pipeline,
        test_mode=True,
    ),
)

test_dataloader = val_dataloader

# ── Evaluator ──
val_evaluator = dict(
    type='CocoMetric',
    ann_file=ANNOT_DIR + '/val.json',
    metric='bbox',
    classwise=True,
)
test_evaluator = val_evaluator

# ── Optimizer ──
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='SGD',
        lr=base_lr,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    ),
    paramwise_cfg=dict(norm_decay_mult=0.0, bias_decay_mult=0.0),
)

# ── LR Schedule ──
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-5,
        by_epoch=False,
        begin=0,
        end=500,
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.05,
        begin=5,
        end=max_epochs - num_last_epochs,
        T_max=max_epochs - num_last_epochs - 5,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
]

# ── Training loop ──
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=5,
)
val_cfg  = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ── Hooks ──
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(
        type='CheckpointHook',
        interval=5,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
    ),
)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49,
    ),
]

# ── Logging ──
vis_backends  = [dict(type='LocalVisBackend')]
visualizer    = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer',
)
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level     = 'INFO'
env_cfg       = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='gloo'),   # gloo backend for CPU on Windows
)

# ── Pretrained weights ──
load_from = PRETRAIN
resume    = False

# ── Output ──
work_dir  = WORK_DIR
