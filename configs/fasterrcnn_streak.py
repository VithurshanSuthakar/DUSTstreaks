# ═══════════════════════════════════════════════════════════════════════════════
# Faster R-CNN Config — Astronomical Streak Detection
# MMDetection 3.x format — anchor-based two-stage detector
# ResNet-50 + FPN backbone, COCO pretrained weights
# GPU training, 500 training images per fold; CPU benchmark inference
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
WORK_DIR = os.path.join(WORK_ROOT, 'fasterrcnn_streak')
PRETRAIN = os.path.abspath(os.environ.get(
    'DUSTSTREAK_FASTER_RCNN_PRETRAIN',
    os.path.join(PROJECT_ROOT, 'faster_rcnn_r50_fpn_pretrained.pth')))

# ── Settings ──
num_classes = 1
img_scale   = (640, 640)
max_epochs  = 50
base_lr     = 5e-4            # standard Faster R-CNN lr scaled for batch 1

# ── Model ──
model = dict(
    type='FasterRCNN',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,        # freeze stem + stage1 — good for small datasets
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(
            type='Pretrained',
            checkpoint='torchvision://resnet50',
        ),
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5,
    ),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[4, 8],              # smaller scales for streak-sized objects
            ratios=[0.1, 0.5, 1.0, 2.0, 10.0],  # wide range including elongated
            strides=[4, 8, 16, 32, 64],
        ),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0],
        ),
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0
        ),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0),
    ),
    roi_head=dict(
        type='StandardRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32],
        ),
        bbox_head=dict(
            type='Shared2FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=num_classes,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2],
            ),
            reg_class_agnostic=False,
            loss_cls=dict(
                type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0
            ),
            loss_bbox=dict(type='L1Loss', loss_weight=1.0),
        ),
    ),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1,
            ),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False,
            ),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        rpn_proposal=dict(
            nms_pre=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0,
        ),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                ignore_iof_thr=-1,
            ),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True,
            ),
            pos_weight=-1,
            debug=False,
        ),
    ),
    test_cfg=dict(
        rpn=dict(
            nms_pre=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0,
        ),
        rcnn=dict(
            score_thr=0.05,
            nms=dict(type='nms', iou_threshold=0.5),
            max_per_img=100,
        ),
    ),
)

# ── Pipelines ──
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    #dict(type='RandomRotate', prob=0.5, angle=180),   # ← add here
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(4, 4)),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(
        type='Pad',
        pad_to_square=True,
        pad_val=dict(img=(114.0, 114.0, 114.0)),
    ),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'),
    ),
]

# ── Dataloaders ──
dataset_type = 'CocoDataset'
metainfo     = dict(classes=('streak',))

train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        ann_file=ANNOT_DIR + '/train.json',
        data_prefix=dict(img=IMAGE_DIR + '/'),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=train_pipeline,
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
        pipeline=test_pipeline,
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

# ── Optimizer — SGD with momentum ──
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=base_lr, momentum=0.9, weight_decay=0.0001),
    paramwise_cfg=dict(norm_decay_mult=0.0, bias_decay_mult=0.0),
)

# ── LR Schedule ──
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=500,             # warmup for first 500 iters
    ),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[35, 45],
        gamma=0.1,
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
    dist_cfg=dict(backend='gloo'),
)

# ── Pretrained weights ──
load_from = PRETRAIN
resume    = False
work_dir  = WORK_DIR
