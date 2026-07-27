# ============================================================
# CCM ablation: DualBranchNet with ConvNeXt-Tiny backbone
# (use_ccm=True, use_global_branch=False, use_local_branch=True)
# VMamba + ConvNeXt-Tiny dual-branch, CCM with local branch only.
# Replaces ResNet-18 with ConvNeXt-Tiny to verify whether a
# stronger CNN backbone improves local completion gain.
# ConvNeXt-Tiny channels: [96, 192, 384, 768] — matches VSSM-Small.
#
# Expected split format (same as all-angle config):
#   Each line: "{angle}/{scene_id}"   e.g. "90degree/1028135441_0001_1_91"
#   Mixed angles in trn.txt / val.txt.
# ============================================================

custom_imports = dict(
    imports=['model', 'ccm_net', 'mmseg.datasets.uavm'],
    allow_failed_imports=False
)

# ==================== pretrained weights ====================
load_from = '../checkpoints/upernet_vssm_4xb4-160k_ade20k-512x512_small_iter_144000.pth'

# ==================== model (DualBranchNet, ConvNeXt-Tiny, local branch only) ====================
model = dict(
    type='DualBranchNet',
    use_ccm=True,
    use_global_branch=False,
    use_local_branch=True,
    cnn_type='convnext_tiny',
    backbone=dict(
        type='MM_VSSM',
        pretrained=None,
        out_indices=(0, 1, 2, 3),
        dims=96,
        depths=(2, 2, 27, 2),
        ssm_d_state=16,
        ssm_dt_rank='auto',
        ssm_ratio=2.0,
        mlp_ratio=0.0,
        downsample_version='v1',
        patchembed_version='v1',
    ),
    decode_head=dict(
        type='UPerHead',
        in_channels=[96, 192, 384, 768],
        in_index=[0, 1, 2, 3],
        pool_scales=(2, 3, 6, 8),
        channels=512,
        dropout_ratio=0.1,
        num_classes=13,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=384,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=13,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4),
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# ==================== data preprocessor ====================
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    size=(640, 640),
    pad_val=0,
    seg_pad_val=255,
)

# ==================== train pipeline ====================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(640, 640), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(640, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

# ==================== val pipeline ====================
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# ==================== DataLoader ====================
data_root = '/home/carve/data'

train_dataloader = dict(
    batch_size=1,  # ConvNeXt-Tiny params > ResNet-18; bs=1 for 3090 24GB
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='train', seg_map_path='gt'),
        split='ImageSets/trn.txt',
        pipeline=train_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val.txt',
        pipeline=val_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val.txt',
        pipeline=val_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
    )
)

# ==================== evaluation ====================
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

# ==================== train schedule ====================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=160000, val_interval=16000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ==================== optimizer ====================
optim_wrapper = dict(
    clip_grad=dict(max_norm=1.0),
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    optimizer=dict(
        type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.),
        }
    )
)

# ==================== lr schedule ====================
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=False, begin=1500, end=160000),
]

# ==================== logging ====================
log_processor = dict(by_epoch=False)
log_level = 'INFO'

# ==================== default hooks ====================
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=8000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

# ==================== runtime ====================
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
randomness = dict(seed=42)
