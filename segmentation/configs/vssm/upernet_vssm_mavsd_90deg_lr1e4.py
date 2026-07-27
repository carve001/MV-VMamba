# ============================================================
# E3 实验版：VMamba-Small + UPerNet, bs=2, lr=1e-4, MAVSD 13 类语义分割
# 基于 E2 (bs4, lr=6e-5)，仅改学习率和 batch size
# 独立配置，不依赖 _base_，完全兼容 mmseg 1.2.2
# 加速项：混合精度训练 (AMP) + 数据加载线程数增加
# ============================================================

# 注册自定义 UAVMDataset（必须在配置解析前导入）
custom_imports = dict(
    imports=['mmseg.datasets.uavm'],
    allow_failed_imports=False
)

# ==================== 预训练权重 ====================
load_from = '../checkpoints/upernet_vssm_4xb4-160k_ade20k-512x512_small_iter_144000.pth'

# ==================== 模型 ====================
model = dict(
    type='EncoderDecoder',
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

# ==================== 数据预处理（统一处理 Normalize + Pad） ====================
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    size=(640, 640),
    pad_val=0,
    seg_pad_val=255,
)

# ==================== 训练 pipeline（mmseg 1.x 格式） ====================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(640, 640), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(640, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

# ==================== 验证 pipeline（mmseg 1.x 格式） ====================
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# ==================== DataLoader（mmseg 1.x 格式） ====================
data_root = '/home/carve/data'

train_dataloader = dict(
    batch_size=2,
    num_workers=4,               # ★ 增加到 4，加快数据加载
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='train', seg_map_path='gt'),
        split='ImageSets/trn_90.txt',
        pipeline=train_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,               # ★ 增加到 4
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val_90.txt',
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

# ==================== 评估 ====================
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

# ==================== 训练策略 ====================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=160000, val_interval=16000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ==================== 优化器（★ 启用混合精度训练） ====================
optim_wrapper = dict(
    type='AmpOptimWrapper',      # ★ 使用混合精度优化器
    loss_scale='dynamic',        # ★ 动态损失缩放
    optimizer=dict(
        type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.),
        }
    )
)

# ==================== 学习率调度 ====================
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=False, begin=1500, end=160000),
]

# ==================== 日志 ====================
log_processor = dict(by_epoch=False)
log_level = 'INFO'

# ==================== 默认钩子 ====================
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=8000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

# ==================== 运行时 ====================
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
randomness = dict(seed=42)

load_from = '../work_dirs/mavsd_90deg_lr1e4/iter_72000.pth'
resume = False
