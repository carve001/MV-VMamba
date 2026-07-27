# ============================================================
# 多视角早融合 (Early Fusion)：VMamba-Small + UPerNet
# 基于 E3 实验版 (upernet_vssm_mavsd_90deg_lr1e4.py)
#
# 数据加载流程：
#   1. UAVMMultiViewDataset 读取 split 文件（如 'ImageSets/trn.txt'），
#      每行格式 "90degree/xxx" → 扩展为 4 个视角路径
#        {data_root}/train/30degree/xxx.png
#        {data_root}/train/45degree/xxx.png
#        {data_root}/train/60degree/xxx.png
#        {data_root}/train/90degree/xxx.png
#   2. prepare_data() 用 PIL 加载四张图，沿通道轴拼接为 (H,W,12) numpy 数组
#   3. 标注使用 90° 视角的 gt（四个视角共享同一标注）
#   4. pipeline 只含增强变换（无需 LoadImageFromFile/LoadAnnotations）
#   5. backbone 第一层 patch_embed 的 in_chans=12，接受 12 通道输入
#   6. 预训练权重第一层形状不匹配，mmengine 自动跳过该层（随机初始化）
# ============================================================

# 注册自定义 UAVMMultiViewDataset（必须在配置解析前导入）
custom_imports = dict(
    imports=['mmseg_bak.datasets.uavm_multiview'],
    allow_failed_imports=False
)

# ==================== 预训练权重 ====================
# 注意：预训练 checkpoint 的 backbone.patch_embed.proj.weight 形状为
# [96, 3, k, k]，而本模型为 [96, 12, k, k]。mmengine 加载时自动跳过
# 形状不匹配的键（打印 warning），第一层卷积将随机初始化。
# backbone.pretrained=None 避免 mmseg 内部的二次 pretrained 加载尝试。
load_from = '../checkpoints/upernet_vssm_4xb4-160k_ade20k-512x512_small_iter_144000.pth'

# ==================== 模型 ====================
model = dict(
    type='EncoderDecoder',
    backbone=dict(
        type='MM_VSSM',
        pretrained=None,            # ★ 设为 None，避免与 load_from 冲突
        in_chans=12,                # ★ 12 通道输入（4 视角 × 3 通道 RGB）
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

# ==================== 数据预处理（12 通道 normalisation） ====================
# 将 ImageNet 3 通道 mean/std 重复 4 次以匹配 12 通道。
# PIL 加载的图像为 RGB 格式，bgr_to_rgb=False 避免错误的通道反转。
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53] * 4,     # 12 通道均值
    std=[58.395, 57.12, 57.375] * 4,        # 12 通道标准差
    bgr_to_rgb=False,                        # ★ PIL 加载即为 RGB，无需转换
    size=(640, 640),
    pad_val=0,
    seg_pad_val=255,
)

# ==================== 训练 pipeline ====================
# UAVMMultiViewDataset.prepare_data() 已完成以下操作：
#   - 加载 4 视角图像 → 拼接为 (H,W,12) numpy uint8
#   - 加载标注图 (H,W) numpy int
# 因此 pipeline 只需包含数据增强和打包操作。
# 数据集内部的 _filter_pipeline() 会自动过滤掉 LoadImageFromFile 和
# LoadAnnotations（如果 pipeline 中包含它们），确保不会重复加载。
#
# 注意：已移除 PhotoMetricDistortion，因为其内部 HSV 颜色空间转换
# 仅支持 3 通道图像，12 通道输入会报错。如需色彩增强，可在数据集
# prepare_data() 中逐视角施加（参见 mmseg/datasets/uavm_multiview.py
# 中 LoadMultiViewImageFromFile 的 apply_photometric 实现）。
train_pipeline = [
    dict(type='RandomResize', scale=(640, 640), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(640, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackSegInputs'),
]

# ==================== 验证 pipeline ====================
val_pipeline = [
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='PackSegInputs'),
]

# ==================== DataLoader ====================
data_root = '/home/carve/data'

train_dataloader = dict(
    batch_size=1,                # ★ 12ch 显存占用约 4 倍，batch_size 降为 1
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='UAVMMultiViewDataset',
        data_root=data_root,
        data_prefix=dict(img_path='train', seg_map_path='gt'),
        split='ImageSets/trn.txt',
        multi_view_mode='early',  # ★ 早融合模式：4 视角 → 12ch numpy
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
        type='UAVMMultiViewDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val.txt',
        multi_view_mode='early',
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
        type='UAVMMultiViewDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val.txt',
        multi_view_mode='early',
        pipeline=val_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
    )
)

# ==================== 评估 ====================
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

# ==================== 训练策略（与 E3 一致） ====================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=160000, val_interval=16000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ==================== 优化器（★ 混合精度训练，参数与 E3 一致） ====================
optim_wrapper = dict(
    type='AmpOptimWrapper',      # ★ 混合精度优化器，减少显存占用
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

# ==================== 学习率调度（与 E3 一致） ====================
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=False, begin=1500, end=160000),
]

# ==================== 日志（与 E3 一致） ====================
log_processor = dict(by_epoch=False)
log_level = 'INFO'

# ==================== 默认钩子（与 E3 一致） ====================
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=8000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

# ==================== 运行时（与 E3 一致） ====================
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
randomness = dict(seed=42)
