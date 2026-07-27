# ============================================================
# 多视角特征级融合 (Feature-level Fusion)：VMamba-Small + UPerNet
# 基于 E3 实验版 (upernet_vssm_mavsd_90deg_lr1e4.py)
#
# 与早融合 (early fusion) 的区别：
#   - 早融合：4 视角 → 12ch 图像 → backbone(in_chans=12) → decode
#   - 特征融合：4 视角 → backbone(in_chans=3) each → fuse features → decode
#
# 数据加载流程：
#   1. UAVMMultiViewDataset (multi_view_mode='feature') 加载 4 视角，
#      拼接为 (H,W,12) numpy 作为 'img'（兼容标准 pipeline），
#      同时保存 'img_list' = list of 4 × (H,W,3) 供参考。
#   2. pipeline 变换 (H,W,12) numpy → PackSegInputs → tensor (12,H,W)
#   3. data_preprocessor 对 12 通道归一化
#   4. MultiViewEncoderDecoder.extract_feat() 接收 (B,12,H,W)：
#        a) torch.chunk → 4 × (B,3,H,W)     # 拆回 4 个视角
#        b) backbone(in_chans=3) each      # 共享 backbone 提取特征
#        c) concat + 1×1 conv per scale   # 特征拼接 + 投影降维
#        d) → fused feature pyramid → decode_head / auxiliary_head
#
# 优势：
#   - backbone in_chans=3，与 ImageNet 预训练权重完全兼容
#   - 每视角独立提取特征，保留视角特异性
#   - 特征级融合比早融合更灵活，便于后续替换为 CCM 等注意力融合
#
# CCM 扩展接口：
#   在 MultiViewEncoderDecoder._fuse_features() 中，当前使用
#   torch.cat + 1×1 conv。后续可将此步骤替换为 Cross-Correlation
#   Module (CCM)，无需修改数据流和其余模型结构。
# ============================================================

# 注册自定义模块（必须在配置解析前导入）
custom_imports = dict(
    imports=[
        'mmseg_bak.datasets.uavm_multiview',  # UAVMMultiViewDataset
        'multi_view_model',                     # MultiViewEncoderDecoder
    ],
    allow_failed_imports=False
)

# ==================== 预训练权重 ====================
# backbone in_chans=3，与 ImageNet 预训练权重形状完全匹配，
# 无需 checkpoint expansion。load_from 直接加载全部权重。
load_from = '../checkpoints/upernet_vssm_4xb4-160k_ade20k-512x512_small_iter_144000.pth'

# ==================== 模型 ====================
model = dict(
    type='MultiViewEncoderDecoder',   # ★ 特征级融合：拆 12ch → 4×3ch → backbone → fuse
    fusion_project=True,              # ★ 1×1 conv 投影融合特征
    num_views=4,
    backbone=dict(
        type='MM_VSSM',
        pretrained=None,              # ★ 避免与 load_from 二次加载冲突
        # in_chans=3 为默认值，无需显式指定（与预训练权重完全兼容）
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
        in_channels=[96, 192, 384, 768],  # 融合后通道数不变（1×1 conv 投影）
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
# Pipeline 输出 12ch tensor，data_preprocessor 按 12 通道归一化。
# PIL 加载的图像为 RGB 格式，bgr_to_rgb=False 避免错误反转。
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53] * 4,     # 12 通道均值
    std=[58.395, 57.12, 57.375] * 4,        # 12 通道标准差
    bgr_to_rgb=False,                        # ★ PIL 加载即为 RGB
    size=(640, 640),
    pad_val=0,
    seg_pad_val=255,
)

# ==================== 训练 pipeline ====================
# UAVMMultiViewDataset.prepare_data() 已完成：
#   - 加载 4 视角 → 拼接为 (H,W,12) numpy uint8
#   - 加载标注 → (H,W) numpy int
# 因此 pipeline 无需 LoadImageFromFile / LoadAnnotations。
# 数据集内部 _filter_pipeline() 自动过滤这些 transform。
#
# 注意：PhotoMetricDistortion 内部使用 HSV 颜色空间转换（cv2.cvtColor），
# 仅支持 3 通道输入。12 通道图像通过时会报错。如需色彩增强，
# 可在数据集 prepare_data() 中逐视角施加后再拼接。当前已注释。
train_pipeline = [
    dict(type='RandomResize', scale=(640, 640), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(640, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PhotoMetricDistortion'),   # 仅支持 3ch，12ch 会崩溃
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
    batch_size=1,                # ★ 12ch 显存占用高，batch_size=1
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='UAVMMultiViewDataset',
        data_root=data_root,
        data_prefix=dict(img_path='train', seg_map_path='gt'),
        split='ImageSets/trn.txt',
        multi_view_mode='feature',  # ★ 特征融合模式：12ch img + img_list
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
        multi_view_mode='feature',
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
        multi_view_mode='feature',
        pipeline=val_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
    )
)

# ==================== 评估（与 E3 一致） ====================
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

# ==================== 训练策略（与 E3 一致） ====================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=160000, val_interval=16000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ==================== 优化器（★ 混合精度，参数与 E3 一致） ====================
optim_wrapper = dict(
    type='AmpOptimWrapper',
    loss_scale='dynamic',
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
