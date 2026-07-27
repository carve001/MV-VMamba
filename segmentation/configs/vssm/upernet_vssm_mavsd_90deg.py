# ============================================================
# VMamba-Small + UPerNet 训练配置：MAVSD 数据集 90° 视角，13 类语义分割
# 继承自 upernet_vssm_4xb4-160k_ade20k-640x640_small.py
# WSL2 训练命令：
#   cd ~/VMamba/segmentation
#   bash tools/dist_train.sh configs/vssm/upernet_vssm_mavsd_90deg.py 1 --work-dir ../work_dirs/mavsd_90deg_small
# ============================================================
custom_imports = dict(
    imports=['mmseg.datasets.uavm'],
    allow_failed_imports=False
)
_base_ = [
    './upernet_vssm_4xb4-160k_ade20k-640x640_small.py'
]

# ============================================================
# 预训练权重：加载 ADE20K 上训练 144k iter 的 VMamba-Small 分割 checkpoint
# 骨干网络权重会被复用，分割头因类别数不同（150→13）会被自动跳过（strict=False）
# ============================================================
load_from = 'checkpoints/upernet_vssm_4xb4-160k_ade20k-512x512_small_iter_144000.pth'

# ============================================================
# 模型修正：13 类（背景 0 + 目标 1-12），显式指定通道和池化尺度
# ============================================================
model = dict(
    backbone=dict(
        pretrained=None,  # 取消 ImageNet 权重加载，改由 load_from 整体加载 ADE20K 预训练权重
    ),
    decode_head=dict(
        in_channels=[96, 192, 384, 768],  # VSSM-Small 四个 stage 的输出通道数
        pool_scales=(2, 3, 6, 8),          # 金字塔池化尺度，去掉 scale=1（对 640x640 输入帮助不大），增加 scale=8（感受野更大）
        num_classes=13,                     # MAVSD 13 类：0=背景，1-12=目标类别
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    auxiliary_head=dict(
        in_channels=384,                    # Stage2 输出通道
        num_classes=13,                     # 与主头保持一致
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4),
    ),
    test_cfg=dict(mode='whole'),            # 全图推理模式
)

# ============================================================
# 数据预处理：通过 data_preprocessor 统一处理 Normalize + Pad
# mean/std 与 ImageNet 预训练一致，Normalize 和 Pad 自动在 PackSegInputs 阶段完成
# ============================================================
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],   # 对应 img_norm_cfg.mean
    std=[58.395, 57.12, 57.375],      # 对应 img_norm_cfg.std
    bgr_to_rgb=True,                   # 对应 to_rgb=True，OpenCV BGR → RGB
    size=(640, 640),                   # 确保输入尺寸一致
    pad_val=0,                         # 图像 padding 值
    seg_pad_val=255,                   # 标注 ignore 填充值
)

# ============================================================
# 数据集配置：使用自定义 UAVMDataset，支持 split 文件、PNG 标注
# 数据根目录为 WSL2 Linux 路径
# ============================================================
dataset_type = 'UAVMDataset'
data_root = '/home/carve/data'

# ============================================================
# 训练 pipeline：与 ConvNeXt 配置等效，保留 Resize、RandomCrop、Flip、PhotoMetricDistortion
# Normalize 和 Pad 可在此 pipeline 中保留，也可由 data_preprocessor 完成。为与成功模型完全一致，保留在此。
# ============================================================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', img_scale=(640, 640), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(640, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='Pad', size=(640, 640), pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

# ============================================================
# 验证 pipeline：固定 640x640，不保持宽高比（与 ConvNeXt 测试配置一致）
# ============================================================
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug',
        img_scale=(640, 640), flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=False),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ]
    )
]

# ============================================================
# DataLoader 配置：使用 UAVMDataset，通过 data_prefix 指定图像和标注子目录
# split 文件内容如：90degree/1028135441_0001_1_91，自动拼接后缀 .png
# ============================================================
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='train', seg_map_path='gt'),
        split='ImageSets/trn_90.txt',
        pipeline=train_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False
    ),
    val=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val_90.txt',
        pipeline=val_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False
    ),
    test=dict(
        type='UAVMDataset',
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='gt'),
        split='ImageSets/val.txt',
        pipeline=val_pipeline,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False
    )
)

# ============================================================
# 训练设置：IterBasedTrainLoop，160k 迭代
# （schedule_160k 已在 _base_ 中定义，此处无需覆盖）
# 优化器：AdamW (lr=6e-5, betas=(0.9,0.999), weight_decay=0.01)
# 学习率调度：Linear warmup (1500 iter) + PolyLR
# 以上均在 _base_ 继承链中设定，无需额外覆盖
# ============================================================