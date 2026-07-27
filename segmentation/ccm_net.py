"""
Dual-Branch Semantic Segmentation Network with Cooperative Completion Module.

Architecture
------------
  Input (B, 3, H, W)
       |
   ┌───┴────┐
   │        │
  VSSM   ResNet-18
  (VMamba)  (CNN)
   │        │
   │   [1×1 Proj]  ── match channels to VSSM
   │        │
   └───┬────┘
       │
  ┌────┴────┐
  │  CCM ×4 │   (or concat fusion when use_ccm=False)
  └────┬────┘
       │
  UPerHead / FCNHead
       │
  Segmentation output

CCM (Cooperative Completion Module)
  - Global branch: Window-based Multi-head Self-Attention on CNN features
  - Local branch:  Conv2d+BN+ReLU on VSS features
  - Fusion: concat + 1×1 conv

Compatible with mmseg 1.2.2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

from mmseg.registry import MODELS
from mmseg.models.segmentors import EncoderDecoder


# ═══════════════════════════════════════════════════════════════════════════
# Window-based Multi-head Self-Attention (W-MSA)
# ═══════════════════════════════════════════════════════════════════════════

class WindowMSA(nn.Module):
    """Window-based Multi-head Self-Attention.

    Partitions the feature map into non-overlapping windows of size
    ``window_size × window_size`` and applies multi-head self-attention
    within each window independently.

    Args:
        dim (int): Number of input channels.
        window_size (int): Window size (default 8).
        num_heads (int): Number of attention heads.  Defaults to
            ``dim // 32`` (clamped to at least 1).
    """

    def __init__(self, dim: int, window_size: int = 8, num_heads: int = None):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        if num_heads is None:
            num_heads = max(dim // 32, 1)
        self.num_heads = num_heads
        assert dim % num_heads == 0, \
            f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ws = self.window_size

        # ── pad to make H, W divisible by window_size ──
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, Hp, Wp = x.shape

        num_wh = Hp // ws
        num_ww = Wp // ws
        num_windows = num_wh * num_ww

        # ── partition into windows ──
        # (B, C, Hp, Wp) → (B, C, nWh, ws, nWw, ws)
        x = x.view(B, C, num_wh, ws, num_ww, ws)
        # → (B, nWh, nWw, ws, ws, C)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        # → (B * nWh * nWw, ws*ws, C)
        x = x.view(B * num_windows, ws * ws, C)

        # ── multi-head self-attention ──
        qkv = self.qkv(x).view(B * num_windows, ws * ws, 3, self.num_heads,
                                self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*nW, nH, L, hD)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B * num_windows, ws * ws, C)

        x = self.proj(x)

        # ── reverse window partition ──
        # (B*nW, ws*ws, C) → (B, nWh, nWw, ws, ws, C)
        x = x.view(B, num_wh, num_ww, ws, ws, C)
        # → (B, C, nWh, ws, nWw, ws)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        # → (B, C, Hp, Wp)
        x = x.view(B, C, Hp, Wp)

        # ── remove padding ──
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :H, :W]

        return x


# ═══════════════════════════════════════════════════════════════════════════
# Cooperative Completion Module (CCM)
# ═══════════════════════════════════════════════════════════════════════════

class CCMModule(nn.Module):
    """Cooperative Completion Module.

    Fuses a CNN feature map (global context via W-MSA) and a VSS feature
    map (local detail via convolution), then merges them via concatenation
    and a 1×1 convolution.

    Args:
        channels (int): Number of input / output channels.
        window_size (int): Window size for W-MSA (default 8).
    """

    def __init__(self, channels: int, window_size: int = 8,
                 use_global: bool = True, use_local: bool = True):
        super().__init__()
        self.use_global = use_global
        self.use_local = use_local

        if self.use_global:
            self.global_branch = WindowMSA(channels, window_size)
        if self.use_local:
            self.local_branch = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                           bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
        # Concat → project back to original channels
        self.fusion = nn.Conv2d(channels * 2, channels, kernel_size=1,
                                bias=False)

    def forward(self, cnn_feat: torch.Tensor,
                vss_feat: torch.Tensor) -> torch.Tensor:
        """Fuse CNN and VSS features.

        Args:
            cnn_feat (Tensor): (B, C, H, W) from CNN backbone (after proj).
            vss_feat (Tensor): (B, C, H, W) from VSSM backbone.

        Returns:
            Tensor: (B, C, H, W) fused feature map.
        """
        # Global branch: W-MSA on CNN features (zero if disabled)
        if self.use_global:
            global_out = self.global_branch(cnn_feat)
        else:
            global_out = torch.zeros_like(cnn_feat)

        # Local branch: 3×3 conv on VSS features (zero if disabled)
        if self.use_local:
            local_out = self.local_branch(vss_feat)
        else:
            local_out = torch.zeros_like(vss_feat)

        # If both branches are disabled, passthrough VSS features directly
        if not self.use_global and not self.use_local:
            return vss_feat

        fused = self.fusion(torch.cat([global_out, local_out], dim=1))
        return fused


# ═══════════════════════════════════════════════════════════════════════════
# View-Aware Enhancement Module (VAEM)
# ═══════════════════════════════════════════════════════════════════════════

class VAEM(nn.Module):
    """视角感知增强模块 (View-Aware Enhancement Module)

    通过多尺度感受野模拟不同视角下的互补信息，增强目标物种的关键形态特征感知。

    - ``branch_30`` (3×3 conv): 模拟 30° 倾斜视角 —— 捕获侧面轮廓细节。
    - ``branch_60`` (5×5 conv): 模拟 60° 过渡视角 —— 在倾斜与俯视间起桥接作用。
    - ``branch_90`` (7×7 conv): 模拟 90° 俯视视角 —— 捕获冠层分布全局信息。
    - ``channel_att``: 通道注意力自适应加权，依据输入内容动态调整三个视角的贡献。
    - 残差连接确保模块稳定训练，至少保留原始特征。

    Args:
        in_channels (int): 输入通道数。
    """

    def __init__(self, in_channels):
        super().__init__()
        # 三个并行卷积分支，模拟不同视角
        self.branch_30 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
        )
        self.branch_60 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 5, padding=2, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
        )
        self.branch_90 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 7, padding=3, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
        )
        # 通道注意力自适应加权
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 3 // 4, in_channels // 8, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, 3, 1, bias=False),
            nn.Softmax(dim=1)
        )
        # 输出投影
        self.out_proj = nn.Sequential(
            nn.Conv2d(in_channels * 3 // 4, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        f30 = self.branch_30(x)
        f60 = self.branch_60(x)
        f90 = self.branch_90(x)
        fused = torch.cat([f30, f60, f90], dim=1)
        att = self.channel_att(fused)
        att = att.repeat(1, fused.shape[1] // 3, 1, 1)
        fused = fused * att
        out = self.out_proj(fused)
        return out + x  # 残差连接


# ═══════════════════════════════════════════════════════════════════════════
# ResNet-18 Backbone (4-stage feature extractor)
# ═══════════════════════════════════════════════════════════════════════════

class ResNet18Backbone(nn.Module):
    """ResNet-18 adapted to output 4 stage features for dual-branch fusion.

    Output strides: 4, 8, 16, 32  (aligned with VMamba out_indices 0-3).
    Output channels: 64, 128, 256, 512.

    Weights are loaded from torchvision's ImageNet-pretrained ResNet-18.
    """

    def __init__(self):
        super().__init__()
        import torchvision.models as tv_models

        # Load pretrained ResNet-18 (compatible with torchvision ≥0.13 and <0.13)
        try:
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1
            resnet = tv_models.resnet18(weights=weights)
        except AttributeError:
            resnet = tv_models.resnet18(pretrained=True)

        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1 = resnet.layer1   # out:  64 ch, stride  4
        self.layer2 = resnet.layer2   # out: 128 ch, stride  8
        self.layer3 = resnet.layer3   # out: 256 ch, stride 16
        self.layer4 = resnet.layer4   # out: 512 ch, stride 32

        # Freeze BatchNorm stats (recommended for transfer learning)
        self._freeze_bn()

    def _freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        f0 = self.layer1(x)
        f1 = self.layer2(f0)
        f2 = self.layer3(f1)
        f3 = self.layer4(f2)
        return f0, f1, f2, f3


# ═══════════════════════════════════════════════════════════════════════════
# ConvNeXt-Tiny Backbone (4-stage feature extractor)
# ═══════════════════════════════════════════════════════════════════════════

class ConvNeXtTinyBackbone(nn.Module):
    """ConvNeXt-Tiny adapted to output 4 stage features for dual-branch fusion.

    Output strides: 4, 8, 16, 32  (aligned with VMamba out_indices 0-3).
    Output channels: 96, 192, 384, 768  (matches VMamba-Small exactly).

    Torchvision ConvNeXt-Tiny ``model.features`` layout (flat Sequential):

        index  content                        stride   channels
        ─────  ─────────────────────────────  ──────   ────────
        0      Stem: Conv2d(k4,s4) + LN2d    4         96
        1      Stage1: 3× CNBlocks           4         96
        2      Down1→2: LN2d + Conv2d(k2,s2) 8        192
        3      Stage2: 3× CNBlocks           8        192
        4      Down2→3: LN2d + Conv2d(k2,s2) 16       384
        5      Stage3: 9× CNBlocks           16       384
        6      Down3→4: LN2d + Conv2d(k2,s2) 32       768
        7      Stage4: 3× CNBlocks           32       768

    We group downsample + blocks into each stage so that the four
    outputs match VMamba strides (4,8,16,32) and channels (96,192,384,768).
    """

    def __init__(self):
        super().__init__()
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        feats = model.features  # nn.Sequential of 8 sub-modules

        # ── Stem: Conv2d(k4,s4) + LayerNorm → stride 4, 96ch ──
        self.stem = feats[0]

        # ── Stage 1: CNBlocks (stride 4, 96ch) ──
        self.stage1 = feats[1]

        # ── Stage 2: Downsample(96→192) + CNBlocks (stride 8, 192ch) ──
        self.stage2 = nn.Sequential(feats[2], feats[3])

        # ── Stage 3: Downsample(192→384) + CNBlocks (stride 16, 384ch) ──
        self.stage3 = nn.Sequential(feats[4], feats[5])

        # ── Stage 4: Downsample(384→768) + CNBlocks (stride 32, 768ch) ──
        self.stage4 = nn.Sequential(feats[6], feats[7])

        # ConvNeXt-Tiny uses LayerNorm (not BatchNorm) → no BN freezing needed.
        # LN is deterministic regardless of train/eval mode.

    def forward(self, x):
        """Return 4 feature maps at strides (4, 8, 16, 32).

        Returns
        -------
        tuple[Tensor, ...]
            (f0, f1, f2, f3) with channels (96, 192, 384, 768).
        """
        x = self.stem(x)       # stride 4,  96 ch
        f0 = self.stage1(x)    # stride 4,  96 ch
        f1 = self.stage2(f0)   # stride 8, 192 ch
        f2 = self.stage3(f1)   # stride 16, 384 ch
        f3 = self.stage4(f2)   # stride 32, 768 ch
        return (f0, f1, f2, f3)


# ═══════════════════════════════════════════════════════════════════════════
# Dual-Branch Network
# ═══════════════════════════════════════════════════════════════════════════

@MODELS.register_module()
class DualBranchNet(EncoderDecoder):
    """Dual-branch segmentation network with VMamba + ResNet-18 encoders.

    The VSSM (VMamba) backbone serves as the primary encoder; ResNet-18
    provides complementary CNN features.  The two streams are fused via
    Cooperative Completion Modules (CCM) or simple concatenation.

    Args:
        use_ccm (bool): If True, use CCMModule for fusion at each scale.
            If False, concatenate features and project with 1×1 conv.
            Default: True.
        use_global_branch (bool): Enable W-MSA global branch in CCM.
            Default: True.
        use_local_branch (bool): Enable conv local branch in CCM.
            Default: True.
        use_vaem (bool): If True, apply View-Aware Enhancement Module
            after CCM fusion at each scale.  Default: False.
        cnn_type (str): CNN backbone type ('resnet18' or 'convnext_tiny').
            Default: 'resnet18'.
        **kwargs: Forwarded to :class:`EncoderDecoder` (backbone config,
            decode_head, auxiliary_head, etc.).
    """

    # VSSM channel progression (small variant)
    VSS_CHANNELS = [96, 192, 384, 768]

    # CNN channel progression lookup (populated in __init__)
    CNN_CHANNELS_MAP = {
        'resnet18':       [64,  128, 256, 512],
        'convnext_tiny':  [96,  192, 384, 768],
    }

    def __init__(self, use_ccm: bool = True,
                 use_global_branch: bool = True,
                 use_local_branch: bool = True,
                 use_vaem: bool = False,
                 cnn_type: str = 'resnet18',
                 **kwargs):
        self.use_ccm = use_ccm
        self.use_global_branch = use_global_branch
        self.use_local_branch = use_local_branch
        self.use_vaem = use_vaem
        self.cnn_type = cnn_type

        # Validate and store CNN channel array
        if cnn_type not in self.CNN_CHANNELS_MAP:
            raise ValueError(
                f"Unsupported cnn_type='{cnn_type}'. "
                f"Choose from {list(self.CNN_CHANNELS_MAP.keys())}.")
        self.cnn_channels = self.CNN_CHANNELS_MAP[cnn_type]

        # EncoderDecoder.__init__ builds self.backbone (VSSM),
        # self.decode_head, self.auxiliary_head from kwargs.
        super().__init__(**kwargs)

        # Build the CNN branch on top of the already-built VSSM backbone
        self._build_cnn_branch()

    # ── CNN branch construction ───────────────────────────────────────

    def _build_cnn_branch(self):
        """Create CNN backbone, channel projections, and CCM / fusion
        modules.  All are registered as sub-modules for proper device
        placement and checkpointing."""
        # ── Select CNN backbone + set channel array explicitly ──
        if self.cnn_type == 'resnet18':
            self.cnn_backbone = ResNet18Backbone()
            self.cnn_channels = [64, 128, 256, 512]
        elif self.cnn_type == 'convnext_tiny':
            self.cnn_backbone = ConvNeXtTinyBackbone()
            self.cnn_channels = [96, 192, 384, 768]
        else:
            raise ValueError(f"Unknown cnn_type: {self.cnn_type}")

        # 1×1 convs to lift CNN channels → VSSM channels
        self.cnn_projs = nn.ModuleList([
            nn.Conv2d(c_cnn, c_vss, kernel_size=1, bias=False)
            for c_cnn, c_vss in zip(self.cnn_channels, self.VSS_CHANNELS)
        ])

        # Fusion modules
        if self.use_ccm:
            self.ccms = nn.ModuleList([
                CCMModule(ch, window_size=8,
                          use_global=self.use_global_branch,
                          use_local=self.use_local_branch)
                for ch in self.VSS_CHANNELS
            ])
        else:
            # Simple concat + 1×1 conv (no attention, no local conv)
            self.fusion_convs = nn.ModuleList([
                nn.Conv2d(ch * 2, ch, kernel_size=1, bias=False)
                for ch in self.VSS_CHANNELS
            ])

        # VAEM — applied after CCM / concat fusion (one per scale)
        if self.use_vaem:
            self.vaems = nn.ModuleList([
                VAEM(ch) for ch in self.VSS_CHANNELS
            ])
        else:
            self.vaems = None

    # ── Feature extraction ────────────────────────────────────────────

    def extract_feat(self, inputs: torch.Tensor):
        """Extract and fuse features from both branches.

        Args:
            inputs (Tensor): (B, 3, H, W) RGB image.

        Returns:
            tuple[Tensor, ...]: 4 fused feature maps at strides 4, 8, 16, 32.
        """
        # Primary VSSM backbone
        vss_feats = self.backbone(inputs)  # tuple of 4 tensors

        # Auxiliary CNN backbone
        cnn_raw = self.cnn_backbone(inputs)  # tuple of 4 tensors

        # Fuse per stage
        fused = []
        for i in range(4):
            # Project CNN features to match VSSM channel count
            cnn_proj = self.cnn_projs[i](cnn_raw[i])

            if self.use_ccm:
                # Cooperative Completion Module
                fused.append(self.ccms[i](cnn_proj, vss_feats[i]))
            else:
                # Concatenation + 1×1 conv
                cat = torch.cat([cnn_proj, vss_feats[i]], dim=1)
                fused.append(self.fusion_convs[i](cat))

        if self.use_vaem:
            for i in range(4):
                fused[i] = self.vaems[i](fused[i])

        return tuple(fused)

    # ── Forward pass (override for full-resolution output) ────────────

    def _forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Tensor-mode forward returning logits at **input** resolution.

        mmseg's ``EncoderDecoder._forward`` returns raw decode_head output
        (typically 1/4 of input resolution — 160×160 for 640×640 input).
        We override to add bilinear upsampling so that
        ``model(img_tensor)`` directly yields ``(B, num_classes, H, W)``.
        """
        feats = self.extract_feat(inputs)
        seg_logits = self.decode_head(feats)
        return self._resize_to_input(seg_logits, inputs)

    def inference(self, inputs, batch_img_metas=None):
        """Inference with full-resolution output.

        mmseg's ``EncoderDecoder.inference`` calls ``_forward`` and then
        tries to resize.  We override to ensure the resize always produces
        the **input** resolution as a fallback, even when ``batch_img_metas``
        provides inconsistent ``img_shape`` metadata.
        """
        feats = self.extract_feat(inputs)
        seg_logits = self.decode_head(feats)
        # Resize to input resolution unconditionally
        seg_logits = self._resize_to_input(seg_logits, inputs)
        # If batch_img_metas requests a different target size, resize again
        if batch_img_metas is not None:
            target_h, target_w = batch_img_metas[0].get('img_shape',
                                                        inputs.shape[2:])
            if (target_h, target_w) != inputs.shape[2:]:
                align = getattr(self.decode_head, 'align_corners', False)
                seg_logits = F.interpolate(
                    seg_logits, size=(target_h, target_w),
                    mode='bilinear', align_corners=align,
                )
        return seg_logits

    @staticmethod
    def _resize_to_input(seg_logits: torch.Tensor,
                          inputs: torch.Tensor) -> torch.Tensor:
        """Upsample ``seg_logits`` to match the spatial size of ``inputs``."""
        if seg_logits.shape[2:] != inputs.shape[2:]:
            seg_logits = F.interpolate(
                seg_logits,
                size=inputs.shape[2:],
                mode='bilinear',
                align_corners=False,
            )
        return seg_logits

# ====== 独立数据集类，不依赖 mmseg 基类 ======
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from mmseg.registry import DATASETS
from mmseg.structures import SegDataSample
from mmengine.structures import PixelData

@DATASETS.register_module()
class SimpleUAVMDataset(Dataset):
    """独立 UAVMDataset，绕过 BaseSegDataset 加载问题"""
    
    def __init__(self, data_root, split, img_dir='train', ann_dir='gt',
                 img_suffix='.png', seg_map_suffix='.png',
                 pipeline=None, reduce_zero_label=False, **kwargs):
        self.data_root = data_root
        self.split = split
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.img_suffix = img_suffix
        self.seg_map_suffix = seg_map_suffix
        self.reduce_zero_label = reduce_zero_label
        self.pipeline = pipeline
        
        # 读取 split 文件
        split_path = os.path.join(data_root, split)
        with open(split_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        self.samples = []
        for line in lines:
            img_path = os.path.join(data_root, img_dir, line + img_suffix)
            seg_path = os.path.join(data_root, ann_dir, line + seg_map_suffix)
            if os.path.exists(img_path) and os.path.exists(seg_path):
                self.samples.append((img_path, seg_path))
        
        # 基础预处理
        self.base_transform = transforms.Compose([
            transforms.Resize((640, 640)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, seg_path = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        seg = Image.open(seg_path)
        seg = np.array(seg).astype(np.uint8)
        seg = Image.fromarray(seg)
        
        # 同步 resize
        img = self.base_transform(img)
        seg = seg.resize((640, 640), Image.NEAREST)
        seg = torch.from_numpy(np.array(seg)).long()
        
        return {'inputs': img, 'data_samples': [SegDataSample(gt_sem_seg=PixelData(data=seg))], 'img_path': img_path}

