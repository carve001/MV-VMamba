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

    def __init__(self, channels: int, window_size: int = 8):
        super().__init__()
        self.global_branch = WindowMSA(channels, window_size)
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
        global_out = self.global_branch(cnn_feat)
        local_out = self.local_branch(vss_feat)
        fused = self.fusion(torch.cat([global_out, local_out], dim=1))
        return fused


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
        **kwargs: Forwarded to :class:`EncoderDecoder` (backbone config,
            decode_head, auxiliary_head, etc.).
    """

    # VSSM channel progression (small variant)
    VSS_CHANNELS = [96, 192, 384, 768]

    # ResNet-18 channel progression
    CNN_CHANNELS = [64, 128, 256, 512]

    def __init__(self, use_ccm: bool = True, **kwargs):
        self.use_ccm = use_ccm

        # EncoderDecoder.__init__ builds self.backbone (VSSM),
        # self.decode_head, self.auxiliary_head from kwargs.
        super().__init__(**kwargs)

        # Build the CNN branch on top of the already-built VSSM backbone
        self._build_cnn_branch()

    # ── CNN branch construction ───────────────────────────────────────

    def _build_cnn_branch(self):
        """Create ResNet-18 backbone, channel projections, and CCM / fusion
        modules.  All are registered as sub-modules for proper device
        placement and checkpointing."""
        self.cnn_backbone = ResNet18Backbone()

        # 1×1 convs to lift CNN channels → VSSM channels
        self.cnn_projs = nn.ModuleList([
            nn.Conv2d(c_cnn, c_vss, kernel_size=1, bias=False)
            for c_cnn, c_vss in zip(self.CNN_CHANNELS, self.VSS_CHANNELS)
        ])

        # Fusion modules
        if self.use_ccm:
            self.ccms = nn.ModuleList([
                CCMModule(ch, window_size=8) for ch in self.VSS_CHANNELS
            ])
        else:
            # Simple concat + 1×1 conv (no attention, no local conv)
            self.fusion_convs = nn.ModuleList([
                nn.Conv2d(ch * 2, ch, kernel_size=1, bias=False)
                for ch in self.VSS_CHANNELS
            ])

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
