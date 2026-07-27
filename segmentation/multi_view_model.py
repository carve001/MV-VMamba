"""
Multi-view feature fusion model for VMamba segmentation.

MultiViewEncoderDecoder:
  1. Receives 12-channel input (B,12,H,W) — same as early fusion pipeline
  2. Splits into 4 × (B,3,H,W) views
  3. Each view goes through shared backbone → 4 sets of multi-scale features
  4. Fuses per FPN level via concatenation + 1×1 conv projection
  5. Feeds fused features to standard decode/auxiliary heads

Requires: mmseg, torch, model.MM_VSSM (auto-imported by tools/train.py)
"""

import torch
import torch.nn as nn

from mmseg.registry import MODELS
from mmseg.models import EncoderDecoder


@MODELS.register_module()
class MultiViewEncoderDecoder(EncoderDecoder):
    """Feature-level 4-view fusion.

    Splits 12-channel input into 4 separate RGB views, runs shared backbone
    on each, concatenates features per-scale, and projects back to the
    original channel count via 1×1 conv before decoding.

    Config keys (in model dict):
      fusion_project: bool — use 1×1 conv projection (default True)
      num_views: int — number of views to split into (default 4)
    """

    def __init__(self, fusion_project=True, num_views=4, **kwargs):
        super().__init__(**kwargs)
        self.fusion_project = fusion_project
        self.num_views = num_views
        self._fusion_convs = None

    def _build_fusion_convs(self, in_channels):
        if self._fusion_convs is not None:
            return
        self._fusion_convs = nn.ModuleList([
            nn.Conv2d(ch * self.num_views, ch, kernel_size=1, bias=False)
            for ch in in_channels
        ])

    def extract_feat(self, inputs):
        """Split 12-ch input → 4 views → backbone each → fuse per scale."""
        # inputs: (B, 12, H, W) from data_preprocessor
        # Split into list of (B, 3, H, W) views
        views = torch.chunk(inputs, self.num_views, dim=1)

        all_feats = []  # List[List[Tensor]]: views × levels
        for v in range(self.num_views):
            feats = self.backbone(views[v])  # tuple of (B, Ci, Hi, Wi)
            all_feats.append(feats)

        if self.fusion_project:
            in_chs = [f.shape[1] for f in all_feats[0]]
            self._build_fusion_convs(in_chs)

        num_levels = len(all_feats[0])
        fused = []
        for lvl in range(num_levels):
            cat = torch.cat([v[lvl] for v in all_feats], dim=1)  # (B, 4*C, H, W)
            if self.fusion_project:
                cat = self._fusion_convs[lvl](cat)
            fused.append(cat)

        return tuple(fused)
