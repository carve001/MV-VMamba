#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 Grad-CAM 语义分割特征可视化 (支持单模型 / 多模型对比 / 目标裁剪)
================================================================================

 功能:
   - 单模型模式: 对一张图像计算 Grad-CAM 热力图并单独保存
   - 多模型模式: 对比多个模型的 Grad-CAM，拼接成一张大图
   - 裁剪模式:  仅在目标类别的局部区域上计算并放大展示
   - 目标类别:  Solidago canadensis (class index = 1)

 用法:
   # 单模型 (推荐)
   python tools/visualize_gradcam_multimodel.py \
       --model-name "VMamba-Small" \
       --image-path test/90degree/1031150407_0003_3_751.png

   # 单模型 + 目标裁剪
   python tools/visualize_gradcam_multimodel.py \
       --config configs/vssm/upernet_vssm_ccm_no_global.py \
       --checkpoint work_dirs/ccm_no_global/iter_160000.pth \
       --image-path test/90degree/1031150407_0003_3_751.png \
       --crop-to-class 1

   # 多模型对比
   python tools/visualize_gradcam_multimodel.py

 依赖:
   pip install torch torchvision mmengine mmsegmentation opencv-python pillow matplotlib
================================================================================
"""

import argparse
import os
import os.path as osp
import re
import sys
import warnings
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
#  项目路径配置
# ==============================================================================

_SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
_PROJECT_ROOT = None
for _c in [_SCRIPT_DIR, osp.dirname(_SCRIPT_DIR), osp.dirname(osp.dirname(_SCRIPT_DIR))]:
    if osp.exists(osp.join(_c, "vmamba.py")) or \
       osp.exists(osp.join(_c, "segmentation", "model.py")):
        _PROJECT_ROOT = osp.abspath(_c)
        break
if _PROJECT_ROOT is None:
    _PROJECT_ROOT = osp.dirname(_SCRIPT_DIR)

_SEG_ROOT = osp.join(_PROJECT_ROOT, "segmentation")
_CLS_ROOT = osp.join(_PROJECT_ROOT, "classification")

for _p in [_PROJECT_ROOT, _SEG_ROOT, _CLS_ROOT]:
    if osp.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

print(f"[信息] 项目根目录: {_PROJECT_ROOT}")

for _mod_name in ["model", "ccm_net", "mmseg.datasets.uavm"]:
    try:
        __import__(_mod_name)
        print(f"  V 已导入 {_mod_name}")
    except ImportError:
        pass


# ==============================================================================
#  用户配置区
# ==============================================================================

# ----- 模型注册表 -----
MODELS = [
    {
        "name": "VMamba-Small",
        "config": "segmentation/configs/vssm/upernet_vssm_4xb4-160k_ade20k-512x512_small.py",
        "checkpoint": "checkpoints/upernet_vssm_4xb4-160k_ade20k-512x512_small_iter_144000.pth",
        "target_layers": [],
    },
    {
        "name": "Ours (CCM)",
        "config": "segmentation/work_dirs/ccm_exp5_90+30+60/upernet_vssm_ccm_no_global_90+30+60_fixed.py",
        "checkpoint": "work_dirs/ccm_exp5_90+30+60/iter_160000.pth",
        "target_layers": [],
    },
]

# ----- 数据配置 -----
IMAGE_PATH = "test/90degree/1031150407_0003_3_751.png"
LABEL_PATH = ""
DATA_ROOT = "/home/carve/data"

# ----- 可视化配置 -----
OUTPUT_DIR  = "work_dirs"
OUTPUT_PATH = "work_dirs/gradcam_compare.png"
TARGET_CLASS = 1
ALPHA = 0.5
COLORMAP = cv2.COLORMAP_JET
INPUT_SIZE = (640, 640)
MODELS_PER_ROW = 2
DPI = 300

# ----- 裁剪模式默认值 -----
CROP_PADDING = 20       # bbox 向外扩展像素
CROP_SIZE    = 320      # 裁剪后 resize 到的正方形边长

# ----- 运行时配置 -----
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ----- 类别定义 -----
CLASS_NAMES = [
    "Background", "S. canadensis", "Person", "Road",
    "Pine", "Bush", "Reed", "Stone",
    "Water", "Cypress", "Building", "Vegetable garden", "E-bicycle",
]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_PALETTE = np.array([
    [0, 0, 0],       # 0
    [252, 233, 79],  # 1
    [173, 127, 168], # 2
    [239, 41, 41],   # 3
    [138, 226, 52],  # 4
    [78, 154, 6],    # 5
    [143, 89, 2],    # 6
    [211, 215, 207], # 7
    [0, 255, 255],   # 8
    [114, 159, 207], # 9
    [233, 185, 110], # 10
    [196, 160, 0],   # 11
    [164, 0, 0],     # 12
], dtype=np.uint8)


# ==============================================================================
#  命令行参数
# ==============================================================================

def parse_args():
    model_names = [m["name"] for m in MODELS]
    parser = argparse.ArgumentParser(
        description="Grad-CAM 语义分割特征可视化",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
可用模型 (--model-name): {model_names}

示例:
  # 单模型
  python tools/visualize_gradcam_multimodel.py \\
      --model-name "VMamba-Small" \\
      --image-path test/90degree/1031150407_0003_3_751.png

  # 单模型 + 目标裁剪
  python tools/visualize_gradcam_multimodel.py \\
      --config configs/vssm/upernet_vssm_ccm_no_global.py \\
      --checkpoint work_dirs/ccm_no_global/iter_160000.pth \\
      --image-path test/90degree/1031150407_0003_3_751.png \\
      --crop-to-class 1

  # 多模型对比 (不传 --model-name)
  python tools/visualize_gradcam_multimodel.py
        """,
    )
    parser.add_argument("--model-name", default=None,
                        help=f"从 MODELS 列表中选择模型: {model_names}")
    parser.add_argument("--config", default=None,
                        help="配置文件路径 (覆盖 MODELS 列表中的值)")
    parser.add_argument("--checkpoint", default=None,
                        help="权重文件路径 (覆盖 MODELS 列表中的值)")
    parser.add_argument("--image-path", default=None,
                        help="图像路径 (绝对路径, 或相对 DATA_ROOT 的路径)")
    parser.add_argument("--label-path", default=None,
                        help="标注路径 (留空自动从图像路径推导)")
    parser.add_argument("--data-root", default=None,
                        help="数据集根目录")
    parser.add_argument("--output-path", default=None,
                        help="输出图片路径")
    parser.add_argument("--models-per-row", type=int, default=None,
                        help="多模型模式每行模型数")
    parser.add_argument("--device", default=None,
                        help="推理设备")
    # ---- 裁剪模式 ----
    parser.add_argument("--crop-to-class", type=int, default=None,
                        help="启用裁剪模式: 按 GT 中指定类别的 bbox 裁剪图像 "
                             "(default: 不裁剪)")
    parser.add_argument("--crop-padding", type=int, default=CROP_PADDING,
                        help=f"裁剪 bbox 向外扩展像素数 (default: {CROP_PADDING})")
    parser.add_argument("--crop-size", type=int, default=CROP_SIZE,
                        help=f"裁剪后 resize 到的正方形边长 (default: {CROP_SIZE})")
    return parser.parse_args()


# ==============================================================================
#  路径解析
# ==============================================================================

def _resolve_rel(p: str) -> str:
    if osp.isabs(p):
        return osp.abspath(p)
    for base in [_PROJECT_ROOT, _SEG_ROOT, _CLS_ROOT, DATA_ROOT]:
        c = osp.abspath(osp.join(base, p))
        if osp.exists(c):
            return c
    return osp.abspath(osp.join(_PROJECT_ROOT, p))


def _resolve_image_path(p: str) -> str:
    if osp.isabs(p):
        return osp.abspath(p)
    c = osp.join(DATA_ROOT, p)
    if osp.exists(c):
        return osp.abspath(c)
    return _resolve_rel(p)


def _resolve_label_path(img_path: str) -> str:
    p = osp.abspath(img_path)
    for sep in ("/test/", "\\test\\"):
        if sep in p:
            return p.replace(sep, sep.replace("test", "gt"))
    return p


# ==============================================================================
#  图像加载 & 预处理
# ==============================================================================

def _pil_crop_resize(pil_img, bbox, crop_size, interp):
    """Crop PIL image to bbox then resize to (crop_size, crop_size)."""
    return pil_img.crop(bbox).resize((crop_size, crop_size), interp)


def load_image_full(image_path: str) -> np.ndarray:
    """Load raw image as RGB uint8 (H, W, 3)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_label_full(label_path: str) -> np.ndarray:
    """Load raw label as uint8 (H, W)."""
    if not label_path or not osp.exists(label_path):
        return None
    return cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)


def preprocess_tensor(rgb_np: np.ndarray, target_size: tuple) -> torch.Tensor:
    """Convert (H,W,3) uint8 RGB → (1,3,H,W) normalized tensor on DEVICE."""
    img_r = cv2.resize(rgb_np, (target_size[1], target_size[0]),
                       interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(img_r).float().permute(2, 0, 1) / 255.0
    mean_t = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std_t  = torch.tensor(STD,  dtype=torch.float32).view(3, 1, 1)
    t = (t - mean_t) / std_t
    return t.unsqueeze(0).to(DEVICE)


# ==============================================================================
#  裁剪逻辑
# ==============================================================================

def compute_crop_bbox(gt: np.ndarray, class_idx: int,
                      padding: int = 20) -> tuple:
    """从 GT 中计算指定类别的外接矩形 (x1, y1, x2, y2)，含 padding。

    Returns:
        (x1, y1, x2, y2) or None if no pixels of that class.
    """
    ys, xs = np.where(gt == class_idx)
    if len(ys) == 0:
        return None

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1

    H, W = gt.shape
    y1 = max(0, y1 - padding)
    y2 = min(H, y2 + padding)
    x1 = max(0, x1 - padding)
    x2 = min(W, x2 + padding)

    return (x1, y1, x2, y2)


def prepare_input(image_path: str, label_path: str, input_size: tuple,
                  crop_class: int = None, crop_padding: int = CROP_PADDING,
                  crop_size: int = CROP_SIZE) -> dict:
    """统一的输入准备函数。

    非裁剪模式: resize 全图到 input_size。
    裁剪模式:   根据 GT bbox 裁剪 → resize 到 (crop_size, crop_size)。

    Returns dict with keys:
      tensor, image_np, gt, image_raw, bbox, actual_input_size, is_crop
    """
    result = {"bbox": None, "is_crop": False,
              "actual_input_size": input_size}

    raw_img = load_image_full(image_path)
    raw_gt  = load_label_full(label_path) if label_path else None

    if crop_class is not None:
        if raw_gt is None:
            print("  [警告] 裁剪模式需要 GT 标注，但标注不可用。回退到全图模式。")
        else:
            bbox = compute_crop_bbox(raw_gt, crop_class, crop_padding)
            if bbox is None:
                print(f"  [警告] 类别 {crop_class} 在 GT 中无像素。回退到全图模式。")
            else:
                x1, y1, x2, y2 = bbox
                print(f"  [裁剪] class={crop_class}, bbox=({x1},{y1},{x2},{y2}), "
                      f"size=({x2-x1}x{y2-y1}), padding={crop_padding}, "
                      f"target={crop_size}x{crop_size}")

                # Crop & resize image and GT
                img_pil = Image.fromarray(raw_img)
                gt_pil  = Image.fromarray(raw_gt) if raw_gt is not None else None

                img_cropped = np.array(
                    _pil_crop_resize(img_pil, (x1, y1, x2, y2),
                                     crop_size, Image.BILINEAR))
                gt_cropped = np.array(
                    _pil_crop_resize(gt_pil, (x1, y1, x2, y2),
                                     crop_size, Image.NEAREST))

                result["bbox"] = bbox
                result["is_crop"] = True
                result["actual_input_size"] = (crop_size, crop_size)
                result["tensor"] = preprocess_tensor(
                    img_cropped, (crop_size, crop_size))
                result["image_np"] = img_cropped
                result["gt"] = gt_cropped
                result["image_raw"] = raw_img   # keep full image for reference
                return result

    # ---- 非裁剪模式 (或回退) ----
    img_resized = cv2.resize(raw_img, (input_size[1], input_size[0]),
                             interpolation=cv2.INTER_LINEAR)
    gt_resized = None
    if raw_gt is not None:
        gt_resized = cv2.resize(raw_gt, (input_size[1], input_size[0]),
                                interpolation=cv2.INTER_NEAREST)

    result["tensor"] = preprocess_tensor(img_resized, input_size)
    result["image_np"] = img_resized
    result["gt"] = gt_resized
    result["image_raw"] = raw_img
    return result


# ==============================================================================
#  模型加载
# ==============================================================================

def build_model_from_config(config_path: str, device: str):
    from mmengine.config import Config
    cfg = Config.fromfile(config_path)

    try:
        from mmseg.apis import init_model as _init_model
        try:
            model = _init_model(cfg, checkpoint=None, device=device)
        except TypeError:
            model = _init_model(cfg, checkpoint=None).to(device)
        model.eval()
        return model, cfg
    except ImportError:
        pass

    try:
        from mmseg.apis import init_segmentor
        model = init_segmentor(cfg, checkpoint=None, device=device)
        model.eval()
        return model, cfg
    except (ImportError, TypeError):
        pass

    try:
        from mmseg.registry import MODELS
        model = MODELS.build(cfg.model).to(device).eval()
        return model, cfg
    except Exception:
        pass

    raise RuntimeError("无法从配置文件构建模型——已尝试所有已知 API。")


def load_checkpoint(model: nn.Module, ckpt_path: str) -> None:
    if not osp.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint 不存在: {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    if "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif "model" in ckpt:
        sd = ckpt["model"]
    elif isinstance(ckpt, dict) and any(
        k.startswith(("backbone.", "decode_head.")) for k in ckpt):
        sd = ckpt
    else:
        sd = ckpt

    new_sd = OrderedDict((k[7:] if k.startswith("module.") else k, v)
                         for k, v in sd.items())
    miss, unexp = model.load_state_dict(new_sd, strict=False)
    if miss:
        print(f"  [警告] 缺失 {len(miss)} 键, 前3: {miss[:3]}")
    if unexp:
        print(f"  [警告] 多余 {len(unexp)} 键, 前3: {unexp[:3]}")
    print(f"  V 已加载权重: {osp.basename(ckpt_path)} "
          f"(匹配 {len(new_sd) - len(unexp)} 键)")


# ==============================================================================
#  Grad-CAM
# ==============================================================================

class GradCAM:
    def __init__(self, model: nn.Module, target_layers: list):
        self.model = model
        self.target_layers = target_layers
        self.activations = {}
        self.gradients = {}
        self.handles = []
        self._registered = False
        self._fired = set()

    def _register_hooks(self):
        if self._registered:
            return

        def _make_fwd_hook(layer_name: str):
            def hook(module, input, output):
                self.activations[layer_name] = output
                self._fired.add(layer_name)
            return hook

        def _make_bwd_hook(layer_name: str):
            def hook(module, grad_input, grad_output):
                self.gradients[layer_name] = grad_output[0]
            return hook

        for name, module in self.model.named_modules():
            if name in self.target_layers:
                h_fwd = module.register_forward_hook(_make_fwd_hook(name))
                h_bwd = module.register_full_backward_hook(_make_bwd_hook(name))
                self.handles.append((name, h_fwd, h_bwd))
                print(f"  [GradCAM] 注册: {name}  ({type(module).__name__})")
        self._registered = True

    def remove_hooks(self):
        for _, hf, hb in self.handles:
            hf.remove()
            hb.remove()
        self.handles.clear()
        self._fired.clear()
        self._registered = False

    def _forward_model(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "_forward"):
            try:
                out = self.model._forward(input_tensor)
                if isinstance(out, torch.Tensor):
                    return out
            except Exception:
                pass

        try:
            out = self.model(input_tensor, mode="tensor")
            if isinstance(out, torch.Tensor):
                return out
            if isinstance(out, (list, tuple)):
                return out[0]
            if hasattr(out, "seg_logits"):
                return out.seg_logits
        except Exception:
            pass

        out = self.model(input_tensor)
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (list, tuple)):
            return out[0]
        if hasattr(out, "seg_logits"):
            return out.seg_logits
        raise TypeError(f"无法从模型输出提取 logits: {type(out)}")

    def __call__(self, input_tensor: torch.Tensor, class_idx: int = 1) -> np.ndarray:
        self._register_hooks()
        self.activations.clear()
        self.gradients.clear()
        self._fired.clear()

        logits = self._forward_model(input_tensor)

        not_fired = set(self.target_layers) - self._fired
        if not_fired:
            print(f"  [调试] {len(not_fired)} 个 hook 未触发: {list(not_fired)}")

        if logits.dim() == 4:
            target = logits[:, class_idx, :, :]
        elif logits.dim() == 3:
            target = logits[:, class_idx, :]
        else:
            raise ValueError(f"Unexpected logits shape: {logits.shape}")

        score = target.mean()
        self.model.zero_grad()
        score.backward(retain_graph=False)

        cams = []
        for name in self.target_layers:
            act = self.activations.get(name)
            grad = self.gradients.get(name)
            if act is None or grad is None:
                print(f"  [警告] '{name}' 缺激活/梯度")
                continue
            act2d = _to_2d(act)
            grad2d = _to_2d(grad)
            w = grad2d.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * act2d).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=input_tensor.shape[2:],
                                mode="bilinear", align_corners=False)
            cam = cam.squeeze().detach().cpu().numpy()
            if cam.max() > 0:
                cam /= cam.max()
            cams.append(cam)

        if not cams:
            raise RuntimeError("无有效 Grad-CAM。请检查 target_layers。")
        cam = np.mean(cams, axis=0)
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def _to_2d(x: torch.Tensor) -> torch.Tensor:
    """Convert feature tensor to (B, C, H, W) channel-first format."""
    if x.dim() == 4:
        if x.shape[-1] > x.shape[1] and x.shape[-1] > x.shape[2]:
            return x.permute(0, 3, 1, 2).contiguous()
        return x
    if x.dim() == 3:
        B, N, C = x.shape
        h = w = int(N ** 0.5)
        if h * w == N:
            return x.permute(0, 2, 1).reshape(B, C, h, w)
        return x.permute(0, 2, 1).unsqueeze(-1)
    if x.dim() == 5:
        return x.mean(dim=1) if x.shape[1] > 1 else x[:, 0]
    raise ValueError(f"Cannot convert {x.shape}")


# ==============================================================================
#  目标层发现
# ==============================================================================

MAMBA_DEFAULT_TARGETS = [
    "backbone.layers.3.blocks.1",
    "backbone.layers.3.blocks.0",
    "backbone.layers.3.blocks.-1",
    "backbone.layers.2.blocks.-1",
    "backbone.layers.3.blocks.1.op",
    "backbone.layers.3.blocks.0.op",
]


def detect_architecture(model: nn.Module) -> str:
    for _, m in model.named_modules():
        if "VSSBlock" in type(m).__name__:
            return "mamba"
    for _, m in model.named_modules():
        if "SS2D" in type(m).__name__:
            return "mamba"

    conv_n = sum(1 for _, m in model.named_modules() if isinstance(m, nn.Conv2d))
    bn_n = sum(1 for _, m in model.named_modules() if isinstance(m, nn.BatchNorm2d))
    attn_n = sum(1 for _, m in model.named_modules() if "Attention" in type(m).__name__)
    ln_n = sum(1 for _, m in model.named_modules() if "LayerNorm" in type(m).__name__)

    if attn_n > 0 and ln_n > bn_n:
        return "transformer"
    if conv_n > 10:
        return "cnn"
    return "unknown"


def _resolve_layer_name(model: nn.Module, pattern: str) -> str:
    if "-1" not in pattern:
        return pattern if any(n == pattern for n, _ in model.named_modules()) else ""
    m = re.match(r"(.+layers\.)(\d+)(\.blocks\.)-1(.*)", pattern)
    if m:
        prefix, layer_idx, mid, suffix = m.groups()
        block_prefix = f"{prefix}{layer_idx}{mid}"
        max_b = -1
        for n, _ in model.named_modules():
            if n.startswith(block_prefix):
                parts = n[len(block_prefix):].split(".")
                if parts and parts[0].isdigit():
                    max_b = max(max_b, int(parts[0]))
        if max_b >= 0:
            resolved = f"{block_prefix}{max_b}{suffix}"
            if any(n == resolved for n, _ in model.named_modules()):
                print(f"  [解析] {pattern} -> {resolved}")
                return resolved
    return ""


def find_candidate_layers(model: nn.Module, arch: str = None,
                          max_candidates: int = 30) -> list:
    if arch is None:
        arch = detect_architecture(model)

    candidates = []
    if arch == "mamba":
        for name, module in model.named_modules():
            if "VSSBlock" in type(module).__name__:
                candidates.append(name)
        if not candidates:
            for name, module in model.named_modules():
                if "SS2D" in type(module).__name__:
                    candidates.append(name)
        if candidates:
            candidates = [candidates[-1]] + candidates[:max_candidates - 1]

    elif arch == "cnn":
        cl = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                cl.append(name)
        cl.sort(key=lambda x: (x.count("layer"), x.count("stage"), len(x)), reverse=True)
        candidates = cl[:max_candidates]

    elif arch == "transformer":
        for name, _ in model.named_modules():
            if any(kw in name.lower() for kw in ["attn", "attention", "mlp", "ffn"]):
                candidates.append(name)
        candidates.sort(key=lambda x: (x.count("."), len(x)), reverse=True)
        candidates = candidates[:max_candidates]

    else:
        for name, module in model.named_modules():
            if list(module.parameters(recurse=False)):
                candidates.append(name)
        candidates.sort(key=lambda x: (x.count("."), len(x)), reverse=True)
        candidates = candidates[:max_candidates]

    return candidates


def resolve_target_layers(model: nn.Module, arch: str = None,
                          user_specified: list = None) -> list:
    if user_specified:
        resolved = []
        for pat in user_specified:
            name = _resolve_layer_name(model, pat)
            if name:
                resolved.append(name)
            else:
                print(f"  [警告] 用户指定的层不存在: {pat}")
        if resolved:
            print(f"  [使用用户指定层] {resolved}")
            return resolved

    if arch is None:
        arch = detect_architecture(model)

    if arch == "mamba":
        print(f"  [Mamba 默认目标层] 按优先级尝试 ...")
        for pat in MAMBA_DEFAULT_TARGETS:
            name = _resolve_layer_name(model, pat)
            if name:
                print(f"  [默认选择] -> {name}")
                return [name]
        print(f"  [警告] 所有默认层均不存在，回退到自动发现 ...")

    return auto_detect_target_layers(model, arch)


def auto_detect_target_layers(model: nn.Module, arch: str = None) -> list:
    if arch is None:
        arch = detect_architecture(model)
    candidates = find_candidate_layers(model, arch, max_candidates=10)
    if not candidates:
        return []

    print(f"  [自动发现] 架构: {arch}, 候选层 (前10):")
    for i, n in enumerate(candidates[:10]):
        print(f"    {i+1}. {n}")

    if arch == "mamba":
        for c in candidates:
            print(f"  [自动选择] -> {c}")
            return [c]
    elif arch == "cnn":
        def _s(nm):
            s = nm.count(".") * 10
            for kw, wt in [("layer4", 100), ("stage4", 100),
                           ("layer3", 50), ("stage3", 50)]:
                if kw in nm:
                    s += wt
            if nm.endswith(".conv3"):
                s += 20
            return s
        best = max(candidates, key=_s)
        print(f"  [自动选择] -> {best}")
        return [best]
    elif arch == "transformer":
        for c in candidates:
            if "attn" in c.lower() or "attention" in c.lower():
                print(f"  [自动选择] -> {c}")
                return [c]
        return [candidates[0]]
    print(f"  [自动选择] -> {candidates[0]}")
    return [candidates[0]]


# ==============================================================================
#  可视化
# ==============================================================================

def apply_colormap(cam: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    cam_u8 = (cam * 255).astype(np.uint8)
    hm = cv2.applyColorMap(cam_u8, colormap)
    return cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)


def overlay_heatmap_on_image(image: np.ndarray, cam: np.ndarray,
                              alpha: float = ALPHA) -> np.ndarray:
    """叠加热力图到图像上，自适应尺寸。"""
    h, w = image.shape[:2]
    if cam.shape[:2] != (h, w):
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap = apply_colormap(cam, COLORMAP)
    return (image.astype(np.float32) * (1 - alpha)
            + heatmap.astype(np.float32) * alpha).astype(np.uint8)


def build_gt_contour_overlay(image: np.ndarray, gt: np.ndarray,
                              class_idx: int = 1,
                              alpha: float = 0.35,
                              contour_color: tuple = (255, 0, 0),
                              contour_thickness: int = 2) -> np.ndarray:
    """在图像上叠加类别蒙版 + 白色轮廓。返回 RGB uint8。"""
    if gt is None:
        return image.copy()
    overlay = image.copy()
    mask = (gt == class_idx)
    if mask.any():
        color = CLASS_PALETTE[class_idx].tolist()
        overlay[mask] = ((1 - alpha) * overlay[mask].astype(np.float32)
                         + alpha * np.array(color, dtype=np.float32)).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, contour_color, contour_thickness)
    return overlay


# ---- 单模型保存 ----

def save_single_gradcam(image_np: np.ndarray, cam: np.ndarray,
                        model_name: str, output_dir: str,
                        gt: np.ndarray = None, bbox: tuple = None,
                        dpi: int = 300):
    """保存单模型 Grad-CAM。

    裁剪模式: 左=GT轮廓叠加, 右=GradCAM热力图
    全图模式: 仅GradCAM热力图
    """
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", model_name).strip("_")
    tname = CLASS_NAMES[TARGET_CLASS] if TARGET_CLASS < len(CLASS_NAMES) else f"Cls{TARGET_CLASS}"
    out_path = osp.join(output_dir, f"gradcam_{safe_name}.png")

    if bbox is not None and gt is not None:
        # ---- 裁剪模式: side-by-side ----
        overlay = overlay_heatmap_on_image(image_np, cam)
        gt_contour = build_gt_contour_overlay(image_np, gt, class_idx=TARGET_CLASS)

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 6), dpi=dpi)
        ax_l.imshow(gt_contour)
        ax_l.set_title(f"GT Contour ({tname})", fontsize=13, fontweight="bold")
        ax_l.axis("off")

        ax_r.imshow(overlay)
        ax_r.set_title(f"Grad-CAM ({tname})", fontsize=13, fontweight="bold")
        ax_r.axis("off")

        x1, y1, x2, y2 = bbox
        fig.suptitle(f"{model_name} | Crop [{x1},{y1},{x2},{y2}] | {tname}",
                     fontsize=14, fontweight="bold", y=0.98)
    else:
        # ---- 全图模式 ----
        overlay = overlay_heatmap_on_image(image_np, cam)
        fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
        ax.imshow(overlay)
        ax.set_title(f"{model_name}  |  {tname}", fontsize=14, fontweight="bold")
        ax.axis("off")

    # 颜色条
    cbar_ax = fig.add_axes([0.92, 0.15, 0.03, 0.7])
    plt.colorbar(matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=0, vmax=1),
        cmap=matplotlib.cm.jet), cax=cbar_ax, label="Grad-CAM")

    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"\n  V 单模型热力图已保存: {out_path}")
    return out_path


# ---- 多模型对比图 ----

def create_comparison_figure(image_np: np.ndarray, gt: np.ndarray,
                             model_results: list, models_per_row: int = 2,
                             output_path: str = "work_dirs/gradcam_compare.png",
                             is_crop: bool = False, bbox: tuple = None,
                             dpi: int = 300):
    n_models = len(model_results)

    if is_crop and bbox is not None:
        # 裁剪模式: 第一行=GT轮廓图, 后续行=各模型
        rows_m = (n_models + models_per_row - 1) // models_per_row
        n_rows = 1 + rows_m
    else:
        rows_m = (n_models + models_per_row - 1) // models_per_row
        n_rows = 1 + rows_m

    fig, axes = plt.subplots(n_rows, models_per_row,
                             figsize=(models_per_row * 5, n_rows * 4.8),
                             squeeze=False)
    for ax_row in axes:
        for ax in ax_row:
            ax.set_visible(False)

    th, tw = image_np.shape[:2]
    tname = CLASS_NAMES[TARGET_CLASS] if TARGET_CLASS < len(CLASS_NAMES) else f"Cls{TARGET_CLASS}"

    if is_crop:
        # 裁剪模式第一行: GT 轮廓图 (占用 1 列)
        ax0 = axes[0, 0]; ax0.set_visible(True)
        gt_overlay = build_gt_contour_overlay(image_np, gt, class_idx=TARGET_CLASS)
        ax0.imshow(gt_overlay)
        ax0.set_title(f"GT Contour ({tname})", fontsize=12, fontweight="bold")
        ax0.axis("off")
        for j in range(1, models_per_row):
            axes[0, j].set_visible(False)
        sub_title = f"Crop [{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}]"
    else:
        # 非裁剪模式第一行: 原图 + GT
        ax0 = axes[0, 0]; ax0.set_visible(True)
        ax0.imshow(image_np)
        ax0.set_title("Original Image", fontsize=12, fontweight="bold")
        ax0.axis("off")
        if models_per_row >= 2:
            ax1 = axes[0, 1]; ax1.set_visible(True)
            gt_overlay = build_gt_contour_overlay(image_np, gt, class_idx=TARGET_CLASS)
            ax1.imshow(gt_overlay)
            ax1.set_title(f"GT ({tname})", fontsize=12, fontweight="bold")
            ax1.axis("off")
        for j in range(2, models_per_row):
            axes[0, j].set_visible(False)
        sub_title = "Solidago canadensis (Class 1)"

    for idx, res in enumerate(model_results):
        r, c = 1 + idx // models_per_row, idx % models_per_row
        ax = axes[r, c]; ax.set_visible(True)
        if res["success"]:
            overlay = overlay_heatmap_on_image(image_np, res["cam"])
            ax.imshow(overlay)
            ax.set_title(res["name"], fontsize=12, fontweight="bold", color="black")
        else:
            ax.text(0.5, 0.5,
                    f"FAILED\n{res.get('error_msg','')[:80]}",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=8, color="red")
            ax.set_title(res["name"], fontsize=12, fontweight="bold", color="red")
        ax.axis("off")

    fig.suptitle(f"Grad-CAM Comparison: {sub_title}",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(pad=1.5, rect=[0, 0, 1, 0.96])

    cbar_ax = fig.add_axes([0.92, 0.02, 0.02, 0.3])
    plt.colorbar(matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=0, vmax=1),
        cmap=matplotlib.cm.jet), cax=cbar_ax, label="Grad-CAM\nImportance")

    d = osp.dirname(output_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"\n[完成] 对比图已保存至: {output_path}")


# ==============================================================================
#  模型处理
# ==============================================================================

def process_one_model(model_cfg: dict, input_tensor: torch.Tensor) -> dict:
    name = model_cfg["name"]
    config_path = model_cfg["config"]
    ckpt_path = model_cfg["checkpoint"]
    target_layers = model_cfg.get("target_layers", []) or []

    print(f"\n{'=' * 60}")
    print(f"处理模型: {name}")
    print(f"  配置: {config_path}")
    print(f"  权重: {ckpt_path}")

    result = {"name": name, "cam": None, "success": False, "error_msg": ""}

    try:
        config_abs = _resolve_rel(config_path)
        ckpt_abs = _resolve_rel(ckpt_path)

        print(f"  [1/4] 构建模型 ...")
        model, cfg = build_model_from_config(config_abs, DEVICE)
        model.eval()

        print(f"  [2/4] 加载权重 ...")
        load_checkpoint(model, ckpt_abs)

        print(f"  [3/4] 解析目标层 ...")
        arch = detect_architecture(model)
        layers = resolve_target_layers(model, arch, target_layers if target_layers else None)
        if not layers:
            all_c = find_candidate_layers(model, arch, max_candidates=60)
            print(f"\n  !! 无法确定目标层。候选列表:")
            for i, ln in enumerate(all_c[:60]):
                print(f"    {i+1:3d}. {ln}")
            result["error_msg"] = "无法确定目标层，请手动指定"
            return result

        # Pre-flight verify
        for ln in layers:
            for n, m in model.named_modules():
                if n == ln:
                    print(f"  [验证] 目标层存在: {n}  ({type(m).__name__})")
                    break

        print(f"  [4/4] 计算 Grad-CAM ...")
        gradcam = GradCAM(model, layers)
        cam = gradcam(input_tensor, class_idx=TARGET_CLASS)
        gradcam.remove_hooks()

        result["cam"] = cam
        result["success"] = True
        print(f"  V {name} 完成 (cam: {cam.shape})")

    except Exception as e:
        result["error_msg"] = f"{type(e).__name__}: {e}"
        print(f"  X {name} 失败: {result['error_msg']}")

    if 'model' in locals():
        del model
    torch.cuda.empty_cache()
    return result


# ==============================================================================
#  主流程
# ==============================================================================

def main():
    args = parse_args()

    global DEVICE, DATA_ROOT, IMAGE_PATH, LABEL_PATH, OUTPUT_PATH, MODELS_PER_ROW

    if args.device is not None:
        DEVICE = args.device
    if args.data_root is not None:
        DATA_ROOT = args.data_root
    if args.output_path is not None:
        OUTPUT_PATH = args.output_path
    if args.models_per_row is not None:
        MODELS_PER_ROW = args.models_per_row

    crop_class  = args.crop_to_class
    crop_padding = args.crop_padding
    crop_size    = args.crop_size

    # ---- 确定模型 ----
    single_model_cfg = None
    if args.model_name:
        for m in MODELS:
            if m["name"] == args.model_name:
                single_model_cfg = dict(m)
                break
        if single_model_cfg is None:
            print(f"[错误] 未找到模型 '{args.model_name}'。")
            print(f"  可用模型: {[m['name'] for m in MODELS]}")
            return
        print(f"[信息] 单模型模式: {single_model_cfg['name']}")
    elif args.config and args.checkpoint:
        single_model_cfg = {
            "name": osp.splitext(osp.basename(args.config))[0],
            "config": args.config,
            "checkpoint": args.checkpoint,
            "target_layers": [],
        }
        print(f"[信息] 单模型模式 (手动): {single_model_cfg['name']}")

    if single_model_cfg and args.config:
        single_model_cfg["config"] = args.config
    if single_model_cfg and args.checkpoint:
        single_model_cfg["checkpoint"] = args.checkpoint

    # ---- 确定图像 ----
    img_path = args.image_path if args.image_path else IMAGE_PATH
    lbl_path = args.label_path if args.label_path else LABEL_PATH

    print("=" * 60)
    print("  Grad-CAM 语义分割可视化")
    print("=" * 60)
    print(f"  模式:    {'单模型' if single_model_cfg else '多模型对比'}")
    print(f"  裁剪:    {'class=' + str(crop_class) + ', size=' + str(crop_size) if crop_class is not None else '全图'}")
    print(f"  目标类别: {TARGET_CLASS} ({CLASS_NAMES[TARGET_CLASS]})")
    print(f"  设备:    {DEVICE}")
    print(f"  数据根:  {DATA_ROOT}")
    print()

    # 解析图像
    img_resolved = _resolve_image_path(img_path)
    if not osp.exists(img_resolved):
        print(f"[错误] 图像不存在: {img_resolved}")
        return

    if not lbl_path:
        lbl_path = _resolve_label_path(img_resolved)
    lbl_resolved = lbl_path if (lbl_path and osp.exists(lbl_path)) else None
    print(f"[图像] {img_resolved}")
    print(f"[标注] {lbl_resolved if lbl_resolved else '(未找到)'}")

    # 统一准备输入
    input_data = prepare_input(
        image_path=img_resolved,
        label_path=lbl_resolved,
        input_size=INPUT_SIZE,
        crop_class=crop_class,
        crop_padding=crop_padding,
        crop_size=crop_size,
    )
    input_tensor = input_data["tensor"]
    image_np     = input_data["image_np"]
    gt           = input_data["gt"]
    bbox         = input_data["bbox"]
    is_crop      = input_data["is_crop"]
    actual_size  = input_data["actual_input_size"]

    print(f"[尺寸] 显示={image_np.shape[:2]}, 模型输入={actual_size}")

    # ---- 单模型模式 ----
    if single_model_cfg:
        result = process_one_model(single_model_cfg, input_tensor)
        if not result["success"]:
            print(f"\n[错误] 模型运行失败: {result['error_msg']}")
            return

        out_dir = osp.join(_PROJECT_ROOT, OUTPUT_DIR)
        save_single_gradcam(
            image_np, result["cam"],
            single_model_cfg["name"], out_dir,
            gt=gt, bbox=bbox, dpi=DPI,
        )
        return

    # ---- 多模型模式 ----
    models_to_run = MODELS
    print(f"\n[多模型] 共 {len(models_to_run)} 个模型\n")
    model_results = []
    for mcfg in models_to_run:
        model_results.append(process_one_model(mcfg, input_tensor))

    n_ok = sum(1 for r in model_results if r["success"])
    print(f"\n[统计] 成功={n_ok}, 失败={len(model_results) - n_ok}")
    if n_ok == 0:
        print("[错误] 全部失败，无法生成对比图。")
        return

    out_path = _resolve_rel(OUTPUT_PATH)
    create_comparison_figure(image_np, gt, model_results,
                             MODELS_PER_ROW, out_path,
                             is_crop=is_crop, bbox=bbox, dpi=DPI)

    print(f"\n{'=' * 60}")
    for r in model_results:
        s = "V" if r["success"] else "X"
        print(f"  {s} {r['name']:<25s} {r.get('error_msg','')[:50]}")
    print(f"  输出: {out_path}")


if __name__ == "__main__":
    main()
