#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 多角度语义分割评估脚本 — 重点关注 Solidago canadensis IoU
================================================================================

 功能:
   加载已训练的 mmseg 模型，在 30°、45°、60°、90° 四个角度的验证集上分别评估，
   输出各类别 IoU / mIoU，并重点展示和汇总 Solidago canadensis 的 IoU。

 用法（两种方式均可）:
   方式 1 — 修改下方"默认配置区"后直接运行:
     python eval_multi_angle.py

   方式 2 — 通过命令行参数覆盖:
     python eval_multi_angle.py \
         --config configs/vssm/upernet_vssm_mavsd_90deg.py \
         --checkpoint work_dirs/mavsd_90deg_lr1e4/iter_160000.pth \
         --data-root /home/carve/data \
         --target-size 640 640

     # 评估 ccm_no_global_90only 模型示例:
     python eval_multi_angle.py \
         --config configs/vssm/upernet_vssm_ccm_no_global.py \
         --checkpoint work_dirs/ccm_no_global_90only/iter_160000.pth

 依赖:
     pip install torch torchvision mmengine mmsegmentation mmcv pillow numpy
     （项目中的 model 模块需要能导入；脚本会自动设置 sys.path）

 数据路径约定:
     验证集 split:  {data_root}/ImageSets/val_{angle}.txt
     图像:          {data_root}/test/{line}.png    (line 来自 split 文件)
     标注:          {data_root}/gt/{line}.png
================================================================================
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ============================================================
#  默认配置区（直接运行 python eval_multi_angle.py 时使用）
#  命令行传参会覆盖以下默认值
# ============================================================
CONFIG = "configs/vssm/upernet_vssm_mavsd_90deg.py"
CHECKPOINT = "work_dirs/mavsd_90deg_lr1e4/iter_160000.pth"
DATA_ROOT = "/home/carve/data"
TARGET_SIZE = (640, 640)
DEVICE = "cuda"
NUM_CLASSES = 13
ANGLES = ["30", "45", "60", "90"]
# ============================================================

# ---------- 自动设置 sys.path：确保能导入项目中的 model 模块 ----------
_SEG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SEG_ROOT not in sys.path:
    sys.path.insert(0, _SEG_ROOT)

# 同时将项目根目录加入路径（classification/ 在上一级）
_PROJ_ROOT = os.path.dirname(_SEG_ROOT)
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)


def _norm_path(p: str) -> str:
    """将反斜杠统一转为正斜杠。"""
    return str(p).replace("\\", "/")


def _resolve(path: str, base: str) -> str:
    """若 path 为相对路径，则相对于 base 解析为绝对路径。"""
    p = Path(path)
    if p.is_absolute():
        return _norm_path(str(p))
    return _norm_path(str(Path(base) / path))


# ============================================================
#  命令行参数解析
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-angle evaluation for semantic segmentation "
                    "(Solidago canadensis IoU focus)")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Model config file path (overrides default CONFIG)")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Checkpoint file path (overrides default CHECKPOINT)")
    parser.add_argument(
        "--data-root", type=str, default=None,
        help=f"Dataset root directory (default: {DATA_ROOT})")
    parser.add_argument(
        "--target-size", type=int, nargs=2, default=None,
        metavar=("H", "W"),
        help=f"Target resize size H W (default: {TARGET_SIZE[0]} {TARGET_SIZE[1]})")
    parser.add_argument(
        "--device", type=str, default=None,
        choices=["cuda", "cpu"],
        help=f"Device for inference (default: {DEVICE})")
    parser.add_argument(
        "--num-classes", type=int, default=None,
        help=f"Number of classes (default: {NUM_CLASSES})")
    parser.add_argument(
        "--angles", type=str, nargs="+", default=None,
        help=f"Angles to evaluate (default: {' '.join(ANGLES)})")
    parser.add_argument(
        "--img-dir", type=str, default="test",
        help="Image subdirectory relative to data-root (default: test)")
    parser.add_argument(
        "--ann-dir", type=str, default="gt",
        help="Annotation subdirectory relative to data-root (default: gt)")
    parser.add_argument(
        "--img-suffix", type=str, default=".png",
        help="Image file suffix (default: .png)")
    parser.add_argument(
        "--seg-suffix", type=str, default=".png",
        help="Segmentation mask suffix (default: .png)")
    return parser.parse_args()


# ============================================================
#  Split 文件加载
# ============================================================

def load_split(split_path: str) -> list:
    """
    读取 split 文件，每行一个样本标识（如 "30degree/xxx"）。
    忽略空行和以 # 开头的注释行。
    """
    samples = []
    with open(split_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            samples.append(line.split()[0])
    return samples


# ============================================================
#  图像预处理
# ============================================================

class ImagePreprocessor:
    """
    图像预处理：Resize → ToTensor → Normalize。
    """

    def __init__(self, target_size: tuple, mean: list, std: list):
        self.target_size = tuple(target_size)  # (H, W)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    def __call__(self, image: Image.Image):
        """
        Args:
            image: PIL RGB Image
        Returns:
            tensor: (1, 3, H, W) normalized tensor, ready for model input
            orig_size: (H_orig, W_orig) original image size
        """
        orig_size = (image.height, image.width)  # (H, W)

        # Resize 到 target_size
        image = image.resize(
            (self.target_size[1], self.target_size[0]),  # PIL: (W, H)
            resample=Image.BILINEAR,
        )

        # 转为 numpy 并归一化
        image_np = np.array(image, dtype=np.float32) / 255.0  # (H, W, 3)
        image_np = (image_np - self.mean) / self.std

        # (H, W, 3) → (1, 3, H, W)
        tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float().unsqueeze(0)

        return tensor, orig_size


# ============================================================
#  混淆矩阵 & 指标计算
# ============================================================

def compute_confusion_matrix(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """
    计算混淆矩阵。

    Args:
        pred:        预测标签 (H, W)
        gt:          真实标签 (H, W)
        num_classes: 类别总数
        ignore_index: 忽略的标签值

    Returns:
        cm: (num_classes, num_classes), cm[i, j] = 类别 i 被预测为 j 的像素数
    """
    mask = gt != ignore_index
    pred = pred[mask]
    gt = gt[mask]

    cm = np.bincount(
        num_classes * gt + pred,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).astype(np.float64)

    return cm


def compute_metrics(cm: np.ndarray) -> dict:
    """
    从混淆矩阵计算 OA, mIoU, per-class IoU。

    Returns:
        dict with keys: OA, mIoU, per_class_IoU (list of floats), confusion_matrix
    """
    num_classes = cm.shape[0]
    diag = np.diag(cm)                        # TP per class
    sum_row = cm.sum(axis=1)                  # GT pixels per class
    sum_col = cm.sum(axis=0)                  # Pred pixels per class

    # Overall Accuracy
    oa = diag.sum() / (cm.sum() + 1e-10)

    # Per-class IoU
    union = sum_row + sum_col - diag
    iou = np.where(union > 0, diag / union, float("nan"))

    # mIoU — only over classes present in GT
    valid = sum_row > 0
    miou = float(np.nanmean(iou[valid])) if valid.any() else float("nan")

    return {
        "OA": float(oa),
        "mIoU": miou,
        "per_class_IoU": [float(v) if not np.isnan(v) else None for v in iou],
        "confusion_matrix": cm,
    }


# ============================================================
#  模型加载
# ============================================================

def load_model(config_path: str, checkpoint_path: str, device: str):
    """
    使用 mmseg.apis.init_model 加载模型并加载 checkpoint。

    Returns:
        model: 已加载权重并设为 eval() 模式的模型
    """
    from mmseg.apis import init_model

    # 注册自定义模块（MM_VSSM backbone）
    import model  # noqa: F401

    print(f"[信息] 正在从配置文件构建模型: {config_path}")
    model = init_model(config_path, checkpoint=None, device=device)

    # 规范化路径：消除 .. 和多余的目录层级
    checkpoint_path = os.path.abspath(checkpoint_path)

    print(f"[信息] 正在加载权重: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint 文件不存在: {checkpoint_path}")

    # 兼容不同 PyTorch 版本的 torch.load
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")

    # 提取 state_dict
    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    # 去掉 module. 前缀
    new_sd = {}
    for k, v in state_dict.items():
        new_sd[k[7:] if k.startswith("module.") else k] = v

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing:
        warnings.warn(f"Checkpoint 缺少 {len(missing)} 个键，前5: {missing[:5]}")
    if unexpected:
        warnings.warn(f"Checkpoint 多余 {len(unexpected)} 个键，前5: {unexpected[:5]}")

    model.eval()
    print(f"  - 匹配键数: {len(new_sd) - len(unexpected)}")
    print("")

    return model


# ============================================================
#  模型前向推理（兼容多种 mmseg API）
# ============================================================

def model_inference(model, image_tensor: torch.Tensor) -> torch.Tensor:
    """
    调用模型前向，返回 logits tensor (1, C, H, W)。

    按优先级尝试:
      1. model(image, mode='tensor')
      2. model.encode_decode(image, [img_metas])
      3. model(image, [img_metas], return_loss=False)
      4. model(image) — 然后从返回值中解析
    """
    img_metas = [{
        "ori_shape": (image_tensor.shape[2], image_tensor.shape[3], 3),
        "img_shape": (image_tensor.shape[2], image_tensor.shape[3], 3),
        "pad_shape": (image_tensor.shape[2], image_tensor.shape[3], 3),
        "scale_factor": 1.0,
        "flip": False,
    }]

    # 方式 1: mode='tensor'
    try:
        out = model(image_tensor, mode="tensor")
        if isinstance(out, torch.Tensor):
            return out
    except (TypeError, ValueError, AttributeError):
        pass

    # 方式 2: encode_decode
    try:
        out = model.encode_decode(image_tensor, img_metas)
        if isinstance(out, torch.Tensor):
            if out.ndim == 3:
                out = out.unsqueeze(0)
            return out
    except (TypeError, AttributeError):
        pass

    # 方式 3: 旧版 API
    try:
        out = model(image_tensor, img_metas, return_loss=False)
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (list, tuple)):
            return out[0]
        if isinstance(out, dict):
            return out.get("seg_logits", out.get("out", list(out.values())[0]))
    except (TypeError, ValueError):
        pass

    # 方式 4: 最简调用
    try:
        out = model(image_tensor)
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (list, tuple)):
            return out[0]
        if isinstance(out, dict):
            return out.get("seg_logits", out.get("out", list(out.values())[0]))
    except (TypeError, ValueError):
        pass

    raise RuntimeError("无法调用模型前向——已尝试所有已知 API。")


# ============================================================
#  单角度评估
# ============================================================

@torch.no_grad()
def evaluate_angle(
    model,
    data_root: str,
    angle: str,
    preprocessor: ImagePreprocessor,
    num_classes: int,
    device: str,
    img_dir: str = "test",
    ann_dir: str = "gt",
    img_suffix: str = ".png",
    seg_suffix: str = ".png",
    ignore_index: int = 255,
) -> dict:
    """
    对指定角度的验证集进行推理并计算指标。

    Args:
        model:        已加载权重的 mmseg 模型
        data_root:    数据集根目录
        angle:        角度字符串，如 "30", "45", "60", "90"
        preprocessor: 图像预处理器
        num_classes:  类别总数
        device:       推理设备
        img_dir:      图像子目录
        ann_dir:      标注子目录
        img_suffix:   图像后缀
        seg_suffix:   标注后缀
        ignore_index: 忽略标签值

    Returns:
        metrics dict (OA, mIoU, per_class_IoU, confusion_matrix)
    """
    split_path = os.path.join(data_root, "ImageSets", f"val_{angle}.txt")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split 文件不存在: {split_path}")

    samples = load_split(split_path)
    print(f"[{angle}°] 共 {len(samples)} 个样本")

    img_root = os.path.join(data_root, img_dir)
    ann_root = os.path.join(data_root, ann_dir)

    cm_total = np.zeros((num_classes, num_classes), dtype=np.float64)

    for idx, sample_name in enumerate(samples):
        img_path = os.path.join(img_root, sample_name + img_suffix)
        ann_path = os.path.join(ann_root, sample_name + seg_suffix)

        # 加载图像
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(ann_path)
        mask_np = np.array(mask, dtype=np.int64)
        if mask_np.ndim == 3:
            mask_np = mask_np[:, :, 0]

        # 预处理（Resize + Normalize）
        image_tensor, orig_size = preprocessor(image)
        image_tensor = image_tensor.to(device)

        # 前向推理
        logits = model_inference(model, image_tensor)  # (1, C, H_out, W_out)

        # 将 logits 插值回原始标注尺寸
        orig_h, orig_w = orig_size
        if logits.shape[2] != orig_h or logits.shape[3] != orig_w:
            logits = F.interpolate(
                logits,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )

        # argmax 得到预测标签
        pred_np = logits.argmax(dim=1).squeeze(0).cpu().numpy()  # (H, W)

        # 累积混淆矩阵
        cm_total += compute_confusion_matrix(
            pred_np, mask_np, num_classes, ignore_index
        )

        # 进度提示
        if (idx + 1) % max(1, len(samples) // 5) == 0 or (idx + 1) == len(samples):
            print(f"  [{angle}°] 进度: {idx + 1}/{len(samples)}")

    metrics = compute_metrics(cm_total)
    return metrics


# ============================================================
#  结果输出
# ============================================================

CLASS_NAMES = [
    "Background",
    "Solidago canadensis",
    "Person",
    "Road",
    "Pine",
    "Bush",
    "Reed",
    "Stone",
    "Water",
    "Cypress",
    "Building",
    "Vegetable garden",
    "Electric bicycle",
]

# Solidago canadensis 的类别索引
SOLIDAGO_INDEX = 1


def format_iou(val) -> str:
    """将 IoU 值格式化为百分比字符串。"""
    if val is None:
        return "   N/A"
    return f"{val * 100:6.2f}%"


def print_angle_result(angle: str, metrics: dict):
    """打印单个角度的评估结果。"""
    print(f"\n{'─' * 60}")
    print(f"  角度: {angle}°")
    print(f"{'─' * 60}")
    print(f"  OA   : {metrics['OA'] * 100:.2f}%")
    print(f"  mIoU : {metrics['mIoU'] * 100:.2f}%")
    print(f"\n  各类别 IoU:")
    for i, name in enumerate(CLASS_NAMES):
        iou = metrics["per_class_IoU"][i]
        marker = "  ← Solidago canadensis" if i == SOLIDAGO_INDEX else ""
        print(f"    {i:2d}  {name:<22s}  {format_iou(iou)}{marker}")
    print(f"{'─' * 60}")


def print_summary_table(all_metrics: dict):
    """
    以表格形式汇总各角度的 Solidago canadensis IoU 和 mIoU。

    Args:
        all_metrics: {angle: metrics_dict, ...}
    """
    angles = sorted(all_metrics.keys(), key=int)

    print(f"\n{'=' * 70}")
    print(f"  多角度评估汇总")
    print(f"{'=' * 70}")

    # ---- 表头 ----
    header = f"  {'Metric':<28s}"
    for a in angles:
        header += f" {a + '°':>8s}"
    header += f" {'Mean':>8s}  {'Std':>8s}"
    print(header)
    print(f"  {'─' * (28 + 10 * len(angles) + 18)}")

    # ---- mIoU 行 ----
    mious = [all_metrics[a]["mIoU"] for a in angles]
    row_miou = f"  {'mIoU':<28s}"
    for v in mious:
        row_miou += f" {v * 100:7.2f}%"
    row_miou += f" {np.mean(mious) * 100:7.2f}%  {np.std(mious) * 100:6.2f}%"
    print(row_miou)

    # ---- Solidago canadensis IoU 行 ----
    sc_ious = [all_metrics[a]["per_class_IoU"][SOLIDAGO_INDEX] for a in angles]
    # 若有 None，转为 nan 以便计算
    sc_vals = np.array([v if v is not None else float("nan") for v in sc_ious])
    row_sc = f"  {'Solidago canadensis IoU':<28s}"
    for v in sc_ious:
        if v is not None:
            row_sc += f" {v * 100:7.2f}%"
        else:
            row_sc += f" {'N/A':>8s}"
    mean_sc = np.nanmean(sc_vals)
    std_sc = np.nanstd(sc_vals)
    row_sc += f" {mean_sc * 100:7.2f}%  {std_sc * 100:6.2f}%"
    print(row_sc)

    # ---- 分隔线 + OA 行 ----
    print(f"  {'─' * (28 + 10 * len(angles) + 18)}")

    oas = [all_metrics[a]["OA"] for a in angles]
    row_oa = f"  {'OA (Overall Accuracy)':<28s}"
    for v in oas:
        row_oa += f" {v * 100:7.2f}%"
    row_oa += f" {np.mean(oas) * 100:7.2f}%  {np.std(oas) * 100:6.2f}%"
    print(row_oa)

    print(f"{'=' * 70}\n")

    # ---- 角度鲁棒性小结 ----
    if all(v is not None for v in sc_ious):
        best_idx = int(np.argmax(sc_ious))
        worst_idx = int(np.argmin(sc_ious))
        delta = sc_ious[best_idx] - sc_ious[worst_idx]
        print(f"  Solidago canadensis IoU —")
        print(f"    最佳角度: {angles[best_idx]}°  ({sc_ious[best_idx] * 100:.2f}%)")
        print(f"    最差角度: {angles[worst_idx]}°  ({sc_ious[worst_idx] * 100:.2f}%)")
        print(f"    ΔIoU:     {delta * 100:.2f}%")
        print()

    # ---- 所有类别 IoU 横向对比表 ----
    print(f"  {'─' * (28 + 10 * len(angles) + 18)}")
    print(f"  各类别 IoU 横向对比")
    print(f"  {'─' * (28 + 10 * len(angles) + 18)}")
    row_fmt = f"  {{:<28s}}" + f" {{:>8s}}" * len(angles)
    print(row_fmt.format("Class", *[f"{a}°" for a in angles]))
    print(f"  {'─' * (28 + 10 * len(angles))}")

    for cls_idx in range(len(CLASS_NAMES)):
        name = CLASS_NAMES[cls_idx]
        row = f"  {name:<28s}"
        for a in angles:
            iou = all_metrics[a]["per_class_IoU"][cls_idx]
            row += f" {format_iou(iou):>8s}"
        print(row)

    print(f"  {'─' * (28 + 10 * len(angles) + 18)}")
    print()


# ============================================================
#  主函数
# ============================================================

def main():
    args = parse_args()

    # ---- 合并默认配置与命令行参数 ----
    config_path    = args.config if args.config is not None else CONFIG
    checkpoint_path = args.checkpoint if args.checkpoint is not None else CHECKPOINT
    data_root      = args.data_root if args.data_root is not None else DATA_ROOT
    target_size    = tuple(args.target_size) if args.target_size is not None else TARGET_SIZE
    device         = args.device if args.device is not None else DEVICE
    num_classes    = args.num_classes if args.num_classes is not None else NUM_CLASSES
    angles         = args.angles if args.angles is not None else ANGLES

    # 路径解析（相对路径 → 绝对路径），并用 abspath 消除 .. 和多余层级
    config_path = os.path.abspath(_resolve(config_path, _SEG_ROOT))
    checkpoint_path = os.path.abspath(_resolve(checkpoint_path, _SEG_ROOT))

    # ---- 设备检查 ----
    if device == "cuda" and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退至 CPU")
        device = "cpu"

    # ---- 打印运行配置 ----
    print("=" * 70)
    print("  多角度语义分割评估")
    print("=" * 70)
    print(f"  配置文件:     {config_path}")
    print(f"  权重文件:     {checkpoint_path}")
    print(f"  数据集根目录: {data_root}")
    print(f"  目标尺寸:     {target_size[0]} × {target_size[1]}")
    print(f"  评估角度:     {', '.join(angles)}°")
    print(f"  设备:         {device}")
    print(f"  类别数:       {num_classes}")
    print("")

    # ---- 加载模型 ----
    model = load_model(config_path, checkpoint_path, device)

    # ---- 初始化预处理器 ----
    preprocessor = ImagePreprocessor(
        target_size=target_size,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    # ---- 逐角度评估 ----
    all_metrics = {}
    for angle in angles:
        print(f"\n{'▶' * 30} 开始评估 {angle}° {'◀' * 30}")
        metrics = evaluate_angle(
            model=model,
            data_root=data_root,
            angle=angle,
            preprocessor=preprocessor,
            num_classes=num_classes,
            device=device,
            img_dir=args.img_dir,
            ann_dir=args.ann_dir,
            img_suffix=args.img_suffix,
            seg_suffix=args.seg_suffix,
        )
        all_metrics[angle] = metrics
        print_angle_result(angle, metrics)

    # ---- 汇总表格 ----
    print_summary_table(all_metrics)

    print("[完成] 多角度评估结束。")


if __name__ == "__main__":
    main()
