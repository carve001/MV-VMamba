# -*- coding: utf-8 -*-
"""
================================================================================
 语义分割模型验证集评估脚本
 输出: OA (Overall Accuracy), mIoU, Mean F1, 及各类别 IoU / F1
 兼容: Windows / Linux, PyTorch + MMSegmentation
================================================================================

 用法:
   1. 修改下方"用户配置区"的参数（CONFIG_PATH, CHECKPOINT_PATH 等）
   2. 运行: python evaluate_baseline.py
   3. 结果保存至 OUTPUT_DIR 下的 eval_results.txt 和 eval_results.pkl

 依赖:
   pip install torch torchvision mmengine mmsegmentation mmcv
   （如 mmseg 为本地源码，请确保 PROJECT_ROOT 正确并已加入 sys.path）
"""

import os
import sys
import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ============ 用户配置区 (实验4 全角度模型完整评估) ============
CONFIG_PATH = "configs/vssm/upernet_vssm_ccm_no_global.py"
CHECKPOINT_PATH = "work_dirs/ccm_no_global/iter_160000.pth"
DATA_ROOT = "/home/carve/data"
GT_SPLIT = "ImageSets/val.txt"            # ★ 全角度验证集
NUM_CLASSES = 13
OUTPUT_DIR = "work_dirs/ccm_no_global"
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
TARGET_SIZE = (640, 640)
# ====================================================

# ----- 可选配置 ---------------------------------------------------
PROJECT_ROOT     = "/home/carve/VMamba/segmentation"  # 项目根目录（mmseg 配置 / 模型 / 输出均以此为基准）
DEVICE           = "cuda"             # 推理设备: "cuda" 或 "cpu"
BATCH_SIZE       = 1                  # 验证批次大小（>1 需保证所有图尺寸一致）
NUM_WORKERS      = 2                  # DataLoader 工作进程数
IMG_SUFFIX       = ".png"             # 图像文件后缀（如无法从 config 自动获取则使用此值）
SEG_MAP_SUFFIX   = ".png"             # 标注文件后缀
IGNORE_INDEX     = 255                # 忽略标签值（不计入混淆矩阵）
IMG_DIR          = "test"             # 图像子目录（相对于 DATA_ROOT）
ANN_DIR          = "gt"               # 标注子目录（相对于 DATA_ROOT）
TEST_IMG_SIZE    = (512, 512)         # 推理时统一缩放到此尺寸 (H, W)；None 则保持原图
KEEP_RATIO       = True               # 缩放时是否保持宽高比（保持比例后 padding 至 divisor 倍数）
SIZE_DIVISOR     = 32                 # 特征图对齐因子（ResNet 系列通常为 32）

# ============================================================
#  内部工具函数
# ============================================================

def _norm_path(p: str) -> str:
    """将 Windows 反斜杠统一转为 POSIX 正斜杠，避免路径解析问题。"""
    return str(p).replace("\\", "/")


def _resolve(path: str, base: str) -> str:
    """若 path 为相对路径，则相对于 base 拼接；否则原样返回。"""
    p = Path(path)
    if p.is_absolute():
        return _norm_path(str(p))
    return _norm_path(str(Path(base) / path))


def _load_split(split_path: str) -> list:
    """
    读取 split 文件，每行一个样本名（不含路径和扩展名）。
    忽略空行和以 # 开头的注释行。
    """
    samples = []
    with open(split_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # 有些 split 文件格式为 "img_name mask_name"，取第一列
            samples.append(line.split()[0])
    return samples


def _build_model_from_config(config_path: str, device: str):
    """
    从 MMSegmentation 配置文件构建模型，不加载权重。
    返回 (model, cfg) 元组。

    兼容多种 mmseg 版本:
      - mmseg >= 1.0:  mmseg.apis.init_model
      - mmseg < 1.0:   mmseg.apis.init_segmentor (旧版 API)
      - 无 mmseg apis:  手动通过 Config 构建
    """
    from mmengine.config import Config

    cfg = Config.fromfile(config_path)

    # ---- 尝试方式 1: mmseg >= 1.0 的 init_model ----
    try:
        from mmseg.apis import init_model as _init_model
        try:
            model = _init_model(cfg, checkpoint=None, device=device)
        except TypeError:
            model = _init_model(cfg, checkpoint=None)
            model = model.to(device)
        model.eval()
        return model, cfg
    except ImportError:
        pass

    # ---- 尝试方式 2: mmseg < 1.0 的 init_segmentor ----
    try:
        from mmseg.apis import init_segmentor
        model = init_segmentor(cfg, checkpoint=None, device=device)
        if model is None:
            # 某些旧版 init_segmentor 无 checkpoint 时可能不返回模型
            raise RuntimeError("init_segmentor 未返回模型（需要 checkpoint）")
        model.eval()
        return model, cfg
    except (ImportError, TypeError):
        pass

    # ---- 尝试方式 3: 手动通过 MODELS registry 构建 ----
    try:
        from mmseg.registry import MODELS
        model = MODELS.build(cfg.model)
        model = model.to(device)
        model.eval()
        return model, cfg
    except Exception:
        pass

    # ---- 尝试方式 4: 通过 mmcv build_from_cfg ----
    try:
        from mmcv.utils import build_from_cfg
        from mmseg.models import build_segmentor
        model = build_segmentor(cfg.model)
        model = model.to(device)
        model.eval()
        return model, cfg
    except Exception:
        pass

    raise RuntimeError(
        "无法从配置文件构建模型——已尝试所有已知 API。\n"
        "请检查 mmsegmentation 版本和安装方式。"
    )


def _load_checkpoint(model: torch.nn.Module, ckpt_path: str) -> None:
    """加载 checkpoint state_dict 到模型。"""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint 不存在: {ckpt_path}")

    # 兼容不同 PyTorch 版本的 torch.load
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location="cpu")

    # 尝试多种常见的 checkpoint 格式
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and any(
        k.startswith("backbone.") or k.startswith("decode_head.") for k in checkpoint
    ):
        state_dict = checkpoint
    else:
        # 尝试将整个 checkpoint 作为 state_dict
        state_dict = checkpoint

    # 去掉可能存在的 module. 前缀（DP/DDP 训练残留）
    new_sd = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_sd[k[7:]] = v
        else:
            new_sd[k] = v

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing:
        warnings.warn(f"Checkpoint 缺少 {len(missing)} 个键，"
                       f"前 5 个: {missing[:5]}")
    if unexpected:
        warnings.warn(f"Checkpoint 多余 {len(unexpected)} 个键，"
                       f"前 5 个: {unexpected[:5]}")

    print(f"[信息] 已加载 checkpoint: {ckpt_path}")
    print(f"  - 匹配键数: {len(new_sd) - len(unexpected)}")
    if missing:
        print(f"  - 缺失键数: {len(missing)}")
    if unexpected:
        print(f"  - 多余键数: {len(unexpected)}")


def _try_extract_data_dirs(cfg) -> tuple:
    """尝试从 MMSegmentation 配置中提取 img_dir / ann_dir / split / suffix。"""
    img_dir = IMG_DIR
    ann_dir = ANN_DIR
    img_suffix = IMG_SUFFIX
    seg_suffix = SEG_MAP_SUFFIX
    split_file = GT_SPLIT

    # ── 辅助：安全提取 dataset 配置的 dict ──
    def _maybe_dict(obj):
        """容纳 mmengine Config / ConfigDict / 普通 dict 等可 .get() 的对象"""
        if hasattr(obj, "get"):
            return obj
        return {}

    try:
        # cfg 可能是 Config 对象或普通字典
        # 兼容两种格式:
        #   格式 A (旧): cfg.data.val_dataloader / cfg.data.test
        #   格式 B (新): cfg.val_dataloader / cfg.test_dataloader (顶层键)
        dataset_cfg = {}
        for container in (cfg, _maybe_dict(cfg).get("data", {})):
            container = _maybe_dict(container)
            for test_key in ("test_dataloader", "val_dataloader", "test", "val"):
                candidate = _maybe_dict(container.get(test_key, {}))
                dataset_cfg = _maybe_dict(candidate.get("dataset", candidate))
                if isinstance(dataset_cfg, dict) and (
                    "img_dir" in dataset_cfg or "ann_dir" in dataset_cfg
                    or "data_prefix" in dataset_cfg
                ):
                    break
            else:
                continue
            break  # found in this container

        dataset_cfg = _maybe_dict(dataset_cfg)
        if dataset_cfg:
            # mmseg < 1.0: img_dir / ann_dir
            if "img_dir" in dataset_cfg:
                img_dir = dataset_cfg["img_dir"]
            if "ann_dir" in dataset_cfg:
                ann_dir = dataset_cfg["ann_dir"]
            # mmseg >= 1.0: data_prefix = dict(img_path=..., seg_map_path=...)
            data_prefix = _maybe_dict(dataset_cfg.get("data_prefix", {}))
            if "img_path" in data_prefix:
                img_dir = data_prefix["img_path"]
            if "seg_map_path" in data_prefix:
                ann_dir = data_prefix["seg_map_path"]
            if "img_suffix" in dataset_cfg:
                img_suffix = dataset_cfg["img_suffix"]
            if "seg_map_suffix" in dataset_cfg:
                seg_suffix = dataset_cfg["seg_map_suffix"]
            if "split" in dataset_cfg:
                split_file = dataset_cfg["split"]
            print(f"[信息] 从 config 自动解析 → img_dir={img_dir}, ann_dir={ann_dir}, "
                  f"img_suffix={img_suffix}, seg_suffix={seg_suffix}, split={split_file}")
    except Exception as e:
        print(f"[信息] 从 config 解析数据目录失败 ({e})，使用默认值")

    return img_dir, ann_dir, img_suffix, seg_suffix, split_file


def _force_target_size_in_config(cfg, target_size: tuple) -> None:
    """
    强制将测试/验证管道中所有与图像尺寸相关的参数替换为 TARGET_SIZE。

    修改 cfg 的以下部分（原地修改）:
      - 'MultiScaleFlipAug' 变换: img_scale → target_size
      - 其内部的 'Resize' / 'ResizeToMultiple' 子变换: img_scale/scale/size → target_size
      - 普通 'Resize' / 'ResizeToMultiple' 变换: img_scale/scale/size → target_size
      - 其他含 'img_scale' 键的变换: img_scale → target_size
      - keep_ratio 保持原值不变

    Args:
        cfg:         mmengine Config 对象
        target_size: 目标尺寸 (H, W)，如 (640, 640)
    """
    if target_size is None:
        return

    target_size = tuple(target_size)

    for pipeline_key in ("test", "val"):
        try:
            data_cfg = cfg.get("data", {}) if hasattr(cfg, "get") else getattr(cfg, "data", {})
            if not isinstance(data_cfg, dict):
                continue
            split_cfg = data_cfg.get(pipeline_key, {})
            if not isinstance(split_cfg, dict):
                continue
            pipeline = split_cfg.get("pipeline", [])
            if not isinstance(pipeline, (list, tuple)):
                continue

            modified_count = 0
            for transform in pipeline:
                if not isinstance(transform, dict):
                    continue

                t_type = transform.get("type", "")

                if t_type == "MultiScaleFlipAug":
                    # MultiScaleFlipAug 使用 'img_scale' 参数
                    if "img_scale" in transform:
                        old_scale = transform["img_scale"]
                        transform["img_scale"] = target_size
                        modified_count += 1
                        print(
                            f"[信息] 已将 {pipeline_key} pipeline 中 "
                            f"MultiScaleFlipAug 的 img_scale: {old_scale} → {target_size}"
                        )
                    # 同时检查 MultiScaleFlipAug 内部的 transforms 列表
                    transforms_list = transform.get("transforms", [])
                    for sub_t in transforms_list:
                        if isinstance(sub_t, dict):
                            sub_type = sub_t.get("type", "")
                            if sub_type in ("Resize", "ResizeToMultiple"):
                                for scale_key in ("img_scale", "scale", "size"):
                                    if scale_key in sub_t:
                                        old = sub_t[scale_key]
                                        sub_t[scale_key] = target_size
                                        modified_count += 1
                                        print(
                                            f"[信息] 已将 {pipeline_key} pipeline 中 "
                                            f"MultiScaleFlipAug/{sub_type} 的 "
                                            f"{scale_key}: {old} → {target_size}"
                                        )
                                        break

                elif t_type in ("Resize", "ResizeToMultiple"):
                    for scale_key in ("img_scale", "scale", "size"):
                        if scale_key in transform:
                            old = transform[scale_key]
                            transform[scale_key] = target_size
                            modified_count += 1
                            print(
                                f"[信息] 已将 {pipeline_key} pipeline 中 "
                                f"{t_type} 的 {scale_key}: {old} → {target_size}"
                            )
                            break

                else:
                    # 其他变换如果包含 img_scale 也一并替换
                    if "img_scale" in transform:
                        old = transform["img_scale"]
                        transform["img_scale"] = target_size
                        modified_count += 1
                        print(
                            f"[信息] 已将 {pipeline_key} pipeline 中 "
                            f"{t_type} 的 img_scale: {old} → {target_size}"
                        )

            if modified_count > 0:
                print(
                    f"[信息] {pipeline_key} pipeline: 共修改 {modified_count} 个变换的尺寸参数"
                )
        except Exception as e:
            print(f"[信息] 无法修改 {pipeline_key} pipeline: {e}")


# ============================================================
#  数据集类
# ============================================================

class SegmentationEvalDataset(Dataset):
    """
    语义分割验证集数据集。

    每个样本:
      - image: PIL RGB 图像
      - mask:  PIL 灰度标注 (值 ∈ [0, NUM_CLASSES-1] 或 IGNORE_INDEX)
      - name:  样本名（不含扩展名）
      - orig_size: 原始图像尺寸 (H, W)
    """

    def __init__(
        self,
        data_root: str,
        split_path: str,
        img_dir: str,
        ann_dir: str,
        img_suffix: str = ".jpg",
        seg_suffix: str = ".png",
        num_classes: int = 13,
        ignore_index: int = 255,
        test_size: tuple = None,
        keep_ratio: bool = True,
        size_divisor: int = 32,
        mean: list = None,
        std: list = None,
    ):
        self.data_root = data_root
        self.img_dir = _resolve(img_dir, data_root)
        self.ann_dir = _resolve(ann_dir, data_root)
        self.img_suffix = img_suffix
        self.seg_suffix = seg_suffix
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.test_size = test_size
        self.keep_ratio = keep_ratio
        self.size_divisor = size_divisor
        self.mean = np.array(mean, dtype=np.float32) if mean else None
        self.std  = np.array(std,  dtype=np.float32) if std  else None

        self.samples = _load_split(split_path)
        if not self.samples:
            raise RuntimeError(f"Split 文件为空或不存在: {split_path}")

        # 预检查：第一个样本的图像和标注是否存在
        first_img = os.path.join(self.img_dir, self.samples[0] + self.img_suffix)
        first_ann = os.path.join(self.ann_dir, self.samples[0] + self.seg_suffix)
        if not os.path.exists(first_img):
            raise FileNotFoundError(
                f"找不到样本图像，请检查 IMG_DIR / IMG_SUFFIX。\n"
                f"  期望路径: {first_img}\n"
                f"  样本名: {self.samples[0]}"
            )
        if not os.path.exists(first_ann):
            raise FileNotFoundError(
                f"找不到样本标注，请检查 ANN_DIR / SEG_MAP_SUFFIX。\n"
                f"  期望路径: {first_ann}"
            )

        print(f"[信息] 数据集加载完成: {len(self.samples)} 个样本")
        print(f"  - 图像目录: {self.img_dir}")
        print(f"  - 标注目录: {self.ann_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name = self.samples[idx]

        # 加载图像与标注
        img_path = os.path.join(self.img_dir, name + self.img_suffix)
        mask_path = os.path.join(self.ann_dir, name + self.seg_suffix)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        orig_size = (image.height, image.width)  # PIL: (H, W)

        # 转为 numpy 数组
        image_np = np.array(image, dtype=np.float32)
        mask_np  = np.array(mask, dtype=np.int64)

        # 若标注为 RGB 调色板格式，取第一个通道
        if mask_np.ndim == 3:
            mask_np = mask_np[:, :, 0]

        # --- 预处理：仅缩放图像 ---
        # mask 保持原始尺寸不变 → 评估时 logits 插值回 orig_size 后与 mask 对齐
        if self.test_size is not None:
            if self.keep_ratio:
                image_np = self._resize_image_keep_ratio(
                    image_np, self.test_size, self.size_divisor
                )
            else:
                image_np = self._resize(image_np, self.test_size, "bilinear")
        else:
            # 不缩放，但对齐到 divisor
            h, w = image_np.shape[:2]
            new_h = ((h + self.size_divisor - 1) // self.size_divisor) * self.size_divisor
            new_w = ((w + self.size_divisor - 1) // self.size_divisor) * self.size_divisor
            if (new_h != h) or (new_w != w):
                image_np = self._resize(image_np, (new_h, new_w), "bilinear")

        # 归一化: (H, W, 3) → (3, H, W)，除以 255 并应用 mean/std
        image_np = image_np / 255.0
        if self.mean is not None:
            image_np = (image_np - self.mean) / self.std

        image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float()
        mask_tensor  = torch.from_numpy(mask_np).long()

        # 构建 img_metas（旧版 mmseg forward 需要，shape 格式为 (H, W, C)）
        cur_h, cur_w = image_tensor.shape[1], image_tensor.shape[2]
        img_metas = {
            "ori_shape":   (*orig_size, 3),   # (H, W, 3)
            "img_shape":   (cur_h, cur_w, 3),  # (H, W, 3)
            "pad_shape":   (cur_h, cur_w, 3),  # (H, W, 3)
            "scale_factor": 1.0,
            "flip":        False,
            "filename":    name,
        }

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "name": name,
            "orig_size": orig_size,
            "img_metas": img_metas,
        }

    @staticmethod
    def _resize(arr: np.ndarray, size: tuple, mode: str) -> np.ndarray:
        """调整数组尺寸 (H, W) 或 (H, W, C)。优先使用 OpenCV，回退到 PIL。
        保持输入数组的维度数量不变。"""
        h, w = size  # size = (H, W)
        is_2d = (arr.ndim == 2)

        try:
            import cv2
            interp = cv2.INTER_NEAREST if mode == "nearest" else cv2.INTER_LINEAR
            return cv2.resize(arr, (w, h), interpolation=interp)
        except ImportError:
            pass

        # ---- PIL 回退 ----
        if is_2d:
            pil_img = Image.fromarray(arr.astype(np.uint8))
        else:
            pil_img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        pil_resample = Image.NEAREST if mode == "nearest" else Image.BILINEAR
        pil_resized = pil_img.resize((w, h), resample=pil_resample)
        return np.array(pil_resized)

    def _resize_image_keep_ratio(
        self, image: np.ndarray, target_size: tuple, divisor: int
    ) -> np.ndarray:
        """
        保持宽高比缩放图像，使长边不超过 target_size 中的较大值，
        然后对齐至 divisor 的倍数。仅处理图像，不处理 mask。
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        max_long = max(target_h, target_w)

        # 按长边缩放
        scale = max_long / max(h, w)
        new_h = int(h * scale)
        new_w = int(w * scale)

        # 对齐 divisor
        new_h = ((new_h + divisor - 1) // divisor) * divisor
        new_w = ((new_w + divisor - 1) // divisor) * divisor

        return self._resize(image, (new_h, new_w), "bilinear")


# ============================================================
#  指标计算
# ============================================================

def compute_confusion_matrix(
    pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore_index: int
) -> np.ndarray:
    """
    计算混淆矩阵（仅考虑有效像素）。

    Args:
        pred:         预测标签 (H, W) 或 (N,)
        gt:           真实标签 (H, W) 或 (N,)
        num_classes:  类别数
        ignore_index: 忽略标签值

    Returns:
        confusion_matrix: (num_classes, num_classes)
          confusion_matrix[i, j] = 真实类别 i 被预测为类别 j 的像素数
    """
    mask = (gt != ignore_index)
    pred = pred[mask]
    gt   = gt[mask]

    cm = np.bincount(
        num_classes * gt + pred,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).astype(np.float64)

    return cm


def compute_metrics_from_cm(cm: np.ndarray, class_names: list = None) -> dict:
    """
    从混淆矩阵计算所有评估指标。

    Args:
        cm:          混淆矩阵 (num_classes, num_classes)
        class_names: 类别名称列表，默认使用数字索引

    Returns:
        dict 包含:
          - OA:             Overall Accuracy
          - mIoU:           mean IoU (对所有有效类别取平均)
          - Mean_F1:        mean F1-score
          - per_class_IoU:  dict, 各类别 IoU
          - per_class_F1:   dict, 各类别 F1
          - per_class_Precision: dict
          - per_class_Recall:    dict
          - confusion_matrix:    numpy 数组
          - valid_classes:       list, 存在于验证集中的类别索引
    """
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    # 对角线 = 正确预测
    diag = np.diag(cm)

    # 每个类别的真实像素总数 (行求和)
    sum_row = cm.sum(axis=1)
    # 每个类别的预测像素总数 (列求和)
    sum_col = cm.sum(axis=0)

    # 存在于验证集的类别（真实像素数 > 0）
    valid = sum_row > 0

    # ---- OA ----
    oa = diag.sum() / (cm.sum() + 1e-10)

    # ---- 各类别 IoU ----
    union = sum_row + sum_col - diag
    iou = np.where(union > 0, diag / union, np.nan)

    # ---- 各类别 Precision / Recall / F1 ----
    precision = np.where(sum_col > 0, diag / sum_col, np.nan)
    recall    = np.where(sum_row > 0, diag / sum_row, np.nan)
    f1 = np.where(
        (precision + recall) > 0,
        2 * precision * recall / (precision + recall),
        np.nan,
    )

    # ---- mIoU & Mean F1 (仅对有效类别取平均) ----
    miou    = np.nanmean(iou[valid]) if valid.any() else float("nan")
    mean_f1 = np.nanmean(f1[valid])  if valid.any() else float("nan")

    # 构建各类别字典
    per_class_iou  = {}
    per_class_f1   = {}
    per_class_prec = {}
    per_class_rec  = {}
    for i in range(num_classes):
        per_class_iou[class_names[i]]  = float(iou[i])  if not np.isnan(iou[i])  else None
        per_class_f1[class_names[i]]   = float(f1[i])   if not np.isnan(f1[i])   else None
        per_class_prec[class_names[i]] = float(precision[i]) if not np.isnan(precision[i]) else None
        per_class_rec[class_names[i]]  = float(recall[i])    if not np.isnan(recall[i])    else None

    return {
        "OA":                 float(oa),
        "mIoU":               float(miou),
        "Mean_F1":            float(mean_f1),
        "per_class_IoU":      per_class_iou,
        "per_class_F1":       per_class_f1,
        "per_class_Precision": per_class_prec,
        "per_class_Recall":   per_class_rec,
        "confusion_matrix":   cm,
        "valid_classes":      [class_names[i] for i in range(num_classes) if valid[i]],
    }


# ============================================================
#  评估主循环
# ============================================================

def _eval_collate(batch: list) -> dict:
    """
    自定义 collate 函数——避免 img_metas（dict）被默认 collate 合并成 dict-of-lists。
    保持 img_metas 为 list of dict。
    """
    collated = {}
    for key in batch[0]:
        if key == "img_metas":
            # 保持为 list of dict，不 stack
            collated[key] = [item[key] for item in batch]
        elif key in ("name",):
            collated[key] = [item[key] for item in batch]
        elif key == "orig_size":
            collated[key] = [item[key] for item in batch]
        else:
            # image / mask — 默认 torch.stack
            collated[key] = torch.utils.data.dataloader.default_collate(
                [item[key] for item in batch]
            )
    return collated


def _model_forward(model: torch.nn.Module, images: torch.Tensor, img_metas_list: list) -> torch.Tensor:
    """
    调用模型前向，返回 (B, C, H_out, W_out) 的 logits 张量。

    按优先级尝试:
      1. model(images, mode='tensor')          —— mmseg >= 1.0
      2. model.encode_decode(images, img_metas) —— mmseg BaseSegmentor
      3. model(images, img_metas, return_loss=False)  —— 旧版 mmseg
      4. model(images)                          —— 最简调用
    """
    # ---- 方式 1: 新版 mmseg (mode='tensor') ----
    try:
        output = model(images, mode="tensor")
        if isinstance(output, torch.Tensor):
            return output
    except (TypeError, ValueError):
        pass

    # ---- 方式 2: encode_decode（部分 mmseg 版本支持的测试接口） ----
    try:
        output = model.encode_decode(images, img_metas_list)
        if isinstance(output, torch.Tensor):
            return output.unsqueeze(0) if output.ndim == 3 else output
    except (TypeError, AttributeError):
        pass

    # ---- 方式 3: 旧版 mmseg (img_metas + return_loss) ----
    try:
        output = model(images, img_metas_list, return_loss=False)
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (list, tuple)):
            return output[0]
        if isinstance(output, dict):
            return output.get("seg_logits", output.get("out", list(output.values())[0]))
    except (TypeError, ValueError):
        pass

    # ---- 方式 4: 最简调用，然后从返回值中解析 logits ----
    try:
        output = model(images)
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (list, tuple)):
            return output[0]
        if isinstance(output, dict):
            return output.get("seg_logits", output.get("out", list(output.values())[0]))
    except (TypeError, ValueError):
        pass

    raise RuntimeError(
        "无法调用模型前向——已尝试所有已知 API。"
        "请检查模型类型和 mmsegmentation 版本。"
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    num_classes: int,
    ignore_index: int,
    device: str,
    class_names: list = None,
) -> dict:
    """
    在验证集上运行全量评估。

    Returns:
        metrics: compute_metrics_from_cm 的返回字典
    """
    model.eval()
    cm_total = np.zeros((num_classes, num_classes), dtype=np.float64)
    total_samples = len(dataloader.dataset)

    try:
        from tqdm import tqdm
        pbar = tqdm(dataloader, desc="Evaluating", unit="sample")
    except ImportError:
        pbar = dataloader
        print("[信息] 未安装 tqdm，不显示进度条")

    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device)          # (B, 3, H, W)
        masks  = batch["mask"].cpu().numpy()         # (B, H, W)  — 保持在 CPU
        img_metas_list = batch["img_metas"]          # list of dict

        # ---- 模型前向（兼容多种 mmseg API） ----
        logits = _model_forward(model, images, img_metas_list)

        # ---- 将 logits 双线性插值回原始尺寸 ----
        for b in range(logits.shape[0]):
            pred_logits = logits[b:b+1]                    # (1, C, H_in, W_in)
            # 从 img_metas 取原始尺寸 (H, W) — 比 orig_sizes 更可靠
            ori_shape = img_metas_list[b]["ori_shape"]     # (H, W, 3)
            orig_h, orig_w = ori_shape[0], ori_shape[1]

            if (pred_logits.shape[2] != orig_h) or (pred_logits.shape[3] != orig_w):
                pred_logits = F.interpolate(
                    pred_logits,
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )

            pred_label = pred_logits.argmax(dim=1).squeeze(0).cpu().numpy()  # (H, W)
            gt_label   = masks[b]

            # 累积混淆矩阵
            cm_total += compute_confusion_matrix(
                pred_label, gt_label, num_classes, ignore_index
            )

        if isinstance(pbar, type(dataloader)):
            # 无 tqdm 时的简单进度输出
            if (batch_idx + 1) % max(1, total_samples // 10) == 0:
                print(f"  ... {batch_idx + 1}/{len(dataloader)} batches")

    # ---- 计算最终指标 ----
    metrics = compute_metrics_from_cm(cm_total, class_names)
    return metrics


# ============================================================
#  结果输出
# ============================================================

def format_percent(value: float, decimals: int = 2) -> str:
    """将 [0,1] 区间的值格式化为百分比字符串，None → 'N/A'。"""
    if value is None or np.isnan(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def print_and_save(metrics: dict, output_dir: str, class_names: list = None):
    """打印评估结果到终端并保存 txt / pkl 文件。"""
    os.makedirs(output_dir, exist_ok=True)

    num_classes = metrics["confusion_matrix"].shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    # ---- 构建文本报告 ----
    lines = []
    lines.append("=" * 72)
    lines.append("  语义分割验证集评估结果")
    lines.append("=" * 72)
    lines.append(f"  评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  类别总数: {num_classes}")
    lines.append(f"  存在于验证集的类别: {', '.join(metrics['valid_classes'])}")
    lines.append("")

    # 总体指标
    lines.append("-" * 72)
    lines.append("  总体指标")
    lines.append("-" * 72)
    lines.append(f"  OA (Overall Accuracy) : {format_percent(metrics['OA'])}")
    lines.append(f"  mIoU (mean IoU)       : {format_percent(metrics['mIoU'])}")
    lines.append(f"  Mean F1-Score         : {format_percent(metrics['Mean_F1'])}")
    lines.append("")

    # 各类别指标
    lines.append("-" * 72)
    lines.append(f"  {'Class':<20s} {'IoU':>10s}  {'F1':>10s}  {'Precision':>10s}  {'Recall':>10s}")
    lines.append("-" * 72)

    for i in range(num_classes):
        name = class_names[i]
        iou  = metrics["per_class_IoU"].get(name)
        f1   = metrics["per_class_F1"].get(name)
        prec = metrics["per_class_Precision"].get(name)
        rec  = metrics["per_class_Recall"].get(name)
        lines.append(
            f"  {name:<20s} {format_percent(iou):>10s}  "
            f"{format_percent(f1):>10s}  {format_percent(prec):>10s}  "
            f"{format_percent(rec):>10s}"
        )

    lines.append("-" * 72)
    lines.append("")

    # 混淆矩阵
    lines.append("-" * 72)
    lines.append("  混淆矩阵 (行=GT, 列=Pred)")
    lines.append("-" * 72)
    cm = metrics["confusion_matrix"].astype(np.int64)
    # 表头
    header = "      " + " ".join(f"{class_names[j]:>6s}" for j in range(num_classes))
    lines.append(header)
    for i in range(num_classes):
        row = " ".join(f"{cm[i, j]:6d}" for j in range(num_classes))
        lines.append(f"  {class_names[i]:<4s} {row}")
    lines.append("")

    report = "\n".join(lines)

    # 终端输出
    print("\n" + report)

    # 保存 txt
    txt_path = os.path.join(output_dir, "eval_results.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[信息] 文本报告已保存至: {txt_path}")

    # 保存 pkl（结构化数据，方便后续分析）
    pkl_path = os.path.join(output_dir, "eval_results.pkl")
    pkl_data = {
        "OA": metrics["OA"],
        "mIoU": metrics["mIoU"],
        "Mean_F1": metrics["Mean_F1"],
        "per_class_IoU": metrics["per_class_IoU"],
        "per_class_F1": metrics["per_class_F1"],
        "per_class_Precision": metrics["per_class_Precision"],
        "per_class_Recall": metrics["per_class_Recall"],
        "confusion_matrix": metrics["confusion_matrix"],
        "class_names": class_names,
        "eval_timestamp": datetime.now().isoformat(),
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(pkl_data, f)
    print(f"[信息] 结构化结果已保存至: {pkl_path}")


# ============================================================
#  主函数
# ============================================================

def main():
    # ---- 路径解析 ----
    project_root = _norm_path(PROJECT_ROOT)
    config_path   = _resolve(CONFIG_PATH,      project_root)
    checkpoint_path = _resolve(CHECKPOINT_PATH, project_root)
    data_root     = _norm_path(DATA_ROOT)
    split_path    = _resolve(GT_SPLIT, data_root)
    output_dir    = _resolve(OUTPUT_DIR, project_root)

    print("=" * 72)
    print("  语义分割评估脚本")
    print("=" * 72)
    print(f"  项目根目录:   {project_root}")
    print(f"  配置文件:     {config_path}")
    print(f"  权重文件:     {checkpoint_path}")
    print(f"  数据集根目录: {data_root}")
    print(f"  Split 文件:   {split_path}")
    print(f"  输出目录:     {output_dir}")
    print(f"  设备:         {DEVICE}")
    print("")

    # ---- 设备检查 ----
    if DEVICE == "cuda" and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退至 CPU")
        device = "cpu"
    else:
        device = DEVICE

    # ---- 将项目根目录加入 sys.path（确保 mmseg 等模块可导入） ----
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # ---- 注册自定义模块（必须在构建模型之前完成） ----
    import model   # noqa: F401 — 注册 MM_VSSM backbone 到 mmseg registry

    # ---- 构建模型 ----
    print("[信息] 正在从配置文件构建模型 ...")
    model, cfg = _build_model_from_config(config_path, device)

    # ---- 强制将测试管道中的图像尺寸替换为 TARGET_SIZE ----
    _force_target_size_in_config(cfg, TARGET_SIZE)

    # ---- 加载权重 ----
    _load_checkpoint(model, checkpoint_path)

    # ---- 尝试从配置中提取数据集参数 ----
    img_dir, ann_dir, img_suffix, seg_suffix, cfg_split = _try_extract_data_dirs(cfg)

    # 若 config 提供了 split 路径，优先使用（可能是相对于 data_root 的路径）
    if cfg_split != GT_SPLIT:
        print(f"[信息] 从 config 读取到 split 文件: {cfg_split}")
        split_path = _resolve(cfg_split, data_root)

    print(f"[信息] 图像目录: {img_dir}  (后缀: {img_suffix})")
    print(f"[信息] 标注目录: {ann_dir}  (后缀: {seg_suffix})")

    # ---- 尝试从配置中提取测试时的图像尺寸 ----
    global TEST_IMG_SIZE, KEEP_RATIO
    try:
        test_pipeline = (
            cfg.get("test_pipeline", None)
            if hasattr(cfg, "get")
            else getattr(cfg, "test_pipeline", None)
        )
        if test_pipeline is None:
            data_cfg = cfg.get("data", {}) if hasattr(cfg, "get") else getattr(cfg, "data", {})
            test_cfg = data_cfg.get("test", {}) if isinstance(data_cfg, dict) else {}
            test_pipeline = test_cfg.get("pipeline", [])

        if isinstance(test_pipeline, (list, tuple)):
            for transform in test_pipeline:
                if hasattr(transform, "get"):
                    t_type = transform.get("type", "")
                    if t_type in ("Resize", "ResizeToMultiple"):
                        scale = transform.get("scale", transform.get("size", None))
                        keep_ratio = transform.get("keep_ratio", KEEP_RATIO)
                        if scale is not None:
                            if isinstance(scale, (list, tuple)) and len(scale) == 2:
                                TEST_IMG_SIZE = tuple(scale)
                                KEEP_RATIO = keep_ratio
                                print(f"[信息] 从 config test_pipeline 读取到推理尺寸: "
                                       f"{TEST_IMG_SIZE}, keep_ratio={KEEP_RATIO}")
                            break
    except Exception:
        pass  # 解析失败则使用默认值

    # ---- 强制使用 TARGET_SIZE（覆盖从 config 读取的值） ----
    if TARGET_SIZE is not None:
        TEST_IMG_SIZE = TARGET_SIZE
        KEEP_RATIO = False  # 固定尺寸推断，不保持宽高比
        print(f"[信息] TARGET_SIZE 已设置，强制 TEST_IMG_SIZE={TARGET_SIZE}, "
              f"KEEP_RATIO=False")

    if TEST_IMG_SIZE is not None:
        print(f"[信息] 最终推理尺寸: {TEST_IMG_SIZE}, keep_ratio={KEEP_RATIO}")
    else:
        print("[信息] 使用原始图像尺寸进行推理（无缩放）")

    # ---- 构建 DataLoader ----
    dataset = SegmentationEvalDataset(
        data_root=data_root,
        split_path=split_path,
        img_dir=img_dir,
        ann_dir=ann_dir,
        img_suffix=img_suffix,
        seg_suffix=seg_suffix,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        test_size=TEST_IMG_SIZE,
        keep_ratio=KEEP_RATIO,
        size_divisor=SIZE_DIVISOR,
        mean=MEAN,
        std=STD,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda"),
        drop_last=False,
        collate_fn=_eval_collate,  # 防止 img_metas 被默认 collate 损坏
    )

    # ---- 类别名称 ----
    class_names = [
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

    # ---- 运行评估 ----
    print("\n[信息] 开始评估 ...")
    metrics = evaluate(
        model=model,
        dataloader=dataloader,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        device=device,
        class_names=class_names,
    )

    # ---- 输出结果 ----
    print_and_save(metrics, output_dir, class_names)

    print("\n[完成] 评估结束。")


if __name__ == "__main__":
    main()
