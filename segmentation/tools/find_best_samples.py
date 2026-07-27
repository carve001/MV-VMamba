#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 逐类别最佳样本查找脚本
 ================================================================================

 功能:
   - 遍历验证集所有图像，对每张图计算每个类别的 IoU
   - 为每个类别找出 IoU 最高的样本
   - 打印结果表格
   - 可选: 将最佳样本复制到指定目录 (--copy-dir)
   - 可选: 生成带轮廓的各类别最佳样本网格图 (--draw-contours)

 用法:
   python tools/find_best_samples.py \
       --config segmentation/configs/vssm/upernet_vssm_ccm_no_global.py \
       --checkpoint work_dirs/ccm_no_global/iter_160000.pth

   python tools/find_best_samples.py \
       --config segmentation/configs/vssm/upernet_vssm_ccm_no_global.py \
       --checkpoint work_dirs/ccm_no_global/iter_160000.pth \
       --copy-dir work_dirs/best_samples \
       --draw-contours

 依赖:
   pip install torch torchvision mmengine mmsegmentation opencv-python numpy pillow tqdm
   (需要 mamba_ssm 若使用 VMamba 系列模型)
================================================================================
"""

import argparse
import os
import os.path as osp
import shutil
import sys
import warnings
from collections import OrderedDict

# 屏蔽无害的第三方库 deprecation 警告
warnings.filterwarnings("ignore", message=".*register_pytree_node.*")
warnings.filterwarnings("ignore", message=".*_register_pytree_node.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# --- OpenCV: 延迟导入，失败时仅禁用轮廓功能 ---
_CV2_AVAILABLE = False
_cv2 = None
try:
    import cv2 as _cv2
    _CV2_AVAILABLE = True
except ImportError:
    pass


# ==============================================================================
#  sys.path 配置 --- 确保能导入 segmentation / classification 下的自定义模块
# ==============================================================================

# --- 项目根目录自动检测 ---
# 脚本可能放在 tools/ 或 segmentation/tools/ 下，向上查找 vmamba.py 或
# segmentation/model.py 来确定项目根目录
_SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
_PROJECT_ROOT = None
for _candidate in [_SCRIPT_DIR, osp.dirname(_SCRIPT_DIR), osp.dirname(osp.dirname(_SCRIPT_DIR))]:
    if osp.exists(osp.join(_candidate, "vmamba.py")) or \
       osp.exists(osp.join(_candidate, "segmentation", "model.py")):
        _PROJECT_ROOT = osp.abspath(_candidate)
        break
if _PROJECT_ROOT is None:
    _PROJECT_ROOT = osp.dirname(_SCRIPT_DIR)  # fallback

_SEG_ROOT = osp.join(_PROJECT_ROOT, "segmentation")
_CLS_ROOT = osp.join(_PROJECT_ROOT, "classification")

# 将项目根目录、segmentation/、classification/ 加入 sys.path
for _p in [_PROJECT_ROOT, _SEG_ROOT, _CLS_ROOT]:
    if osp.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

print(f"[信息] 项目根目录: {_PROJECT_ROOT}")
print(f"[信息] sys.path 头部: {sys.path[:3]}")
print()

# --- 注册自定义模块 (必须在构建模型前发生) ---
_import_errors = []

for _mod_name in ["model", "ccm_net", "mmseg.datasets.uavm"]:
    try:
        _mod = __import__(_mod_name)
        _mod_file = getattr(_mod, "__file__", "unknown")
        print(f"  V 已导入 {_mod_name:<25s} <- {_mod_file}")
    except ImportError as e:
        _import_errors.append(f"{_mod_name}: {e}")
        print(f"  X 导入失败 {_mod_name}: {e}")

if _import_errors:
    print("\n[警告] 部分自定义模块导入失败，模型构建可能出错。")
    print(f"  sys.path 当前包含:")
    for i, p in enumerate(sys.path[:8]):
        print(f"    [{i}] {p}")
    print()

# 验证 registry 状态 (尽早发现问题)
try:
    from mmseg.registry import MODELS as MMSEG_MODELS
    registered_keys = list(MMSEG_MODELS.module_dict.keys())
    relevant = [k for k in registered_keys if any(
        kw in k.lower() for kw in ["dual", "vssm", "ccm"]
    )]
    print(f"  [registry] mmseg MODELS 中已注册的相关类: {relevant if relevant else '(无)'}")
    if "DualBranchNet" not in MMSEG_MODELS.module_dict:
        print("  [警告] DualBranchNet 未找到！ccm_net.py 的 @MODELS.register_module() 可能未执行。")
        print(f"          mmseg MODELS 总共注册了 {len(registered_keys)} 个类。")
except Exception as e:
    print(f"  [警告] 无法检查 mmseg registry: {e}")
    import traceback
    traceback.print_exc()

# ==============================================================================
#  常量
# ==============================================================================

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

NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 255
IMG_SIZE = (640, 640)

# ImageNet 均值 & 标准差 (与 mmseg data_preprocessor 一致)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 轮廓绘制常量
CONTOUR_COLOR = (255, 0, 0)    # BGR 红色
CONTOUR_THICKNESS = 2
MOSAIC_COLS = 3                 # 每行 3 列 → 13 类 = 5 行
MOSAIC_TILE_SIZE = (640, 640)
MOSAIC_DPI = 300


# ==============================================================================
#  参数解析
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="逐类别查找验证集上 IoU 最高的样本图像",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本用法
  python tools/find_best_samples.py \\
      --config segmentation/configs/vssm/upernet_vssm_ccm_no_global.py \\
      --checkpoint work_dirs/ccm_no_global/iter_160000.pth

  # 同时复制最佳样本并生成轮廓图
  python tools/find_best_samples.py \\
      --config segmentation/configs/vssm/upernet_vssm_ccm_no_global.py \\
      --checkpoint work_dirs/ccm_no_global/iter_160000.pth \\
      --copy-dir work_dirs/best_samples \\
      --draw-contours

注意: 脚本必须在项目根目录 (E:/VMamba) 下运行。
      配置文件路径相对于项目根目录或使用绝对路径均可。
        """,
    )
    parser.add_argument(
        "--config", required=True,
        help="mmseg 配置文件路径 (相对于项目根目录或绝对路径)",
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="权重文件 .pth 路径 (相对于项目根目录或绝对路径)",
    )
    parser.add_argument(
        "--data-root", default="/home/carve/data",
        help="数据集根目录 (default: /home/carve/data)",
    )
    parser.add_argument(
        "--split", default="ImageSets/val.txt",
        help="验证集 split 文件，相对于 DATA_ROOT (default: ImageSets/val.txt)",
    )
    parser.add_argument(
        "--img-dir", default="test",
        help="图片子目录，相对于 DATA_ROOT (default: test)",
    )
    parser.add_argument(
        "--ann-dir", default="gt",
        help="标注子目录，相对于 DATA_ROOT (default: gt)",
    )
    parser.add_argument(
        "--device", default="cuda:0",
        help="推理设备 (default: cuda:0)",
    )
    parser.add_argument(
        "--copy-dir", default=None,
        help="若指定，将最佳样本图片和标注复制到此目录",
    )
    parser.add_argument(
        "--draw-contours", action="store_true", default=False,
        help="生成带 GT 轮廓的最佳样本网格大图 "
             "(需 opencv-python, 输出到 <copy-dir>/class_contours.png, "
             "若未指定 --copy-dir 则输出到 work_dirs/best_samples/)",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        print("\n[提示] 请提供 --config 和 --checkpoint 参数。")
        print("  示例:")
        print("    python tools/find_best_samples.py \\")
        print("        --config segmentation/configs/vssm/upernet_vssm_ccm_no_global.py \\")
        print("        --checkpoint work_dirs/ccm_no_global/iter_160000.pth")
        sys.exit(0)

    return parser.parse_args()


# ==============================================================================
#  数据加载 & 预处理
# ==============================================================================

def preprocess_image(img_path: str, device: str = "cuda:0") -> torch.Tensor:
    """加载并预处理单张图像 -> (1, 3, 640, 640) tensor。"""
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_np = (img_np - MEAN) / STD
    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def load_ground_truth(gt_path: str) -> np.ndarray:
    """加载标注并 resize 到 (640, 640)，返回 uint8 numpy。"""
    gt = Image.open(gt_path)
    gt = gt.resize(IMG_SIZE, Image.NEAREST)
    return np.array(gt, dtype=np.uint8)


# ==============================================================================
#  模型构建 & 权重加载
# ==============================================================================

def build_model(config_path: str, checkpoint_path: str,
                device: str = "cuda:0"):
    """构建模型并加载权重。

    Returns:
        model (nn.Module): eval 模式下的 PyTorch 模型
        cfg (Config): mmengine 配置对象
    """
    from mmengine.config import Config
    from mmseg.registry import MODELS  # 与 ccm_net.py 使用相同的 registry

    cfg = Config.fromfile(config_path)

    # --- 自定义模块已在模块顶层导入，此处只做验证 ---
    if "DualBranchNet" not in MODELS.module_dict:
        registered = [k for k in MODELS.module_dict
                      if "dual" in k.lower() or "vssm" in k.lower()]
        all_keys = list(MODELS.module_dict.keys())
        print(f"[错误] DualBranchNet 未注册到 MODELS registry。")
        print(f"  已注册的 VSSM/Dual 相关类: {registered if registered else '(无)'}")
        print(f"  共计注册 {len(all_keys)} 个类")
        print(f"  请确认上方导入日志中 ccm_net 的来源路径是否正确。")
        raise RuntimeError(
            "DualBranchNet 未注册。可能原因:\n"
            "  1. ccm_net.py 不在正确的路径下 (应为 segmentation/ccm_net.py)\n"
            "  2. ccm_net.py 中的 @MODELS.register_module() 内部抛了异常\n"
            "  3. mmseg.registry.MODELS 与 ccm_net 使用的 registry 不一致"
        )

    print(f"[信息] 从配置构建模型: {config_path}")
    model = MODELS.build(cfg.model)
    model = model.to(device)

    # 加载权重
    print(f"[信息] 加载权重: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    # 去除 DDP 的 "module." 前缀
    new_sd = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        new_sd[k] = v

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing:
        print(f"  - 缺失键数: {len(missing)}")
    if unexpected:
        print(f"  - 多余键数: {len(unexpected)}")

    model.eval()
    print(f"  V 模型构建完成 ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M 参数)")
    return model, cfg


# ==============================================================================
#  指标计算
# ==============================================================================

def compute_per_class_iou(pred: np.ndarray, gt: np.ndarray,
                          num_classes: int = NUM_CLASSES,
                          ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """计算单张图像上每个类别的 IoU。

    Args:
        pred: (H, W) 预测标签
        gt:   (H, W) 真实标签
        num_classes: 类别总数
        ignore_index: 忽略的标签值

    Returns:
        iou: np.ndarray of shape (num_classes,)
             值为 NaN 表示该类别在图像中不存在 (无真值也无预测)
             值为 0.0 表示存在但完全错误
    """
    ious = np.full(num_classes, np.nan, dtype=np.float64)

    # 过滤忽略像素
    valid = (gt != ignore_index)

    for c in range(num_classes):
        gt_c = (gt == c) & valid
        pred_c = (pred == c) & valid

        intersection = (gt_c & pred_c).sum()
        union = (gt_c | pred_c).sum()

        if union > 0:
            ious[c] = intersection / union
        # 否则保持 NaN

    return ious


# ==============================================================================
#  轮廓绘制 (--draw-contours)
# ==============================================================================

def draw_class_contour(img_path: str, gt: np.ndarray,
                       class_idx: int, class_name: str,
                       iou: float) -> np.ndarray:
    """在原始图像上绘制指定类别的 GT 轮廓，并标注类别名称与 IoU。

    Args:
        img_path: 原始图像文件路径
        gt: (H, W) uint8 标注 (已 resize 到 IMG_SIZE)
        class_idx: 目标类别索引
        class_name: 类别英文名
        iou: 该类别的 IoU 值

    Returns:
        numpy (H, W, 3) uint8 BGR tile, 尺寸 = MOSAIC_TILE_SIZE
    """
    # 读取原始图像并 resize
    img = _cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"无法读取: {img_path}")
    img = _cv2.resize(img, IMG_SIZE[::-1])  # cv2 size = (W, H)

    # 提取当前类别二值掩码
    mask = (gt == class_idx).astype(np.uint8) * 255
    if mask.sum() == 0:
        # 无该类别像素 → 返回原图 + 文字说明
        result = img.copy()
        _put_text(result, f"{class_name}\nIoU: -- (no GT pixels)")
        return result

    # 找轮廓
    contours, _ = _cv2.findContours(mask, _cv2.RETR_EXTERNAL,
                                     _cv2.CHAIN_APPROX_SIMPLE)

    # 在原图上画红色轮廓
    result = img.copy()
    _cv2.drawContours(result, contours, -1, CONTOUR_COLOR, CONTOUR_THICKNESS)

    # 左上角标注类别名 + IoU
    label = f"{class_name}\nIoU: {iou*100:.1f}%"
    _put_text(result, label)

    return result


def _put_text(image: np.ndarray, text: str,
              pos: tuple = None, font_scale: float = 0.7,
              thickness: int = 2):
    """在 OpenCV 图像左上角叠加多行文本，带半透明黑色背景。"""
    if pos is None:
        pos = (10, 30)
    x0, y0 = pos
    lines = text.split("\n")

    # 先计算背景矩形的尺寸
    font = _cv2.FONT_HERSHEY_SIMPLEX
    line_height = int(28 * font_scale)
    widths = []
    total_h = 0
    for line in lines:
        (tw, th), _ = _cv2.getTextSize(line, font, font_scale, thickness)
        widths.append(tw)
        total_h += line_height

    max_w = max(widths) + 20
    total_h += 10  # padding

    # 半透明背景
    overlay = image.copy()
    _cv2.rectangle(overlay, (x0 - 2, y0 - line_height + 2),
                   (x0 + max_w, y0 + total_h - line_height),
                   (0, 0, 0), -1)
    _cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)

    # 逐行写文字
    y = y0
    for line in lines:
        _cv2.putText(image, line, (x0 + 6, y - 4), font,
                     font_scale, (255, 255, 255), thickness,
                     _cv2.LINE_AA)
        y += line_height


def build_contour_mosaic(tiles: list, cols: int, tile_size: tuple,
                         class_names: list) -> np.ndarray:
    """将各类别 tile 拼接成大图网格。

    Args:
        tiles: list of (np.ndarray or None), 按 class_idx 排列
        cols: 每行列数
        tile_size: (H, W) 每个 cell 的尺寸
        class_names: 类别名称列表

    Returns:
        mosaic: (total_H, total_W, 3) uint8 BGR
    """
    h, w = tile_size
    n = len(tiles)
    rows = (n + cols - 1) // cols

    # 确定每个 cell 的实际尺寸 (所有 cell 等大小)
    cell = np.zeros((h, w, 3), dtype=np.uint8)

    row_images = []
    for r in range(rows):
        row_tiles = []
        for c in range(cols):
            idx = r * cols + c
            if idx < n and tiles[idx] is not None:
                # 缩放 tile 到统一尺寸
                t = tiles[idx]
                if t.shape[:2] != (h, w):
                    t = _cv2.resize(t, (w, h))
                row_tiles.append(t)
            else:
                # 空白格: 深灰底 + "No Sample" 文字
                blank = np.full((h, w, 3), 40, dtype=np.uint8)
                label = (f"({idx}) {class_names[idx]}\nNo Sample"
                         if idx < n else "")
                if label:
                    font = _cv2.FONT_HERSHEY_SIMPLEX
                    line1 = f"({idx}) {class_names[idx]}" if idx < n else ""
                    line2 = "No Sample" if (idx < n and tiles[idx] is None) else ""
                    if line2:
                        _cv2.putText(blank, line1,
                                     (int(w * 0.05), int(h * 0.42)),
                                     font, 0.65, (180, 180, 180), 1, _cv2.LINE_AA)
                        _cv2.putText(blank, line2,
                                     (int(w * 0.05), int(h * 0.42) + 30),
                                     font, 0.65, (180, 180, 180), 1, _cv2.LINE_AA)
                    elif line1:
                        _cv2.putText(blank, line1,
                                     (int(w * 0.05), int(h * 0.48)),
                                     font, 0.65, (180, 180, 180), 1, _cv2.LINE_AA)
                row_tiles.append(blank)
        row_images.append(np.hstack(row_tiles))

    mosaic = np.vstack(row_images)
    return mosaic


# ==============================================================================
#  主流程
# ==============================================================================

def main():
    args = parse_args()

    # --- 路径解析 ---
    def _resolve_path(p: str) -> str:
        """智能解析相对路径，依次尝试多个基础目录。"""
        if osp.isabs(p):
            return osp.abspath(p)
        bases = [
            _PROJECT_ROOT,
            osp.join(_PROJECT_ROOT, "segmentation"),
            osp.join(_PROJECT_ROOT, "classification"),
        ]
        for base in bases:
            candidate = osp.abspath(osp.join(base, p))
            if osp.exists(candidate):
                return candidate
        return osp.abspath(osp.join(_PROJECT_ROOT, p))

    config_path = _resolve_path(args.config)
    checkpoint_path = _resolve_path(args.checkpoint)
    data_root = args.data_root
    split_path = osp.join(data_root, args.split)
    img_dir = osp.join(data_root, args.img_dir)
    ann_dir = osp.join(data_root, args.ann_dir)

    print("=" * 72)
    print("  逐类别最佳样本查找")
    print("=" * 72)
    print(f"  项目根目录: {_PROJECT_ROOT}")
    print(f"  配置文件:   {config_path}")
    print(f"  权重文件:   {checkpoint_path}")
    print(f"  数据集根:   {data_root}")
    print(f"  Split 文件: {split_path}")
    print(f"  图像目录:   {img_dir}")
    print(f"  标注目录:   {ann_dir}")
    print(f"  设备:       {args.device}")
    print(f"  绘制轮廓:   {'是' if args.draw_contours else '否'}")
    print()

    # --- 轮廓功能的前置检查 ---
    if args.draw_contours and not _CV2_AVAILABLE:
        print("[警告] --draw-contours 需要 opencv-python，但未安装。")
        print("       请运行: pip install opencv-python")
        print("       将跳过轮廓绘制，继续原有功能。")
        args.draw_contours = False

    # --- 确定轮廓输出目录 ---
    if args.draw_contours:
        if args.copy_dir:
            contour_out_dir = _resolve_path(args.copy_dir)
        else:
            contour_out_dir = osp.join(_PROJECT_ROOT, "work_dirs", "best_samples")
        os.makedirs(contour_out_dir, exist_ok=True)

    # --- 早期检查: 配置文件 ---
    if not osp.exists(config_path):
        print(f"[错误] 配置文件不存在: {config_path}")
        print(f"  尝试的基准目录:")
        for _b in [_PROJECT_ROOT,
                   osp.join(_PROJECT_ROOT, "segmentation"),
                   osp.join(_PROJECT_ROOT, "classification")]:
            print(f"    {_b}")
        print(f"  入参: --config {args.config}")
        print(f"  提示: 配置文件实际位于 segmentation/configs/ 下。")
        print(f"        可以简写为 configs/vssm/xxx.py (自动在 segmentation/ 下查找)。")
        sys.exit(1)

    # --- 早期检查: 权重文件 ---
    if not osp.exists(checkpoint_path):
        print(f"[错误] 权重文件不存在: {checkpoint_path}")
        found_any = False
        search_roots = [
            osp.join(_PROJECT_ROOT, "work_dirs"),
            osp.join(_SEG_ROOT, "work_dirs"),
            _PROJECT_ROOT,
        ]
        for wd in search_roots:
            if not osp.isdir(wd):
                continue
            for root, dirs, files in os.walk(wd):
                for f in files:
                    if f.endswith(".pth"):
                        found = osp.join(root, f)
                        if not found_any:
                            print(f"  项目中存在以下 .pth 文件:")
                            found_any = True
                        print(f"    -> {found}")
        if not found_any:
            print(f"  未在项目中找到任何 .pth 权重文件。请先训练模型。")
        sys.exit(1)

    # --- 检查设备 ---
    device = args.device
    if "cuda" in device and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退到 CPU")
        device = "cpu"

    # --- 读取验证集 split ---
    if not osp.exists(split_path):
        print(f"[错误] Split 文件不存在: {split_path}")
        sys.exit(1)

    with open(split_path, "r", encoding="utf-8") as f:
        samples = [line.strip() for line in f if line.strip()]
    print(f"[信息] 验证集样本数: {len(samples)}")

    # --- 构建模型 ---
    try:
        model, cfg = build_model(config_path, checkpoint_path, device)
    except Exception as e:
        print(f"[错误] 模型构建失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # --- 初始化最佳样本跟踪 ---
    best_records = {}
    for c in range(NUM_CLASSES):
        best_records[c] = {
            "sample_id": None,
            "iou": -1.0,
            "img_path": None,
            "gt_path": None,
        }

    # --- 各类别统计 ---
    class_has_gt = np.zeros(NUM_CLASSES, dtype=np.int64)

    # --- 遍历验证集 ---
    print(f"\n[信息] 开始推理 {len(samples)} 个样本 ...")
    with torch.no_grad():
        for sample_id in tqdm(samples, desc="Processing", unit="sample"):
            img_path = osp.join(img_dir, f"{sample_id}.png")
            gt_path = osp.join(ann_dir, f"{sample_id}.png")

            if not osp.exists(img_path):
                print(f"\n[警告] 图像不存在，跳过: {img_path}")
                continue
            if not osp.exists(gt_path):
                print(f"\n[警告] 标注不存在，跳过: {gt_path}")
                continue

            # 加载 & 预处理
            try:
                img_tensor = preprocess_image(img_path, device)
                gt = load_ground_truth(gt_path)
            except Exception as e:
                print(f"\n[警告] 加载失败 {sample_id}: {e}")
                continue

            # 模型前向
            try:
                logits = model._forward(img_tensor)  # (1, C, 640, 640)
            except AttributeError:
                try:
                    logits = model(img_tensor, mode="tensor")
                except TypeError:
                    output = model(img_tensor)
                    if isinstance(output, torch.Tensor):
                        logits = output
                    elif isinstance(output, (list, tuple)):
                        logits = output[0]
                    elif hasattr(output, "seg_logits"):
                        logits = output.seg_logits
                    else:
                        print(f"\n[错误] 无法从模型输出中提取 logits: {type(output)}")
                        continue

            pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()  # (640, 640)

            # 计算各类别 IoU
            per_class_iou = compute_per_class_iou(pred, gt)

            for c in range(NUM_CLASSES):
                iou_c = per_class_iou[c]
                if not np.isnan(iou_c):
                    class_has_gt[c] += 1
                    if iou_c > best_records[c]["iou"]:
                        best_records[c]["iou"] = iou_c
                        best_records[c]["sample_id"] = sample_id
                        best_records[c]["img_path"] = img_path
                        best_records[c]["gt_path"] = gt_path
                if (gt == c).sum() > 0:
                    class_has_gt[c] = max(class_has_gt[c], 1)

    # --- 清理模型 ---
    del model
    torch.cuda.empty_cache()

    # --- 打印结果表格 ---
    print("\n")
    print("=" * 90)
    print("  各类别最佳样本 (按 IoU 排序)")
    print("=" * 90)
    header = (f"  {'Class':<5s} {'Name':<24s} {'Best IoU':>10s}  "
              f"{'Sample ID':<40s}")
    print(header)
    print("  " + "-" * 88)

    found_count = 0
    for c in range(NUM_CLASSES):
        rec = best_records[c]
        if rec["sample_id"] is not None:
            iou_str = f"{rec['iou']:.4f} ({rec['iou']*100:.2f}%)"
            print(f"  {c:<5d} {CLASS_NAMES[c]:<24s} {iou_str:>10s}  "
                  f"{rec['sample_id']:<40s}")
            found_count += 1
        else:
            status = "无有效样本" if class_has_gt[c] == 0 else "IoU 始终为 0"
            print(f"  {c:<5d} {CLASS_NAMES[c]:<24s} {'--':>10s}  "
                  f"{status:<40s}")

    print("  " + "-" * 88)
    print(f"  共 {NUM_CLASSES} 个类别，{found_count} 个找到有效最佳样本")
    print("=" * 90)
    print()

    # --- 各类别统计 ---
    print("[统计] 验证集中各类别出现频次:")
    for c in range(NUM_CLASSES):
        iou_val = best_records[c]["iou"]
        iou_disp = f"best IoU={iou_val*100:.1f}%" if iou_val >= 0 else "--"
        print(f"  {c:2d} {CLASS_NAMES[c]:<24s} -> 出现于 {class_has_gt[c]:>5d} 张图  "
              f"({iou_disp})")
    print()

    # --- 可选: 复制最佳样本 ---
    if args.copy_dir:
        copy_dir = _resolve_path(args.copy_dir)
        os.makedirs(copy_dir, exist_ok=True)
        print(f"[复制] 将最佳样本复制到: {copy_dir}")
        print()

        copied = 0
        for c in range(NUM_CLASSES):
            rec = best_records[c]
            if rec["sample_id"] is None:
                print(f"  [跳过] 类别 {c} '{CLASS_NAMES[c]}' 无有效样本")
                continue

            src_img = rec["img_path"]
            src_gt  = rec["gt_path"]
            safe_name = CLASS_NAMES[c].replace(" ", "_").replace("/", "_")
            dst_img = osp.join(copy_dir, f"class_{c:02d}_{safe_name}.png")
            dst_gt  = osp.join(copy_dir, f"class_{c:02d}_{safe_name}_gt.png")

            try:
                if osp.exists(src_img):
                    shutil.copy2(src_img, dst_img)
                else:
                    print(f"  [警告] 源图像不存在: {src_img}")
                if osp.exists(src_gt):
                    shutil.copy2(src_gt, dst_gt)
                else:
                    print(f"  [警告] 源标注不存在: {src_gt}")
                print(f"  V 类别 {c:2d} '{CLASS_NAMES[c]}' -> "
                      f"class_{c:02d}_{safe_name}.png  "
                      f"(IoU={rec['iou']*100:.1f}%)")
                copied += 1
            except Exception as e:
                print(f"  X 类别 {c} 复制失败: {e}")

        print(f"\n[完成] 共复制 {copied} 个类别的最佳样本到 {copy_dir}")

    # --- 可选: 生成轮廓网格大图 (--draw-contours) ---
    if args.draw_contours:
        print(f"\n[轮廓] 为各类别最佳样本绘制 GT 轮廓 ...")
        print(f"  输出目录: {contour_out_dir}")

        tiles = []
        for c in range(NUM_CLASSES):
            rec = best_records[c]
            if rec["sample_id"] is None:
                tiles.append(None)
                print(f"  [跳过] 类别 {c:2d} '{CLASS_NAMES[c]}' 无最佳样本")
                continue

            # 加载 GT
            try:
                gt = load_ground_truth(rec["gt_path"])
            except Exception as e:
                print(f"  [警告] 类别 {c} 加载 GT 失败: {e}")
                tiles.append(None)
                continue

            # 绘制轮廓
            try:
                tile = draw_class_contour(
                    img_path=rec["img_path"],
                    gt=gt,
                    class_idx=c,
                    class_name=CLASS_NAMES[c],
                    iou=rec["iou"],
                )
                tiles.append(tile)
                print(f"  V 类别 {c:2d} '{CLASS_NAMES[c]}' "
                      f"(IoU={rec['iou']*100:.1f}%)")
            except Exception as e:
                print(f"  X 类别 {c:2d} 轮廓绘制失败: {e}")
                tiles.append(None)

        # 拼接大图
        print(f"\n[轮廓] 拼接 {len(tiles)} 个 tile 为 {MOSAIC_COLS} 列网格 ...")
        mosaic = build_contour_mosaic(
            tiles, cols=MOSAIC_COLS,
            tile_size=MOSAIC_TILE_SIZE,
            class_names=CLASS_NAMES,
        )

        # 用 matplotlib 保存高 DPI 图片 (避免 cv2.imwrite 不支持 DPI)
        contour_path = osp.join(contour_out_dir, "class_contours.png")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            mosaic_rgb = _cv2.cvtColor(mosaic, _cv2.COLOR_BGR2RGB)
            h, w = mosaic_rgb.shape[:2]
            fig, ax = plt.subplots(figsize=(w / MOSAIC_DPI, h / MOSAIC_DPI),
                                   dpi=MOSAIC_DPI)
            ax.imshow(mosaic_rgb)
            ax.axis("off")
            fig.tight_layout(pad=0)
            fig.savefig(contour_path, dpi=MOSAIC_DPI, bbox_inches="tight",
                        facecolor="white", edgecolor="none")
            plt.close(fig)
            print(f"  V 轮廓网格图已保存: {contour_path}")
        except ImportError:
            # 回退: 直接用 cv2 保存 (无 DPI 控制)
            _cv2.imwrite(contour_path, mosaic)
            print(f"  V 轮廓网格图已保存 (无 DPI, matplotlib 不可用): {contour_path}")

    print("\n[完成] 查找结束。")


if __name__ == "__main__":
    main()
