#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 语义类别可视化脚本 —— 为每个类别选取示例图，叠加蒙版，拼成一张大图

 用法:
   1. 修改下方"用户配置区"的变量
   2. 诊断: python tools/visualize_classes.py --diagnose
   3. 运行: python tools/visualize_classes.py
   4. 输出: tools/class_examples_mosaic.png

 依赖:
   pip install opencv-python numpy pillow
================================================================================
"""

import os
import sys
import glob as _glob
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ═══════════════════════════════════════════════════════════════════════════════
#  用户配置区
# ═══════════════════════════════════════════════════════════════════════════════

# 数据集根目录
DATA_ROOT = "/home/carve/data"

# 数据集划分文件 (相对于 DATA_ROOT)
SPLIT_FILE = "ImageSets/trn.txt"

# 图片目录 (相对于 DATA_ROOT), 列表，自动尝试每个目录
#   test/ 没有图片时会回退到 train/，也可以手动指定多个
IMAGE_DIRS = ["test", "train"]
LABEL_DIR = "gt"         # 标注目录

# 输出路径
OUTPUT_PATH = "tools/class_examples_mosaic.png"

# 单张示例图的显示尺寸 (W, H)，原图会被等比缩放并居中裁剪
EXAMPLE_SIZE = (480, 360)

# 蒙版透明度 (0.0 ~ 1.0, 越大蒙版越不透明)
MASK_ALPHA = 0.45

# 随机种子 (保证结果可复现)
RANDOM_SEED = 42

# ═══════════════════════════════════════════════════════════════════════════════
#  类别定义
# ═══════════════════════════════════════════════════════════════════════════════

CLASSES = [
    'Background',
    'Solidago canadensis',
    'Person',
    'Road',
    'Pine',
    'Bush',
    'Reed',
    'Stone',
    'Water',
    'Cypress',
    'Building',
    'Vegetable garden',
    'Electric bicycle',
]

PALETTE = np.array([
    [0, 0, 0],       # 0  Background
    [252, 233, 79],   # 1  Solidago canadensis
    [173, 127, 168],  # 2  Person
    [239, 41, 41],    # 3  Road
    [138, 226, 52],   # 4  Pine
    [78, 154, 6],     # 5  Bush
    [143, 89, 2],     # 6  Reed
    [211, 215, 207],  # 7  Stone
    [0, 255, 255],    # 8  Water
    [114, 159, 207],  # 9  Cypress
    [233, 185, 110],  # 10 Building
    [196, 160, 0],    # 11 Vegetable garden
    [164, 0, 0],      # 12 Electric bicycle
], dtype=np.uint8)

NUM_CLASSES = len(CLASSES)

# ═══════════════════════════════════════════════════════════════════════════════
#  工具函数
# ═══════════════════════════════════════════════════════════════════════════════


def load_split(split_path: str) -> list:
    """读取数据集划分文件，每行格式: ``90degree/xxx``。

    Returns:
        list[str]: 去掉首尾空白后的行列表。
    """
    with open(split_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    print(f"[信息] 从 {split_path} 读取 {len(lines)} 条记录")
    return lines


def _find_file(base_path_no_ext: str) -> str:
    """自动补全文件后缀，返回第一个存在的路径。

    尝试顺序: 无后缀, .png, .jpg, .jpeg, .bmp, .tif, .tiff, .PNG, .JPG, .JPEG
    Returns:
        存在的文件路径，若都不存在返回空字符串。
    """
    # 先尝试完全匹配（无扩展名的情况）
    if os.path.exists(base_path_no_ext) and os.path.isfile(base_path_no_ext):
        return base_path_no_ext
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff",
                ".PNG", ".JPG", ".JPEG", ".BMP", ".TIF", ".TIFF"):
        cand = base_path_no_ext + ext
        if os.path.exists(cand):
            return cand
    return ""


def _find_image(image_id: str, data_root: str, image_dirs: list) -> str:
    """在多个候选图片目录中查找图片。

    Args:
        image_id: split 中的行，如 ``30degree/1106160707_0003_1_1411``
        data_root: 数据集根目录
        image_dirs: 候选图片目录列表，如 ["test", "train"]

    Returns:
        存在的图片路径，若都找不到返回空字符串。
    """
    for img_dir in image_dirs:
        img_base = os.path.join(data_root, img_dir, image_id)
        found = _find_file(img_base)
        if found:
            return found
    return ""


def diagnose(data_root: str, split_path: str, image_dirs: list, label_dir: str):
    """诊断模式：打印目录结构、文件命名信息，帮助排查路径不匹配问题。"""
    print("=" * 60)
    print("  诊断模式")
    print("=" * 60)
    print(f"  DATA_ROOT  = {data_root}")
    print(f"  IMAGE_DIRS = {image_dirs}")
    print(f"  LABEL_DIR  = {label_dir}")
    print()

    # 1. 列出 DATA_ROOT 下的目录
    print("[诊断 1] DATA_ROOT 下一级内容:")
    if os.path.isdir(data_root):
        for item in sorted(os.listdir(data_root)):
            item_path = os.path.join(data_root, item)
            tag = "[DIR]" if os.path.isdir(item_path) else "[FILE]"
            print(f"  {tag} {item}")
    else:
        print(f"  [错误] DATA_ROOT 不存在: {data_root}")
        return

    # 2. 检查各个图片目录
    lbl_dir_full = os.path.join(data_root, label_dir)
    for i, img_dir in enumerate(image_dirs):
        img_dir_full = os.path.join(data_root, img_dir)
        print(f"\n[诊断 2.{i}] 图片目录 [{img_dir}]: {img_dir_full}")
        if os.path.isdir(img_dir_full):
            sub_items = sorted(os.listdir(img_dir_full))
            for item in sub_items[:15]:
                item_path = os.path.join(img_dir_full, item)
                tag = "[DIR]" if os.path.isdir(item_path) else "[FILE]"
                print(f"    {tag} {item}")
            if len(sub_items) > 15:
                print(f"    ... 还有 {len(sub_items) - 15} 项")
        else:
            print(f"  [跳过] 目录不存在")

    print(f"\n[诊断 3] 标注目录: {lbl_dir_full}")
    if os.path.isdir(lbl_dir_full):
        sub_items = sorted(os.listdir(lbl_dir_full))
        for item in sub_items[:15]:
            item_path = os.path.join(lbl_dir_full, item)
            tag = "[DIR]" if os.path.isdir(item_path) else "[FILE]"
            print(f"    {tag} {item}")
        if len(sub_items) > 15:
            print(f"    ... 还有 {len(sub_items) - 15} 项")
    else:
        print(f"  [错误] 标注目录不存在!")

    # 3. 读取 split 文件的头几行
    print(f"\n[诊断 4] split 文件头 5 行:")
    if os.path.exists(split_path):
        with open(split_path, "r") as f:
            for i, line in enumerate(f):
                if i >= 5:
                    break
                print(f"  {i + 1}: {line.rstrip()}")
    else:
        print(f"  [错误] split 文件不存在: {split_path}")
        return

    # 4. 用 split 第一行在所有图片目录中测试
    print(f"\n[诊断 5] 用 split 第一行测试文件查找:")
    with open(split_path, "r") as f:
        first_line = f.readline().strip()
    if first_line:
        lbl_base = os.path.join(lbl_dir_full, first_line)
        lbl_found = _find_file(lbl_base)
        print(f"  split 行:   {first_line}")
        print(f"  标注基路径: {lbl_base}")
        print(f"    → 找到:   {lbl_found if lbl_found else '(未找到!)'}")
        for img_dir in image_dirs:
            img_base = os.path.join(data_root, img_dir, first_line)
            img_found = _find_file(img_base)
            tag = "✓ 找到" if img_found else "✗ 未找到"
            print(f"  图片 [{img_dir}]: {img_base}")
            print(f"    → {tag}")

    # 5. 对比每个图片目录和 gt/ 的子目录结构
    for img_dir in image_dirs:
        img_dir_full = os.path.join(data_root, img_dir)
        if not os.path.isdir(img_dir_full):
            continue
        print(f"\n[诊断 6] {img_dir}/ vs gt/ 子目录对比:")
        img_subs = set(os.listdir(img_dir_full))
        lbl_subs = set(os.listdir(lbl_dir_full))
        common = img_subs & lbl_subs
        only_img = img_subs - lbl_subs
        only_lbl = lbl_subs - img_subs
        print(f"  共同子目录: {len(common)}, 仅在{img_dir}/: {len(only_img)}, 仅在gt/: {len(only_lbl)}")

        # 深入共同子目录对比文件
        common_subs = sorted(common)
        if common_subs:
            sample_sub = common_subs[0]
            img_sub_path = os.path.join(img_dir_full, sample_sub)
            lbl_sub_path = os.path.join(lbl_dir_full, sample_sub)
            img_files = sorted(os.listdir(img_sub_path)) if os.path.isdir(img_sub_path) else []
            lbl_files = sorted(os.listdir(lbl_sub_path)) if os.path.isdir(lbl_sub_path) else []

            img_stems = {os.path.splitext(f)[0] for f in img_files}
            lbl_stems = {os.path.splitext(f)[0] for f in lbl_files}
            common_stems = img_stems & lbl_stems

            print(f"\n  [{img_dir}/{sample_sub}/] 文件数: {len(img_files)}, stem 数: {len(img_stems)}")
            print(f"  [gt/{sample_sub}/] 文件数: {len(lbl_files)}, stem 数: {len(lbl_stems)}")
            print(f"  共同 stem: {len(common_stems)}")

            only_img_stems = img_stems - lbl_stems
            only_lbl_stems = lbl_stems - img_stems
            if only_img_stems:
                print(f"  仅在 {img_dir} 的 stem 样本: {sorted(only_img_stems)[:5]}")
            if only_lbl_stems:
                print(f"  仅在 gt 的 stem 样本: {sorted(only_lbl_stems)[:5]}")

            # 后缀分布
            if img_files:
                exts = {}
                for f in img_files:
                    ext = os.path.splitext(f)[1].lower()
                    exts[ext] = exts.get(ext, 0) + 1
                print(f"  {img_dir}/{sample_sub}/ 后缀: {sorted(exts.items())}")
            if lbl_files:
                exts = {}
                for f in lbl_files:
                    ext = os.path.splitext(f)[1].lower()
                    exts[ext] = exts.get(ext, 0) + 1
                print(f"  gt/{sample_sub}/ 后缀:   {sorted(exts.items())}")

    print()

    print("[诊断完成]")


def scan_classes(image_ids: list, data_root: str, image_dirs: list, label_dir: str):
    """遍历所有样本，建立 类别 → 图像ID列表 的索引。

    Args:
        image_ids: split 文件中的行列表
        data_root: 数据集根目录
        image_dirs: 候选图片目录列表
        label_dir: 标注子目录名

    Returns:
        dict[int, list[str]]: class_id → [image_id, ...]
    """
    class_to_images = defaultdict(list)
    total = len(image_ids)

    for idx, img_id in enumerate(image_ids):
        lbl_base = os.path.join(data_root, label_dir, img_id)
        label_path = _find_file(lbl_base)
        if not label_path:
            continue

        gt = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue

        present = np.unique(gt)
        for cls_id in present:
            if 0 <= cls_id < NUM_CLASSES:
                class_to_images[int(cls_id)].append(img_id)

        if (idx + 1) % max(1, total // 10) == 0:
            print(f"  [扫描] {idx + 1}/{total} ...")

    print(f"[信息] 扫描完成，各类别样本数:")
    for cls_id in range(NUM_CLASSES):
        count = len(class_to_images.get(cls_id, []))
        print(f"  {cls_id:2d} {CLASSES[cls_id]:<22s} → {count} 张")
    return dict(class_to_images)


def pick_examples(class_to_images: dict, seed: int = 42) -> dict:
    """从每个类别的候选列表中随机选取一张示例图。

    Background (class 0) 特殊处理：任选一张图，不显示蒙版。

    Returns:
        dict[int, str]: class_id → image_id
    """
    rng = random.Random(seed)
    picks = {}

    # Background: 从任意有标注的图中选一张
    all_images = set()
    for imgs in class_to_images.values():
        all_images.update(imgs)
    if all_images:
        picks[0] = rng.choice(sorted(all_images))
    else:
        picks[0] = None

    # 其余类别: 各自选取
    for cls_id in range(1, NUM_CLASSES):
        candidates = class_to_images.get(cls_id, [])
        if not candidates:
            print(f"  [警告] 类别 {cls_id} '{CLASSES[cls_id]}' 无样本，将留空")
            picks[cls_id] = None
        else:
            picks[cls_id] = rng.choice(candidates)

    return picks


def resize_and_pad(img: np.ndarray, target_w: int, target_h: int,
                   pad_color=(0, 0, 0)) -> np.ndarray:
    """等比缩放图片并居中填充至目标尺寸。

    Args:
        img: 输入图像 (H, W, 3) uint8
        target_w, target_h: 目标宽高
        pad_color: 填充颜色 (R, G, B)

    Returns:
        裁剪/填充后的图像 (target_h, target_w, 3)
    """
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def build_class_overlay(image: np.ndarray, gt: np.ndarray, class_id: int,
                        alpha: float = 0.45) -> np.ndarray:
    """在图像上叠加指定类别的半透明蒙版。

    Args:
        image: 原始 RGB 图像 (H, W, 3)
        gt: 单通道标注 (H, W), 值为类别 ID
        class_id: 要高亮的类别 ID
        alpha: 蒙版透明度 (0=完全透明, 1=完全不透明)

    Returns:
        叠加后的 RGB 图像 (H, W, 3)
    """
    overlay = image.copy()
    mask = (gt == class_id)
    if not mask.any():
        return overlay

    color = PALETTE[class_id].tolist()  # [R, G, B]
    overlay[mask] = (
        (1 - alpha) * overlay[mask].astype(np.float32)
        + alpha * np.array(color, dtype=np.float32)
    ).astype(np.uint8)

    # 在蒙版区域边界画细白线，增强可视化效果
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)

    return overlay


def build_example_tile(image_id: str, class_id: int, data_root: str,
                       image_dirs: list, label_dir: str, target_w: int,
                       target_h: int, alpha: float) -> np.ndarray:
    """构建单个类别的示例 tile。

    1. 加载原图 + 标注 (自动匹配 .png / .jpg 等后缀，图片跨多个目录搜索)
    2. 叠加蒙版 (Background 则不叠加)
    3. 等比缩放居中填充
    4. 在底部添加类别名称条

    Returns:
        numpy (target_h + label_bar, target_w, 3) uint8 BGR
    """
    # 加载图片 — 在多个候选目录中搜索
    img_path = _find_image(image_id, data_root, image_dirs)

    # 加载标注
    lbl_base = os.path.join(data_root, label_dir, image_id)
    lbl_path = _find_file(lbl_base)

    if not img_path:
        raise FileNotFoundError(
            f"无法找到图片 (在 {image_dirs} 中搜索 {image_id}.*)"
        )

    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {img_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    gt = None
    if lbl_path:
        gt = cv2.imread(lbl_path, cv2.IMREAD_GRAYSCALE)

    # 蒙版叠加 (class 0 = Background 不叠加)
    if class_id > 0 and gt is not None:
        image = build_class_overlay(image, gt, class_id, alpha)

    # 等比缩放 + 居中填充
    tile = resize_and_pad(image, target_w, target_h)

    # 底部文字条
    bar_h = 36
    bar = np.full((bar_h, target_w, 3), 40, dtype=np.uint8)  # 深灰底
    # 类别色块
    color = PALETTE[class_id].tolist()
    swatch_w = 24
    bar[6:bar_h - 6, 8:8 + swatch_w] = color[::-1]  # RGB→BGR
    bar[6:bar_h - 6, 8:8 + swatch_w] = cv2.rectangle(
        bar[6:bar_h - 6, 8:8 + swatch_w].copy(), (0, 0), (swatch_w - 1, bar_h - 13),
        (255, 255, 255), 1
    )

    # 文字 (PIL 渲染中文)
    bar_pil = Image.fromarray(bar)
    draw = ImageDraw.Draw(bar_pil)
    try:
        font = ImageFont.truetype("simhei.ttf", 16)
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("C:\\Windows\\Fonts\\simhei.ttf", 16)
        except (IOError, OSError):
            font = ImageFont.load_default()
    label_text = f"({class_id}) {CLASSES[class_id]}"
    draw.text((8 + swatch_w + 8, 8), label_text, fill=(255, 255, 255), font=font)
    bar = np.array(bar_pil)

    return np.vstack([tile, bar])


def build_mosaic(tiles: list, cols: int = 5) -> np.ndarray:
    """将 tile 列表拼接成大图。

    Args:
        tiles: list of np.ndarray, 每个 tile (H, W, 3)
        cols: 每行列数

    Returns:
        mosaic (H_total, W_total, 3)
    """
    if not tiles:
        raise ValueError("tiles 为空")

    tile_h, tile_w = tiles[0].shape[:2]

    # 补足空位
    total_cells = ((len(tiles) + cols - 1) // cols) * cols
    empty = np.full((tile_h, tile_w, 3), 30, dtype=np.uint8)
    while len(tiles) < total_cells:
        tiles.append(empty)

    rows = []
    for r in range(len(tiles) // cols):
        row_tiles = tiles[r * cols:(r + 1) * cols]
        rows.append(np.hstack(row_tiles))

    return np.vstack(rows)


# ═══════════════════════════════════════════════════════════════════════════════
#  主函数
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    # ---- 命令行参数 ----
    if "--diagnose" in sys.argv or "-d" in sys.argv:
        data_root = DATA_ROOT
        split_path = os.path.join(data_root, SPLIT_FILE)
        diagnose(data_root, split_path, IMAGE_DIRS, LABEL_DIR)
        return

    # 解析绝对路径
    data_root = DATA_ROOT
    split_path = os.path.join(data_root, SPLIT_FILE)
    output_path = OUTPUT_PATH
    if not os.path.isabs(output_path):
        # 相对于脚本所在项目根目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        output_path = os.path.join(project_root, output_path)

    print("=" * 60)
    print("  语义类别可视化")
    print("=" * 60)
    print(f"  数据根目录: {data_root}")
    print(f"  划分文件:   {split_path}")
    print(f"  输出路径:   {output_path}")
    print(f"  类别数:     {NUM_CLASSES}")
    print()

    # ---- 1. 读取 split ----
    print("[步骤 1/5] 读取数据集划分文件 ...")
    if not os.path.exists(split_path):
        print(f"[错误] 划分文件不存在: {split_path}")
        sys.exit(1)
    image_ids = load_split(split_path)

    # ---- 2. 扫描各类别的样本 ----
    print("[步骤 2/5] 扫描各类别样本 ...")
    class_to_images = scan_classes(image_ids, data_root, IMAGE_DIRS, LABEL_DIR)

    # ---- 3. 选取示例 ----
    print("[步骤 3/5] 为每个类别选取示例图 ...")
    picks = pick_examples(class_to_images, seed=RANDOM_SEED)
    for cls_id, img_id in picks.items():
        status = img_id if img_id else "(无样本)"
        print(f"  类别 {cls_id:2d} '{CLASSES[cls_id]}' → {status}")

    # ---- 4. 生成 tile ----
    print("[步骤 4/5] 生成各类别示例 tile ...")
    tiles = []
    for cls_id in range(NUM_CLASSES):
        img_id = picks.get(cls_id)
        if img_id is None:
            # 空占位 tile
            tile = np.full(
                (EXAMPLE_SIZE[1] + 36, EXAMPLE_SIZE[0], 3), 30, dtype=np.uint8
            )
            bar_pil = Image.fromarray(tile[-36:])
            draw = ImageDraw.Draw(bar_pil)
            try:
                font = ImageFont.truetype("simhei.ttf", 14)
            except (IOError, OSError):
                try:
                    font = ImageFont.truetype("C:\\Windows\\Fonts\\simhei.ttf", 14)
                except (IOError, OSError):
                    font = ImageFont.load_default()
            draw.text((12, 8), f"({cls_id}) {CLASSES[cls_id]} [无样本]",
                      fill=(150, 150, 150), font=font)
            tile[-36:] = np.array(bar_pil)
            tiles.append(tile)
            print(f"  类别 {cls_id:2d} → 占位 (无样本)")
            continue

        try:
            tile = build_example_tile(
                image_id=img_id,
                class_id=cls_id,
                data_root=data_root,
                image_dirs=IMAGE_DIRS,
                label_dir=LABEL_DIR,
                target_w=EXAMPLE_SIZE[0],
                target_h=EXAMPLE_SIZE[1],
                alpha=MASK_ALPHA,
            )
            tiles.append(tile)
            print(f"  类别 {cls_id:2d} → {img_id}")
        except Exception as e:
            print(f"  [错误] 类别 {cls_id} 生成 tile 失败: {e}")
            tile = np.full(
                (EXAMPLE_SIZE[1] + 36, EXAMPLE_SIZE[0], 3), 30, dtype=np.uint8
            )
            tiles.append(tile)

    # ---- 5. 拼接并保存 ----
    print("[步骤 5/5] 拼接大图并保存 ...")
    cols = 5  # 13 类 → 3 行 × 5 列
    mosaic = build_mosaic(tiles, cols=cols)

    # RGB → BGR for cv2.imwrite
    mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(output_path, mosaic_bgr)
    print(f"[完成] 大图已保存至: {output_path}")
    print(f"       尺寸: {mosaic_bgr.shape[1]}×{mosaic_bgr.shape[0]}")


if __name__ == "__main__":
    main()
