#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 Training Curve Plotter — parses MMengine logs, plots Loss + mIoU curves.
 ================================================================================

 Usage:
   1. Edit MODELS list below (name + log_path for each model).
   2. Run:  python tools/plot_training_curves.py
   3. Or:   python tools/plot_training_curves.py --output-dir work_dirs/plots

 Output:
   - loss_curves.png  (Training Loss vs Iteration)
   - miou_curves.png  (Validation mIoU vs Iteration)
   Both 300 DPI, grid, legend, ready for paper use.

 Dependencies:
   pip install matplotlib numpy
================================================================================
"""

import argparse
import os
import os.path as osp
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

# ==============================================================================
#  User configuration — edit this list to add/remove models
# ==============================================================================

MODELS = [
    {"name": "DeepLabV3+",        "log_path": "work_dirs/base/3090_dlv3_all_ori_300e/train.log"},
    {"name": "PSPNet",            "log_path": "work_dirs/base/3090_pspnet_all_300e/train.log"},
    {"name": "SegFormer",         "log_path": "work_dirs/base/3090_segformer_all_ori_300e/train.log"},
    {"name": "UPerNet",           "log_path": "work_dirs/base/3090_upernet_all_300e/train.log"},
    {"name": "BiSeNetV2",         "log_path": "work_dirs/base/3090_bisenetv2_all_ori_300e/train.log"},
    {"name": "BEiT-L+UPerNet",    "log_path": "work_dirs/beit-l_all_640/train.log"},
    {"name": "ConvNeXt-L+",       "log_path": "work_dirs/base/3090_convnext-l_all_ori_300e/train.log"},
    {"name": "VMamba-S",          "log_path": "work_dirs/mavsd_all_lr1e4/train.log"},
    {"name": "Ours",              "log_path": "work_dirs/ccm_no_global/train.log"},
]

# ==============================================================================
#  Plot styling
# ==============================================================================

# 9 distinct colours (colour-blind friendly Set1-like palette)
COLORS = [
    "#E41A1C",  # red
    "#377EB8",  # blue
    "#4DAF4A",  # green
    "#984EA3",  # purple
    "#FF7F00",  # orange
    "#A65628",  # brown
    "#F781BF",  # pink
    "#66C2A5",  # teal
    "#000000",  # black — reserved for "Ours" (last model)
]

OURS_COLOR     = "#000000"   # black
OURS_LINEWIDTH = 2.5         # bold
DEFAULT_LINEWIDTH = 1.5
OURS_ZORDER    = 99          # draw on top
MARKER_SIZE    = 0           # no markers by default (set >0 to enable)
MARKER_EVERY   = None        # e.g. 16000 = one marker per val epoch
ALPHA          = 0.85
GRID_ALPHA     = 0.3
FIG_SIZE       = (12, 6)
DPI            = 300


# ==============================================================================
#  Log parsing
# ==============================================================================

# Regex for training lines
# Example: "06/14 20:07:32 - mmengine - INFO - Iter(train) [  100/160000]  ...  loss: 2.2430  ..."
_RE_TRAIN = re.compile(
    r"Iter\s*\(train\)\s*\[\s*(\d+)/\d+\].*?\bloss:\s*([\d.]+)"
)

# Regex for validation lines
# Example: "06/14 18:44:32 - mmengine - INFO - Iter(val) [249/249]  aAcc: 94.9200  mIoU: 72.3400  ..."
_RE_VAL = re.compile(
    r"Iter\s*\(val\)\s*\[\s*\d+/\d+\].*?\bmIoU:\s*([\d.]+)"
)


def parse_log(log_path: str) -> dict:
    """Parse a single MMengine log file.

    Returns:
        dict with keys:
          - "train_iters":  list[int]     iteration numbers (training)
          - "train_loss":   list[float]   loss values
          - "val_iters":    list[int]     iteration numbers (validation, snapshotted from last train)
          - "val_miou":     list[float]   mIoU values (in %, already 0-100)
          - "name":         str           basename for display
    """
    if not osp.exists(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")

    train_iters = []
    train_loss  = []
    val_iters   = []
    val_miou    = []

    last_train_iter = 0

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            # Try training line first
            m = _RE_TRAIN.search(line)
            if m:
                it = int(m.group(1))
                loss = float(m.group(2))
                train_iters.append(it)
                train_loss.append(loss)
                last_train_iter = it
                continue

            # Try validation line
            m = _RE_VAL.search(line)
            if m:
                miou = float(m.group(1))
                val_iters.append(last_train_iter)
                val_miou.append(miou)

    return {
        "train_iters": train_iters,
        "train_loss":  train_loss,
        "val_iters":   val_iters,
        "val_miou":    val_miou,
        "name":        osp.splitext(osp.basename(log_path))[0],
    }


def smooth(data: list, window: int = 50) -> np.ndarray:
    """Apply simple moving-average smoothing.

    Args:
        data: 1-D list or array of values.
        window: window size (odd → centred; even → slightly forward-weighted).

    Returns:
        np.ndarray of same length; first (window//2) and last (window//2)
        points are linearly tapered toward the raw value to avoid edge
        artefacts.
    """
    if window <= 1 or len(data) < window:
        return np.array(data, dtype=np.float64)

    arr = np.array(data, dtype=np.float64)
    half = window // 2
    kernel = np.ones(window) / window
    smoothed = np.convolve(arr, kernel, mode="same")

    # Fix edge effects: blend first/last `half` points toward raw
    for i in range(half):
        w = (i + 1) / (half + 1)
        smoothed[i] = w * smoothed[i] + (1 - w) * arr[i]
        smoothed[-i - 1] = w * smoothed[-i - 1] + (1 - w) * arr[-i - 1]

    return smoothed


# ==============================================================================
#  Plotting helpers
# ==============================================================================

def _plot_curves(x_vals_list: list, y_vals_list: list,
                 labels: list, ylabel: str, title: str,
                 output_path: str, dpi: int = DPI,
                 smooth_window: int = 0,
                 percentage: bool = False):
    """Generic curve plotter.

    Args:
        x_vals_list:  list of 1-D arrays (x axis values)
        y_vals_list:  list of 1-D arrays (y axis values)
        labels:       list of str (model names)
        ylabel:       y-axis label (e.g. "Training Loss")
        title:        plot title
        output_path:  where to save the PNG
        dpi:          output DPI
        smooth_window: >0 to apply moving-average smoothing
        percentage:    if True, y-axis formatted as "%.0f%%"
    """
    n = len(x_vals_list)
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=dpi)
    ax.grid(True, alpha=GRID_ALPHA, linestyle="--")

    for i in range(n):
        x = np.array(x_vals_list[i])
        y = np.array(y_vals_list[i])

        if len(x) == 0 or len(y) == 0:
            continue

        # Sort by x (iteration order)
        order = np.argsort(x)
        x, y = x[order], y[order]

        if smooth_window > 0:
            y = smooth(y, window=smooth_window)

        name = labels[i]
        is_ours = (name.lower() in ("ours", "ours (ccm)", "our"))

        color = OURS_COLOR if is_ours else COLORS[i % (len(COLORS) - 1)]
        lw   = OURS_LINEWIDTH if is_ours else DEFAULT_LINEWIDTH
        z    = OURS_ZORDER if is_ours else 1

        ax.plot(x, y, label=name, color=color, linewidth=lw, alpha=ALPHA,
                zorder=z,
                marker="o" if MARKER_SIZE > 0 else "",
                markersize=MARKER_SIZE if MARKER_SIZE > 0 else 0,
                markevery=MARKER_EVERY if MARKER_SIZE > 0 else None)

    if percentage:
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    ax.set_xlabel("Iteration", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="best", framealpha=0.85)
    ax.tick_params(axis="both", labelsize=10)

    # Dynamic y-limits: 5% margin below min / above max
    all_y = np.concatenate([np.array(a) for a in y_vals_list if len(a) > 0])
    if len(all_y) > 0:
        ymin, ymax = np.min(all_y), np.max(all_y)
        margin = (ymax - ymin) * 0.08 + 1e-6
        ax.set_ylim(ymin - margin, ymax + margin)

    fig.tight_layout(pad=1.2)
    out_dir = osp.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  V 已保存: {output_path}")


# ==============================================================================
#  Main
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Plot training loss & validation mIoU curves from MMengine logs")
    p.add_argument("--output-dir", default=None,
                   help="Image output directory (default: current directory)")
    p.add_argument("--smooth", type=int, default=0,
                   help="Moving-average smoothing window (0 = off, e.g. 50)")
    p.add_argument("--markers", type=int, default=0,
                   help="Marker size for data points (0 = off, e.g. 4)")
    p.add_argument("--mark-every", type=int, default=None,
                   help="Place a marker every N data points (None = all if markers on)")
    return p.parse_args()


def main():
    args = parse_args()

    # Output directory
    out_dir = args.output_dir if args.output_dir else osp.dirname(osp.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    global MARKER_SIZE, MARKER_EVERY
    MARKER_SIZE  = args.markers
    MARKER_EVERY = args.mark_every

    print("=" * 60)
    print("  Training Curve Plotter")
    print("=" * 60)
    print(f"  Models:  {len(MODELS)}")
    print(f"  Out dir: {out_dir}")
    print(f"  Smooth:  {args.smooth if args.smooth else 'off'}")
    print()

    # ---- Parse all logs ----
    parsed = []
    labels = []
    skipped = []

    for m in MODELS:
        name = m["name"]
        log_path = m["log_path"]
        try:
            data = parse_log(log_path)
            n_train = len(data["train_iters"])
            n_val   = len(data["val_iters"])
            print(f"  V {name:<22s}  train pts={n_train:>6d}  val pts={n_val:>3d}")
            parsed.append(data)
            labels.append(name)
        except FileNotFoundError as e:
            print(f"  X {name:<22s}  SKIP — {e}")
            skipped.append(name)
        except Exception as e:
            print(f"  X {name:<22s}  SKIP — {type(e).__name__}: {e}")
            skipped.append(name)

    if skipped:
        print(f"\n  跳过 {len(skipped)} 个模型: {', '.join(skipped)}")
        print()

    if not parsed:
        print("[错误] 没有成功解析任何日志，退出。")
        return

    # ---- Loss curves ----
    print("\n[1/2] 绘制 Loss 曲线 ...")
    _plot_curves(
        x_vals_list=[p["train_iters"] for p in parsed],
        y_vals_list=[p["train_loss"]  for p in parsed],
        labels=labels,
        ylabel="Training Loss",
        title="Training Loss vs Iteration",
        output_path=osp.join(out_dir, "loss_curves.png"),
        smooth_window=args.smooth,
    )

    # ---- mIoU curves ----
    print("\n[2/2] 绘制 mIoU 曲线 ...")
    _plot_curves(
        x_vals_list=[p["val_iters"] for p in parsed],
        y_vals_list=[p["val_miou"]  for p in parsed],
        labels=labels,
        ylabel="Validation mIoU",
        title="Validation mIoU vs Iteration",
        output_path=osp.join(out_dir, "miou_curves.png"),
        smooth_window=args.smooth,
        percentage=True,
    )

    print(f"\n[完成] 共绘制 {len(parsed)} 条曲线，输出目录: {out_dir}")


if __name__ == "__main__":
    main()
