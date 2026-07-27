#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 语义分割模型效率计算脚本
 计算指标: 参数量 (Params / M) | FLOPs (GFLOPs) | 推理速度 (FPS)

 用法:
   1. 修改下方"用户配置区"的变量
   2. 运行: python tools/compute_efficiency.py
   3. 结果输出到终端并追加保存至 tools/efficiency_results.txt

 依赖:
   pip install torch torchvision mmengine mmsegmentation ptflops
================================================================================
"""

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import model

# ═══════════════════════════════════════════════════════════════════════════════
#  用户配置区 —— 只改下面几个变量即可
# ═══════════════════════════════════════════════════════════════════════════════

# 项目根目录 (WSL2 路径，正斜杠)
#   设为 None 则自动从脚本位置推断（脚本在 PROJECT_ROOT/tools/ 下）
PROJECT_ROOT = None
# ============ 用户配置区 ============
CONFIG_PATH = "configs/vssm/upernet_vssm_mavsd_all_lr1e4.py"
CHECKPOINT_PATH = "work_dirs/mavsd_all_lr1e4/iter_160000.pth"
INPUT_SIZE = (640, 640)
# ====================================


# 计算设备
DEVICE = "cuda:0"

# FPS 预热次数 (warm-up 迭代，不计入统计)
WARMUP_ITERS = 10

# FPS 测量迭代次数
FPS_ITERS = 100

# 结果保存路径 (相对于 PROJECT_ROOT/  或  绝对路径)
OUTPUT_FILE = "tools/efficiency_results.txt"

# ═══════════════════════════════════════════════════════════════════════════════
#  内部工具函数
# ═══════════════════════════════════════════════════════════════════════════════


def _norm_path(p: str) -> str:
    """将反斜杠统一转为正斜杠。"""
    return str(p).replace("\\", "/")


def _is_abs(path: str) -> bool:
    """判断路径是否为绝对路径（Linux / WSL2）。"""
    return path.startswith("/") or (len(path) >= 2 and path[1] == ":")


def _resolve(path: str, base: str) -> str:
    """若 path 为相对路径，则相对于 base 拼接；否则原样返回。"""
    if not path:
        return base
    if _is_abs(path):
        return _norm_path(path)
    return _norm_path(str(Path(base) / path))


def _exists(path: str) -> bool:
    """检查路径是否存在（文件或目录）。"""
    return os.path.exists(path)


def auto_detect_project_root() -> str:
    """从脚本自身位置推断项目根目录。

    假定脚本位于 <PROJECT_ROOT>/tools/ 下。
    如果无法推断，回退到当前工作目录。
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_dir = _norm_path(script_dir)

    # 如果脚本在 tools/ 下，父目录即项目根目录
    parent = _norm_path(str(Path(script_dir).parent))
    # 验证: 检查 parent 下是否有 segmentation/ 目录
    if _exists(os.path.join(parent, "segmentation")):
        return parent
    # 如果脚本在 segmentation/tools/ 下
    grandparent = _norm_path(str(Path(script_dir).parent.parent))
    if _exists(os.path.join(grandparent, "segmentation")):
        return grandparent
    # 回退到当前工作目录
    return _norm_path(os.getcwd())


def setup_sys_path(project_root: str):
    """将项目相关目录加入 sys.path，确保自定义模块可导入。"""
    dirs_to_add = [
        _resolve("segmentation", project_root),
        _resolve("classification", project_root),
        _resolve("tools", project_root),
        project_root,
    ]
    for d in dirs_to_add:
        d = _norm_path(d)
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
            print(f"  [sys.path] 已添加: {d}")


def convert_syncbn_to_bn(module: nn.Module) -> nn.Module:
    """递归将 SyncBN 转换为 nn.BatchNorm2d，以便单 GPU 推理。"""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SyncBatchNorm):
            bn = nn.BatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            if child.affine:
                bn.weight.data.copy_(child.weight.data)
                bn.bias.data.copy_(child.bias.data)
            bn.running_mean.data.copy_(child.running_mean.data)
            bn.running_var.data.copy_(child.running_var.data)
            setattr(module, name, bn)
        else:
            convert_syncbn_to_bn(child)
    return module


def _patch_config_imports(cfg):
    """移除 custom_imports 中无法导入的条目，避免 init_model 失败。"""
    custom_imports = cfg.get("custom_imports") if hasattr(cfg, "get") else getattr(cfg, "custom_imports", None)
    if custom_imports is None:
        return

    imports_list = custom_imports.get("imports") if isinstance(custom_imports, dict) else None
    if imports_list is None:
        return

    good = []
    for mod_name in list(imports_list):
        try:
            __import__(mod_name)
            good.append(mod_name)
        except ImportError:
            print(f"  [警告] custom_imports 中 '{mod_name}' 无法导入，已移除。")

    # 原地修改
    if isinstance(custom_imports, dict):
        custom_imports["imports"] = good
        # 如果所有 import 都失败了，也把 allow_failed_imports 关掉
        if not good:
            custom_imports["allow_failed_imports"] = True


def load_model(config_path: str, checkpoint_path: str, device: str):
    """从 mmseg 配置文件加载模型并加载权重。

    Returns:
        (model, config) —— 始终返回。
    """
    from mmengine.config import Config

    # ---- 读取配置 ----
    print(f"[信息] 读取配置文件: {config_path}")
    cfg = Config.fromfile(config_path)

    # ---- 预处理 custom_imports ----
    # 移除无法导入的模块（如 mmseg.datasets.uavm），否则 init_model 会直接崩
    _patch_config_imports(cfg)

    # ---- 步骤 1: init_model 构建 ----
    print("[信息] 正在构建模型 (init_model, device='cpu')...")
    try:
        from mmseg.apis import init_model as _init_model

        model = _init_model(cfg, checkpoint=None, device="cpu")
        print("[信息] 模型构建完成 (init_model).")
    except Exception as e_init:
        print(f"[警告] init_model 失败: {e_init}")
        print("[信息] 回退到 MODELS.build 手动构建 ...")
        try:
            from mmseg.registry import MODELS
            model = MODELS.build(cfg.model)
            print("[信息] 模型构建完成 (MODELS.build).")
        except Exception as e_build:
            raise RuntimeError(
                f"无法构建模型。\n"
                f"  init_model 错误: {e_init}\n"
                f"  MODELS.build 错误: {e_build}"
            )

    # ---- 步骤 2: 加载 checkpoint ----
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[信息] 正在加载权重: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # 提取 state_dict
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif isinstance(checkpoint, dict) and any(
            k.startswith("backbone.") or k.startswith("decode_head.")
            for k in checkpoint
        ):
            state_dict = checkpoint
        else:
            state_dict = checkpoint

        # 去掉 module. 前缀
        new_sd = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_sd[k[7:]] = v
            else:
                new_sd[k] = v

        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        if missing:
            warnings.warn(
                f"Checkpoint 缺失 {len(missing)} 个键，前 5 个: {missing[:5]}"
            )
        if unexpected:
            warnings.warn(
                f"Checkpoint 多余 {len(unexpected)} 个键，前 5 个: {unexpected[:5]}"
            )
        print(
            f"[信息] 权重已加载 (匹配: {len(new_sd) - len(unexpected)}, "
            f"缺失: {len(missing)}, 多余: {len(unexpected)})"
        )
    else:
        if checkpoint_path:
            print(f"[警告] 权重文件不存在，跳过加载: {checkpoint_path}")
        else:
            print("[信息] 未指定权重文件，跳过加载。")

    # ---- 步骤 3: SyncBN → BN ----
    print("[信息] 正在转换 SyncBN → BatchNorm2d ...")
    model = convert_syncbn_to_bn(model)

    # ---- 步骤 4: 移至目标设备 ----
    model = model.to(device)
    model.eval()

    return model, cfg


# ═══════════════════════════════════════════════════════════════════════════════
#  指标计算
# ═══════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def compute_params(model: nn.Module) -> float:
    """计算模型参数量 (百万, M)。"""
    total = sum(p.numel() for p in model.parameters())
    return total / 1e6


def compute_flops(model: nn.Module, input_size: tuple) -> float:
    """计算模型 FLOPs (GFLOPs)。失败返回 NaN。

    使用包装器让 ptflops 适配 mmseg 的 forward 接口 —— ptflops 调用
    ``model(tensor, )`` 但 mmseg 的 EncoderDecoder.forward 需要
    ``(inputs, data_samples, mode)``, 这会导致参数数量不匹配。
    我们通过包装器将调用委托给 ``model._forward(x)``。
    """
    try:
        from ptflops import get_model_complexity_info

        h, w = input_size

        # ---- 包装器: 让 ptflops 可以调用模型 ----
        class _FLOPsWrapper(nn.Module):
            def __init__(self, seg_model):
                super().__init__()
                self.seg_model = seg_model

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # mmseg EncoderDecoder._forward 接收 (B,3,H,W) 返回 (B,C,H',W')
                out = self.seg_model._forward(x)
                if isinstance(out, (list, tuple)):
                    return out[0]
                return out

        wrapper = _FLOPsWrapper(model)
        macs, _ = get_model_complexity_info(
            wrapper,
            (3, h, w),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
        return macs * 2 / 1e9
    except Exception as e:
        print(f"[警告] FLOPs 计算失败: {e}")
        return float("nan")


@torch.no_grad()
def compute_fps(
    model: nn.Module,
    input_size: tuple,
    device: str,
    warmup: int = 10,
    iters: int = 100,
) -> float:
    """使用 CUDA Event 测量 GPU 推理速度 (fps)。非 CUDA 返回 NaN。

    与 FLOPs 计算一样，这里通过 model._forward() 调用模型以避免
    mmseg BaseSegmentor.forward() 的参数签名不兼容问题。
    """
    if not device.startswith("cuda"):
        print("[警告] 非 CUDA 设备，跳过 FPS 测量。")
        return float("nan")

    h, w = input_size
    dummy_input = torch.randn(1, 3, h, w, device=device)

    # 使用 extract_feat 测量 backbone+neck 推理速度
    # （比 _forward 更快，不包含 decode_head 的上采样开销）
    if hasattr(model, 'extract_feat'):
        _run = model.extract_feat
        print("[信息] 使用 model.extract_feat 测量推理速度")
    elif hasattr(model, '_forward'):
        _run = model._forward
        print("[信息] 使用 model._forward 测量推理速度")
    else:
        _run = model
        print("[信息] 使用 model() 直接调用测量推理速度")

    # 预热
    print(f"[信息] FPS 预热中 ({warmup} 次)...")
    for _ in range(warmup):
        _ = _run(dummy_input)
    if hasattr(torch.cuda, "synchronize"):
        torch.cuda.synchronize()

    # 正式测量
    print(f"[信息] FPS 测量中 ({iters} 次)...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iters):
        _ = _run(dummy_input)
    end_event.record()

    torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)
    return (iters / elapsed_ms) * 1000.0


# ═══════════════════════════════════════════════════════════════════════════════
#  结果输出
# ═══════════════════════════════════════════════════════════════════════════════


def _isnan(val) -> bool:
    """跨版本 NaN 检测。"""
    if val is None:
        return True
    if isinstance(val, float):
        return val != val
    return False


def format_value(value: float, unit: str, decimals: int = 2) -> str:
    """格式化数值为可读字符串。"""
    if _isnan(value):
        return "N/A"
    return f"{value:.{decimals}f} {unit}"


def print_and_save(
    config_name: str,
    checkpoint_name: str,
    input_size: tuple,
    params_m: float,
    flops_g: float,
    fps: float,
    output_path: str,
    device: str,
):
    """打印结果到终端并追加保存到文件。"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("")
    lines.append("=" * 60)
    lines.append(f"  效率评估结果  |  {now_str}")
    lines.append("=" * 60)
    lines.append(f"  配置文件:   {config_name}")
    lines.append(f"  权重文件:   {checkpoint_name}")
    lines.append(f"  输入尺寸:   {input_size[0]}×{input_size[1]}")
    lines.append(f"  设备:       {device}")
    lines.append("-" * 60)
    lines.append(f"  参数量:     {format_value(params_m, 'M')}")
    lines.append(f"  FLOPs:      {format_value(flops_g, 'GFLOPs')}")
    lines.append(f"  FPS:        {format_value(fps, 'fps')}")
    lines.append("-" * 60)
    lines.append("")

    report = "\n".join(lines)
    print(report)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(report)
    print(f"[信息] 结果已追加保存至: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  主函数
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    # ---- 1. 确定项目根目录 ----
    if PROJECT_ROOT is None or PROJECT_ROOT == "":
        project_root = auto_detect_project_root()
        print(f"[信息] 自动检测项目根目录: {project_root}")
    else:
        project_root = _norm_path(PROJECT_ROOT)

    if not _exists(project_root):
        print(f"[错误] 项目根目录不存在: {project_root}")
        print("[提示] 请修改脚本顶部 PROJECT_ROOT 变量为正确的 WSL2 路径。")
        print("       例如: PROJECT_ROOT = '/home/carve/VMamba'")
        sys.exit(1)

    # ---- 2. 路径解析与验证 ----
    # 配置文件: 依次尝试 segmentation/ 和 PROJECT_ROOT 两个基目录
    config_candidates = [
        _resolve(CONFIG_PATH, _resolve("segmentation", project_root)),
        _resolve(CONFIG_PATH, project_root),
    ]
    config_path = None
    for cand in config_candidates:
        if _exists(cand):
            config_path = cand
            break
    if config_path is None:
        config_path = config_candidates[0]  # 用第一个候选报错

    # 权重文件: 依次尝试 PROJECT_ROOT/ 和 PROJECT_ROOT/segmentation/ 两个基目录
    ckpt_rel = CHECKPOINT_PATH.strip() if CHECKPOINT_PATH else ""
    checkpoint_path = None
    if ckpt_rel:
        if _is_abs(ckpt_rel):
            checkpoint_path = _norm_path(ckpt_rel)
        else:
            # 尝试多个基目录
            ckpt_candidates = [
                _resolve(ckpt_rel, project_root),
                _resolve(ckpt_rel, _resolve("segmentation", project_root)),
            ]
            for cand in ckpt_candidates:
                if _exists(cand):
                    checkpoint_path = cand
                    break
            if checkpoint_path is None:
                # 都不存在，使用第一个候选（后续会给出警告）
                checkpoint_path = ckpt_candidates[0]
    output_path = _resolve(OUTPUT_FILE, project_root)

    # 验证配置文件
    if not _exists(config_path):
        print(f"[错误] 配置文件不存在: {config_path}")
        print("[提示] 请检查 CONFIG_PATH 变量。")
        print(f"       项目根目录: {project_root}")
        print(f"       已搜索的路径:")
        for cand in config_candidates:
            print(f"         - {cand}")
        # 列出可用的配置文件
        for search_dir_name in ["segmentation/configs/vssm", "configs/vssm"]:
            vssm_dir = _resolve(search_dir_name, project_root)
            if _exists(vssm_dir):
                print(f"       可用配置文件 ({vssm_dir}/):")
                for f in sorted(os.listdir(vssm_dir)):
                    print(f"         - {f}")
        sys.exit(1)

    # 检查设备
    if DEVICE.startswith("cuda") and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退至 CPU。")
        device = "cpu"
    else:
        device = DEVICE

    # ---- 3. 设置 sys.path ----
    print("[信息] 设置 sys.path ...")
    setup_sys_path(project_root)

    # ---- 4. 打印运行摘要 ----
    ckpt_display_print = ckpt_rel if ckpt_rel else "(未指定)"
    print("")
    print("=" * 60)
    print("  语义分割模型效率计算")
    print("=" * 60)
    print(f"  项目根目录: {project_root}")
    print(f"  配置文件:   {CONFIG_PATH}")
    print(f"  权重文件:   {ckpt_display_print}")
    print(f"  输入尺寸:   {INPUT_SIZE[0]}×{INPUT_SIZE[1]}")
    print(f"  设备:       {device}")
    print("")

    # ---- 5. 加载模型 ----
    model, cfg = load_model(config_path, checkpoint_path, device)

    has_weights = bool(checkpoint_path and _exists(checkpoint_path))

    # ---- 6. 参数量 ----
    print("[信息] 正在计算参数量 ...")
    params_m = compute_params(model)
    print(f"  → 参数量: {params_m:.2f} M")

    # ---- 7. FLOPs ----
    print("[信息] 正在计算 FLOPs ...")
    flops_g = compute_flops(model, INPUT_SIZE)
    if _isnan(flops_g):
        print("  → FLOPs: N/A (计算失败)")
    else:
        print(f"  → FLOPs: {flops_g:.2f} GFLOPs")

    # ---- 8. FPS ----
    if has_weights and device.startswith("cuda"):
        print("[信息] 正在测量 FPS ...")
        fps = compute_fps(model, INPUT_SIZE, device, WARMUP_ITERS, FPS_ITERS)
        if _isnan(fps):
            print("  → FPS: N/A")
        else:
            print(f"  → FPS: {fps:.2f} fps")
    elif not has_weights:
        print("[信息] 未加载权重，跳过 FPS 测量。")
        fps = float("nan")
    else:
        print("[信息] 非 CUDA 设备，跳过 FPS 测量。")
        fps = float("nan")

    # ---- 9. 输出结果 ----
    ckpt_display = ckpt_rel if ckpt_rel else "(none)"
    print_and_save(
        config_name=CONFIG_PATH,
        checkpoint_name=ckpt_display,
        input_size=INPUT_SIZE,
        params_m=params_m,
        flops_g=flops_g,
        fps=fps,
        output_path=output_path,
        device=device,
    )

    print("[完成] 效率计算结束。")


if __name__ == "__main__":
    main()
