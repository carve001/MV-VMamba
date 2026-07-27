"""
绘制最终模型（实验4）的整体架构图与CCM模块细节图（论文风格）
运行：cd ~/VMamba/segmentation && python tools/draw_architecture.py
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ================= 样式设置 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 8

# 颜色方案
C_VSS   = '#4A90D9'   # VMamba蓝色
C_CNN   = '#6DBD6D'   # ResNet绿色
C_CCM   = '#F5A623'   # CCM橙色
C_DEC   = '#9B9B9B'   # 解码器灰色
C_LOSS  = '#D0021B'   # 损失红色
C_BG    = '#FFFFFF'
C_EDGE  = '#333333'

# 绘图辅助函数：绘制一个模块块
def draw_block(ax, x, y, w, h, text, color, fontsize=8, textcolor='white', edgecolor=C_EDGE, style='round'):
    """绘制一个带文字的矩形模块"""
    box = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle=f"round,pad=0.1",
                         facecolor=color, edgecolor=edgecolor, linewidth=1.2)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, color=textcolor, weight='bold')

def draw_arrow(ax, x1, y1, x2, y2, lw=1.0, color='#555555'):
    """绘制箭头"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw))

# ====================================================================
# 图1：整体架构图
# ====================================================================
fig1, ax1 = plt.subplots(figsize=(14, 8))
ax1.set_xlim(0, 14)
ax1.set_ylim(0, 9)
ax1.axis('off')

# ---- 输入 ----
draw_block(ax1, 7, 8.5, 3.0, 0.6, 'Input Image (640×640×3)', '#E8E8E8', fontsize=9, textcolor='black')

# ---- 双分支编码器 ----
# VMamba 分支
draw_block(ax1, 3.5, 7.2, 2.8, 0.7, 'VMamba-S Encoder', C_VSS)
ax1.text(3.5, 6.7, 'Stage0: 96\nStage1: 192\nStage2: 384\nStage3: 768', ha='center', va='top', fontsize=7, color=C_VSS)

# ResNet 分支
draw_block(ax1, 10.5, 7.2, 2.8, 0.7, 'ResNet-18 Encoder', C_CNN)
ax1.text(10.5, 6.7, 'Stage0: 64\nStage1: 128\nStage2: 256\nStage3: 512', ha='center', va='top', fontsize=7, color=C_CNN)

# 箭头：输入到两个编码器
draw_arrow(ax1, 7, 8.2, 3.5, 7.5)
draw_arrow(ax1, 7, 8.2, 10.5, 7.5)

# ---- 1x1 投影 ----
draw_block(ax1, 7, 5.8, 4.0, 0.6, '1×1 Conv Projection\n(align channels)', '#D0D0D0', textcolor='black')

# 箭头：编码器到投影
draw_arrow(ax1, 3.5, 6.8, 7, 6.1)
draw_arrow(ax1, 10.5, 6.8, 7, 6.1)

# ---- CCM 模块 ×4 ----
draw_block(ax1, 7, 4.8, 4.0, 0.7, 'CCM Modules (×4)\n(W‑MSA global completion)', C_CCM)
ax1.text(7, 4.4, 'Conv branch removed', ha='center', va='top', fontsize=7, color=C_CCM, style='italic')

draw_arrow(ax1, 7, 5.5, 7, 5.1)

# ---- 解码器 ----
draw_block(ax1, 7, 3.5, 3.5, 0.6, 'UPerHead Decoder\n(FPN + PPM)', C_DEC)
draw_arrow(ax1, 7, 4.4, 7, 3.8)

# ---- 输出 ----
draw_block(ax1, 7, 2.5, 3.0, 0.6, 'Output Map (13 classes)', '#E8E8E8', textcolor='black')
draw_arrow(ax1, 7, 3.2, 7, 2.8)

# ---- 损失 ----
draw_block(ax1, 7, 1.5, 3.0, 0.5, 'Cross-Entropy + Auxiliary Loss', C_LOSS)
draw_arrow(ax1, 7, 2.2, 7, 1.8)

ax1.set_title('Overall Architecture of the Proposed Model (Experiment 4)', fontsize=13, pad=15, fontweight='bold')
plt.tight_layout()
fig1.savefig('work_dirs/plots/architecture_overall.png', dpi=300, bbox_inches='tight')
print('整体架构图已保存至 work_dirs/plots/architecture_overall.png')
plt.close(fig1)

# ====================================================================
# 图2：CCM模块细节图 (CCM‑G)
# ====================================================================
fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 7)
ax2.axis('off')

# ---- 标题 ----
ax2.text(5, 6.6, 'CCM Module (CCM‑G, Final Version)', ha='center', va='center', fontsize=12, fontweight='bold')

# ---- 输入特征 ----
draw_block(ax2, 2.5, 5.8, 2.2, 0.6, 'CNN Feature F_c', C_CNN)
draw_block(ax2, 7.5, 5.8, 2.2, 0.6, 'VSS Feature F_v', C_VSS)

# ---- LayerNorm ----
draw_block(ax2, 2.5, 5.0, 2.0, 0.5, 'LayerNorm', '#E0E0E0', textcolor='black')
draw_arrow(ax2, 2.5, 5.5, 2.5, 5.25)

# ---- W‑MSA 模块 ----
draw_block(ax2, 2.5, 4.2, 2.8, 0.7, 'W‑MSA\n(Window Multi‑head\nSelf‑Attention)', C_CCM)
draw_arrow(ax2, 2.5, 4.75, 2.5, 4.55)

# ---- 虚线框：已移除的Conv分支 ----
rect = mpatches.FancyBboxPatch((5.8, 3.8), 3.2, 2.2, boxstyle='round,pad=0.1',
                               facecolor='white', edgecolor='#F5A623', linestyle='dashed', linewidth=1.8)
ax2.add_patch(rect)
ax2.text(7.4, 5.2, 'Conv Branch (Removed)\n3×3 Conv → BN → ReLU', ha='center', va='center',
         fontsize=8, color='#F5A623', style='italic')
draw_arrow(ax2, 7.5, 5.5, 7.5, 5.2, lw=1.0, color='#F5A623')

# ---- 残差融合 ----
draw_block(ax2, 5, 3.0, 2.5, 0.6, 'Residual Addition', '#D0D0D0', textcolor='black')
# 箭头到融合
draw_arrow(ax2, 3.5, 3.8, 4.6, 3.3)
draw_arrow(ax2, 6.5, 3.8, 5.4, 3.3)

# ---- 输出 ----
draw_block(ax2, 5, 2.0, 2.8, 0.6, 'Enhanced Feature F_out', '#E8E8E8', textcolor='black')
draw_arrow(ax2, 5, 2.7, 5, 2.3)

ax2.set_title('Details of the Collaborative Completion Module (CCM‑G)', fontsize=12, pad=12, fontweight='bold')
plt.tight_layout()
fig2.savefig('work_dirs/plots/ccm_module_detail.png', dpi=300, bbox_inches='tight')
print('CCM模块细节图已保存至 work_dirs/plots/ccm_module_detail.png')
plt.close(fig2)