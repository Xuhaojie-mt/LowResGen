"""
scaling_law_mt.py
═══════════════════════════════════════════════════════════
ACL / EMNLP 风格 · 机器翻译合成数据 Scaling Law 折线图
三图并排：BLEU · chrF++ · COMET
配色参考：NeurIPS / ICML / ACL 顶会规范
  - 主色：ColorBrewer Blues 学术蓝（非网页蓝）
  - 辅色：中性灰（避免红色的"警告"语义）
  - 高亮：同色系极浅蓝（灰度打印友好）
═══════════════════════════════════════════════════════════
依赖：pip install matplotlib numpy
运行：python scaling_law_mt.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ═══════════════════════════════════════════════════════════
# ① 数据区 —— 只需修改此处
# ═══════════════════════════════════════════════════════════

X_LABELS = ["Base\n(0×)", "0.5×", "1×", "2×", "3×", "4×", "5×"]
X_IDX    = list(range(7))

BLEU  = [13.71, 13.62, 15.54, 16.13, 16.78, 17.40, 17.44]
CHRF  = [32.60, 33.54, 34.19, 35.28, 35.66, 36.60, 36.53]
COMET = [64.52, 64.80, 66.77, 67.52, 68.60, 70.06, 70.36]

METRICS = [
    {
        "label":  "BLEU",
        "data":   BLEU,
        "ylim":   (12.5, 18.5),
        "yticks": [13, 14, 15, 16, 17, 18],
    },
    {
        "label":  "chrF++",
        "data":   CHRF,
        "ylim":   (31.5, 37.5),
        "yticks": [32, 33, 34, 35, 36, 37],
    },
    {
        "label":  "COMET",
        "data":   COMET,
        "ylim":   (63.0, 72.0),
        "yticks": [64, 66, 68, 70],
    },
]

PLATEAU_START_IDX = 5
BASELINE_IDX      = 0

# ═══════════════════════════════════════════════════════════
# ② 顶会风格配色方案
# ═══════════════════════════════════════════════════════════
#
#  参考来源：
#    · ColorBrewer Blues 调色板（学界标准，色盲友好）
#    · NeurIPS 2023/2024 论文图表审美规范
#    · ACL Anthology 高引论文配色统计
#
#  设计原则：
#    · 单一主色 + 中性辅色 → 视觉层次清晰，不喧宾夺主
#    · 同色系填充 → 高亮区域协调，不与主线竞争
#    · 避免纯红/纯黄 → 语义中立 + 灰度打印友好

C_LINE         = "#2171B5"   # ColorBrewer Blues-7（学术蓝，非网页蓝）
C_BASELINE_REF = "#969696"   # 中性灰（语义中立的参考标注）
C_PLATEAU_FILL = "#EFF4FB"   # 极浅蓝（同色系，几乎不干扰视线）
C_PLATEAU_EDGE = "#9ECAE1"   # ColorBrewer Blues-4（plateau 边界，同族）
C_GRID         = "#E5E5E5"   # 浅灰网格（存在感低，不与数据竞争）
C_ANNOT_TEXT   = "#525252"   # 深灰标注文字（比纯黑更轻盈）
C_PLATEAU_LABEL= "#4A90C4"   # Plateau 文字：与边界线同色系

FS_AXIS   = 10
FS_TICK   = 9
FS_VALUE  = 7.5
FS_LEGEND = 9.5
FS_ANNOT  = 8.0

FIG_W, FIG_H = 11.5, 4.0

SHOW_DATA_LABELS = True
OUTPUT_FILE = "scaling_law_mt.pdf"
OUTPUT_DPI  = 300

# ═══════════════════════════════════════════════════════════
# ③ 绘图逻辑
# ═══════════════════════════════════════════════════════════

def setup_style():
    rcParams.update({
        "font.family":        "DejaVu Sans",
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.spines.left":   True,
        "axes.spines.bottom": True,
        "axes.grid":          False,
        "axes.facecolor":     "white",
        "figure.facecolor":   "white",
        "legend.framealpha":  0.95,
        "legend.edgecolor":   "#CCCCCC",
    })


def draw_subplot(ax, metric_cfg, x_idx, x_labels, show_plateau_label=False):
    data    = metric_cfg["data"]
    ylim    = metric_cfg["ylim"]
    yticks  = metric_cfg["yticks"]
    ylabel  = metric_cfg["label"]
    n       = len(x_idx)
    y_range = ylim[1] - ylim[0]

    # ── 水平参考线 ───────────────────────────────────────
    for y_val in yticks:
        if ylim[0] < y_val <= ylim[1]:
            ax.axhline(y_val, color=C_GRID, linewidth=0.7, zorder=0)

    # ── Plateau 区域高亮（极浅蓝，不抢主线风头）────────
    ax.axvspan(
        PLATEAU_START_IDX - 0.5,
        n - 0.5,
        facecolor=C_PLATEAU_FILL,
        edgecolor="none",
        alpha=1.0,
        zorder=1,
    )
    ax.axvline(
        x=PLATEAU_START_IDX - 0.5,
        color=C_PLATEAU_EDGE,
        linewidth=1.0,
        linestyle="--",
        zorder=2,
        alpha=0.85,
    )

    # ── Baseline 参考竖线（中性灰，语义中立）────────────
    ax.axvline(
        x=BASELINE_IDX,
        color=C_BASELINE_REF,
        linestyle=":",
        linewidth=1.1,
        zorder=2,
        alpha=0.80,
    )

    # ── 主折线 ───────────────────────────────────────────
    ax.plot(
        x_idx, data,
        color=C_LINE, linewidth=2.0,
        zorder=4, solid_capstyle="round",
    )

    # Baseline 点（0×）：空心圆，突出"起点"含义
    ax.plot(
        x_idx[0], data[0],
        marker="o", markersize=7.5,
        markerfacecolor="white",
        markeredgecolor=C_LINE,
        markeredgewidth=2.1,
        linestyle="none", zorder=5,
    )
    # 其余数据点：实心圆
    ax.plot(
        x_idx[1:], data[1:],
        marker="o", markersize=5.5,
        markerfacecolor=C_LINE,
        markeredgecolor="white",
        markeredgewidth=1.3,
        linestyle="none", zorder=5,
    )

    # ── 数值标注 ─────────────────────────────────────────
    if SHOW_DATA_LABELS:
        offset = y_range * 0.038
        for i, (xi, yi) in enumerate(zip(x_idx, data)):
            if i == 1 and data[i] < data[0]:
                va, dy = "top", -offset * 0.85
            elif yi + offset > ylim[1] - y_range * 0.07:
                va, dy = "top", -offset * 0.85
            else:
                va, dy = "bottom", offset
            ax.text(
                xi, yi + dy,
                f"{yi:.2f}",
                ha="center", va=va,
                fontsize=FS_VALUE,
                color=C_ANNOT_TEXT,
                zorder=6,
            )

    # ── Plateau 文字注解（仅最右图显示）─────────────────
    if show_plateau_label:
        mid_x = (PLATEAU_START_IDX + n - 1) / 2
        mid_y = ylim[0] + y_range * 0.10
        ax.text(
            mid_x, mid_y,
            "Plateau\n(4×–5×)",
            ha="center", va="bottom",
            fontsize=FS_ANNOT,
            color=C_PLATEAU_LABEL,
            fontweight="bold",
            zorder=7,
            bbox=dict(
                boxstyle="round,pad=0.28",
                fc="white",
                ec=C_PLATEAU_EDGE,
                lw=0.8,
                alpha=0.95,
            ),
        )

    # ── 坐标轴外观 ───────────────────────────────────────
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(ylim)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, fontsize=FS_TICK)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelsize=FS_TICK, length=0)
    ax.set_ylabel(ylabel, fontsize=FS_AXIS, labelpad=5, fontweight="bold")
    # 坐标轴边框用浅灰，整体更轻盈（顶会常见处理方式）
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color("#BBBBBB")


def main():
    setup_style()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(FIG_W, FIG_H),
        constrained_layout=True,
    )

    for i, (ax, mc) in enumerate(zip(axes, METRICS)):
        draw_subplot(
            ax, mc, X_IDX, X_LABELS,
            show_plateau_label=(i == 2),
        )

    # ── 共享 X 轴标签（兼容所有 matplotlib 版本）─────────
    fig.text(
        0.5, -0.02,
        "Synthetic Data Injection Ratio  (×  real data size,  20k real data fixed)",
        ha="center", va="top",
        fontsize=FS_AXIS,
        color="#444444",
    )

    # ── 图例（三图共享，底部居中）────────────────────────
    legend_handles = [
        Line2D(
            [0], [0],
            color=C_LINE, linewidth=2.0,
            marker="o", markersize=5.5,
            markerfacecolor=C_LINE,
            markeredgecolor="white", markeredgewidth=1.3,
            label="Ours  (20k real + synthetic data)",
        ),
        Line2D(
            [0], [0],
            color="none",
            marker="o", markersize=7.5,
            markerfacecolor="white",
            markeredgecolor=C_LINE, markeredgewidth=2.1,
            label="Baseline  (0×,  real data only)",
        ),
        Patch(
            facecolor=C_PLATEAU_FILL,
            edgecolor=C_PLATEAU_EDGE,
            linewidth=0.9,
            label="Performance Plateau  (4×–5×)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        fontsize=FS_LEGEND,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        borderaxespad=0,
        framealpha=0.95,
        edgecolor="#CCCCCC",
    )

    plt.savefig(OUTPUT_FILE, dpi=OUTPUT_DPI, bbox_inches="tight", pad_inches=0.05)
    print(f"✓ 图表已保存至：{OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()