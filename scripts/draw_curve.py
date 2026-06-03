"""
curriculum_curves.py
═══════════════════════════════════════════════════════════
ACL / EMNLP 风格 · 课程学习训练曲线对比（三图并排）
图例移至顶部，底部仅保留 X 轴标签
═══════════════════════════════════════════════════════════
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

# ═══════════════════════════════════════════════════════════
# ① 数据区
# ═══════════════════════════════════════════════════════════

STEPS = [
    1000,  2000,  3000,  4000,  5000,  6000,  7000,  8000,  9000,  10000,
    11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000,
    21000, 22000, 22500,
]

RANDOM_BLEU  = [6.98,  8.79,  6.98,  8.46,  9.36,  10.73, 10.89, 13.34, 13.61, 13.50,
                14.20, 13.41, 14.88, 16.30, 14.77, 15.68, 17.28, 17.42, 16.23, 16.83,
                16.69, 16.65, 17.40]
RANDOM_CHRF  = [27.21, 28.22, 27.53, 28.28, 29.04, 30.42, 30.56, 33.82, 33.87, 33.88,
                34.02, 34.01, 35.05, 35.85, 34.93, 35.70, 36.32, 36.48, 36.20, 36.42,
                36.60, 36.31, 36.60]
RANDOM_COMET = [55.56, 57.84, 58.28, 60.07, 60.95, 62.07, 62.61, 67.16, 67.06, 67.65,
                67.36, 67.42, 68.24, 69.58, 68.93, 70.40, 70.75, 71.41, 70.76, 71.30,
                71.08, 70.44, 71.06]

EASY_BLEU    = [7.90,  9.48,  9.44,  11.32, 12.47, 12.41, 10.57, 15.36, 14.34, 14.66,
                16.10, 16.60, 15.08, 15.21, 17.34, 18.04, 18.05, 18.66, 18.19, 18.56,
                18.86, 18.40, 18.97]
EASY_CHRF    = [28.65, 28.72, 29.59, 31.66, 32.12, 32.37, 31.31, 34.95, 34.71, 35.01,
                35.31, 35.32, 35.00, 35.11, 35.90, 36.99, 37.01, 37.32, 37.08, 37.29,
                37.41, 37.33, 37.40]
EASY_COMET   = [57.19, 58.82, 61.23, 63.51, 64.40, 64.43, 64.81, 68.54, 67.99, 67.67,
                69.00, 69.56, 69.30, 69.31, 70.10, 71.80, 71.10, 72.06, 71.64, 71.95,
                72.22, 72.20, 72.35]

HARD_BLEU    = [5.84,  9.10,  9.03,  10.96, 12.51, 12.41, 15.37, 14.43, 15.88, 15.10,
                14.11, 14.77, 15.42, 15.62, 16.90, 17.18, 17.13, 18.35, 17.82, 18.08,
                18.36, 18.21, 18.62]
HARD_CHRF    = [26.03, 28.53, 29.99, 29.58, 32.57, 32.35, 34.00, 34.14, 34.54, 34.84,
                33.48, 34.25, 34.99, 35.17, 36.06, 36.15, 36.36, 36.83, 36.66, 36.79,
                37.13, 36.87, 37.16]
HARD_COMET   = [54.03, 58.54, 60.52, 60.98, 64.98, 64.56, 67.12, 67.60, 68.57, 67.51,
                66.62, 67.79, 68.99, 68.97, 70.07, 71.08, 70.70, 70.82, 70.94, 71.12,
                71.48, 71.51, 71.56]

EPOCH_BOUNDARIES = [7500, 15000, 22500]

# ═══════════════════════════════════════════════════════════
# ② 样式配置
# ═══════════════════════════════════════════════════════════

C_RANDOM = "#4C72B0"
C_EASY   = "#DD8452"
C_HARD   = "#55A868"

SERIES = [
    ("C0 Random",                       C_RANDOM, "o", 4.5),
    ("C1 Easy-to-Hard Curriculum",      C_EASY,   "s", 4.5),
    ("C2 Hard-to-Easy Anti-Curriculum", C_HARD,   "^", 5.2),
]

LINE_W    = 1.65
FS_TITLE  = 11
FS_AXIS   = 10
FS_TICK   = 8.5
FS_LEGEND = 9.5
FS_EPOCH  = 7.5

FIG_W, FIG_H = 14.0, 5.0   # 高度增至 5.0，顶部图例 + 子图 + 底部标签均有余量

PANELS = [
    {
        "y_data": [RANDOM_BLEU,  EASY_BLEU,  HARD_BLEU],
        "ylabel": "BLEU",
        "title":  "(a) BLEU",
        "ylim":   (4.0,  21.5),
        "ymajor": 3,
    },
    {
        "y_data": [RANDOM_CHRF,  EASY_CHRF,  HARD_CHRF],
        "ylabel": "chrF++",
        "title":  "(b) chrF++",
        "ylim":   (24.0, 40.0),
        "ymajor": 2,
    },
    {
        "y_data": [RANDOM_COMET, EASY_COMET, HARD_COMET],
        "ylabel": "COMET",
        "title":  "(c) COMET",
        "ylim":   (52.0, 75.0),
        "ymajor": 4,
    },
]

OUTPUT_DIR  = "curve_fig"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "curriculum_curves_acl.pdf")
OUTPUT_DPI  = 300

# ═══════════════════════════════════════════════════════════
# ③ 全局样式
# ═══════════════════════════════════════════════════════════

def setup_style():
    rcParams.update({
        "font.family":          "DejaVu Sans",
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "axes.spines.left":     True,
        "axes.spines.bottom":   True,
        "axes.linewidth":       0.8,
        "axes.facecolor":       "white",
        "figure.facecolor":     "white",
        "axes.grid":            True,
        "axes.grid.axis":       "y",
        "grid.linestyle":       "--",
        "grid.linewidth":       0.5,
        "grid.alpha":           0.45,
        "grid.color":           "#BEBEBE",
        "xtick.direction":      "out",
        "ytick.direction":      "out",
        "xtick.major.size":     3.0,
        "ytick.major.size":     3.0,
        "xtick.major.width":    0.7,
        "ytick.major.width":    0.7,
        "legend.framealpha":    0.93,
        "legend.edgecolor":     "#CCCCCC",
        "legend.borderpad":     0.5,
        "legend.handlelength":  2.2,
        "legend.handletextpad": 0.6,
    })

# ═══════════════════════════════════════════════════════════
# ④ 主绘图
# ═══════════════════════════════════════════════════════════

def main():
    setup_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    x        = np.array(STEPS)
    x_ticks  = [1000, 5000, 10000, 15000, 20000, 22500]
    x_labels = ["1k", "5k", "10k", "15k", "20k", "22.5k"]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, FIG_H))

    for ax, panel in zip(axes, PANELS):

        # ── 折线 ─────────────────────────────────────────────
        for (label, color, marker, ms), y_vals in zip(SERIES, panel["y_data"]):
            ax.plot(
                x, y_vals,
                color=color, linewidth=LINE_W,
                marker=marker, markersize=ms,
                markevery=2,
                markeredgewidth=0.55,
                markeredgecolor="white",
                alpha=0.93,
                label=label,
                zorder=3,
            )

        # ── Epoch 边界：点状竖线 + 顶部 "Ep. N" 标注 ─────────
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        for i, ep in enumerate(EPOCH_BOUNDARIES):
            ax.axvline(
                x=ep,
                color="#BBBBBB", linewidth=0.9,
                linestyle=":", zorder=1,
            )
            ax.text(
                ep, 1.02,
                f"Ep. {i + 1}",
                transform=trans,
                ha="center", va="bottom",
                fontsize=FS_EPOCH,
                color="#888888",
                clip_on=False,
            )

        # ── Y 轴 ─────────────────────────────────────────────
        ax.set_ylim(panel["ylim"])
        ax.yaxis.set_major_locator(mticker.MultipleLocator(panel["ymajor"]))
        ax.set_ylabel(panel["ylabel"], fontsize=FS_AXIS, labelpad=4)

        # ── X 轴（无独立 xlabel，共用 fig.text）──────────────
        ax.set_xlim(200, 24000)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontsize=FS_TICK)

        # ── 子图标题 ─────────────────────────────────────────
        ax.set_title(
            panel["title"],
            fontsize=FS_TITLE,
            fontweight="bold",
            pad=14,
        )
        ax.tick_params(labelsize=FS_TICK)

    # ── 共享图例（顶部居中）────────────────────────────────────
    # loc="lower center" + bbox_to_anchor y=0.97：
    #   图例框的「下中边缘」对齐到 y=0.97，框体向上延伸，远离子图
    legend_handles = [
        Line2D(
            [0], [0],
            color=c, marker=m, markersize=ms + 0.5,
            markeredgecolor="white", markeredgewidth=0.55,
            linewidth=LINE_W,
            label=lbl,
        )
        for lbl, c, m, ms in SERIES
    ]
    fig.legend(
        handles=legend_handles,
        fontsize=FS_LEGEND,
        loc="lower center",            # 图例框底边对齐锚点 → 框体向上展开
        bbox_to_anchor=(0.5, 0.85),    # 锚点：水平居中，紧贴 figure 顶部
        ncol=3,
        frameon=True,
        columnspacing=2.5,
        handlelength=2.4,
        borderaxespad=0.0,
    )

    # ── 共享 X 轴标签（底部居中）──────────────────────────────
    # bottom=0.13 → subplots 底边；x 轴刻度占 ~0.06；标签置于 y=0.04
    fig.text(
        0.5, 0.04,
        "Training Steps",
        ha="center", va="center",
        fontsize=FS_AXIS,
    )

    # ── 整体布局 ─────────────────────────────────────────────
    # top=0.74：子图顶边，留出约 0.26 figure 高度给图例+Ep.标注+标题
    # bottom=0.13：子图底边，留出约 0.13 figure 高度给刻度+X轴标签
    fig.subplots_adjust(
        left=0.065, right=0.985,
        top=0.74,   bottom=0.13,
        wspace=0.30,
    )

    plt.savefig(OUTPUT_FILE, dpi=OUTPUT_DPI, bbox_inches="tight", pad_inches=0.08)
    print(f"✓ 图表已保存至：{OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()