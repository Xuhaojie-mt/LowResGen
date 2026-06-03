"""
mono_ppl_bar.py
═══════════════════════════════════════════════════════════
ACL / EMNLP 风格 · 大语言模型字符级困惑度横向柱状图
单图双轴：底部 Char PPL · 顶部 Relative Ratio（twiny 同步）
═══════════════════════════════════════════════════════════
依赖：pip install matplotlib numpy
运行：python mono_ppl_bar.py
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ═══════════════════════════════════════════════════════════
# ① 数据区 —— 只需修改此处
# ═══════════════════════════════════════════════════════════

LANGUAGES = ["English", "Azerbaijani", "Burmese", "Kazakh", "Khmer", "Lao", "Nepali"]
CHAR_PPL  = [2.123,      3.577,         3.480,     3.574,    3.642,  3.738,  3.778]
REL_RATIO = [1.00,       1.68,          1.64,      1.68,     1.72,   1.76,   1.78]
ENG_PPL   = 2.123   # 英语基准，用于两轴换算

# ═══════════════════════════════════════════════════════════
# ② 样式配置区
# ═══════════════════════════════════════════════════════════

C_LOW_RES = "#4C72B0"
C_ENGLISH = "#C44E52"
C_REF_18  = "#55A868"

FS_SUB    = 12
FS_AXIS   = 11
FS_TICK   = 9
FS_LEGEND = 10
FS_VALUE  = 8.0

FIG_W, FIG_H = 9.5, 4.6
BAR_H = 0.50

PPL_XLIM = (0.0, 5.2)
PPL_STEP = 0.5

RATIO_REF = 1.8
REF_PPL   = RATIO_REF * ENG_PPL   # ≈ 3.821

SHOW_BAR_VALUE = True

OUTPUT_FILE = "mono_ppl_bar.pdf"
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
        "legend.framealpha":  0.92,
        "legend.edgecolor":   "#BBBBBB",
    })


def main():
    setup_style()

    # 逆序：English 显示在顶部
    langs  = LANGUAGES[::-1]
    ppls   = CHAR_PPL[::-1]
    ratios = REL_RATIO[::-1]

    n = len(langs)
    y = np.arange(n)
    colors = [C_ENGLISH if lang == "English" else C_LOW_RES for lang in langs]

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)

    # ── 横向柱 ────────────────────────────────────────────
    bars = ax.barh(
        y, ppls, BAR_H,
        color=colors, edgecolor="white",
        linewidth=0.7, zorder=3, alpha=0.93,
    )

    # ── 底部主轴（Char PPL）刻度与参考竖线 ───────────────
    ax.set_xlim(PPL_XLIM)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(PPL_STEP))
    ax.xaxis.set_tick_params(length=0)
    ax.set_axisbelow(True)
    for x_val in ax.get_xticks():
        if PPL_XLIM[0] < x_val <= PPL_XLIM[1]:
            ax.axvline(x=x_val, color="#E0E0E0", linewidth=0.6, zorder=0)

    # ── 英语基准虚线 ──────────────────────────────────────
    ax.axvline(
        x=ENG_PPL, color=C_ENGLISH, linestyle="--",
        linewidth=1.3, zorder=4, alpha=0.85,
    )

    # ── 1.8× 阈值点线 + bbox 标注 ────────────────────────
    ax.axvline(
        x=REF_PPL, color=C_REF_18, linestyle=":",
        linewidth=1.4, zorder=4, alpha=0.9,
    )
    ax.text(
        REF_PPL + 0.07, n / 2,
        f"1.8× Threshold\n(PPL = {REF_PPL:.3f})",
        ha="left", va="center",
        fontsize=8.0, color=C_REF_18, fontweight="bold",
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.28",
            fc="white", ec=C_REF_18,
            lw=0.7, alpha=0.92,
        ),
    )

    # ── 柱右数值标注：PPL + Ratio ─────────────────────────
    if SHOW_BAR_VALUE:
        x_range = PPL_XLIM[1] - PPL_XLIM[0]
        off = x_range * 0.012
        for bar, ppl, ratio in zip(bars, ppls, ratios):
            ax.text(
                ppl + off,
                bar.get_y() + bar.get_height() / 2,
                f"{ppl:.3f}  ({ratio:.2f}×)",
                ha="left", va="center",
                fontsize=FS_VALUE, color="#222222",
            )

    # ── 顶部次坐标轴（Relative Ratio）─────────────────────
    # twiny() 共享 Y 轴，手动设置等比 X 范围实现双轴同步
    ax_top = ax.twiny()
    ratio_xlim = (PPL_XLIM[0] / ENG_PPL, PPL_XLIM[1] / ENG_PPL)
    ax_top.set_xlim(ratio_xlim)
    ax_top.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax_top.tick_params(labelsize=FS_TICK, length=0)
    ax_top.set_xlabel(
        "Relative Ratio (vs. English)",
        fontsize=FS_AXIS, labelpad=8,
    )
    # 顶轴只保留上边框线，其余与主轴不重叠
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)

    # ── 主轴坐标轴标签 ────────────────────────────────────
    # ax.set_title(
    #     "Character-level Perplexity of LLM across Languages",
    #     fontsize=FS_SUB, fontweight="bold", pad=36,  # pad 留出顶轴空间
    # )
    ax.set_xlabel("Character-level Perplexity (Char PPL)", fontsize=FS_AXIS)
    ax.set_yticks(y)
    ax.set_yticklabels(langs, fontsize=FS_TICK)
    ax.tick_params(axis="x", labelsize=FS_TICK)

    # ── 图例 ──────────────────────────────────────────────
    # legend_handles = [
    #     Patch(facecolor=C_ENGLISH, edgecolor="white",
    #           label="English (baseline)"),
    #     Patch(facecolor=C_LOW_RES, edgecolor="white",
    #           label="Low-resource Languages"),
    #     Line2D([0], [0], color=C_ENGLISH, linestyle="--", linewidth=1.5,
    #            label=f"English Baseline  (PPL = {ENG_PPL:.3f})"),
    #     Line2D([0], [0], color=C_REF_18, linestyle=":", linewidth=1.5,
    #            label=f"1.8× Threshold  (PPL = {REF_PPL:.3f})"),
    # ]
    # ax.legend(
    #     handles=legend_handles,
    #     fontsize=FS_LEGEND,
    #     loc="lower left",
    #     bbox_to_anchor=(0.5, 1.18),  # y=1.18 越过顶部次坐标轴
    #     ncol=2,
    #     borderaxespad=0,
    # )

    plt.savefig(OUTPUT_FILE, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"✓ 图表已保存至：{OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()