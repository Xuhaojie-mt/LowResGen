"""
trans_asymmetry_bar.py
═══════════════════════════════════════════════════════════
ACL / EMNLP 风格 · 低资源语言翻译方向不对称性柱状图
En→X  vs  X→En  |  BLEU + COMET
═══════════════════════════════════════════════════════════
依赖：pip install matplotlib numpy
运行：python trans_asymmetry_bar.py
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import rcParams
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════
# ① 数据区 —— 只需修改此处
# ═══════════════════════════════════════════════════════════

LANGUAGES = [
    "Azerbaijani",
    "Burmese",
    "Kazakh",
    "Khmer",
    "Lao",
    "Nepali",
]

# ── En → X 方向 ──────────────────────────────────────────
EN2X_BLEU  = [7.67, 2.06, 8.91, 4.17, 6.75, 6.07]
EN2X_COMET = [78.57, 81.10, 80.58, 70.66, 69.60, 73.11]

# ── X → En 方向 ──────────────────────────────────────────
X2EN_BLEU  = [20.46, 21.11, 28.19, 25.16, 30.74, 33.58]
X2EN_COMET = [85.21, 84.93, 85.88, 84.96, 85.40, 89.00]

# ═══════════════════════════════════════════════════════════
# ② 样式配置区 —— 可自由调整
# ═══════════════════════════════════════════════════════════

# ── 配色（基于 Seaborn deep palette）───────────────────────
C_EN2X  = "#4C72B0"   # 蓝：En→X
C_X2EN  = "#DD8452"   # 暖橙：X→En
C_DELTA = "#55A868"   # 绿：差距标注

# ── 字号 ──────────────────────────────────────────────────
FS_MAIN   = 13    # 总标题
FS_SUB    = 12    # 子图标题
FS_AXIS   = 11    # 坐标轴标签
FS_TICK   = 9     # 刻度标签
FS_LEGEND = 10    # 图例
FS_VALUE  = 7.5   # 柱顶数值
FS_DELTA  = 7.0   # Δ 标注

# ── 图尺寸（英寸）─────────────────────────────────────────
FIG_W, FIG_H = 14, 5.8

# ── 柱宽 ──────────────────────────────────────────────────
BAR_W = 0.32

# ── Y 轴范围与刻度步长 ────────────────────────────────────
# BLEU  数据区间 2.06–33.58：(0, 40) 底部归零，顶留标注空间
# COMET 数据区间 69.60–89.00：旧 (55,93) 底部空白达轴高 38%
#        改为 (65, 95) 去除无效空白，两栏视觉松紧感趋于一致
# 两栏均用 step=5：BLEU 8 条参考线、COMET 7 条，密度接近 → 保留参考线
BLEU_YLIM  = (0,  40)
COMET_YLIM = (65, 95)
BLEU_STEP  = 5
COMET_STEP = 5

# ── 功能开关 ──────────────────────────────────────────────
SHOW_BAR_VALUE = True    # 是否在柱顶显示具体数值
SHOW_DELTA     = True    # 是否显示差距 Δ 标注
USE_HATCH      = False   # 是否添加纹理（适合黑白打印）
HATCH_EN2X     = "//"    # En→X 纹理（USE_HATCH=True 时生效）
HATCH_X2EN     = "\\\\"  # X→En 纹理

# ── 文字内容 ──────────────────────────────────────────────
MAIN_TITLE     = ""
BLEU_SUBTITLE  = "(a) BLEU Score"
COMET_SUBTITLE = "(b) COMET Score"

# ── 输出 ──────────────────────────────────────────────────
OUTPUT_FILE = "trans_asymmetry_bar.pdf"   # 改为 .png 输出 PNG
OUTPUT_DPI  = 300

# ═══════════════════════════════════════════════════════════
# ③ 绘图逻辑（一般无需修改）
# ═══════════════════════════════════════════════════════════

def setup_style():
    """全局学术论文绘图风格"""
    rcParams.update({
        "font.family":        "DejaVu Sans",
        "axes.spines.top":    False,
        "axes.spines.right":  True,
        "axes.spines.left":   True,
        "axes.spines.bottom": True,
        "axes.grid":          False,
        "axes.facecolor":     "white",
        "figure.facecolor":   "white",
        "legend.framealpha":  0.92,
        "legend.edgecolor":   "#BBBBBB",
    })


def add_bar_labels(ax, bars, ylim):
    """柱顶数值标注"""
    y_range = ylim[1] - ylim[0]
    offset  = y_range * 0.012

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:.2f}",
            ha="center", va="bottom",
            fontsize=FS_VALUE, color="#222222",
        )


def add_delta_labels(ax, x_centers, val_a, val_b, ylim):
    """
    差距标注：
    · 虚线连接 En→X 柱顶 → X→En 柱顶
    · Δ 文字统一置于较高柱（X→En）顶端上方
      偏移量 y_range * 0.05 >> 数值标注偏移 0.012，确保无遮挡
    """
    y_range = ylim[1] - ylim[0]
    v_off   = y_range * 0.05      # ← 改动：定位于柱顶上方，远离柱体与数值标注

    for xi, a, b in zip(x_centers, val_a, val_b):
        diff   = b - a
        xa     = xi - BAR_W / 2
        xb     = xi + BAR_W / 2
        y_high = max(a, b)        # ← 改动：以较高柱顶为基准

        # 连接两柱顶的虚线（保持原有视觉语意）
        ax.plot(
            [xa, xb], [a, b],
            color=C_DELTA, linestyle=":",
            linewidth=1.15, zorder=5, alpha=0.85,
        )

        # Δ 标注浮于较高柱顶上方
        ax.text(
            xi, y_high + v_off,
            f"+{diff:.1f}",
            ha="center", va="bottom",
            fontsize=FS_DELTA, color=C_DELTA,
            fontweight="bold", zorder=6,
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="white", ec=C_DELTA,
                lw=0.7, alpha=0.90,
            ),
        )


def draw_panel(ax, data_a, data_b, subtitle, ylabel, ylim, tick_step):
    """绘制单个指标面板"""
    n = len(LANGUAGES)
    x = np.arange(n)

    common_kw = dict(edgecolor="white", linewidth=0.7, zorder=3, alpha=0.93)

    bars_a = ax.bar(
        x - BAR_W / 2, data_a, BAR_W,
        label="En→X", color=C_EN2X,
        hatch=HATCH_EN2X if USE_HATCH else None,
        **common_kw,
    )
    bars_b = ax.bar(
        x + BAR_W / 2, data_b, BAR_W,
        label="X→En", color=C_X2EN,
        hatch=HATCH_X2EN if USE_HATCH else None,
        **common_kw,
    )

    # ── 先固定范围与刻度，所有后续偏移计算均以此为基准 ──────
    ax.set_ylim(ylim)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(tick_step))   # ← 新增

    if SHOW_BAR_VALUE:
        add_bar_labels(ax, bars_a, ylim)
        add_bar_labels(ax, bars_b, ylim)

    if SHOW_DELTA:
        add_delta_labels(ax, x, data_a, data_b, ylim)

    # ── 参考横线（与 Y 刻度严格对齐）────────────────────────
    ax.yaxis.set_tick_params(length=0)
    ax.set_axisbelow(True)
    for y_val in ax.get_yticks():                 # MultipleLocator 设定后取值准确
        if ylim[0] <= y_val <= ylim[1]:           # 只画范围内的线，避免溢出
            ax.axhline(y=y_val, color="#E0E0E0", linewidth=0.6, zorder=0)

    # ── 坐标轴文字 ────────────────────────────────────────
    ax.set_title(subtitle, fontsize=FS_SUB, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, fontsize=FS_AXIS)
    ax.set_xticks(x)
    ax.set_xticklabels(LANGUAGES, fontsize=FS_TICK, ha="center")
    ax.tick_params(axis="y", labelsize=FS_TICK)

    # ── 图例（含 Δ 折线说明）─────────────────────────────
    delta_legend = Line2D(
        [0], [0],
        color=C_DELTA, linestyle=":",
        linewidth=1.8,
        label="Gap (+Δ, X→En − En→X)",
    )
    handles, labels_list = ax.get_legend_handles_labels()
    ax.legend(
        handles + [delta_legend],
        labels_list + ["Gap (+Δ, X→En − En→X)"],
        fontsize=FS_LEGEND,
        loc="upper left",
    )


def main():
    setup_style()

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(FIG_W, FIG_H),
        constrained_layout=True,
    )

    draw_panel(
        ax1,
        data_a=EN2X_BLEU, data_b=X2EN_BLEU,
        subtitle=BLEU_SUBTITLE, ylabel="BLEU",
        ylim=BLEU_YLIM, tick_step=BLEU_STEP,
    )
    draw_panel(
        ax2,
        data_a=EN2X_COMET, data_b=X2EN_COMET,
        subtitle=COMET_SUBTITLE, ylabel="COMET",
        ylim=COMET_YLIM, tick_step=COMET_STEP,
    )

    if MAIN_TITLE:
        fig.suptitle(
            MAIN_TITLE,
            fontsize=FS_MAIN, fontweight="bold", y=1.02,
        )

    plt.savefig(OUTPUT_FILE, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"✓ 图表已保存至：{OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()