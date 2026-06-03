"""
dumbbell_translation_asymmetry.py
═══════════════════════════════════════════════════════════
ACL / EMNLP 风格 · 翻译方向不对称性哑铃图（2×2 布局）
  (a) BLEU   双向哑铃图
  (b) chrF++ 双向哑铃图
  (c) COMET  双向哑铃图
  (d) 三指标平均方向差值总结横条图
═══════════════════════════════════════════════════════════
依赖：pip install matplotlib numpy
运行：python dumbbell_translation_asymmetry.py
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import rcParams
from matplotlib.lines import Line2D

# ════════════════════════════════════════════════════════════
# § 1  数据区 —— 只需修改此处
# ════════════════════════════════════════════════════════════

LANGUAGES = [
    "Azerbaijani",
    "Burmese",
    "Kazakh",
    "Khmer",
    "Lao",
    "Nepali",
]

EN2X = {                                        # En → X
    "BLEU":  [12.93, 10.96, 16.54, 11.58, 12.96, 13.39],
    "chrF":  [34.02, 31.09, 37.51, 26.79, 31.89, 34.35],
    "COMET": [78.57, 81.10, 80.58, 70.66, 69.60, 73.11],
}

X2EN = {                                        # X → En
    "BLEU":  [24.22, 23.63, 31.30, 28.49, 33.74, 36.49],
    "chrF":  [48.90, 47.55, 53.30, 52.22, 55.45, 58.48],
    "COMET": [85.21, 84.93, 85.88, 84.96, 85.40, 89.00],
}
# ════════════════════════════════════════════════════════════
# § 2  样式参数配置区
# ════════════════════════════════════════════════════════════

C_EN2X  = "#D9534F"    # 暖红 · En→X（弱势方向）
C_X2EN  = "#337AB7"    # 深蓝 · X→En（强势方向）
C_CONN  = "#C0C0C0"    # 哑铃连接线
C_ZEBRA = "#F7F7F7"    # 斑马纹行背景
C_GRID  = "#E4E4E4"    # 轻量纵向网格
C_SPINE = "#CCCCCC"    # 坐标轴边框线

MS    = 80             # 散点面积（scatter 的 s 参数）
LW_C  = 1.8            # 哑铃连接线宽度

FS_YL   =  9.0         # y 轴标签字号
FS_XL   =  9.0         # x 轴刻度字号
FS_ALB  = 10.0         # 轴标题字号
FS_PAN  = 11.5         # 子图面板标签字号 (a)(b)(c)(d)
FS_LEG  = 10.5         # 图例字号
FS_ANN  = 10.0         # 数值标注字号（总结图专用）
FS_FN   =  7.5         # 脚注字号

FIG_W, FIG_H = 13.0, 10.5
OUTPUT_FILE  = "translation_asymmetry.pdf"
OUTPUT_DPI   = 300

# ════════════════════════════════════════════════════════════
# § 3  全局样式初始化
# ════════════════════════════════════════════════════════════

def setup_style():
    rcParams.update({
        "font.family":       "DejaVu Sans",
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          False,
        "axes.facecolor":     "white",
        "figure.facecolor":   "white",
        "legend.framealpha":  0.95,
        "legend.edgecolor":   "#CCCCCC",
        "pdf.fonttype":       42,    # PDF 中文字可编辑/嵌入
        "ps.fonttype":        42,
    })

# ════════════════════════════════════════════════════════════
# § 4  辅助函数
# ════════════════════════════════════════════════════════════

def grid_ticks(xlim, step):
    """返回 xlim 区间内（不含端点）步长为 step 的刻度位置列表"""
    start = np.ceil(xlim[0] / step) * step
    return [x for x in np.arange(start, xlim[1], step)
            if xlim[0] < x < xlim[1]]


def mean_delta(x2en_list, en2x_list):
    """计算均值 (X→En − En→X)，自动跳过 None 值"""
    diffs = [b - a for a, b in zip(en2x_list, x2en_list)
             if a is not None and b is not None]
    return float(np.mean(diffs))

# ════════════════════════════════════════════════════════════
# § 5  哑铃图子图绘制函数
# ════════════════════════════════════════════════════════════

def draw_dumbbell(ax, langs, vals_en2x, vals_x2en,
                  xlabel, xlim, panel_label,
                  step=5, footnote=None):
    """
    在给定 Axes 上绘制横向哑铃图。

    Parameters
    ----------
    langs      : list[str]   语言标签（已按展示顺序排列）
    vals_en2x  : list        En→X 数值序列（可含 None）
    vals_x2en  : list        X→En 数值序列（可含 None）
    xlabel     : str         x 轴标题
    xlim       : tuple       (xmin, xmax)
    panel_label: str         面板字母标签，如 "(a)"
    step       : float       x 轴主刻度间隔，兼用于网格步长
    footnote   : str|None    子图底部脚注（可选）
    """
    n = len(langs)
    y = np.arange(n)

    # ── 行斑马纹背景 ──────────────────────────────────
    for i in range(n):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5,
                       facecolor=C_ZEBRA, lw=0, zorder=0)

    # ── 纵向轻网格（先于数据绘制）────────────────────
    for xv in grid_ticks(xlim, step):
        ax.axvline(xv, color=C_GRID, lw=0.8, zorder=1)

    # ── 哑铃连接线（两端均有值才绘制）────────────────
    for i in range(n):
        a, b = vals_en2x[i], vals_x2en[i]
        if a is not None and b is not None:
            ax.plot([a, b], [i, i], color=C_CONN,
                    lw=LW_C, zorder=2, solid_capstyle="round")

    # ── En→X 端点：圆形 ○ ─────────────────────────────
    for i in range(n):
        v = vals_en2x[i]
        if v is not None:
            ax.scatter(v, i, s=MS, c=C_EN2X, marker="o",
                       edgecolors="white", linewidths=1.0, zorder=4)

    # ── X→En 端点：菱形 ◆ ────────────────────────────
    for i in range(n):
        v = vals_x2en[i]
        if v is not None:
            ax.scatter(v, i, s=MS, c=C_X2EN, marker="D",
                       edgecolors="white", linewidths=1.0, zorder=4)

    # ── y 轴设置 ──────────────────────────────────────
    ax.set_yticks(y)
    ax.set_yticklabels(langs, fontsize=FS_YL)
    ax.set_ylim(-0.55, n - 0.45)
    ax.tick_params(axis="y", length=0)

    # ── x 轴设置 ──────────────────────────────────────
    ax.set_xlim(xlim)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(step))
    ax.tick_params(axis="x", labelsize=FS_XL, length=3, width=0.7)
    ax.set_xlabel(xlabel, fontsize=FS_ALB, labelpad=5)

    # ── 边框颜色 ──────────────────────────────────────
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)

    # ── 面板标签 ──────────────────────────────────────
    ax.text(-0.02, 1.05, panel_label, transform=ax.transAxes,
            fontsize=FS_PAN, fontweight="bold",
            ha="left", va="bottom")

    # ── 可选脚注（缺失数据说明等）──────────────────────
    if footnote:
        ax.text(0.0, -0.16, footnote, transform=ax.transAxes,
                fontsize=FS_FN, color="#999999",
                ha="left", va="top", style="italic")

# ════════════════════════════════════════════════════════════
# § 6  总结条形图子图绘制函数
# ════════════════════════════════════════════════════════════

def draw_summary(ax, delta_dict, panel_label):
    """
    绘制三指标平均方向差值总结横条图（图 d）。

    Parameters
    ----------
    delta_dict : dict  {"BLEU": float, "chrF++": float, "COMET": float}
    panel_label: str   面板标签 "(d)"
    """
    metrics    = list(delta_dict.keys())
    deltas     = list(delta_dict.values())
    # 三指标使用独立配色（与哑铃图端点颜色有区别，避免混淆语义）
    bar_colors = ["#DD7777", "#6AAF9D", "#6A9FD4"]

    n     = len(metrics)
    y     = np.arange(n)
    max_d = max(deltas)
    xmax  = max_d * 1.52

    # ── 行斑马纹背景 ──────────────────────────────────
    for i in range(n):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5,
                       facecolor=C_ZEBRA, lw=0, zorder=0)

    # ── 纵向轻网格 ────────────────────────────────────
    for xv in np.arange(5, xmax, 5):
        if 0 < xv < xmax:
            ax.axvline(xv, color=C_GRID, lw=0.8, zorder=1)

    # ── 横向条形 ──────────────────────────────────────
    bars = ax.barh(y, deltas, 0.50, color=bar_colors,
                   edgecolor="white", lw=0.8, zorder=3, alpha=0.88)

    # ── 条尾数值标注 ──────────────────────────────────
    for bar, val in zip(bars, deltas):
        ax.text(val + max_d * 0.04,
                bar.get_y() + bar.get_height() / 2,
                f"+{val:.2f}",
                ha="left", va="center",
                fontsize=FS_ANN, color="#1A1A1A", fontweight="bold")

    # ── y 轴 ──────────────────────────────────────────
    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=FS_YL + 1, fontweight="bold")
    ax.set_ylim(-0.55, n - 0.45)
    ax.tick_params(axis="y", length=0)

    # ── x 轴 ──────────────────────────────────────────
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.tick_params(axis="x", labelsize=FS_XL, length=3, width=0.7)
    ax.set_xlabel("Mean Δ  (X→En − En→X)", fontsize=FS_ALB, labelpad=5)

    ax.axvline(0, color=C_SPINE, lw=1.0, zorder=2)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)

    # ── 面板标签 ──────────────────────────────────────
    ax.text(-0.02, 1.05, panel_label, transform=ax.transAxes,
            fontsize=FS_PAN, fontweight="bold",
            ha="left", va="bottom")

    # ── 结论说明文本框 ────────────────────────────────
    ax.text(0.97, 0.06,
            "All Δ > 0:\nX→En consistently\noutperforms En→X",
            transform=ax.transAxes,
            fontsize=8.0, color="#555555",
            ha="right", va="bottom", style="italic",
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec="#DDDDDD", alpha=0.92))

# ════════════════════════════════════════════════════════════
# § 7  主函数
# ════════════════════════════════════════════════════════════

def main():
    setup_style()

    # ── 计算各指标平均方向差值 ────────────────────────
    delta_dict = {
        "BLEU":   mean_delta(X2EN["BLEU"],  EN2X["BLEU"]),
        "chrF++": mean_delta(X2EN["chrF"],  EN2X["chrF"]),
        "COMET":  mean_delta(X2EN["COMET"], EN2X["COMET"]),
    }

    # 打印验证（可注释掉）
    for k, v in delta_dict.items():
        print(f"  Δ {k:7s} = +{v:.2f}")

    # ── 逆序排列语言（首个语言显示在子图顶部）──────────
    def rev(lst): return list(reversed(lst))
    langs_r = rev(LANGUAGES)

    # ── 建立画布与子图网格 ────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(
        top=0.88, bottom=0.10,
        left=0.12, right=0.97,
        hspace=0.46, wspace=0.33,
    )

    # ── (a) BLEU 哑铃图 ────────────────────────────────
    draw_dumbbell(
        axes[0, 0], langs_r,
        rev(EN2X["BLEU"]), rev(X2EN["BLEU"]),
        xlabel="BLEU Score",
        xlim=(0, 44),
        panel_label="(a)",
        step=5,
    )

    # ── (b) chrF++ 哑铃图 ──────────────────────────────
    draw_dumbbell(
        axes[0, 1], langs_r,
        rev(EN2X["chrF"]), rev(X2EN["chrF"]),
        xlabel="chrF++ Score",
        xlim=(14, 68),
        panel_label="(b)",
        step=5,
    )

    # ── (c) COMET 哑铃图（含缺失值脚注）──────────────────
    draw_dumbbell(
        axes[1, 0], langs_r,
        rev(EN2X["COMET"]), rev(X2EN["COMET"]),
        xlabel="COMET Score",
        xlim=(62, 94),
        panel_label="(c)",
        step=5,
        
    )

    # ── (d) 平均差值总结图 ─────────────────────────────
    draw_summary(axes[1, 1], delta_dict, "(d)")

    # ── 全图共享图例（顶部居中）──────────────────────────
    legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=C_EN2X, markersize=10,
               markeredgecolor="white",
               label="En→X  (lower performance)"),
        Line2D([0], [0], marker="D", color="w",
               markerfacecolor=C_X2EN, markersize=10,
               markeredgecolor="white",
               label="X→En  (higher performance)"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        fontsize=FS_LEG,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=2,
        frameon=True, framealpha=0.95,
        edgecolor="#CCCCCC",
        handletextpad=0.5, columnspacing=2.2,
    )

    # ── 保存与展示 ────────────────────────────────────
    plt.savefig(OUTPUT_FILE, dpi=OUTPUT_DPI)
    print(f"\n✓ 图表已保存至：{OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()