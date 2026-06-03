"""
radar_triple.py
═══════════════════════════════════════════════════════════
ACL / EMNLP 风格 · 三联雷达图
Qwen3-14B vs NLLB-3.3B  低资源语言回译性能对比
三个语向：azj→en · km→en · lo→en
三个指标：BLEU · chrF++ · COMET
═══════════════════════════════════════════════════════════
依赖：pip install matplotlib numpy
运行：python radar_triple.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════
# ① 数据区 —— 只需修改此处
# ═══════════════════════════════════════════════════════════

SPOKE_LABELS = ["azj→en", "km→en", "lo→en"]

#   panel  : 子图编号 (a)/(b)/(c)
#   title  : 指标名称
#   vmin/vmax : 雷达值域（非零基线，放大差异，突出趋势）
#   ticks  : 同心三角形对应的刻度值
METRICS = [
    {
        "panel":     "(a)",
        "title":     "BLEU",
        "Qwen3-14B": [24.22, 28.49, 33.74],
        "NLLB-3.3B": [29.29, 35.45, 39.43],
        "vmin":  15.0,  "vmax":  45.0,
        "ticks": [20, 25, 30, 35, 40],
    },
    {
        "panel":     "(b)",
        "title":     "chrF++",
        "Qwen3-14B": [48.90, 52.22, 55.45],
        "NLLB-3.3B": [52.59, 56.47, 60.06],
        "vmin":  43.0,  "vmax":  65.0,
        "ticks": [46, 50, 54, 58, 62],
    },
    {
        "panel":     "(c)",
        "title":     "COMET",
        "Qwen3-14B": [85.21, 84.96, 85.40],
        "NLLB-3.3B": [86.55, 86.12, 86.85],
        "vmin":  83.5,  "vmax":  88.0,
        "ticks": [84, 85, 86, 87, 88],
    },
]

MODELS = ["Qwen3-14B", "NLLB-3.3B"]

# ═══════════════════════════════════════════════════════════
# ② 样式配置区
# ═══════════════════════════════════════════════════════════

C_QWEN = "#4C72B0"    # 蓝 —— Qwen3-14B
C_NLLB = "#C44E52"    # 红 —— NLLB-3.3B
COLORS = [C_QWEN, C_NLLB]

ALPHA_FILL = 0.18     # 多边形填充透明度
LW_BORDER  = 2.2      # 模型轮廓线宽
LW_GRID    = 0.65     # 同心网格线宽
LW_SPOKE   = 0.85     # 辐射线宽
MARKER_S   = 32       # 顶点标记大小（scatter s=）

FS_TITLE   = 12       # 面板标题字号
FS_SPOKE   = 9.5      # 辐线末端标签字号
FS_TICK    = 7.5      # 网格刻度标签字号
FS_LEGEND  = 10.5     # 图例字号

FIG_W, FIG_H = 10.5, 4.2

OUTPUT_FILE = "radar_triple.pdf"
OUTPUT_DPI  = 300

# ═══════════════════════════════════════════════════════════
# ③ 绘图逻辑
# ═══════════════════════════════════════════════════════════

def setup_style():
    rcParams.update({
        "font.family":       "DejaVu Sans",
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "legend.framealpha": 0.95,
        "legend.edgecolor":  "#CCCCCC",
    })


def _norm(val, vmin, vmax):
    """线性归一化至 [0, 1]（非零基线）"""
    return (val - vmin) / (vmax - vmin)


def draw_one_radar(ax, cfg):
    """
    在普通 Axes 上手绘三轴雷达图（等边三角形布局）

    轴角布局（顺时针，首轴置顶）：
        angles[0] → azj→en  90°  (顶部正中)
        angles[1] → km→en  −30°  (右下)
        angles[2] → lo→en −150°  (左下)
    """
    N    = len(SPOKE_LABELS)
    vmin = cfg["vmin"]
    vmax = cfg["vmax"]

    # 轴角度：从 90° 起顺时针，每 120° 一轴
    angles = [np.pi / 2 - 2 * np.pi * i / N for i in range(N)]

    tick_norms = [_norm(t, vmin, vmax) for t in cfg["ticks"]]

    # ── ① 同心网格三角形 ─────────────────────────────────────
    for lv in tick_norms:
        pts = [(lv * np.cos(a), lv * np.sin(a)) for a in angles]
        pts.append(pts[0])           # 闭合多边形
        xs_g, ys_g = zip(*pts)
        ax.plot(xs_g, ys_g,
                color="#DDDDDD", linewidth=LW_GRID, zorder=1)

    # ── ② 辐射线（spoke）────────────────────────────────────
    for a in angles:
        ax.plot([0, np.cos(a)], [0, np.sin(a)],
                color="#CCCCCC", linewidth=LW_SPOKE, zorder=1)

    # ── ③ 最外圈边界三角形（略加粗，作为参考框）────────────
    out = [(np.cos(a), np.sin(a)) for a in angles]
    out.append(out[0])
    ax.plot(*zip(*out), color="#BBBBBB", linewidth=1.0, zorder=1)

    # ── ④ 刻度标签（沿第一辐线 azj→en，右侧偏移标注）───────
    #   a0 = π/2，cos(π/2)≈0, sin(π/2)=1，轴竖直向上
    a0 = angles[0]
    for lv, tv in zip(tick_norms, cfg["ticks"]):
        ax.text(
            lv * np.cos(a0) + 0.06,   # 右偏 0.06 单位，避免与辐线重叠
            lv * np.sin(a0),
            str(tv),
            ha="left", va="center",
            fontsize=FS_TICK, color="#999999", zorder=5,
            bbox=dict(boxstyle="square,pad=0.04",
                      fc="white", ec="none", alpha=0.80),
        )

    # ── ⑤ 数据多边形（填充 + 边线 + 顶点圆点）──────────────
    for model, color in zip(MODELS, COLORS):
        norms  = [_norm(v, vmin, vmax) for v in cfg[model]]
        xs     = [n * np.cos(a) for n, a in zip(norms, angles)]
        ys     = [n * np.sin(a) for n, a in zip(norms, angles)]
        xs_c   = xs + [xs[0]]        # 闭合
        ys_c   = ys + [ys[0]]
        ax.fill(xs_c, ys_c,
                color=color, alpha=ALPHA_FILL, zorder=2)
        ax.plot(xs_c, ys_c,
                color=color, linewidth=LW_BORDER,
                solid_capstyle="round", solid_joinstyle="round",
                zorder=3)
        ax.scatter(xs, ys,
                   s=MARKER_S, color=color, zorder=4,
                   edgecolors="white", linewidth=0.9)

    # ── ⑥ 辐线末端轴标签 ─────────────────────────────────────
    R_LBL = 1.28    # 标签距原点半径（比数据域略大）
    for label, angle in zip(SPOKE_LABELS, angles):
        cx, cy = np.cos(angle), np.sin(angle)
        # 水平对齐：正右→左对齐，负左→右对齐，顶/底→居中
        ha = "center" if abs(cx) < 0.25 else ("left" if cx > 0 else "right")
        # 垂直对齐：上方→底部对齐（文字在上），下方→顶部对齐（文字在下）
        va = "bottom" if cy > 0.10 else ("top" if cy < -0.10 else "center")
        ax.text(R_LBL * cx, R_LBL * cy, label,
                ha=ha, va=va,
                fontsize=FS_SPOKE, fontweight="bold",
                color="#333333", zorder=5)

    # ── ⑦ 面板标题：(a) BLEU  /  (b) chrF++  /  (c) COMET ──
    ax.set_title(
        f"{cfg['panel']}  {cfg['title']}",
        fontsize=FS_TITLE, fontweight="bold",
        color="#222222", pad=14,
    )

    # ── ⑧ 坐标范围 & 关闭默认轴框 ───────────────────────────
    ax.set_xlim(-1.68, 1.68)
    ax.set_ylim(-1.68, 1.68)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    setup_style()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(FIG_W, FIG_H),
        constrained_layout=True,
    )

    for ax, cfg in zip(axes, METRICS):
        draw_one_radar(ax, cfg)

    # ── 全图共享图例（底部居中）──────────────────────────────
    legend_handles = [
        Line2D(
            [0], [0],
            color=C_QWEN, linewidth=LW_BORDER,
            marker="o", markersize=6,
            markerfacecolor=C_QWEN,
            markeredgecolor="white", markeredgewidth=0.9,
            label="Qwen3-14B",
        ),
        Line2D(
            [0], [0],
            color=C_NLLB, linewidth=LW_BORDER,
            marker="o", markersize=6,
            markerfacecolor=C_NLLB,
            markeredgecolor="white", markeredgewidth=0.9,
            label="NLLB-3.3B",
        ),
    ]

    leg = fig.legend(                      # ← 保存返回值，用于 bbox 计算
        handles=legend_handles,
        fontsize=FS_LEGEND,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=2,
        frameon=True, framealpha=0.95,
        edgecolor="#CCCCCC",
        handletextpad=0.6, columnspacing=2.5,
    )

    plt.savefig(
        OUTPUT_FILE, dpi=OUTPUT_DPI,
        bbox_inches="tight",
        bbox_extra_artists=[leg],          # ← 确保图例纳入裁切区
    )
    print(f"✓ 图表已保存至：{OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()