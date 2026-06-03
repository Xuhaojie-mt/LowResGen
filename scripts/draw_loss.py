import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 1. 路径与绘图参数
# =========================
MODEL_CONFIGS = [
    {
        "label": "C0 Random",
        "path": "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l10/trainer_log.jsonl",
    },
    {
        "label": "C1 Easy-to-Hard",
        "path": "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l10_sort/trainer_log.jsonl",
    },
    {
        "label": "C2 Hard-to-Easy",
        "path": "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l10_sort_re/trainer_log.jsonl",
    },
]

# 输出目录
OUTPUT_DIR = Path("./loss_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 训练 loss 的“原始曲线”最多显示多少个点（避免太密）
MAX_RAW_POINTS = 280

# EMA 平滑强度：按照总长度的比例自适应设置
# 对于 2296 行左右的日志，0.02 对应大约 45~50 的 span，通常比较合适
EMA_SPAN_RATIO = 0.02

# 右侧放大图展示最后多少比例的训练过程
TAIL_PORTION = 0.35

# 自动裁剪 y 轴时使用的分位数，增强曲线间可分辨性，避免个别异常点压缩整体差异
LOWER_PERCENTILE = 1
UPPER_PERCENTILE = 99

# 训练 / 验证 loss 的候选字段名
TRAIN_KEYS = ["loss"]
VAL_KEYS = ["eval_loss"]

# 中文显示（如环境中没有这些字体，matplotlib 会自动回退）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 300


# =========================
# 2. 基础工具函数
# =========================
def load_jsonl(path: str) -> pd.DataFrame:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                obj["_line_id"] = i
                records.append(obj)
            except json.JSONDecodeError:
                warnings.warn(f"[跳过] {path} 第 {i} 行 JSON 解析失败")
    if not records:
        raise ValueError(f"文件为空或无法解析: {path}")
    return pd.DataFrame(records)


def find_first_existing_column(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def find_step_column(df: pd.DataFrame):
    # LLaMA-Factory / HF Trainer 常见步数字段
    candidates = ["current_steps", "global_step", "step", "steps"]
    return find_first_existing_column(df, candidates)


def extract_metric_series(df: pd.DataFrame, metric_candidates):
    """
    从混合日志中抽取某个 metric（例如 train loss / eval loss）的 step-value 序列。
    自动寻找 step 列和 metric 列。
    """
    metric_col = find_first_existing_column(df, metric_candidates)
    step_col = find_step_column(df)

    if metric_col is None:
        return pd.DataFrame(columns=["step", "value"])
    if step_col is None:
        raise ValueError("日志中未找到步数字段（current_steps/global_step/step/steps）")

    sub = df[[step_col, metric_col]].copy()
    sub.columns = ["step", "value"]

    sub["step"] = pd.to_numeric(sub["step"], errors="coerce")
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.dropna(subset=["step", "value"]).sort_values("step")

    # 如果同一步出现多次记录，保留最后一次
    sub = sub.groupby("step", as_index=False).last()
    return sub


def downsample_uniform(df: pd.DataFrame, max_points: int = 280) -> pd.DataFrame:
    """
    对原始 noisy 曲线做均匀抽样，只用于“淡色背景原始轨迹”的可视化。
    主曲线仍使用全量数据的平滑结果，不丢信息。
    """
    n = len(df)
    if n <= max_points:
        return df.copy()

    idx = np.linspace(0, n - 1, max_points, dtype=int)
    idx = np.unique(idx)
    return df.iloc[idx].copy()


def ema_smooth(y, span: int):
    y = pd.Series(y, dtype=float)
    return y.ewm(span=span, adjust=False).mean().to_numpy()


def auto_ylim(arrays, lower_p=1, upper_p=99, margin_ratio=0.10):
    """
    基于分位数自动设置 y 轴范围：
    - 避免极端离群点把整体差异压扁
    - 让三条曲线之间的相对距离更清晰
    """
    valid = [np.asarray(a, dtype=float) for a in arrays if len(a) > 0]
    if not valid:
        return None

    all_vals = np.concatenate(valid)
    lo = np.nanpercentile(all_vals, lower_p)
    hi = np.nanpercentile(all_vals, upper_p)

    if not np.isfinite(lo) or not np.isfinite(hi):
        return None

    if hi <= lo:
        delta = max(abs(lo) * 0.05, 0.05)
        return lo - delta, hi + delta

    margin = (hi - lo) * margin_ratio
    return lo - margin, hi + margin


def summarize_stability(train_df: pd.DataFrame, smooth_y: np.ndarray, tail_portion: float = 0.35):
    """
    计算一个简洁的“稳定性”摘要，方便你在终端里快速查看：
    1) 全局残差标准差：原始曲线相对平滑曲线的波动幅度
    2) 尾段残差标准差：后期优化是否更稳定
    3) 平均相邻变化量：越小通常越平滑
    """
    raw_y = train_df["value"].to_numpy()
    resid = raw_y - smooth_y

    tail_start = int(len(raw_y) * (1 - tail_portion))
    tail_resid = resid[tail_start:] if len(resid) > tail_start else resid
    tail_smooth = smooth_y[tail_start:] if len(smooth_y) > tail_start else smooth_y

    return {
        "final_smoothed_loss": float(smooth_y[-1]),
        "global_residual_std": float(np.std(resid)),
        "tail_residual_std": float(np.std(tail_resid)),
        "tail_adjacent_change_mean": float(np.mean(np.abs(np.diff(tail_smooth)))) if len(tail_smooth) > 1 else np.nan,
    }


# =========================
# 3. 读取三组日志并提取 loss
# =========================
all_results = []

for cfg in MODEL_CONFIGS:
    path = cfg["path"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在: {path}")

    df = load_jsonl(path)
    train_df = extract_metric_series(df, TRAIN_KEYS)
    val_df = extract_metric_series(df, VAL_KEYS)

    if train_df.empty:
        raise ValueError(
            f"{path} 中没有找到训练 loss 字段。请检查 TRAIN_KEYS={TRAIN_KEYS} "
            f"是否与你日志里的字段名一致。当前列名为：{list(df.columns)}"
        )

    span = max(9, int(len(train_df) * EMA_SPAN_RATIO))
    smooth_y = ema_smooth(train_df["value"].to_numpy(), span=span)
    raw_ds = downsample_uniform(train_df, max_points=MAX_RAW_POINTS)
    stats = summarize_stability(train_df, smooth_y, tail_portion=TAIL_PORTION)

    all_results.append(
        {
            "label": cfg["label"],
            "path": path,
            "train_df": train_df,
            "train_raw_ds": raw_ds,
            "train_smooth_y": smooth_y,
            "val_df": val_df,
            "ema_span": span,
            "stats": stats,
        }
    )


# =========================
# 4. 打印稳定性摘要
# =========================
print("\n================ 训练稳定性摘要 ================")
for r in all_results:
    s = r["stats"]
    print(
        f"{r['label']:<18} | "
        f"EMA span={r['ema_span']:<3d} | "
        f"final={s['final_smoothed_loss']:.6f} | "
        f"global_std={s['global_residual_std']:.6f} | "
        f"tail_std={s['tail_residual_std']:.6f} | "
        f"tail_adj_change={s['tail_adjacent_change_mean']:.6f}"
    )
print("说明：tail_std 和 tail_adj_change 越小，通常表示后期优化越平滑、震荡越弱。")
print("==============================================\n")


# =========================
# 5. 绘制训练 loss：全局 + 尾段放大
# =========================
fig, axes = plt.subplots(
    1, 2, figsize=(14, 5), constrained_layout=True, gridspec_kw={"width_ratios": [2.3, 1.2]}
)

ax_main, ax_tail = axes

# 默认颜色循环
default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

main_smooth_arrays = []
tail_smooth_arrays = []

for idx, r in enumerate(all_results):
    color = default_colors[idx % len(default_colors)]

    train_df = r["train_df"]
    raw_ds = r["train_raw_ds"]
    smooth_y = r["train_smooth_y"]

    # 淡色原始轨迹（已下采样），用于展示噪声和波动
    ax_main.plot(
        raw_ds["step"],
        raw_ds["value"],
        color=color,
        alpha=0.18,
        linewidth=0.9,
        label="_nolegend_",
    )

    # 主曲线：全量数据 EMA 平滑
    ax_main.plot(
        train_df["step"],
        smooth_y,
        color=color,
        linewidth=2.4,
        label=r["label"],
    )
    main_smooth_arrays.append(smooth_y)

    # 尾段放大：更适合观察“后期是否更稳定 / 是否震荡更小”
    tail_start = int(len(train_df) * (1 - TAIL_PORTION))
    tail_df = train_df.iloc[tail_start:]
    tail_smooth = smooth_y[tail_start:]

    ax_tail.plot(
        tail_df["step"],
        tail_smooth,
        color=color,
        linewidth=2.4,
        label=r["label"],
    )
    tail_smooth_arrays.append(tail_smooth)

# 主图样式
ax_main.set_title("Training Loss (Full)")
ax_main.set_xlabel("Training Step")
ax_main.set_ylabel("Loss")
ax_main.grid(True, linestyle="--", alpha=0.25)
ax_main.legend(frameon=False)

ylim_main = auto_ylim(main_smooth_arrays, lower_p=LOWER_PERCENTILE, upper_p=UPPER_PERCENTILE, margin_ratio=0.10)
if ylim_main is not None:
    ax_main.set_ylim(*ylim_main)

# 尾段放大图样式
ax_tail.set_title(f"Training Loss (Last {int(TAIL_PORTION * 100)}%)")
ax_tail.set_xlabel("Training Step")
ax_tail.set_ylabel("Loss")
ax_tail.grid(True, linestyle="--", alpha=0.25)

ylim_tail = auto_ylim(tail_smooth_arrays, lower_p=LOWER_PERCENTILE, upper_p=UPPER_PERCENTILE, margin_ratio=0.12)
if ylim_tail is not None:
    ax_tail.set_ylim(*ylim_tail)

# train_png = OUTPUT_DIR / "train_loss_comparison.png"
train_pdf = OUTPUT_DIR / "train_loss_comparison.pdf"
# fig.savefig(train_png, bbox_inches="tight")
fig.savefig(train_pdf, bbox_inches="tight")
plt.close(fig)

# print(f"[已保存] {train_png}")
print(f"[已保存] {train_pdf}")


# =========================
# 6. 绘制验证 loss（如果日志里有 eval_loss / val_loss）
# =========================
has_val = any(not r["val_df"].empty for r in all_results)

if has_val:
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    val_arrays = []

    for idx, r in enumerate(all_results):
        color = default_colors[idx % len(default_colors)]
        val_df = r["val_df"]

        if val_df.empty:
            print(f"[提示] {r['label']} 未找到 validation loss，已跳过该曲线。")
            continue

        # validation loss 通常本来就比较稀疏，不再下采样
        ax.plot(
            val_df["step"],
            val_df["value"],
            marker="o",
            markersize=3.8,
            linewidth=2.0,
            color=color,
            label=r["label"],
        )
        val_arrays.append(val_df["value"].to_numpy())

    ax.set_title("Validation Loss")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation Loss")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(frameon=False)

    ylim_val = auto_ylim(val_arrays, lower_p=0, upper_p=100, margin_ratio=0.08)
    if ylim_val is not None:
        ax.set_ylim(*ylim_val)

    # val_png = OUTPUT_DIR / "validation_loss_comparison.png"
    val_pdf = OUTPUT_DIR / "validation_loss_comparison.pdf"
    # fig.savefig(val_png, bbox_inches="tight")
    fig.savefig(val_pdf, bbox_inches="tight")
    plt.close(fig)

    # print(f"[已保存] {val_png}")
    print(f"[已保存] {val_pdf}")
else:
    print("[提示] 三个日志中都没有找到 validation loss 字段，因此只绘制了训练 loss。")
    print(f"       如果你确实做了验证评估，请检查字段名是否为 {VAL_KEYS} 中之一。")


# =========================
# 7. 导出一个汇总表，方便论文分析
# =========================
summary_rows = []
for r in all_results:
    row = {"model": r["label"], "ema_span": r["ema_span"]}
    row.update(r["stats"])
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_csv = OUTPUT_DIR / "loss_stability_summary.csv"
summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
print(f"[已保存] {summary_csv}")

print("\n全部完成。")