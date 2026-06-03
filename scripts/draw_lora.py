import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

def make_acl_style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",   # 通用且稳定，避免字体缺失
        "axes.linewidth": 0.8,
    })

def draw_block(ax, x, y, w, h, facecolor, edgecolor, text,
               text_color="black", lw=1.0, linestyle="-", rounding=0.02,
               fontsize=10, weight="normal", alpha=1.0, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={rounding}",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fontsize, color=text_color,
        fontweight=weight, zorder=zorder + 1
    )
    return box

def draw_arrow(ax, x1, y1, x2, y2, color="#4D4D4D", lw=1.2, style="-|>", mutation=12, zorder=3):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=mutation,
        linewidth=lw,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arrow)

def build_comparison_figure(save_path_pdf="fullft_vs_lora_acl_style.pdf",
                            save_path_png="fullft_vs_lora_acl_style.png"):
    make_acl_style()

    # ----- Colors: restrained, publication-friendly -----
    COLORS = {
        "bg": "#FFFFFF",
        "text": "#222222",
        "muted": "#6B7280",
        "edge": "#4B5563",
        "frozen_fill": "#ECEFF3",
        "frozen_edge": "#AEB7C2",
        "trainable_full": "#4C78A8",   # muted blue
        "trainable_full_edge": "#355C85",
        "lora_fill": "#F2B880",        # soft orange
        "lora_edge": "#C98742",
        "accent": "#2F3E46",
        "light_line": "#CBD5E1",
        "note_fill": "#F8FAFC",
    }

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ----- Title -----
    ax.text(
        0.5, 0.95,
        "Full Fine-tuning vs LoRA Fine-tuning",
        ha="center", va="center",
        fontsize=15, fontweight="bold", color=COLORS["text"]
    )
    ax.text(
        0.5, 0.91,
        "Parameter update scope and trainable components",
        ha="center", va="center",
        fontsize=10.5, color=COLORS["muted"]
    )

    # ----- Layout -----
    panel_w = 0.40
    panel_h = 0.68
    left_x = 0.07
    right_x = 0.53
    panel_y = 0.16

    # Panel backgrounds
    draw_block(ax, left_x, panel_y, panel_w, panel_h,
               facecolor="#FCFCFD", edgecolor="#D6DCE5",
               text="", lw=1.0, rounding=0.025, zorder=0)
    draw_block(ax, right_x, panel_y, panel_w, panel_h,
               facecolor="#FCFCFD", edgecolor="#D6DCE5",
               text="", lw=1.0, rounding=0.025, zorder=0)

    # Titles
    ax.text(left_x + panel_w/2, panel_y + panel_h - 0.05,
            "Full Fine-tuning", ha="center", va="center",
            fontsize=13, fontweight="bold", color=COLORS["accent"])
    ax.text(right_x + panel_w/2, panel_y + panel_h - 0.05,
            "LoRA Fine-tuning", ha="center", va="center",
            fontsize=13, fontweight="bold", color=COLORS["accent"])

    # Shared geometry
    inner_margin_x = 0.06
    inner_margin_top = 0.13
    model_w = 0.16
    block_h = 0.075
    gap = 0.028
    n_layers = 5

    # -------- Left panel: Full FT --------
    lx = left_x + inner_margin_x
    model_x = lx + 0.09
    top_y = panel_y + panel_h - inner_margin_top

    # Input
    draw_block(ax, model_x, top_y - n_layers*(block_h+gap) - 0.08, model_w, 0.06,
               facecolor=COLORS["note_fill"], edgecolor=COLORS["edge"],
               text="Input", fontsize=10, lw=0.9)

    # Layers
    layer_centers_left = []
    for i in range(n_layers):
        y = top_y - i*(block_h + gap) - block_h
        layer_name = f"Transformer Layer {n_layers - i}"
        draw_block(ax, model_x, y, model_w, block_h,
                   facecolor=COLORS["trainable_full"],
                   edgecolor=COLORS["trainable_full_edge"],
                   text=layer_name,
                   text_color="white", fontsize=9.5, lw=1.0)
        layer_centers_left.append((model_x + model_w/2, y + block_h/2))

    # Output
    draw_block(ax, model_x, top_y + 0.01, model_w, 0.06,
               facecolor=COLORS["note_fill"], edgecolor=COLORS["edge"],
               text="Output", fontsize=10, lw=0.9)

    # Vertical arrows
    draw_arrow(ax, model_x + model_w/2, top_y + 0.01, model_x + model_w/2, top_y - 0.005)
    for i in range(n_layers - 1):
        y1 = top_y - i*(block_h + gap) - block_h
        y2 = top_y - (i+1)*(block_h + gap)
        draw_arrow(ax, model_x + model_w/2, y1, model_x + model_w/2, y2)
    draw_arrow(ax, model_x + model_w/2,
               top_y - (n_layers-1)*(block_h+gap) - block_h,
               model_x + model_w/2,
               top_y - n_layers*(block_h+gap) - 0.02)

    # Side annotation
    draw_block(ax, lx + 0.29, panel_y + 0.28, 0.09, 0.16,
               facecolor="#E9F1FB", edgecolor="#B9D0EA",
               text="All model\nweights\nupdated",
               fontsize=10, lw=0.9, rounding=0.02)
    for (_, cy) in layer_centers_left:
        draw_arrow(ax, lx + 0.29, panel_y + 0.36, model_x + model_w + 0.005, cy,
                   color=COLORS["trainable_full_edge"], lw=0.9, mutation=10)

    ax.text(left_x + panel_w/2, panel_y + 0.06,
            "Large memory footprint • Many trainable parameters",
            ha="center", va="center", fontsize=9.5, color=COLORS["muted"])

    # -------- Right panel: LoRA --------
    rx = right_x + inner_margin_x
    model_x2 = rx + 0.09
    top_y2 = panel_y + panel_h - inner_margin_top

    draw_block(ax, model_x2, top_y2 - n_layers*(block_h+gap) - 0.08, model_w, 0.06,
               facecolor=COLORS["note_fill"], edgecolor=COLORS["edge"],
               text="Input", fontsize=10, lw=0.9)

    layer_centers_right = []
    lora_centers = []

    for i in range(n_layers):
        y = top_y2 - i*(block_h + gap) - block_h
        layer_name = f"Transformer Layer {n_layers - i}"

        # Frozen backbone layer
        draw_block(ax, model_x2, y, model_w, block_h,
                   facecolor=COLORS["frozen_fill"],
                   edgecolor=COLORS["frozen_edge"],
                   text=layer_name,
                   text_color=COLORS["text"], fontsize=9.5, lw=1.0)

        # LoRA adapter on the side
        adapter_w = 0.09
        adapter_h = block_h * 0.62
        adapter_x = model_x2 + model_w + 0.035
        adapter_y = y + (block_h - adapter_h) / 2
        draw_block(ax, adapter_x, adapter_y, adapter_w, adapter_h,
                   facecolor=COLORS["lora_fill"],
                   edgecolor=COLORS["lora_edge"],
                   text="LoRA\n(A,B)",
                   text_color=COLORS["text"], fontsize=8.5, lw=1.0)

        # Arrow from adapter to layer
        draw_arrow(ax, adapter_x, adapter_y + adapter_h/2,
                   model_x2 + model_w + 0.004, y + block_h/2,
                   color=COLORS["lora_edge"], lw=1.0, mutation=11)

        layer_centers_right.append((model_x2 + model_w/2, y + block_h/2))
        lora_centers.append((adapter_x + adapter_w/2, adapter_y + adapter_h/2))

    draw_block(ax, model_x2, top_y2 + 0.01, model_w, 0.06,
               facecolor=COLORS["note_fill"], edgecolor=COLORS["edge"],
               text="Output", fontsize=10, lw=0.9)

    # Vertical arrows through backbone
    draw_arrow(ax, model_x2 + model_w/2, top_y2 + 0.01, model_x2 + model_w/2, top_y2 - 0.005)
    for i in range(n_layers - 1):
        y1 = top_y2 - i*(block_h + gap) - block_h
        y2 = top_y2 - (i+1)*(block_h + gap)
        draw_arrow(ax, model_x2 + model_w/2, y1, model_x2 + model_w/2, y2)
    draw_arrow(ax, model_x2 + model_w/2,
               top_y2 - (n_layers-1)*(block_h+gap) - block_h,
               model_x2 + model_w/2,
               top_y2 - n_layers*(block_h+gap) - 0.02)

    # Frozen annotation
    draw_block(ax, rx + 0.29, panel_y + 0.27, 0.09, 0.18,
               facecolor="#F8FAFC", edgecolor="#D1D9E6",
               text="Backbone\nfrozen\nOnly adapters\nupdated",
               fontsize=9.5, lw=0.9, rounding=0.02)
    for (_, cy) in lora_centers:
        draw_arrow(ax, rx + 0.29, panel_y + 0.35, model_x2 + model_w + 0.13, cy,
                   color=COLORS["lora_edge"], lw=0.9, mutation=10)

    ax.text(right_x + panel_w/2, panel_y + 0.06,
            "Lower memory cost • Few trainable parameters",
            ha="center", va="center", fontsize=9.5, color=COLORS["muted"])

    # -------- Legend --------
    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor=COLORS["trainable_full"], edgecolor=COLORS["trainable_full_edge"]),
        Rectangle((0, 0), 1, 1, facecolor=COLORS["frozen_fill"], edgecolor=COLORS["frozen_edge"]),
        Rectangle((0, 0), 1, 1, facecolor=COLORS["lora_fill"], edgecolor=COLORS["lora_edge"]),
        Line2D([0], [0], color=COLORS["edge"], lw=1.2),
    ]
    legend_labels = [
        "Trainable backbone weights",
        "Frozen backbone weights",
        "LoRA adapter parameters",
        "Forward / update path",
    ]
    ax.legend(
        legend_handles, legend_labels,
        loc="lower center", bbox_to_anchor=(0.5, -0.03),
        ncol=4, frameon=False, handlelength=1.8, columnspacing=1.6
    )

    plt.tight_layout()

    # 推荐论文里优先用 PDF；PNG 便于预览
    plt.savefig(save_path_pdf, bbox_inches="tight", pad_inches=0.08)
    # plt.savefig(save_path_png, bbox_inches="tight", pad_inches=0.08)
    plt.show()


if __name__ == "__main__":
    build_comparison_figure()