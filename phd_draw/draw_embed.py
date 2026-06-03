import random
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

num_blocks = 10
block_width = 1.0
block_height = 0.3
gap = 0.08

palette = ["#4C78A8", "#72B7B2", "#9ECAE9", "#B0B0B0", "#6B8EAA"]
edge_color = "#2F2F2F"

fig, ax = plt.subplots(figsize=(8, 1.0))
fig.patch.set_alpha(0.0)
ax.set_facecolor("none")

x = 0.0
for _ in range(num_blocks):
    rect = Rectangle(
        (x, 0),
        block_width,
        block_height,
        facecolor=random.choice(palette),
        edgecolor=edge_color,
        linewidth=1.0
    )
    ax.add_patch(rect)
    x += block_width + gap

total_width = num_blocks * block_width + (num_blocks - 1) * gap
ax.set_xlim(-0.05, total_width + 0.05)
ax.set_ylim(-0.05, block_height + 0.05)
ax.axis("off")

plt.savefig("embedding_bar_clean5.svg", format="svg", transparent=True, bbox_inches="tight", pad_inches=0.02)
plt.show()