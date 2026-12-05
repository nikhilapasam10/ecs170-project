
"""
Creates a visualization of the Stage 5 two-layer GCN.
python3 -m script.stage_5_script.plot_architecture
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUTPUT_DIR = os.path.join(ROOT_DIR, "result", "stage_5_result")

def draw_node(ax, position, dimensions, label, fill):
    """Add a labeled rectangle representing a network operation."""
    x_pos, y_pos = position
    width, height = dimensions
    shape = FancyBboxPatch(
        (x_pos, y_pos),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fill,
        edgecolor="#333333",
        linewidth=1.5,
    )
    ax.add_patch(shape)
    ax.text(
        x_pos + width / 2,
        y_pos + height / 2,
        label,
        ha="center",
        va="center",
        fontsize=9.5,
        wrap=True,
    )

def connect_nodes(ax, start, end):
    """Draw a directional connection between adjacent network layers."""
    connection = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.4,
        color="#333333",
    )
    ax.add_patch(connection)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set(xlim=(0, 13), ylim=(0, 3.6))
    ax.axis("off")
    box_width = 1.7
    box_height = 1.0
    box_y = 1.3
    horizontal_spacing = 0.45
    starting_x = 0.2
    layers = [
        {"label": "Input\nX (N x F)\nA_hat (N x N)", "color": "#dbeafe"},
        {"label": "GraphConv 1\nA_hat X W1\nF -> 16", "color": "#bfdbfe"},
        {"label": "ReLU", "color": "#fde68a"},
        {"label": "Dropout\np = 0.5", "color": "#fde68a"},
        {"label": "GraphConv 2\nA_hat H W2\n16 -> C", "color": "#bfdbfe"},
        {"label": "LogSoftmax\n(C classes)", "color": "#bbf7d0"},
        {"label": "Node\nPredictions", "color": "#dbeafe"},
    ]
    positions = []
    current_x = starting_x
    for layer in layers:
        draw_node(
            ax,
            (current_x, box_y),
            (box_width, box_height),
            layer["label"],
            layer["color"],
        )
        positions.append(current_x)
        current_x += box_width + horizontal_spacing
    center_y = box_y + box_height / 2
    for left_x, right_x in zip(positions[:-1], positions[1:]):
        connect_nodes(
            ax,
            (left_x + box_width, center_y),
            (right_x, center_y),
        )
    ax.text(
        6.5,
        3.2,
        "Stage 5: Two-Layer Graph Convolutional Network (GCN)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )
    explanation = (
        "N = number of nodes, F = input feature count, C = number of classes. "
        "A_hat = D^(-1/2)(A + I)D^(-1/2) represents the normalized "
        "adjacency matrix with self-loops."
    )
    ax.text(
        6.5,
        0.45,
        explanation,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#555555",
        wrap=True,
    )
    fig.tight_layout()
    image_path = os.path.join(OUTPUT_DIR, "gcn_architecture_plot.png")
    fig.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved GCN architecture diagram: {image_path}")

if __name__ == "__main__":
    main()
