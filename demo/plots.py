"""Matplotlib drawing helpers for the Streamlit demo."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Hand-placed 2D layouts (schematic, roughly geographic) keyed by topology name.
NODE_POSITIONS = {
    "nsfnet": {
        0: (0.4, 5.2), 1: (0.6, 2.4), 2: (2.2, 3.7), 3: (3.4, 2.5),
        4: (4.4, 0.7), 5: (4.6, 4.3), 6: (6.0, 1.7), 7: (6.3, 3.6),
        8: (7.6, 5.1), 9: (8.4, 3.6), 10: (7.8, 0.8), 11: (9.6, 4.9),
        12: (9.9, 3.3), 13: (9.5, 1.5),
    },
    "cost239": {
        0: (0.6, 4.4), 1: (1.2, 2.3), 2: (2.6, 3.4), 3: (3.0, 5.0),
        4: (2.6, 1.0), 5: (4.6, 5.8), 6: (4.6, 0.2), 7: (4.8, 4.0),
        8: (6.2, 4.8), 9: (6.0, 2.2), 10: (7.4, 0.9),
    },
}

UTIL_CMAP = plt.get_cmap("RdYlGn_r")
HIGHLIGHT = "#1f77b4"
SRC_COLOR = "#2ca02c"
DST_COLOR = "#ff7f0e"
BLOCK_COLOR = "#d62728"


def _canonical_edges(topology) -> list:
    return [(min(u, v), max(u, v)) for u, v in topology.graph.edges()]


def _draw_network(ax, topology, usage, src, dst, path, blocked, title):
    pos = NODE_POSITIONS[topology.name.lower()]
    edges = _canonical_edges(topology)
    utilization = usage.mean(axis=1)
    norm = Normalize(vmin=0.0, vmax=1.0)

    path_edges = set()
    if path is not None:
        path_edges = {(min(a, b), max(a, b)) for a, b in zip(path[:-1], path[1:])}

    # Highlight the lightpath chosen for this request underneath the links.
    for u, v in edges:
        if (u, v) in path_edges:
            ax.plot(
                [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=HIGHLIGHT, linewidth=11, alpha=0.35,
                solid_capstyle="round", zorder=1,
            )

    for eid, (u, v) in enumerate(edges):
        ax.plot(
            [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
            color=UTIL_CMAP(norm(utilization[eid])), linewidth=3.5,
            solid_capstyle="round", zorder=2,
        )

    labels = getattr(topology, "node_labels", {})
    for node, (x, y) in pos.items():
        edge_color, line_width = "#333333", 1.2
        if node == src:
            edge_color, line_width = SRC_COLOR, 3.5
        elif node == dst:
            edge_color, line_width = DST_COLOR, 3.5
        ax.scatter([x], [y], s=1000, facecolor="white", edgecolor=edge_color,
                   linewidth=line_width, zorder=3)
        ax.text(x, y, labels.get(node, str(node)), ha="center", va="center",
                fontsize=6, zorder=4)

    if blocked:
        for node in (src, dst):
            x, y = pos[node]
            ax.scatter([x], [y], s=1700, facecolor="none", edgecolor=BLOCK_COLOR,
                       linewidth=2, linestyle="--", zorder=3)

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.08)


def draw_comparison(topology, ksp_rec: dict, gnn_rec: dict, step: int):
    """Side-by-side network view of both agents after request ``step``."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for ax, rec, name in ((axes[0], ksp_rec, "KSP-FF (heuristic)"),
                          (axes[1], gnn_rec, "GNN + PPO (learned)")):
        blocked_so_far = int(round(rec["cum_blocking"][step] * (step + 1)))
        outcome = "BLOCKED" if rec["blocked"][step] else "accepted"
        title = (
            f"{name}\nrequest #{step + 1}: {outcome}   |   "
            f"blocked {blocked_so_far}/{step + 1} "
            f"({rec['cum_blocking'][step]:.1%})"
        )
        _draw_network(
            ax, topology, rec["usage"][step], rec["src"][step], rec["dst"][step],
            rec["path"][step], rec["blocked"][step], title,
        )

    sm = ScalarMappable(norm=Normalize(0, 1), cmap=UTIL_CMAP)
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal",
                        fraction=0.04, pad=0.05, aspect=40, shrink=0.55)
    cbar.set_label("Link utilization (fraction of wavelengths in use)", fontsize=9)

    legend_items = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor=SRC_COLOR, markeredgewidth=3, markersize=10,
               label="request source"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor=DST_COLOR, markeredgewidth=3, markersize=10,
               label="request destination"),
        Line2D([0], [0], color=HIGHLIGHT, linewidth=8, alpha=0.35,
               label="lightpath assigned"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor=BLOCK_COLOR, markeredgewidth=2, markersize=12,
               label="request blocked"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=4, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    return fig


def draw_wavelength_grid(topology, usage: np.ndarray, title: str):
    """Heatmap of which wavelength is in use on which link."""
    edges = _canonical_edges(topology)
    labels = getattr(topology, "node_labels", {})
    names = [f"{labels.get(u, u)}–{labels.get(v, v)}" for u, v in edges]

    fig, ax = plt.subplots(figsize=(6, 0.28 * len(edges) + 1.2))
    ax.imshow(usage, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(edges)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xticks(range(usage.shape[1]))
    ax.set_xticklabels([f"λ{i}" for i in range(usage.shape[1])], fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(np.arange(-0.5, usage.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(edges), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    return fig
