"""Neighbourhood rendering for the investigator demo.

Only the local 2-hop subgraph is ever drawn - never the full 203K-node graph.
Risk is encoded by a single-hue ramp plus an explicit legend; ground truth is
encoded by marker shape so it never rests on colour alone.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_MUTED = "#898781"
EDGE_COLOR = "#d5d4cd"

# Risk bands: a single blue->red progression with named, labelled categories.
RISK_BANDS = [
    (0.00, "Very low", "#cde2fb"),
    (0.25, "Low", "#86b6ef"),
    (0.50, "Elevated", "#eda100"),
    (0.75, "High", "#ec835a"),
    (0.90, "Very high", "#d03b3b"),
]

TRUTH_MARKERS = {"illicit": "s", "licit": "o", "unknown": "^"}


def risk_color(risk: float) -> str:
    color = RISK_BANDS[0][2]
    for lower, _, hexcode in RISK_BANDS:
        if risk >= lower:
            color = hexcode
    return color


def risk_band(risk: float) -> str:
    label = RISK_BANDS[0][1]
    for lower, name, _ in RISK_BANDS:
        if risk >= lower:
            label = name
    return label


def render_subgraph(payload: dict[str, Any], threshold: float, figsize=(9, 7)):
    """Draw a subgraph payload from the API into a matplotlib figure."""
    nodes = payload["nodes"]
    edges = payload["edges"]

    graph = nx.Graph()
    for node in nodes:
        graph.add_node(node["node_id"])
    for edge in edges:
        if graph.has_node(edge["source"]) and graph.has_node(edge["target"]):
            graph.add_edge(edge["source"], edge["target"])

    center = next((n for n in nodes if n["is_center"]), nodes[0])
    by_id = {n["node_id"]: n for n in nodes}

    # Deterministic layout: centre pinned, neighbours arranged by hop.
    if graph.number_of_nodes() > 1:
        pos = nx.spring_layout(
            graph, seed=7, k=1.6 / np.sqrt(graph.number_of_nodes()),
            iterations=120, pos={center["node_id"]: (0.0, 0.0)},
        )
    else:
        pos = {center["node_id"]: (0.0, 0.0)}

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    if graph.number_of_edges():
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color=EDGE_COLOR, width=1.2, alpha=0.9)

    for truth, marker in TRUTH_MARKERS.items():
        group = [n for n in nodes if n["ground_truth"] == truth]
        if not group:
            continue
        nx.draw_networkx_nodes(
            graph, pos, ax=ax,
            nodelist=[n["node_id"] for n in group],
            node_color=[risk_color(n["illicit_probability"]) for n in group],
            node_shape=marker,
            node_size=[820 if n["is_center"] else (300 if n["hop"] == 1 else 170) for n in group],
            edgecolors=[INK_PRIMARY if n["is_center"] else "#ffffff" for n in group],
            linewidths=[2.4 if n["is_center"] else 1.2 for n in group],
        )

    # Label the riskiest neighbours only - never every node.
    notable = sorted(
        (n for n in nodes if not n["is_center"]),
        key=lambda n: -n["illicit_probability"],
    )[:5]
    nx.draw_networkx_labels(
        graph, pos,
        labels={n["node_id"]: f"{n['illicit_probability']:.2f}" for n in notable},
        ax=ax, font_size=8, font_color=INK_PRIMARY,
    )

    # The centre carries its id and score below the marker, so neither collides
    # with the marker itself nor with the other label.
    cx, cy = pos[center["node_id"]]
    ax.annotate(
        f"{center['tx_id']}\nrisk {center['illicit_probability']:.2f}",
        xy=(cx, cy), xytext=(0, -30), textcoords="offset points",
        ha="center", va="top", fontsize=9, weight="600", color=INK_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE,
                  edgecolor=INK_MUTED, linewidth=0.8, alpha=0.95),
    )

    risk_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=hexcode, markeredgecolor="#ffffff",
               label=f"{name} (>= {lower:.2f})")
        for lower, name, hexcode in RISK_BANDS
    ]
    truth_handles = [
        Line2D([], [], marker=marker, linestyle="none", markersize=9,
               markerfacecolor="#ffffff", markeredgecolor=INK_MUTED, label=f"Truth: {truth}")
        for truth, marker in TRUTH_MARKERS.items()
    ]
    legend = ax.legend(
        handles=risk_handles + truth_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
        frameon=False, fontsize=8, labelcolor=INK_PRIMARY, title="Legend",
    )
    legend.get_title().set_color(INK_PRIMARY)

    stats = payload["statistics"]
    subtitle = (
        f"{stats['n_nodes']} transactions shown | "
        f"{stats['n_one_hop_high_risk']}/{stats['n_one_hop']} direct neighbours above "
        f"threshold {threshold:.2f}"
    )
    if payload.get("truncated"):
        subtitle += " | neighbourhood truncated for display"

    ax.set_title(
        f"Transaction {center['tx_id']} - {payload['num_hops']}-hop neighbourhood\n{subtitle}",
        color=INK_PRIMARY, fontsize=11, weight="600",
    )
    ax.axis("off")
    fig.tight_layout()
    return fig
