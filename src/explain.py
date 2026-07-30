"""Step 9 - explainability for a flagged transaction.

Two complementary views:

* **Local subgraph** - the 1-hop and 2-hop neighbourhood with per-neighbour risk,
  which is what an investigator actually looks at.
* **Attribution** - GNNExplainer over the trained model, reporting influential
  edges and input feature indices.

Elliptic's feature columns are anonymised. We report feature *indices* and the
paper's local/aggregated block membership, and never invent semantic names.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph

from .data_loader import ILLICIT, LICIT, UNKNOWN
from .utils import get_logger

logger = get_logger(__name__)

LABEL_NAMES = {ILLICIT: "illicit", LICIT: "licit", UNKNOWN: "unknown"}


def feature_block_name(index: int, n_local: int = 93) -> str:
    """Return the Elliptic paper's block for a feature index (no invented semantics)."""
    return "local" if index < n_local else "aggregated"


def local_subgraph(
    data: Data, node_index: int, num_hops: int = 2, max_nodes: int = 60
) -> dict[str, Any]:
    """Extract the k-hop neighbourhood around ``node_index``.

    Elliptic edges are directed, so we traverse them as undirected here: an
    investigator cares about both funding and funded transactions.
    """
    subset, edge_index, mapping, _ = k_hop_subgraph(
        node_idx=int(node_index),
        num_hops=num_hops,
        edge_index=data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes,
        flow="source_to_target",
        directed=False,
    )

    # Hop distance of each member, for display and for trimming large neighbourhoods.
    one_hop, _, _, _ = k_hop_subgraph(
        node_idx=int(node_index), num_hops=1, edge_index=data.edge_index,
        relabel_nodes=False, num_nodes=data.num_nodes, directed=False,
    )
    one_hop_set = set(one_hop.tolist())

    subset_list = subset.tolist()
    hop_of = {
        n: (0 if n == int(node_index) else (1 if n in one_hop_set else 2)) for n in subset_list
    }

    # Keep the graph readable: centre + all 1-hop, then nearest 2-hop members.
    if len(subset_list) > max_nodes:
        ordered = sorted(subset_list, key=lambda n: (hop_of[n], n))
        keep = set(ordered[:max_nodes])
        keep.add(int(node_index))
        keep_local = torch.tensor(
            [i for i, n in enumerate(subset_list) if n in keep], dtype=torch.long
        )
        mask = torch.isin(edge_index[0], keep_local) & torch.isin(edge_index[1], keep_local)
        edge_index = edge_index[:, mask]
        remap = {int(old): i for i, old in enumerate(keep_local.tolist())}
        edge_index = torch.tensor(
            [[remap[int(s)] for s in edge_index[0].tolist()],
             [remap[int(d)] for d in edge_index[1].tolist()]], dtype=torch.long
        ) if edge_index.numel() else torch.zeros((2, 0), dtype=torch.long)
        subset_list = [subset_list[i] for i in keep_local.tolist()]
        mapping = torch.tensor([subset_list.index(int(node_index))], dtype=torch.long)
        truncated = True
    else:
        truncated = False

    return {
        "center_node": int(node_index),
        "center_local_index": int(mapping[0]),
        "node_indices": subset_list,
        "hops": [hop_of[n] for n in subset_list],
        "edge_index_local": edge_index.tolist(),
        "truncated": truncated,
        "num_hops": num_hops,
    }


def describe_subgraph(
    data: Data, subgraph: dict[str, Any], probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Attach ids, labels and risk scores to a subgraph, and summarise neighbours."""
    indices = subgraph["node_indices"]
    tx_ids = data.tx_id.numpy()
    labels = data.y.numpy()
    time_steps = data.time_step.numpy()

    nodes = []
    for local_i, node in enumerate(indices):
        risk = float(probs[node])
        nodes.append({
            "node_id": int(node),
            "tx_id": int(tx_ids[node]),
            "local_index": local_i,
            "hop": subgraph["hops"][local_i],
            "time_step": int(time_steps[node]),
            "risk": risk,
            "predicted_class": "illicit" if risk >= threshold else "licit",
            "true_label": LABEL_NAMES[int(labels[node])],
            "is_center": node == subgraph["center_node"],
        })

    one_hop = [n for n in nodes if n["hop"] == 1]
    high_risk_1h = [n for n in one_hop if n["risk"] >= threshold]
    two_hop = [n for n in nodes if n["hop"] == 2]
    high_risk_2h = [n for n in two_hop if n["risk"] >= threshold]

    return {
        "nodes": nodes,
        "edges": [
            {"source": int(s), "target": int(t)}
            for s, t in zip(*subgraph["edge_index_local"])
        ] if subgraph["edge_index_local"] else [],
        "statistics": {
            "n_nodes": len(nodes),
            "n_edges": len(subgraph["edge_index_local"][0]) if subgraph["edge_index_local"] else 0,
            "n_one_hop": len(one_hop),
            "n_one_hop_high_risk": len(high_risk_1h),
            "n_two_hop": len(two_hop),
            "n_two_hop_high_risk": len(high_risk_2h),
            "mean_one_hop_risk": float(np.mean([n["risk"] for n in one_hop])) if one_hop else None,
            "mean_neighbourhood_risk": float(
                np.mean([n["risk"] for n in nodes if not n["is_center"]])
            ) if len(nodes) > 1 else None,
            "n_known_illicit_neighbours": sum(
                1 for n in nodes if not n["is_center"] and n["true_label"] == "illicit"
            ),
            "truncated": subgraph["truncated"],
        },
    }


def gnn_explain(
    model: nn.Module,
    x: Tensor,
    edge_index: Tensor,
    node_index: int,
    epochs: int = 200,
    top_k_features: int = 10,
) -> dict[str, Any]:
    """Run GNNExplainer for one node and return edge/feature attributions."""
    from torch_geometric.explain import Explainer, GNNExplainer

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )
    explanation = explainer(x, edge_index, index=int(node_index))

    node_mask = explanation.get("node_mask")
    feature_scores = (
        node_mask.abs().sum(dim=0).detach().cpu().numpy() if node_mask is not None else None
    )
    edge_mask = explanation.get("edge_mask")

    result: dict[str, Any] = {"method": "GNNExplainer", "epochs": epochs}

    if feature_scores is not None:
        order = np.argsort(feature_scores)[::-1][:top_k_features]
        total = float(feature_scores.sum()) or 1.0
        result["top_features"] = [
            {
                "feature_index": int(i),
                "block": feature_block_name(int(i)),
                "importance": float(feature_scores[i]),
                "relative_importance": float(feature_scores[i] / total),
            }
            for i in order
        ]

    if edge_mask is not None:
        scores = edge_mask.detach().cpu().numpy()
        order = np.argsort(scores)[::-1][:10]
        result["top_edges"] = [
            {
                "source": int(edge_index[0, i]),
                "target": int(edge_index[1, i]),
                "importance": float(scores[i]),
            }
            for i in order if scores[i] > 0
        ]
    return result


def human_summary(
    tx_id: int,
    risk: float,
    threshold: float,
    stats: dict[str, Any],
    attribution: dict[str, Any] | None = None,
) -> str:
    """Deterministic, non-speculative narrative for an investigator.

    Describes only what was measured. No causal claims, no invented feature names.
    """
    verdict = "HIGH RISK" if risk >= threshold else "LOW RISK"
    lines = [
        f"Transaction {tx_id} has an estimated illicit probability of {risk:.2f} "
        f"({verdict} at the frozen threshold of {threshold:.2f}).",
        "",
        "Local network context:",
    ]

    n1, n1_high = stats["n_one_hop"], stats["n_one_hop_high_risk"]
    if n1:
        lines.append(
            f"- {n1_high} of {n1} directly connected transactions are also scored above threshold."
        )
        if stats["mean_one_hop_risk"] is not None:
            lines.append(f"- Mean risk across direct neighbours: {stats['mean_one_hop_risk']:.2f}.")
    else:
        lines.append("- This transaction has no recorded neighbours in the dataset (isolated node).")

    if stats["n_two_hop"]:
        lines.append(
            f"- The 2-hop neighbourhood contains {stats['n_two_hop']} further transactions, "
            f"{stats['n_two_hop_high_risk']} of them above threshold."
        )
    if stats["n_known_illicit_neighbours"]:
        lines.append(
            f"- {stats['n_known_illicit_neighbours']} neighbour(s) carry a ground-truth "
            f"illicit label in the dataset."
        )

    if attribution and attribution.get("top_features"):
        top = attribution["top_features"][:3]
        rendered = ", ".join(f"#{f['feature_index']} ({f['block']})" for f in top)
        lines += [
            "",
            "Model attribution:",
            f"- Strongest contributing feature indices: {rendered}.",
            "- Elliptic feature columns are anonymised, so these are reported as indices and "
            "block membership only.",
        ]

    if stats.get("truncated"):
        lines += ["", "Note: the neighbourhood was truncated for display."]

    return "\n".join(lines)
