"""Step 9 - explainability for flagged transactions.

Generates local 2-hop subgraphs, GNNExplainer attributions and deterministic
human-readable summaries for a handful of representative test transactions.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np
import torch

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.explain import describe_subgraph, gnn_explain, human_summary, local_subgraph
from src.models import build_model
from src.temporal_split import standardize_features
from src.utils import get_device, get_logger, load_json, save_json

logger = get_logger("09_explain")

MODEL_NAME = "graphsage"
N_EXAMPLES = 5


def pick_examples(data, probs: np.ndarray, threshold: float) -> dict[str, list[int]]:
    """Choose interesting, reproducible test nodes to explain."""
    test_idx = np.where(data.test_mask.numpy())[0]
    y = data.y.numpy()

    illicit = test_idx[y[test_idx] == 1]
    licit = test_idx[y[test_idx] == 0]

    # Highest-risk true illicit, highest-risk true licit (false positives), and the
    # overall top-ranked alerts regardless of label.
    top_illicit = illicit[np.argsort(probs[illicit])[::-1][:N_EXAMPLES]]
    top_false_positive = licit[np.argsort(probs[licit])[::-1][:N_EXAMPLES]]
    top_alerts = test_idx[np.argsort(probs[test_idx])[::-1][:N_EXAMPLES]]

    return {
        "highest_risk_true_illicit": [int(i) for i in top_illicit],
        "highest_risk_true_licit_false_positives": [int(i) for i in top_false_positive],
        "top_ranked_alerts": [int(i) for i in top_alerts],
    }


def main() -> None:
    cfg = load_config()
    device = get_device()
    data = load_processed(cfg)

    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
    probs = np.load(prob_dir / f"probs_{MODEL_NAME}.npy")
    thresholds = load_json(results_path(cfg, "metrics", "thresholds.json"))
    threshold = thresholds["thresholds"][MODEL_NAME]["selected_threshold"]
    logger.info("Explaining %s at frozen threshold %.4f", MODEL_NAME, threshold)

    # Rebuild the trained model for attribution.
    ckpt_path = Path(cfg.paths["results_dir"]) / "checkpoints" / f"{MODEL_NAME}_best.pt"
    checkpoint = torch.load(ckpt_path, weights_only=False)
    x = standardize_features(data).to(device)
    edge_index = data.edge_index.to(device)
    model = build_model(MODEL_NAME, in_channels=x.size(1), cfg=cfg).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    examples = pick_examples(data, probs, threshold)
    output: dict[str, list] = {}

    for category, nodes in examples.items():
        logger.info("=" * 84)
        logger.info("CATEGORY: %s", category)
        logger.info("=" * 84)
        entries = []
        for node in nodes:
            subgraph = local_subgraph(data, node, num_hops=cfg.explain["num_hops"])
            described = describe_subgraph(data, subgraph, probs, threshold)

            attribution = None
            try:
                attribution = gnn_explain(
                    model, x, edge_index, node,
                    epochs=cfg.explain["gnnexplainer_epochs"],
                    top_k_features=cfg.explain["top_k_features"],
                )
            except Exception as exc:  # attribution is best-effort, never fatal
                logger.warning("GNNExplainer failed for node %d: %s", node, exc)

            tx_id = int(data.tx_id[node])
            risk = float(probs[node])
            summary = human_summary(
                tx_id, risk, threshold, described["statistics"], attribution
            )
            logger.info("-" * 84)
            for line in summary.splitlines():
                logger.info("%s", line)

            entries.append({
                "node_index": node,
                "tx_id": tx_id,
                "risk": risk,
                "true_label": described["nodes"][subgraph["center_local_index"]]["true_label"],
                "time_step": int(data.time_step[node]),
                "subgraph": described,
                "attribution": attribution,
                "summary": summary,
            })
        output[category] = entries

    save_json(
        {
            "model": MODEL_NAME,
            "threshold": threshold,
            "num_hops": cfg.explain["num_hops"],
            "note": (
                "Elliptic feature columns are anonymised. Feature attributions are "
                "reported as column indices and local/aggregated block membership only; "
                "no semantic names are invented."
            ),
            "examples": output,
        },
        results_path(cfg, "metrics", "explanations.json"),
    )
    logger.info("Step 9 complete.")


if __name__ == "__main__":
    main()
