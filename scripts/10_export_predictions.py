"""Step 12 - precompute the artefact the demo serves.

The application does no GNN forward pass at request time. Everything it needs -
risk scores for every node, the frozen threshold, id mappings and a compact
adjacency - is written once to ``app/artifacts/inference.npz`` plus a small JSON
manifest. Serving a request is then a dictionary lookup.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.utils import get_logger, load_json, save_json

logger = get_logger("10_export")

# The demo serves the reverse-edge GraphSAGE: the Step 7 ablation showed it is the
# strongest configuration found, so shipping the directed variant would deploy a
# model our own experiments beat.
SERVING_MODEL = "graphsage_reverse_edges"
ALL_MODELS = ("logistic_regression", "random_forest", "xgboost", "graphsage", "gat",
              "graphsage_reverse_edges", "graphsage_tuned", "gat_tuned")


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"

    serving = load_json(results_path(cfg, "metrics", "serving_model.json"))
    threshold = serving["threshold"]

    probs = {n: np.load(prob_dir / f"probs_{n}.npy").astype(np.float32) for n in ALL_MODELS}

    out_dir = Path(cfg.project_root) / "app" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    edge_index = data.edge_index.numpy().astype(np.int32)
    # Sorted CSR-style index over the undirected view, so neighbour lookup is O(deg).
    undirected = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    order = np.lexsort((undirected[1], undirected[0]))
    undirected = undirected[:, order]
    # Deduplicate.
    keys = undirected[0].astype(np.int64) * data.num_nodes + undirected[1]
    _, unique_pos = np.unique(keys, return_index=True)
    undirected = undirected[:, np.sort(unique_pos)]
    neighbour_offsets = np.searchsorted(undirected[0], np.arange(data.num_nodes + 1))

    np.savez_compressed(
        out_dir / "inference.npz",
        tx_id=data.tx_id.numpy().astype(np.int64),
        time_step=data.time_step.numpy().astype(np.int16),
        y=data.y.numpy().astype(np.int8),
        edge_index=edge_index,
        neighbour_targets=undirected[1].astype(np.int32),
        neighbour_offsets=neighbour_offsets.astype(np.int64),
        test_mask=data.test_mask.numpy(),
        val_mask=data.val_mask.numpy(),
        train_mask=data.train_mask.numpy(),
        **{f"risk_{n}": probs[n] for n in ALL_MODELS},
    )

    thresholds = load_json(results_path(cfg, "metrics", "thresholds.json"))
    val_agg = serving["validation_metrics_across_seeds"]
    test_agg = serving["test_metrics_across_seeds"]

    manifest = {
        "serving_model": SERVING_MODEL,
        "threshold": float(threshold),
        "threshold_policy": thresholds["threshold_policy"],
        "models": list(ALL_MODELS),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "split": {k: cfg.split[k] for k in ("train", "val", "test")},
        "feature_blocks": {"local": [0, 92], "aggregated": [93, 164]},
        # Shipped so the UI and API can disclose how this model actually performed
        # rather than presenting risk scores with no accuracy context.
        "measured_performance": {
            "validation_35_42": {
                "pr_auc": round(val_agg["pr_auc"]["mean"], 4),
                "f1": round(val_agg["f1"]["mean"], 4),
                "note": "selection-biased: this window chose the model and threshold",
            },
            "test_43_49": {
                "pr_auc": round(test_agg["pr_auc"]["mean"], 4),
                "f1": round(test_agg["f1"]["mean"], 4),
                "random_baseline_pr_auc": 0.0253,
                "note": (
                    "held out. The test window follows a dark-market shutdown; the "
                    "model degrades to near-random there. Scores on this period are "
                    "not reliable."
                ),
            },
        },
    }
    save_json(manifest, out_dir / "manifest.json")

    size_mb = (out_dir / "inference.npz").stat().st_size / 1024**2
    logger.info("Wrote app/artifacts/inference.npz (%.1f MB) and manifest.json", size_mb)
    logger.info("Serving model: %s | frozen threshold %.4f", SERVING_MODEL, threshold)
    logger.info("Step 12 complete - demo needs no model forward pass at request time.")


if __name__ == "__main__":
    main()
