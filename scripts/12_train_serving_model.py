"""Step 12a - train the model the demo actually serves.

The Step 7 ablation found that adding reverse edges is the single largest
improvement in the project (GraphSAGE validation PR-AUC 0.790 -> 0.834). Serving
the weaker directed-graph model would mean shipping a configuration our own
experiments showed to be inferior.

This trains GraphSAGE on the bidirectional graph across all configured seeds,
selects on validation PR-AUC, and writes the artefacts the demo consumes. It also
records honest test-window performance so the UI can disclose it.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import evaluate_model
from src.train import add_reverse_edges, save_checkpoint, train_gnn
from src.utils import describe_device, get_device, get_logger, mean_std, save_json

logger = get_logger("12_serving_model")

MODEL = "graphsage"
VARIANT = "reverse_edges"


def main() -> None:
    cfg = load_config()
    device = get_device()
    data = load_processed(cfg)

    logger.info("Training serving model on %s", describe_device(device))
    logger.info("Configuration: %s + %s (selected by the Step 7 ablation)", MODEL, VARIANT)

    edge_index = add_reverse_edges(data.edge_index)
    logger.info("Edges: %d directed -> %d bidirectional",
                data.edge_index.size(1), edge_index.size(1))

    seeds = list(cfg.seeds)
    records, best = [], {"val": -np.inf, "probs": None, "seed": None, "result": None}

    for i, seed in enumerate(seeds):
        result = train_gnn(
            data, cfg, MODEL, seed=seed, device=device,
            edge_index=edge_index, verbose=(i == 0),
        )
        record = evaluate_model(
            data, result.node_probabilities, cfg, f"{MODEL}_{VARIANT}",
            extra={"training": result.summary()},
        )
        records.append(record)
        if result.best_val_score > best["val"]:
            best = {"val": result.best_val_score, "probs": result.node_probabilities,
                    "seed": seed, "result": result}

    metrics = ("precision", "recall", "f1", "pr_auc", "roc_auc", "brier")
    aggregate = {m: mean_std([r["test"][m] for r in records]) for m in metrics}
    val_aggregate = {m: mean_std([r["validation"][m] for r in records]) for m in metrics}

    chosen = next(r for r in records if r["training"]["seed"] == best["seed"])

    logger.info("=" * 78)
    logger.info("SERVING MODEL: %s + %s | best seed %s", MODEL, VARIANT, best["seed"])
    logger.info("=" * 78)
    logger.info("Validation (35-42) PR-AUC : %.4f +/- %.4f",
                val_aggregate["pr_auc"]["mean"], val_aggregate["pr_auc"]["std"])
    logger.info("Validation (35-42) F1     : %.4f +/- %.4f",
                val_aggregate["f1"]["mean"], val_aggregate["f1"]["std"])
    logger.info("Test (43-49) PR-AUC       : %.4f +/- %.4f",
                aggregate["pr_auc"]["mean"], aggregate["pr_auc"]["std"])
    logger.info("Test (43-49) F1           : %.4f +/- %.4f",
                aggregate["f1"]["mean"], aggregate["f1"]["std"])
    logger.info("Selected threshold        : %.4f", chosen["threshold"])

    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
    prob_dir.mkdir(parents=True, exist_ok=True)
    np.save(prob_dir / f"probs_{MODEL}_{VARIANT}.npy", best["probs"])
    save_checkpoint(best["result"], cfg, tag=f"{MODEL}_{VARIANT}_serving")

    save_json(
        {
            "model": MODEL,
            "variant": VARIANT,
            "rationale": (
                "Reverse edges were the strongest configuration found in the Step 7 "
                "ablation (validation PR-AUC 0.790 -> 0.834). Serving the directed-graph "
                "model would ship a configuration our own experiments showed to be worse."
            ),
            "seeds": seeds,
            "best_seed": best["seed"],
            "best_validation_pr_auc": best["val"],
            "threshold": chosen["threshold"],
            "validation_metrics_across_seeds": val_aggregate,
            "test_metrics_across_seeds": aggregate,
            "best_seed_record": chosen,
        },
        results_path(cfg, "metrics", "serving_model.json"),
    )
    logger.info("Step 12a complete.")


if __name__ == "__main__":
    main()
