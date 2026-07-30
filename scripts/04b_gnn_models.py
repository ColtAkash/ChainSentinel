"""Step 4b - GraphSAGE and GAT across multiple random seeds.

Each seed is trained independently and selected on validation PR-AUC. The seed
with the best validation score supplies the canonical probabilities used by the
Step 5 comparison; mean +/- std across all seeds is reported for stability.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import evaluate_model
from src.train import save_checkpoint, train_gnn
from src.utils import describe_device, get_device, get_logger, mean_std, save_json

logger = get_logger("04b_gnn")

MODELS = ("graphsage", "gat")
SUMMARY_METRICS = ("precision", "recall", "f1", "pr_auc", "roc_auc", "brier")


def main() -> None:
    cfg = load_config()
    device = get_device()
    logger.info("Training on %s", describe_device(device))

    data = load_processed(cfg)
    if not hasattr(data, "train_mask"):
        raise RuntimeError("Masks missing - run scripts/03_temporal_split.py first.")

    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
    prob_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(cfg.seeds)

    for model_name in MODELS:
        logger.info("=" * 72)
        logger.info("MODEL: %s | seeds: %s", model_name.upper(), seeds)
        logger.info("=" * 72)

        per_seed_records, histories = [], {}
        best = {"val": -np.inf, "probs": None, "seed": None, "result": None}

        for i, seed in enumerate(seeds):
            result = train_gnn(
                data, cfg, model_name, seed=seed, device=device, verbose=(i == 0)
            )
            record = evaluate_model(
                data, result.node_probabilities, cfg, model_name,
                extra={"training": result.summary()},
            )
            per_seed_records.append(record)
            histories[seed] = result.history
            save_json(record, results_path(cfg, "metrics", f"{model_name}_seed_{seed}.json"))

            if result.best_val_score > best["val"]:
                best = {
                    "val": result.best_val_score,
                    "probs": result.node_probabilities,
                    "seed": seed,
                    "result": result,
                }

        # Aggregate test metrics across seeds.
        aggregate = {
            metric: mean_std([r["test"][metric] for r in per_seed_records])
            for metric in SUMMARY_METRICS
        }
        for k in cfg.eval["k_values"]:
            aggregate[f"precision_at_{k}"] = mean_std(
                [r["test"]["precision_at_k"][str(k)] for r in per_seed_records]
            )
            aggregate[f"recall_at_{k}"] = mean_std(
                [r["test"]["recall_at_k"][str(k)] for r in per_seed_records]
            )

        summary = {
            "model": model_name,
            "seeds": seeds,
            "selection": {
                "metric": "validation_pr_auc",
                "best_seed": best["seed"],
                "best_validation_pr_auc": best["val"],
            },
            "test_metrics_across_seeds": aggregate,
            "per_seed": [
                {
                    "seed": r["training"]["seed"],
                    "best_epoch": r["training"]["best_epoch"],
                    "best_val_pr_auc": r["training"]["best_val_pr_auc"],
                    "threshold": r["threshold"],
                    **{m: r["test"][m] for m in SUMMARY_METRICS},
                }
                for r in per_seed_records
            ],
            "training_histories": {str(s): h for s, h in histories.items()},
            "best_seed_record": next(
                r for r in per_seed_records if r["training"]["seed"] == best["seed"]
            ),
        }
        save_json(summary, results_path(cfg, "metrics", f"{model_name}_summary.json"))
        np.save(prob_dir / f"probs_{model_name}.npy", best["probs"])
        save_checkpoint(best["result"], cfg, tag=f"{model_name}_best")

        logger.info("-" * 72)
        for metric in ("f1", "pr_auc", "roc_auc"):
            stat = aggregate[metric]
            logger.info("%-8s test %-8s: %.4f +/- %.4f  (min %.4f, max %.4f)",
                        model_name, metric, stat["mean"], stat["std"], stat["min"], stat["max"])
        logger.info("best seed %s (val PR-AUC %.4f) saved as canonical model",
                    best["seed"], best["val"])

    logger.info("Step 4b complete.")


if __name__ == "__main__":
    main()
