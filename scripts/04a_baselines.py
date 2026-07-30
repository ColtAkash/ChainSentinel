"""Step 4a - feature-only baselines (Logistic Regression, Random Forest).

Node probabilities for the whole graph are cached to
``results/predictions/probs_<model>.npy`` so Step 5 can build the comparison
table without retraining.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.baselines import train_logistic_regression, train_random_forest, train_xgboost
from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import evaluate_model
from src.utils import get_logger, save_json, set_seed

logger = get_logger("04a_baselines")

OUTPUT_NAMES = {
    "logistic_regression": "logreg",
    "random_forest": "random_forest",
    "xgboost": "xgboost",
}


def main() -> None:
    cfg = load_config()
    set_seed(cfg.seed)
    data = load_processed(cfg)

    if not hasattr(data, "train_mask"):
        raise RuntimeError("Masks missing - run scripts/03_temporal_split.py first.")

    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
    prob_dir.mkdir(parents=True, exist_ok=True)

    for trainer in (train_logistic_regression, train_random_forest, train_xgboost):
        result = trainer(data, cfg, seed=cfg.seed)
        record = evaluate_model(
            data, result.node_probabilities, cfg, result.model_name,
            extra={"training": result.summary()},
        )
        out_name = OUTPUT_NAMES[result.model_name]
        save_json(record, results_path(cfg, "metrics", f"{out_name}.json"))
        np.save(prob_dir / f"probs_{result.model_name}.npy", result.node_probabilities)
        logger.info("Saved metrics to results/metrics/%s.json", out_name)

    logger.info("Step 4a complete.")


if __name__ == "__main__":
    main()
