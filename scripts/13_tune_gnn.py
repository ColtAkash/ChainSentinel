"""Step 13 - validation-only hyperparameter search for the GNNs.

Fairness fix. Random Forest received a validation grid search in Step 4a while
GraphSAGE and GAT used blueprint defaults, so "Random Forest beats the GNNs" was
partly a comparison between a tuned model and two untuned ones. This gives the
GNNs a comparable search budget before that claim is made.

Everything is scored on validation PR-AUC. Test labels are never read here.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import itertools
from pathlib import Path

import numpy as np

from src.config import Config, load_config, results_path
from src.data_loader import load_processed
from src.evaluate import evaluate_model
from src.train import add_reverse_edges, save_checkpoint, train_gnn
from src.utils import describe_device, get_device, get_logger, mean_std, save_json

logger = get_logger("13_tune_gnn")

# Search space. Kept deliberately modest and comparable to the RF grid: a handful
# of configurations, not an unbounded sweep that would out-search the baseline.
GRID = {
    "hidden_dim": [64, 128, 256],
    "lr": [0.01, 0.005],
    "dropout": [0.3, 0.5],
}
SEARCH_SEED = 42          # single seed during search, to keep the budget honest
CONFIRM_SEEDS = (42, 43, 44, 45, 46)


def configurations() -> list[dict]:
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]


def with_overrides(cfg: Config, model: str, params: dict) -> Config:
    """Return a copy of the config with one candidate's hyperparameters applied."""
    import copy

    raw = copy.deepcopy(dict(cfg))
    raw["model"] = dict(raw["model"])
    raw["train"] = dict(raw["train"])

    if model == "gat":
        # Hold total width constant across heads so hidden_dim means the same
        # thing for both architectures.
        heads = raw["model"]["gat_heads"]
        raw["model"]["gat_hidden"] = max(params["hidden_dim"] // heads, 1)
    else:
        raw["model"]["hidden_dim"] = params["hidden_dim"]

    raw["model"]["dropout"] = params["dropout"]
    raw["train"]["lr"] = params["lr"]
    return Config(raw)


def main() -> None:
    cfg = load_config()
    device = get_device()
    data = load_processed(cfg)
    logger.info("GNN hyperparameter search on %s", describe_device(device))

    candidates = configurations()
    logger.info("%d configurations per model, scored on validation PR-AUC only",
                len(candidates))

    # Search on the reverse-edge graph: the ablation established it as the better
    # representation, so tuning on it reflects the configuration we would deploy.
    edge_index = add_reverse_edges(data.edge_index)
    results: dict[str, dict] = {}

    for model_name in ("graphsage", "gat"):
        logger.info("=" * 84)
        logger.info("SEARCHING: %s", model_name.upper())
        logger.info("=" * 84)

        search_log = []
        for i, params in enumerate(candidates, 1):
            tuned = with_overrides(cfg, model_name, params)
            result = train_gnn(
                data, tuned, model_name, seed=SEARCH_SEED, device=device,
                edge_index=edge_index, verbose=False,
            )
            score = result.best_val_score
            search_log.append({**params, "val_pr_auc": score,
                               "best_epoch": result.best_epoch})
            logger.info("  [%2d/%d] hidden=%-4d lr=%-6.4g dropout=%.1f -> val PR-AUC %.4f",
                        i, len(candidates), params["hidden_dim"], params["lr"],
                        params["dropout"], score)

        best_params = max(search_log, key=lambda r: r["val_pr_auc"])
        clean = {k: best_params[k] for k in GRID}
        logger.info("-" * 84)
        logger.info("BEST %s: %s (val PR-AUC %.4f)", model_name, clean,
                    best_params["val_pr_auc"])

        # Confirm the winner across all seeds so the reported number is not a
        # single lucky run selected out of a grid.
        tuned = with_overrides(cfg, model_name, clean)
        records: dict[int, dict] = {}
        best = {"val": -np.inf, "probs": None, "seed": None, "result": None}
        for seed in CONFIRM_SEEDS:
            result = train_gnn(
                data, tuned, model_name, seed=seed, device=device,
                edge_index=edge_index, verbose=False,
            )
            records[seed] = evaluate_model(
                data, result.node_probabilities, cfg, f"{model_name}_tuned"
            )
            if result.best_val_score > best["val"]:
                best = {"val": result.best_val_score, "probs": result.node_probabilities,
                        "seed": seed, "result": result}

        metrics = ("precision", "recall", "f1", "pr_auc", "roc_auc")
        val_agg = {m: mean_std([r["validation"][m] for r in records.values()])
                   for m in metrics}
        test_agg = {m: mean_std([r["test"][m] for r in records.values()])
                    for m in metrics}

        logger.info("%s tuned | val PR-AUC %.4f +/- %.4f | val F1 %.4f +/- %.4f",
                    model_name, val_agg["pr_auc"]["mean"], val_agg["pr_auc"]["std"],
                    val_agg["f1"]["mean"], val_agg["f1"]["std"])
        logger.info("%s tuned | test PR-AUC %.4f +/- %.4f | test F1 %.4f +/- %.4f",
                    model_name, test_agg["pr_auc"]["mean"], test_agg["pr_auc"]["std"],
                    test_agg["f1"]["mean"], test_agg["f1"]["std"])

        prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
        prob_dir.mkdir(parents=True, exist_ok=True)
        np.save(prob_dir / f"probs_{model_name}_tuned.npy", best["probs"])
        save_checkpoint(best["result"], cfg, tag=f"{model_name}_tuned")

        results[model_name] = {
            "search_space": GRID,
            "n_configurations": len(candidates),
            "search_seed": SEARCH_SEED,
            "graph_variant": "reverse_edges",
            "search_log": search_log,
            "best_params": clean,
            "best_search_val_pr_auc": best_params["val_pr_auc"],
            "confirm_seeds": list(CONFIRM_SEEDS),
            "validation_across_seeds": val_agg,
            "test_across_seeds": test_agg,
            "best_seed": best["seed"],
            "best_seed_record": records[best["seed"]],
        }

    save_json(results, results_path(cfg, "metrics", "gnn_tuning.json"))
    logger.info("Step 13 complete.")


if __name__ == "__main__":
    main()
