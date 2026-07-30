"""Step 7 - ablation and robustness: is the GNN actually using graph structure?

Variants, all trained through the identical code path and selection rule:

* ``real_graph``     - the directed Elliptic graph as published.
* ``shuffled_graph`` - a random node relabelling of the edge list. Edge count and
  degree sequence are preserved; the correspondence between a node's features and
  its neighbourhood is destroyed. This is the graph-value control.
* ``reverse_edges``  - the directed graph plus every reversed edge.
* depth ablation     - 1 / 2 / 3 GraphSAGE layers.

Ablations are reported on both windows. The validation window is the more
informative one here: the test window sits after the dark-market shutdown where
every model degrades to near-noise, so differences there cannot separate variants.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import evaluate_model
from src.plots import plot_ablation
from src.train import add_reverse_edges, shuffle_edge_index, train_gnn
from src.utils import describe_device, get_device, get_logger, mean_std, save_json

logger = get_logger("07_ablation")

MODELS = ("graphsage", "gat")
ABLATION_SEEDS = (42, 43, 44)
METRICS = ("f1", "pr_auc", "roc_auc")


def _aggregate(records: list[dict], window: str) -> dict:
    return {m: mean_std([r[window][m] for r in records]) for m in METRICS}


def main() -> None:
    cfg = load_config()
    device = get_device()
    data = load_processed(cfg)
    logger.info("Ablations on %s | seeds %s", describe_device(device), list(ABLATION_SEEDS))

    variants = {
        "real_graph": lambda seed: None,
        "shuffled_graph": lambda seed: shuffle_edge_index(data.edge_index, data.num_nodes, seed),
        "reverse_edges": lambda seed: add_reverse_edges(data.edge_index),
    }

    rows: list[dict] = []
    for model_name in MODELS:
        for variant, make_edges in variants.items():
            records = []
            for seed in ABLATION_SEEDS:
                result = train_gnn(
                    data, cfg, model_name, seed=seed, device=device,
                    edge_index=make_edges(seed), verbose=False,
                )
                records.append(evaluate_model(
                    data, result.node_probabilities, cfg, f"{model_name}/{variant}"
                ))
            rows.append({
                "model": model_name,
                "variant": variant,
                "seeds": list(ABLATION_SEEDS),
                **_aggregate(records, "test"),
                "validation": _aggregate(records, "validation"),
            })

    # --- depth ablation (GraphSAGE) ----------------------------------------------
    depth_rows = []
    for num_layers in (1, 2, 3):
        records = []
        for seed in ABLATION_SEEDS:
            result = train_gnn(
                data, cfg, "graphsage", seed=seed, device=device,
                num_layers=num_layers, verbose=False,
            )
            records.append(evaluate_model(
                data, result.node_probabilities, cfg, f"graphsage/{num_layers}L"
            ))
        depth_rows.append({
            "model": "graphsage",
            "num_layers": num_layers,
            **_aggregate(records, "test"),
            "validation": _aggregate(records, "validation"),
        })

    # --- report -------------------------------------------------------------------
    logger.info("=" * 96)
    logger.info("GRAPH ABLATION - mean +/- std over %d seeds", len(ABLATION_SEEDS))
    logger.info("=" * 96)
    logger.info("%-11s %-16s | %-28s | %-28s", "MODEL", "VARIANT",
                "VALIDATION (35-42)", "TEST (43-49)")
    logger.info("%-11s %-16s | %13s %13s | %13s %13s", "", "",
                "F1", "PR-AUC", "F1", "PR-AUC")
    logger.info("-" * 96)
    for row in rows:
        v, t = row["validation"], row
        logger.info(
            "%-11s %-16s | %6.4f+/-%.4f %6.4f+/-%.4f | %6.4f+/-%.4f %6.4f+/-%.4f",
            row["model"], row["variant"],
            v["f1"]["mean"], v["f1"]["std"], v["pr_auc"]["mean"], v["pr_auc"]["std"],
            t["f1"]["mean"], t["f1"]["std"], t["pr_auc"]["mean"], t["pr_auc"]["std"],
        )

    logger.info("-" * 96)
    logger.info("DEPTH ABLATION (GraphSAGE)")
    for row in depth_rows:
        v = row["validation"]
        logger.info("  %d layer(s) | val F1 %.4f+/-%.4f  val PR-AUC %.4f+/-%.4f | test PR-AUC %.4f",
                    row["num_layers"], v["f1"]["mean"], v["f1"]["std"],
                    v["pr_auc"]["mean"], v["pr_auc"]["std"], row["pr_auc"]["mean"])

    # --- interpretation -----------------------------------------------------------
    logger.info("-" * 96)
    logger.info("GRAPH-VALUE VERDICT (validation window, PR-AUC)")
    verdict = {}
    for model_name in MODELS:
        real = next(r for r in rows if r["model"] == model_name and r["variant"] == "real_graph")
        shuffled = next(
            r for r in rows if r["model"] == model_name and r["variant"] == "shuffled_graph"
        )
        real_pr = real["validation"]["pr_auc"]["mean"]
        shuffled_pr = shuffled["validation"]["pr_auc"]["mean"]
        n = len(ABLATION_SEEDS)
        # Standard error of the difference of two seed means, not a raw std.
        se_diff = float(np.sqrt(
            real["validation"]["pr_auc"]["std"] ** 2 + shuffled["validation"]["pr_auc"]["std"] ** 2
        ) / np.sqrt(n))
        delta = real_pr - shuffled_pr
        separated = delta > 2 * se_diff
        verdict[model_name] = {
            "real_pr_auc": real_pr,
            "shuffled_pr_auc": shuffled_pr,
            "delta": delta,
            "std_error_of_difference": se_diff,
            "separated_beyond_2_se": bool(separated),
        }
        logger.info(
            "  %-10s real %.4f vs shuffled %.4f | delta %+.4f (2 SE = %.4f) | separated: %s",
            model_name, real_pr, shuffled_pr, delta, 2 * se_diff, "YES" if separated else "NO",
        )

    figures = results_path(cfg, "figures", "_").parent
    plot_ablation(
        [{**r, "f1": r["validation"]["f1"], "pr_auc": r["validation"]["pr_auc"]} for r in rows],
        "pr_auc", "Graph ablation - validation PR-AUC (mean +/- std over seeds)",
        figures / "ablation_validation_prauc.png",
    )
    plot_ablation(rows, "pr_auc", "Graph ablation - test PR-AUC (mean +/- std over seeds)",
                  figures / "ablation_test_prauc.png")

    save_json(
        {
            "seeds": list(ABLATION_SEEDS),
            "graph_variants": rows,
            "depth_ablation": depth_rows,
            "graph_value_verdict": verdict,
        },
        results_path(cfg, "metrics", "ablation.json"),
    )
    logger.info("Step 7 complete.")


if __name__ == "__main__":
    main()
