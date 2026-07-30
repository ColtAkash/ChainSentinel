"""Step 3 - temporal split, leakage checks and split diagnostics.

Masks are written back into ``data/processed/elliptic_pyg.pt`` so every later
step uses exactly the same split.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from src.config import load_config, results_path
from src.data_loader import load_processed, save_processed
from src.plots import plot_class_distribution_by_time, plot_node_count_by_time
from src.temporal_split import (
    build_masks,
    check_index_alignment,
    graph_connectivity_report,
    print_mask_stats,
    run_leakage_checks,
    split_statistics,
)
from src.utils import get_logger, load_json, save_json

logger = get_logger("03_temporal_split")


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)

    logger.info("Building temporal masks: train %s | val %s | test %s",
                cfg.split["train"], cfg.split["val"], cfg.split["test"])
    data = build_masks(data, cfg)

    check_index_alignment(data)
    mask_stats = print_mask_stats(data)
    checks = run_leakage_checks(data, cfg)
    stats = split_statistics(data, cfg)
    stats["mask_stats"] = mask_stats
    connectivity = graph_connectivity_report(data, cfg)

    logger.info("=" * 72)
    logger.info("%-6s %-10s %10s %10s %10s %10s", "SPLIT", "STEPS", "LABELLED", "ILLICIT", "LICIT", "ILLICIT%")
    logger.info("-" * 72)
    for name, s in stats["splits"].items():
        logger.info("%-6s %-10s %10d %10d %10d %9.2f%%",
                    name, f"{s['time_steps'][0]}-{s['time_steps'][1]}",
                    s["n_labelled"], s["n_illicit"], s["n_licit"], s["illicit_pct"])
    logger.info("=" * 72)

    for name, s in stats["splits"].items():
        logger.info("%-6s | %6d nodes in period, of which %6d unknown (kept in graph)",
                    name, s["n_in_period_all_nodes"], s["n_unknown_in_period"])

    logger.info("-" * 72)
    logger.info("GRAPH CONNECTIVITY ACROSS PERIODS")
    for a in ("train", "val", "test"):
        row = " ".join(f"{b}={connectivity[f'edges_{a}_to_{b}']:>7d}" for b in ("train", "val", "test"))
        logger.info("  edges from %-5s -> %s", a, row)
    logger.info("  edges into test from train/val : %d",
                connectivity["edges_into_test_from_train_or_val"])
    logger.info("  future information into train  : %d",
                connectivity["future_information_into_train"])
    logger.info("-" * 72)

    if connectivity["edges_into_test_from_train_or_val"] == 0:
        logger.info(
            "NOTE: no edges connect test nodes to earlier periods. The Elliptic graph "
            "is a set of per-timestep components, so a test node aggregates only from "
            "contemporaneous neighbours. Training labels therefore cannot leak along edges."
        )

    validation = load_json(results_path(cfg, "metrics", "data_validation.json"))
    per_step = validation["stats"]["nodes_per_time_step"]
    per_step_detail = stats["per_time_step"]
    split_bounds = {name: cfg.split[name] for name in ("train", "val", "test")}

    fig1 = plot_class_distribution_by_time(
        per_step_detail, split_bounds, results_path(cfg, "figures", "class_distribution_by_time.png")
    )
    fig2 = plot_node_count_by_time(
        per_step_detail, split_bounds, results_path(cfg, "figures", "node_count_by_time.png")
    )
    logger.info("Wrote %s", fig1.name)
    logger.info("Wrote %s", fig2.name)

    save_json(
        {"split_config": split_bounds, "statistics": stats,
         "leakage_checks": checks, "graph_connectivity": connectivity},
        results_path(cfg, "metrics", "temporal_split.json"),
    )
    save_processed(data, cfg)
    logger.info("Step 3 complete - masks saved into the processed graph.")


if __name__ == "__main__":
    main()
