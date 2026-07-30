"""Step 2 - build, clean and validate the Elliptic graph.

Produces ``data/processed/elliptic_pyg.pt`` plus a full validation report at
``results/metrics/data_validation.json``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from src.config import load_config, results_path
from src.data_loader import build_data, save_processed
from src.utils import get_logger, save_json

logger = get_logger("02_load_elliptic")


def main() -> None:
    cfg = load_config()
    data, report = build_data(cfg)

    stats = report.stats
    logger.info("=" * 68)
    logger.info("ELLIPTIC GRAPH SUMMARY")
    logger.info("=" * 68)
    logger.info("Nodes                    : %d", stats["n_nodes"])
    logger.info("Edges (directed)         : %d", stats["n_edges"])
    logger.info("Feature dimension        : %d", stats["feature_dim"])
    logger.info("  local / aggregated     : %d / %d",
                stats["n_local_features"], stats["n_aggregated_features"])
    logger.info("Labelled nodes           : %d", stats["n_labelled"])
    logger.info("  illicit                : %d", stats["n_illicit"])
    logger.info("  licit                  : %d", stats["n_licit"])
    logger.info("Unknown nodes (kept)     : %d", stats["n_unknown"])
    logger.info("Illicit %% of labelled    : %.2f%%", 100 * stats["illicit_share_of_labelled"])
    logger.info("-" * 68)
    logger.info("INTEGRITY CHECKS")
    logger.info("Self-loops               : %d", stats["self_loops"])
    logger.info("Invalid edges            : %d", stats["invalid_edges"])
    logger.info("Duplicate edges          : %d", stats["duplicate_edges"])
    logger.info("Reciprocal edge pairs    : %d", stats["reciprocal_edge_endpoints"])
    logger.info("NaNs in features         : %d", stats["feature_nan_count"])
    logger.info("Infs in features         : %d", stats["feature_inf_count"])
    logger.info("Constant feature columns : %d", len(stats["constant_feature_columns"]))
    logger.info("Duplicate txIds          : %d", stats["duplicate_tx_ids_in_features"])
    logger.info("Cross-temporal edges     : %d (%.4f%% of edges)",
                stats["cross_temporal_edges"], 100 * stats["cross_temporal_edge_share"])
    logger.info("  dst later than src     : %d", stats["forward_edges_dst_later"])
    logger.info("  dst earlier than src   : %d", stats["backward_edges_dst_earlier"])
    logger.info("Time steps               : %d-%d (%d distinct)",
                stats["time_step_min"], stats["time_step_max"], stats["n_time_steps"])
    logger.info("-" * 68)

    if report.cleaning_actions:
        logger.info("CLEANING ACTIONS APPLIED")
        for action in report.cleaning_actions:
            logger.info("  - %s", action)
    else:
        logger.info("CLEANING: no corrections were necessary; source data was consistent.")
    logger.info("=" * 68)

    save_processed(data, cfg)
    save_json(report.as_dict(), results_path(cfg, "metrics", "data_validation.json"))
    logger.info("Step 2 complete.")


if __name__ == "__main__":
    main()
