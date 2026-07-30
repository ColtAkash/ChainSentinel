"""Step 6 - alert-ranking evaluation and temporal robustness.

Investigators cannot review every transaction, so ranking quality under a review
budget matters more than accuracy at an arbitrary threshold.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import per_timestep_metrics
from src.metrics import alert_curve, capacity_analysis
from src.plots import plot_alert_curves, plot_k_metric, plot_metric_by_timestep
from src.utils import get_logger, load_json, save_json

logger = get_logger("06_alert_ranking")

MODEL_ORDER = ("logistic_regression", "random_forest", "xgboost", "graphsage", "gat")
METRIC_FILE = {
    "logistic_regression": "logreg.json",
    "random_forest": "random_forest.json",
    "xgboost": "xgboost.json",
    "graphsage": "graphsage_summary.json",
    "gat": "gat_summary.json",
}


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    figures = Path(cfg.paths["results_dir"]) / "figures"
    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"

    probs = {n: np.load(prob_dir / f"probs_{n}.npy") for n in MODEL_ORDER}
    records = {}
    for name in MODEL_ORDER:
        blob = load_json(results_path(cfg, "metrics", METRIC_FILE[name]))
        records[name] = blob.get("best_seed_record", blob)

    test_mask = data.test_mask.numpy()
    y_test = data.y.numpy()[test_mask]
    n_illicit = int(y_test.sum())

    # --- 6.1 Precision@K / Recall@K ----------------------------------------------
    k_values = cfg.eval["k_values"]
    precision_at_k = {n: records[n]["test"]["precision_at_k"] for n in MODEL_ORDER}
    recall_at_k = {n: records[n]["test"]["recall_at_k"] for n in MODEL_ORDER}

    logger.info("=" * 92)
    logger.info("ALERT RANKING - test window %s | %d labelled, %d illicit (%.2f%%)",
                cfg.split["test"], len(y_test), n_illicit, 100 * n_illicit / len(y_test))
    logger.info("=" * 92)
    header = "  ".join(f"P@{k:<5} R@{k:<5}" for k in k_values)
    logger.info("%-22s %s", "MODEL", header)
    logger.info("-" * 92)
    for name in MODEL_ORDER:
        cells = "  ".join(
            f"{precision_at_k[name][str(k)]:<7.4f} {recall_at_k[name][str(k)]:<7.4f}"
            for k in k_values
        )
        logger.info("%-22s %s", name, cells)

    plot_k_metric(precision_at_k, "Precision@K", "Precision at K alerts - test window",
                  figures / "precision_at_k.png")
    plot_k_metric(recall_at_k, "Recall@K", "Illicit recall at K alerts - test window",
                  figures / "recall_at_k.png")

    # --- 6.2 review-capacity analysis --------------------------------------------
    logger.info("-" * 92)
    logger.info("REVIEW-CAPACITY OPERATING POINTS")
    capacity = {}
    for name in MODEL_ORDER:
        capacity[name] = capacity_analysis(y_test, probs[name][test_mask],
                                           cfg.eval["capacity_fractions"])
        cells = "  ".join(
            f"{100*row['capacity_fraction']:.1f}%:n={row['n_alerts']},P={row['precision']:.3f},"
            f"R={row['recall']:.3f}"
            for row in capacity[name]
        )
        logger.info("  %-20s %s", name, cells)

    curves = {n: alert_curve(y_test, probs[n][test_mask]) for n in MODEL_ORDER}
    plot_alert_curves(curves, n_illicit, figures / "alert_capacity_curve.png")

    # --- 6.3 per-timestep performance --------------------------------------------
    logger.info("-" * 92)
    logger.info("PER-TIMESTEP PERFORMANCE (test window)")
    per_timestep = {
        n: per_timestep_metrics(data, probs[n], cfg, records[n]["threshold"])
        for n in MODEL_ORDER
    }

    steps = sorted(per_timestep["random_forest"])
    logger.info("%-6s %8s %8s %10s | %s", "STEP", "N", "ILLICIT", "PREV%",
                "  ".join(f"{n[:9]:>9}" for n in MODEL_ORDER))
    for step in steps:
        base = per_timestep["random_forest"][step]
        f1_cells = "  ".join(f"{per_timestep[n][step]['f1']:>9.4f}" for n in MODEL_ORDER)
        logger.info("%-6d %8d %8d %9.2f%% | %s",
                    step, base["n_labelled"], base["n_illicit"],
                    100 * base["illicit_prevalence"], f1_cells)
    logger.info("  (values above are F1 per model)")

    plot_metric_by_timestep({n: {s: per_timestep[n][s]["f1"] for s in steps} for n in MODEL_ORDER},
                            "F1", figures / "f1_by_timestep.png")
    plot_metric_by_timestep({n: {s: per_timestep[n][s]["pr_auc"] for s in steps} for n in MODEL_ORDER},
                            "PR-AUC", figures / "prauc_by_timestep.png")

    # Prevalence and mean predicted risk drift, which explains threshold decay.
    drift = {
        step: {
            "illicit_prevalence": per_timestep["random_forest"][step]["illicit_prevalence"],
            **{f"mean_risk_{n}": per_timestep[n][step]["mean_predicted_risk"] for n in MODEL_ORDER},
        }
        for step in steps
    }

    save_json(
        {
            "test_window": cfg.split["test"],
            "n_labelled_test": int(len(y_test)),
            "n_illicit_test": n_illicit,
            "precision_at_k": precision_at_k,
            "recall_at_k": recall_at_k,
            "capacity_analysis": capacity,
            "per_timestep": per_timestep,
            "prevalence_and_risk_drift": drift,
        },
        results_path(cfg, "metrics", "alert_ranking.json"),
    )
    logger.info("Step 6 complete.")


if __name__ == "__main__":
    main()
