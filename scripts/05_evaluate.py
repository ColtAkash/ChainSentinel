"""Step 5 - core evaluation: one honest comparison across all four models.

Primary evaluation is the mandated test window (steps 43-49). Because that window
sits entirely after the dataset's dark-market shutdown, a secondary table on the
validation window (35-42) is also reported - clearly flagged, since validation was
used for model and threshold selection and is therefore optimistically biased.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import comparison_table, headline, save_node_predictions
from src.metrics import curve_points
from src.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_pr_curves,
    plot_roc_curves,
    plot_training_curves,
)
from src.utils import get_logger, load_json, save_json

logger = get_logger("05_evaluate")

MODEL_ORDER = ("logistic_regression", "random_forest", "xgboost", "graphsage", "gat")
METRIC_FILE = {
    "logistic_regression": "logreg.json",
    "random_forest": "random_forest.json",
    "xgboost": "xgboost.json",
    "graphsage": "graphsage_summary.json",
    "gat": "gat_summary.json",
}
FEATURE_ONLY = ("logistic_regression", "random_forest", "xgboost")


def load_probabilities(cfg) -> dict[str, np.ndarray]:
    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
    probs = {}
    for name in MODEL_ORDER:
        path = prob_dir / f"probs_{name}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run steps 4a and 4b first.")
        probs[name] = np.load(path)
    return probs


def load_records(cfg) -> dict[str, dict]:
    """Return the canonical evaluation record for each model."""
    records = {}
    for name in MODEL_ORDER:
        blob = load_json(results_path(cfg, "metrics", METRIC_FILE[name]))
        records[name] = blob["best_seed_record"] if "best_seed_record" in blob else blob
    return records


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    probs = load_probabilities(cfg)
    records = load_records(cfg)

    figures = Path(cfg.paths["results_dir"]) / "figures"

    # --- comparison tables --------------------------------------------------------
    test_rows = [headline(records[name]) for name in MODEL_ORDER]
    val_rows = []
    for name in MODEL_ORDER:
        rec = records[name]
        val = rec["validation"]
        val_rows.append({
            "model": name, "threshold": rec["threshold"],
            "precision": val["precision"], "recall": val["recall"], "f1": val["f1"],
            "pr_auc": val["pr_auc"], "roc_auc": val["roc_auc"],
            "precision_at_1000": val["precision_at_k"]["1000"],
        })

    test_table = comparison_table(test_rows)
    val_table = comparison_table(val_rows)

    logger.info("=" * 100)
    logger.info("PRIMARY - TEST WINDOW (time steps %s)", cfg.split["test"])
    logger.info("=" * 100)
    for line in test_table.splitlines():
        logger.info(line)
    logger.info("")
    logger.info("=" * 100)
    logger.info("SECONDARY - VALIDATION WINDOW (time steps %s) - used for selection, biased",
                cfg.split["val"])
    logger.info("=" * 100)
    for line in val_table.splitlines():
        logger.info(line)

    # --- F1 lift (derived statistic only) ----------------------------------------
    best_baseline = max(FEATURE_ONLY, key=lambda n: records[n]["test"]["f1"])
    baseline_f1 = records[best_baseline]["test"]["f1"]
    lifts = {}
    for gnn in ("graphsage", "gat"):
        gnn_f1 = records[gnn]["test"]["f1"]
        lifts[gnn] = {
            "gnn_f1": gnn_f1,
            "baseline_f1": baseline_f1,
            "baseline_model": best_baseline,
            "f1_lift_pct": (
                100 * (gnn_f1 - baseline_f1) / baseline_f1 if baseline_f1 else float("nan")
            ),
        }
    logger.info("-" * 100)
    logger.info("Strongest feature-only baseline on test F1: %s (%.4f)", best_baseline, baseline_f1)
    for gnn, lift in lifts.items():
        logger.info("  %s F1 lift vs %s: %+.1f%%", gnn, best_baseline, lift["f1_lift_pct"])

    # --- figures ------------------------------------------------------------------
    histories = {}
    for gnn in ("graphsage", "gat"):
        summary = load_json(results_path(cfg, "metrics", f"{gnn}_summary.json"))
        best_seed = str(summary["selection"]["best_seed"])
        histories[gnn] = summary["training_histories"][best_seed]
    plot_training_curves(histories, figures / "training_curves.png")

    test_lo, test_hi = cfg.split["test"]
    val_lo, val_hi = cfg.split["val"]

    test_curves = {name: records[name]["curves"] for name in MODEL_ORDER}
    prevalence = records["random_forest"]["test"]["illicit_prevalence"]
    plot_pr_curves(test_curves, prevalence, figures / "pr_curves.png",
                   window_label=f"test period (steps {test_lo}-{test_hi})")
    plot_roc_curves(test_curves, figures / "roc_curves.png")

    short = {"logistic_regression": "logreg", "random_forest": "rf", "xgboost": "xgboost",
             "graphsage": "graphsage", "gat": "gat"}
    for name in MODEL_ORDER:
        plot_confusion_matrix(
            records[name]["test"]["confusion_matrix"], name,
            figures / f"confusion_matrix_{short[name]}.png",
        )

    # Validation-window PR curves, for the regime where models still discriminate.
    val_curves = {}
    for name in MODEL_ORDER:
        mask = data.val_mask.numpy()
        val_curves[name] = curve_points(data.y.numpy()[mask], probs[name][mask])
    val_prevalence = records["random_forest"]["validation"]["illicit_prevalence"]
    plot_pr_curves(
        val_curves, val_prevalence, figures / "pr_curves_validation.png",
        window_label=f"validation period (steps {val_lo}-{val_hi}) - selection-biased",
    )

    comparison_summary = {
        name: {
            "f1": records[name]["test"]["f1"],
            "pr_auc": records[name]["test"]["pr_auc"],
            "precision_at_1000": records[name]["test"]["precision_at_k"]["1000"],
        }
        for name in MODEL_ORDER
    }
    for gnn in ("graphsage", "gat"):
        agg = load_json(results_path(cfg, "metrics", f"{gnn}_summary.json"))["test_metrics_across_seeds"]
        comparison_summary[gnn]["f1_std"] = agg["f1"]["std"]
        comparison_summary[gnn]["pr_auc_std"] = agg["pr_auc"]["std"]
    plot_model_comparison(
        comparison_summary, ["f1", "pr_auc", "precision_at_1000"],
        figures / "model_comparison.png",
    )

    save_node_predictions(data, probs, cfg, "test_predictions.csv")
    save_json(
        {
            "test_window": cfg.split["test"],
            "validation_window": cfg.split["val"],
            "test_comparison": test_rows,
            "validation_comparison": val_rows,
            "f1_lift": lifts,
            "test_table_markdown": test_table,
            "validation_table_markdown": val_table,
        },
        results_path(cfg, "metrics", "model_comparison.json"),
    )
    logger.info("Step 5 complete.")


if __name__ == "__main__":
    main()
