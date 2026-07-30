"""Step 8 - threshold selection and probability calibration.

Everything here is fitted on the validation split. The chosen threshold is
written to ``results/metrics/thresholds.json`` and consumed unchanged by the
demo application, so the deployed risk score is a documented, frozen decision.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from pathlib import Path

import numpy as np

from src.calibration import calibrate_model
from src.config import load_config, results_path
from src.data_loader import load_processed
from src.evaluate import split_arrays
from src.metrics import select_threshold
from src.plots import plot_calibration
from src.utils import get_logger, save_json

logger = get_logger("08_calibration")

MODEL_ORDER = ("logistic_regression", "random_forest", "graphsage", "gat")
TARGET_RECALL = 0.80
TARGET_PRECISION = 0.80


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    prob_dir = Path(cfg.paths["results_dir"]) / "predictions"
    figures = Path(cfg.paths["results_dir"]) / "figures"

    probs = {n: np.load(prob_dir / f"probs_{n}.npy") for n in MODEL_ORDER}

    thresholds: dict[str, dict] = {}
    calibrations: dict[str, dict] = {}
    curves, briers = {}, {}

    logger.info("=" * 96)
    logger.info("THRESHOLD SELECTION - fitted on validation (steps %s), frozen before test",
                cfg.split["val"])
    logger.info("=" * 96)

    for name in MODEL_ORDER:
        y_val, p_val = split_arrays(data, probs[name], "val")
        y_test, p_test = split_arrays(data, probs[name], "test")

        options = {
            "max_f1": select_threshold(y_val, p_val, "f1"),
            "target_recall_80": select_threshold(y_val, p_val, "target_recall", TARGET_RECALL),
            "target_precision_80": select_threshold(y_val, p_val, "target_precision", TARGET_PRECISION),
        }
        thresholds[name] = {
            "selected_objective": "max_f1",
            "selected_threshold": options["max_f1"]["threshold"],
            "options": options,
        }

        logger.info("%s", name)
        for label, opt in options.items():
            logger.info("   %-20s thr %.4f | val P %.4f R %.4f F1 %.4f",
                        label, opt["threshold"], opt["val_precision"],
                        opt["val_recall"], opt["val_f1"])

        # --- calibration ----------------------------------------------------------
        report = calibrate_model(y_val, p_val, y_test, p_test, cfg.eval["calibration_bins"])
        calibrated_test = report.pop("calibrated_test_probabilities")
        calibrations[name] = report

        curves[name] = report["uncalibrated"]["test"]["calibration_curve"]
        briers[name] = report["uncalibrated"]["test"]["brier"]

        # Persist calibrated probabilities for the whole graph, for the demo.
        full_calibrated = 1.0 / (
            1.0 + np.exp(-np.log(np.clip(probs[name], 1e-7, 1 - 1e-7)
                                 / (1 - np.clip(probs[name], 1e-7, 1 - 1e-7)))
                         / report["temperature"])
        )
        np.save(prob_dir / f"probs_calibrated_{name}.npy", full_calibrated)

    logger.info("-" * 96)
    logger.info("CALIBRATION - temperature fitted on validation, reported on test")
    logger.info("%-22s %6s | %-24s | %-24s", "MODEL", "TEMP", "UNCALIBRATED (test)", "TEMP-SCALED (test)")
    logger.info("%-22s %6s | %11s %11s | %11s %11s", "", "", "Brier", "ECE", "Brier", "ECE")
    logger.info("-" * 96)
    for name in MODEL_ORDER:
        rep = calibrations[name]
        u, t = rep["uncalibrated"]["test"], rep["temperature_scaled"]["test"]
        logger.info("%-22s %6.3f | %11.5f %11.5f | %11.5f %11.5f",
                    name, rep["temperature"], u["brier"], u["ece"], t["brier"], t["ece"])

    logger.info("-" * 96)
    for name in MODEL_ORDER:
        u = calibrations[name]["uncalibrated"]["test"]
        logger.info("%-22s mean predicted risk %.4f vs observed illicit rate %.4f",
                    name, u["mean_predicted"], u["observed_rate"])
    logger.info(
        "A mean predicted risk far above the observed rate means the model is "
        "systematically over-confident on the post-shutdown period."
    )

    plot_calibration(curves, briers, figures / "calibration.png")

    save_json(
        {
            "threshold_policy": {
                "fitted_on": "validation",
                "objective": cfg.eval["threshold_objective"],
                "target_recall": TARGET_RECALL,
                "target_precision": TARGET_PRECISION,
                "frozen_before_test": True,
            },
            "thresholds": thresholds,
            "calibration": calibrations,
        },
        results_path(cfg, "metrics", "thresholds.json"),
    )
    logger.info("Step 8 complete.")


if __name__ == "__main__":
    main()
