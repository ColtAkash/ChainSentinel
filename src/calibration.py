"""Probability calibration, fitted on validation data only.

Raw softmax or forest-vote scores are not probabilities. Temperature scaling on
the log-odds gives a single-parameter recalibration that cannot reorder alerts,
so ranking metrics (PR-AUC, Precision@K) are unchanged while Brier and ECE move.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

from .metrics import expected_calibration_error

EPS = 1e-7


def to_logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Divide the log-odds by ``temperature`` and map back through the sigmoid."""
    return 1.0 / (1.0 + np.exp(-to_logit(probs) / max(temperature, EPS)))


def fit_temperature(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    """Find the temperature minimising validation log loss."""
    logits = to_logit(probs_val)
    y = np.asarray(y_val, dtype=int)

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = 1.0 / (1.0 + np.exp(-logits / t))
        return float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))


def fit_isotonic(probs_val: np.ndarray, y_val: np.ndarray) -> IsotonicRegression:
    """Non-parametric alternative; monotone, so ranking is also preserved."""
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(np.asarray(probs_val, dtype=float), np.asarray(y_val, dtype=int))
    return model


def calibration_report(
    y: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=float)
    ece, curve = expected_calibration_error(y, probs, n_bins)
    return {
        "brier": float(brier_score_loss(y, probs)),
        "ece": ece,
        "log_loss": float(log_loss(y, np.clip(probs, EPS, 1 - EPS), labels=[0, 1])),
        "mean_predicted": float(probs.mean()),
        "observed_rate": float(y.mean()),
        "calibration_curve": curve,
    }


def calibrate_model(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    y_test: np.ndarray,
    probs_test: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Fit temperature and isotonic on validation, then score both windows.

    Returns the fitted parameters plus before/after calibration diagnostics. Test
    data is used for reporting only - never for fitting.
    """
    temperature = fit_temperature(probs_val, y_val)
    isotonic = fit_isotonic(probs_val, y_val)

    test_temp = apply_temperature(probs_test, temperature)
    test_iso = isotonic.predict(np.asarray(probs_test, dtype=float))

    return {
        "temperature": temperature,
        "uncalibrated": {
            "validation": calibration_report(y_val, probs_val, n_bins),
            "test": calibration_report(y_test, probs_test, n_bins),
        },
        "temperature_scaled": {
            "validation": calibration_report(
                y_val, apply_temperature(probs_val, temperature), n_bins
            ),
            "test": calibration_report(y_test, test_temp, n_bins),
        },
        "isotonic": {
            "validation": calibration_report(y_val, isotonic.predict(probs_val), n_bins),
            "test": calibration_report(y_test, test_iso, n_bins),
        },
        "calibrated_test_probabilities": test_temp,
    }
