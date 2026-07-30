"""Metric and threshold-selection tests (blueprint Step 17 - Metrics)."""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration import apply_temperature, fit_temperature, to_logit
from src.metrics import (
    alert_curve,
    capacity_analysis,
    evaluate_predictions,
    expected_calibration_error,
    precision_at_k,
    precision_recall_f1,
    recall_at_k,
    select_threshold,
)


# --- known-value tests ------------------------------------------------------------

def test_precision_at_k_on_a_hand_worked_example():
    #                     ranked order ->  0.9   0.8   0.7   0.6   0.1
    y_true = np.array([1, 0, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    assert precision_at_k(y_true, y_prob, 1) == pytest.approx(1.0)
    assert precision_at_k(y_true, y_prob, 2) == pytest.approx(0.5)
    assert precision_at_k(y_true, y_prob, 4) == pytest.approx(0.5)


def test_recall_at_k_on_a_hand_worked_example():
    y_true = np.array([1, 0, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    assert recall_at_k(y_true, y_prob, 1) == pytest.approx(0.5)
    assert recall_at_k(y_true, y_prob, 3) == pytest.approx(1.0)


def test_k_larger_than_population_is_clamped():
    y_true = np.array([1, 0, 1])
    y_prob = np.array([0.9, 0.2, 0.8])
    assert precision_at_k(y_true, y_prob, 100) == pytest.approx(2 / 3)
    assert recall_at_k(y_true, y_prob, 100) == pytest.approx(1.0)


def test_recall_at_k_is_zero_without_positives():
    assert recall_at_k(np.zeros(5), np.linspace(0, 1, 5), 3) == 0.0


def test_precision_recall_f1_matches_manual_counts():
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 1, 0, 1])
    # tp=2, fp=1, fn=1 -> precision 2/3, recall 2/3, f1 2/3
    precision, recall, f1 = precision_recall_f1(y_true, y_pred)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 / 3)


def test_perfect_ranking_gives_perfect_scores():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5, k_values=(2,))
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="Shape mismatch"):
        precision_at_k(np.array([1, 0]), np.array([0.5]), 1)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        precision_at_k(np.array([]), np.array([]), 1)


def test_ties_are_broken_deterministically():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.5, 0.5, 0.5, 0.5])
    assert precision_at_k(y_true, y_prob, 2) == precision_at_k(y_true, y_prob, 2)


# --- threshold selection ----------------------------------------------------------

def test_threshold_selection_maximises_f1():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    selection = select_threshold(y_true, y_prob, "f1")
    assert selection["val_f1"] == pytest.approx(1.0)
    assert 0.3 < selection["threshold"] <= 0.7


def test_target_recall_threshold_reaches_the_target():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    y_prob = np.clip(y_true * 0.6 + rng.normal(0.2, 0.25, size=500), 0, 1)
    selection = select_threshold(y_true, y_prob, "target_recall", target=0.8)
    assert selection["val_recall"] >= 0.8 - 1e-9


def test_target_precision_threshold_reaches_the_target():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, size=500)
    y_prob = np.clip(y_true * 0.6 + rng.normal(0.2, 0.2, size=500), 0, 1)
    selection = select_threshold(y_true, y_prob, "target_precision", target=0.8)
    assert selection["val_precision"] >= 0.8 - 1e-9


def test_unknown_objective_is_rejected():
    with pytest.raises(ValueError, match="Unknown threshold objective"):
        select_threshold(np.array([0, 1]), np.array([0.2, 0.8]), "nonsense")


def test_target_objectives_require_a_target():
    with pytest.raises(ValueError, match="target must be provided"):
        select_threshold(np.array([0, 1]), np.array([0.2, 0.8]), "target_recall")


# --- calibration ------------------------------------------------------------------

def test_ece_is_zero_for_perfectly_calibrated_predictions():
    #  1000 samples at p=0.3 with exactly 30% positives.
    y_prob = np.full(1000, 0.3)
    y_true = np.zeros(1000, dtype=int)
    y_true[:300] = 1
    ece, _ = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_ece_detects_overconfidence():
    y_prob = np.full(1000, 0.9)
    y_true = np.zeros(1000, dtype=int)
    y_true[:100] = 1  # only 10% actually positive
    ece, _ = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece == pytest.approx(0.8, abs=1e-9)


def test_temperature_scaling_preserves_ranking():
    """Calibration must not reorder alerts, or Precision@K would change."""
    rng = np.random.default_rng(3)
    probs = rng.uniform(0.01, 0.99, size=200)
    scaled = apply_temperature(probs, 2.5)
    assert np.array_equal(np.argsort(probs), np.argsort(scaled))


def test_fitted_temperature_softens_overconfident_scores():
    """Confident-but-often-wrong scores should be softened (T > 1).

    The label agrees with the score's sign only 75% of the time, so extreme
    logits are not justified and the fitted temperature must shrink them.
    """
    rng = np.random.default_rng(4)
    n = 4000
    sign = rng.choice([-1.0, 1.0], size=n)
    logits = sign * rng.uniform(3.0, 6.0, size=n)
    correct = rng.random(n) < 0.75
    y = np.where(correct, (sign > 0).astype(int), (sign < 0).astype(int))

    probs = 1 / (1 + np.exp(-logits))
    assert fit_temperature(probs, y) > 1.0


def test_fitted_temperature_sharpens_underconfident_scores():
    """Timid but almost always correct scores should be sharpened (T < 1)."""
    rng = np.random.default_rng(6)
    n = 4000
    y = rng.integers(0, 2, size=n)
    logits = (y * 2 - 1) * rng.uniform(0.1, 0.4, size=n)
    probs = 1 / (1 + np.exp(-logits))
    assert fit_temperature(probs, y) < 1.0


def test_to_logit_is_finite_at_the_boundaries():
    assert np.isfinite(to_logit(np.array([0.0, 1.0]))).all()


# --- capacity / alert curve -------------------------------------------------------

def test_capacity_analysis_returns_one_row_per_fraction():
    y_true = np.concatenate([np.ones(10), np.zeros(990)])
    y_prob = np.concatenate([np.linspace(0.9, 1.0, 10), np.linspace(0.0, 0.5, 990)])
    rows = capacity_analysis(y_true, y_prob, [0.001, 0.01, 0.05])
    assert [r["n_alerts"] for r in rows] == [1, 10, 50]
    assert rows[1]["recall"] == pytest.approx(1.0)


def test_alert_curve_recall_is_monotonically_non_decreasing():
    rng = np.random.default_rng(5)
    y_true = rng.integers(0, 2, size=300)
    y_prob = rng.uniform(size=300)
    curve = alert_curve(y_true, y_prob, n_points=50)
    recall = np.array(curve["recall"])
    assert np.all(np.diff(recall) >= -1e-12)
    assert recall[-1] == pytest.approx(1.0)
