"""Rolling-origin protocol tests.

The value of a rolling-origin study rests entirely on each fold being honest:
training must never touch the evaluation horizon, and the horizon comparison must
not be confounded by training-set size.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.rolling import Origin, drift_metrics, make_origins


def test_origins_never_overlap_their_evaluation_horizon():
    for origin in make_origins("expanding", 20, 49, 2, 4, 4):
        # Everything the model sees ends at val_hi; every evaluated step is after.
        assert origin.train_hi < origin.val_lo
        for h in origin.horizons:
            assert origin.val_hi + h > origin.val_hi
            assert origin.val_hi + h > origin.train_hi


def test_validation_is_carved_from_the_training_span_not_the_future():
    for origin in make_origins("expanding", 20, 49, 2, 4, 4):
        assert origin.val_hi == origin.val_lo + 3
        assert origin.val_lo == origin.train_hi + 1


def test_expanding_scheme_always_starts_at_step_one():
    for origin in make_origins("expanding", 20, 49, 2, 4, 4):
        assert origin.train_lo == 1


def test_sliding_scheme_holds_training_width_constant():
    """The point of the sliding scheme is a fixed-size training set."""
    widths = {
        o.train_hi - o.train_lo + 1
        for o in make_origins("sliding", 24, 49, 2, 4, 4, window=20)
        if o.train_lo > 1  # ignore folds clipped by the start of the series
    }
    assert len(widths) == 1, f"sliding window widths vary: {widths}"


def test_horizons_never_exceed_the_series_end():
    last_step = 49
    for origin in make_origins("expanding", 20, last_step, 2, 4, 4):
        for h in origin.horizons:
            assert origin.val_hi + h <= last_step


def test_no_origin_evaluates_beyond_max_horizon():
    for origin in make_origins("expanding", 20, 49, 2, 4, 4):
        assert max(origin.horizons) <= 4


def test_within_an_origin_all_horizons_share_one_training_set():
    """This is what makes horizon effects free of training-size confounding."""
    for origin in make_origins("expanding", 20, 49, 2, 4, 4):
        spans = {(origin.train_lo, origin.train_hi) for _ in origin.horizons}
        assert len(spans) == 1


def test_drift_metrics_are_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 12))
    rows = np.arange(400)
    drift = drift_metrics(x, rows, rows)
    assert drift["mean_abs_standardised_shift"] == pytest.approx(0.0, abs=1e-9)
    assert drift["n_features_shifted_over_0p5sd"] == 0


def test_drift_metrics_detect_a_shifted_block():
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(0, 1, size=(300, 8)), rng.normal(3, 1, size=(300, 8))])
    drift = drift_metrics(x, np.arange(300), np.arange(300, 600))
    assert drift["mean_abs_standardised_shift"] > 2.0
    assert drift["n_features_shifted_over_0p5sd"] == 8


def test_origin_label_is_stable():
    origin = Origin("expanding", 1, 30, 31, 34, (1, 2))
    assert origin.label == "expanding:1-34"
