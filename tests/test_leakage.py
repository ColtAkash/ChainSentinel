"""Regression tests pinning the leakage-audit invariants.

These exist so that a future refactor cannot silently reintroduce the failure
modes that would explain the validation -> test gap as an artifact rather than
as genuine drift. See scripts/11_leakage_audit.py and results/summary.md §5b.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src.temporal_split import standardize_features


@pytest.fixture(scope="module")
def arrays(real_data):
    xs = standardize_features(real_data).numpy()
    return {
        "xs": xs,
        "x_raw": real_data.x.numpy(),
        "y": real_data.y.numpy(),
        "train": np.where(real_data.train_mask.numpy())[0],
        "val": np.where(real_data.val_mask.numpy())[0],
        "test": np.where(real_data.test_mask.numpy())[0],
    }


def test_scaler_is_fitted_on_training_nodes_only(arrays):
    """Train stats must be exactly (0, 1); val/test must NOT be centred.

    If the scaler were fitted on the full graph, the validation mean would also
    sit at ~0 and future distribution information would have leaked into training.
    """
    xs, train, val = arrays["xs"], arrays["train"], arrays["val"]
    assert abs(float(xs[train].mean())) < 1e-4
    assert abs(float(xs[train].std()) - 1.0) < 1e-3
    assert abs(float(xs[val].mean())) > 1e-3, "validation appears to have been fitted"


def test_no_training_feature_rows_appear_in_val_or_test(arrays):
    """Exact duplicate rows across periods would let memorisation masquerade as skill."""
    x_raw = arrays["x_raw"]

    def keys(idx):
        block = np.ascontiguousarray(x_raw[idx]).view(np.uint8).reshape(len(idx), -1)
        return set(map(bytes, block))

    train_keys = keys(arrays["train"])
    assert len(train_keys & keys(arrays["val"])) == 0
    assert len(train_keys & keys(arrays["test"])) == 0


def test_shuffled_training_labels_destroy_validation_performance(arrays):
    """The control that distinguishes real signal from a pipeline artifact."""
    xs, y = arrays["xs"], arrays["y"]
    train, val = arrays["train"], arrays["val"]

    y_shuffled = y.copy()
    perm = np.random.default_rng(1).permutation(len(train))
    y_shuffled[train] = y[train][perm]

    model = RandomForestClassifier(
        n_estimators=60, class_weight="balanced", n_jobs=-1, random_state=0
    )
    model.fit(xs[train], y_shuffled[train])
    shuffled_pr_auc = average_precision_score(y[val], model.predict_proba(xs[val])[:, 1])

    prevalence = float(y[val].mean())
    assert shuffled_pr_auc < 3 * prevalence, (
        f"shuffled-label model scored {shuffled_pr_auc:.4f} on validation "
        f"(prevalence {prevalence:.4f}) - performance is not coming from the labels"
    )


def test_test_window_is_learnable_with_contemporaneous_labels(arrays):
    """Oracle control: the test period is separable, the transfer is what fails.

    This is what makes 'concept drift' the right diagnosis rather than
    'the test window is noise'.
    """
    xs, y, test = arrays["xs"], arrays["y"], arrays["test"]
    order = np.random.default_rng(2).permutation(len(test))
    half = len(test) // 2
    a, b = test[order[:half]], test[order[half:]]

    model = RandomForestClassifier(
        n_estimators=60, class_weight="balanced", n_jobs=-1, random_state=0
    )
    model.fit(xs[a], y[a])
    oracle = average_precision_score(y[b], model.predict_proba(xs[b])[:, 1])

    assert oracle > 0.5, (
        f"within-test oracle only reached {oracle:.4f}; the test window would be "
        "intrinsically unlearnable and the drift narrative would not hold"
    )


def test_collapse_is_not_explained_by_the_base_rate(arrays):
    """Re-score validation at the test prevalence; it should stay high.

    If PR-AUC fell to test levels purely from subsampling positives, the collapse
    would be arithmetic rather than drift.
    """
    xs, y = arrays["xs"], arrays["y"]
    train, val, test = arrays["train"], arrays["val"], arrays["test"]

    model = RandomForestClassifier(
        n_estimators=60, class_weight="balanced", n_jobs=-1, random_state=0
    )
    model.fit(xs[train], y[train])
    p_val, y_val = model.predict_proba(xs[val])[:, 1], y[val]

    target = float(y[test].mean())
    pos, neg = np.where(y_val == 1)[0], np.where(y_val == 0)[0]
    keep = max(int(round(target * len(neg) / (1 - target))), 1)

    scores = []
    for seed in range(5):
        sel = np.concatenate([
            np.random.default_rng(seed).choice(pos, size=min(keep, len(pos)), replace=False),
            neg,
        ])
        scores.append(average_precision_score(y_val[sel], p_val[sel]))

    rescored = float(np.mean(scores))
    test_pr_auc = average_precision_score(y[test], model.predict_proba(xs[test])[:, 1])
    assert rescored > 5 * test_pr_auc, (
        f"validation at test prevalence ({rescored:.4f}) is not clearly above test "
        f"({test_pr_auc:.4f}); the collapse may be a base-rate effect after all"
    )
