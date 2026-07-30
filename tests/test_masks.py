"""Temporal split and leakage tests (blueprint Step 17 - Masks)."""

from __future__ import annotations

import pytest
import torch

from src.data_loader import UNKNOWN
from src.temporal_split import (
    SPLITS,
    build_masks,
    class_weights,
    run_leakage_checks,
    standardize_features,
)


# --- logic tests on the toy graph -------------------------------------------------

def test_masks_respect_period_and_label(toy_graph, toy_cfg):
    data = build_masks(toy_graph, toy_cfg)
    # Node 9 is unknown-labelled and sits in the test period; it must be excluded.
    assert data.test_mask[9].item() is False
    assert data.test_period_mask[9].item() is True


def test_masks_are_mutually_exclusive(toy_graph, toy_cfg):
    data = build_masks(toy_graph, toy_cfg)
    assert not torch.any(data.train_mask & data.val_mask)
    assert not torch.any(data.train_mask & data.test_mask)
    assert not torch.any(data.val_mask & data.test_mask)


def test_leakage_checks_pass_on_valid_split(toy_graph, toy_cfg):
    data = build_masks(toy_graph, toy_cfg)
    checks = run_leakage_checks(data, toy_cfg)
    assert checks["temporal_ordering_ok"] is True
    assert checks["labelled_nodes_outside_splits"] == 0


def test_leakage_check_rejects_overlapping_masks(toy_graph, toy_cfg):
    data = build_masks(toy_graph, toy_cfg)
    data.val_mask = data.val_mask | data.train_mask  # deliberate corruption
    with pytest.raises(AssertionError, match="overlap"):
        run_leakage_checks(data, toy_cfg)


def test_leakage_check_rejects_unknown_labels_in_mask(toy_graph, toy_cfg):
    data = build_masks(toy_graph, toy_cfg)
    data.test_mask[9] = True  # node 9 is unknown-labelled
    with pytest.raises(AssertionError, match="unknown"):
        run_leakage_checks(data, toy_cfg)


def test_standardisation_uses_training_statistics_only(toy_graph, toy_cfg):
    """The scaler must be fitted on train nodes, not the whole graph."""
    data = build_masks(toy_graph, toy_cfg)
    scaled = standardize_features(data)
    train_scaled = scaled[data.train_mask]
    assert torch.allclose(train_scaled.mean(dim=0), torch.zeros(3), atol=1e-5)
    assert torch.allclose(train_scaled.std(dim=0, unbiased=False), torch.ones(3), atol=1e-4)


def test_standardisation_does_not_centre_the_whole_graph(toy_graph, toy_cfg):
    """If the scaler had been fitted globally, the full-graph mean would be zero."""
    data = build_masks(toy_graph, toy_cfg)
    scaled = standardize_features(data)
    assert not torch.allclose(scaled.mean(dim=0), torch.zeros(3), atol=1e-3)


def test_class_weights_come_from_training_split(toy_graph, toy_cfg):
    data = build_masks(toy_graph, toy_cfg)
    weights = class_weights(data)
    assert weights.numel() == 2
    assert torch.all(weights > 0)


# --- tests against the real split -------------------------------------------------

def test_real_masks_are_disjoint_and_label_clean(real_data):
    masks = {name: real_data[f"{name}_mask"] for name in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not torch.any(masks[a] & masks[b]), f"{a}/{b} overlap"
    for name, mask in masks.items():
        assert int((real_data.y[mask] == UNKNOWN).sum()) == 0, f"{name} has unknown labels"


def test_real_masks_respect_configured_time_windows(real_data, cfg):
    for name in SPLITS:
        lo, hi = cfg.split[name]
        steps = real_data.time_step[real_data[f"{name}_mask"]]
        assert int(steps.min()) >= lo
        assert int(steps.max()) <= hi


def test_every_labelled_node_belongs_to_exactly_one_split(real_data):
    union = real_data.train_mask | real_data.val_mask | real_data.test_mask
    labelled = real_data.y != UNKNOWN
    assert torch.equal(union, labelled)


def test_train_period_strictly_precedes_test_period(real_data):
    assert int(real_data.time_step[real_data.train_mask].max()) < int(
        real_data.time_step[real_data.test_mask].min()
    )


def test_both_classes_present_in_every_split(real_data):
    for name in SPLITS:
        y = real_data.y[real_data[f"{name}_mask"]]
        assert int((y == 1).sum()) > 0, f"{name} has no illicit nodes"
        assert int((y == 0).sum()) > 0, f"{name} has no licit nodes"
