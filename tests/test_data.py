"""Data integrity tests (blueprint Step 17 - Data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_loader import (
    ILLICIT,
    LICIT,
    N_AGGREGATED_FEATURES,
    N_FEATURE_COLUMNS,
    N_LOCAL_FEATURES,
    UNKNOWN,
    _file_has_header,
)


def test_label_constants_are_distinct():
    assert {ILLICIT, LICIT, UNKNOWN} == {1, 0, -1}


def test_feature_block_sizes_sum_to_feature_dim():
    assert N_LOCAL_FEATURES + N_AGGREGATED_FEATURES == N_FEATURE_COLUMNS


def test_header_sniffer_detects_headerless_numeric_file(tmp_path: Path):
    headerless = tmp_path / "headerless.csv"
    headerless.write_text("230425980,1,0.5,0.25\n5530458,1,0.1,0.2\n", encoding="utf-8")
    assert _file_has_header(headerless) is False

    with_header = tmp_path / "with_header.csv"
    with_header.write_text("txId,class\n230425980,unknown\n", encoding="utf-8")
    assert _file_has_header(with_header) is True


# --- tests against the real processed graph --------------------------------------

def test_graph_shape_is_consistent(real_data):
    n = real_data.num_nodes
    assert real_data.x.shape == (n, N_FEATURE_COLUMNS)
    assert real_data.y.shape == (n,)
    assert real_data.time_step.shape == (n,)
    assert real_data.tx_id.shape == (n,)
    assert real_data.edge_index.shape[0] == 2


def test_no_nan_or_inf_in_features(real_data):
    assert torch.isfinite(real_data.x).all(), "feature matrix contains NaN or inf"


def test_labels_only_take_expected_values(real_data):
    assert set(torch.unique(real_data.y).tolist()) <= {ILLICIT, LICIT, UNKNOWN}


def test_edge_indices_are_within_range(real_data):
    assert int(real_data.edge_index.min()) >= 0
    assert int(real_data.edge_index.max()) < real_data.num_nodes


def test_no_self_loops(real_data):
    src, dst = real_data.edge_index
    assert int((src == dst).sum()) == 0


def test_no_duplicate_edges(real_data):
    src, dst = real_data.edge_index
    keys = src.to(torch.int64) * real_data.num_nodes + dst.to(torch.int64)
    assert torch.unique(keys).numel() == keys.numel()


def test_tx_ids_are_unique(real_data):
    assert torch.unique(real_data.tx_id).numel() == real_data.num_nodes


def test_unknown_nodes_are_retained_in_the_graph(real_data):
    """The blueprint forbids dropping unknown-labelled nodes from the graph."""
    n_unknown = int((real_data.y == UNKNOWN).sum())
    assert n_unknown > 0
    assert n_unknown + int((real_data.y != UNKNOWN).sum()) == real_data.num_nodes


def test_time_steps_cover_the_expected_range(real_data):
    assert int(real_data.time_step.min()) == 1
    assert int(real_data.time_step.max()) == 49


def test_txid_and_timestep_are_not_inside_the_feature_matrix(real_data):
    """``x`` must not contain the raw txId or time step as a column."""
    tx = real_data.tx_id.to(torch.float32)
    steps = real_data.time_step.to(torch.float32)
    for col in range(real_data.x.shape[1]):
        column = real_data.x[:, col]
        assert not torch.equal(column, tx), f"column {col} is the raw txId"
        assert not torch.equal(column, steps), f"column {col} is the raw time step"


def test_edges_never_cross_time_steps(real_data):
    """Elliptic edges are intra-timestep; this underpins the temporal claims."""
    src_t = real_data.time_step[real_data.edge_index[0]]
    dst_t = real_data.time_step[real_data.edge_index[1]]
    assert int((src_t != dst_t).sum()) == 0
