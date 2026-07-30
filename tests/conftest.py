"""Shared pytest fixtures.

Tests that need the real processed graph are skipped when it has not been built,
so the suite stays runnable on a fresh clone without the dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.data_loader import load_processed  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def real_data(cfg):
    try:
        data = load_processed(cfg)
    except FileNotFoundError:
        pytest.skip("Processed graph not built; run scripts/02 and 03 first.")
    if not hasattr(data, "train_mask"):
        pytest.skip("Masks not built; run scripts/03_temporal_split.py first.")
    return data


@pytest.fixture
def toy_graph() -> Data:
    """A tiny hand-built graph with known properties, for logic tests.

    10 nodes across 3 time steps; node 9 is deliberately unknown-labelled.
    """
    x = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    edge_index = torch.tensor(
        [[0, 1, 2, 4, 5, 7, 8],
         [1, 2, 0, 5, 4, 8, 7]], dtype=torch.long
    )
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, -1], dtype=torch.long)
    time_step = torch.tensor([1, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.time_step = time_step
    data.tx_id = torch.arange(1000, 1010, dtype=torch.long)
    data.num_nodes = 10
    return data


@pytest.fixture
def toy_cfg(cfg):
    """Config with split boundaries matching :func:`toy_graph`."""
    import copy

    toy = copy.deepcopy(dict(cfg))
    toy["split"] = {"train": [1, 1], "val": [2, 2], "test": [3, 3]}
    from src.config import Config

    return Config(toy)


@pytest.fixture(scope="session")
def api_client():
    """FastAPI test client, skipped when serving artefacts are absent."""
    from fastapi.testclient import TestClient

    try:
        from app.api import create_app
        from app.inference import get_store

        get_store()
    except FileNotFoundError:
        pytest.skip("Serving artefacts not built; run scripts/10_export_predictions.py first.")
    return TestClient(create_app())


@pytest.fixture
def rng():
    return np.random.default_rng(0)
