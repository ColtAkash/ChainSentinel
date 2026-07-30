"""Load, clean and validate the Elliptic Bitcoin dataset into a PyG ``Data`` object.

The three source CSVs are quirky in ways that silently corrupt naive pipelines:

* ``elliptic_txs_features.csv`` ships **without a header row**. Reading it with
  pandas' default ``header=0`` silently consumes the first transaction as column
  names. We sniff the first line and only treat it as a header if it is
  non-numeric.
* The feature file has 167 columns: ``txId``, ``time_step`` and 165 further
  features. The Elliptic paper describes "166 features", counting the time step
  itself as the first of the 94 "local" features. Excluding the time step leaves
  93 local features (indices 0-92) and 72 aggregated features (indices 93-164).
* ``txId`` values are large integers, not row indices, so every id must be
  remapped into a contiguous ``0..N-1`` node index before building ``edge_index``.

Neither ``txId`` nor ``time_step`` is placed into ``x``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .config import Config
from .utils import get_logger

logger = get_logger(__name__)

N_FEATURE_COLUMNS = 165
N_LOCAL_FEATURES = 93          # paper's "local" block, excluding the time step
N_AGGREGATED_FEATURES = 72     # paper's "aggregated" block

LABEL_MAP = {"1": 1, "2": 0, "unknown": -1}
ILLICIT, LICIT, UNKNOWN = 1, 0, -1


@dataclass
class ValidationReport:
    """Every integrity number the blueprint asks us to print, in one object."""

    stats: dict[str, Any] = field(default_factory=dict)
    cleaning_actions: list[str] = field(default_factory=list)

    def add(self, key: str, value: Any) -> None:
        self.stats[key] = value

    def action(self, message: str) -> None:
        self.cleaning_actions.append(message)
        logger.warning("CLEANING: %s", message)

    def as_dict(self) -> dict[str, Any]:
        return {"stats": self.stats, "cleaning_actions": self.cleaning_actions}


def _file_has_header(path: Path) -> bool:
    """Return True when the first line looks like column names rather than data."""
    with open(path, "r", encoding="utf-8") as fh:
        first = fh.readline().split(",")[0].strip().strip('"')
    try:
        int(first)
    except ValueError:
        return True
    return False


def load_features(path: Path, report: ValidationReport) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the feature CSV and return ``(tx_ids, time_steps, features)``."""
    has_header = _file_has_header(path)
    report.add("features_file_has_header", has_header)
    logger.info("Reading features from %s (header detected: %s)", path.name, has_header)

    n_cols = 2 + N_FEATURE_COLUMNS
    dtype = {0: np.int64, 1: np.int64}
    dtype.update({i: np.float32 for i in range(2, n_cols)})

    df = pd.read_csv(
        path,
        header=0 if has_header else None,
        names=range(n_cols),
        dtype=dtype,
        low_memory=False,
    )

    if df.shape[1] != n_cols:
        raise ValueError(
            f"Expected {n_cols} columns in {path.name} (txId + time_step + "
            f"{N_FEATURE_COLUMNS} features), found {df.shape[1]}."
        )
    report.add("feature_rows_raw", int(df.shape[0]))
    report.add("feature_columns", int(df.shape[1]))

    # --- duplicate transactions -------------------------------------------------
    n_dup = int(df[0].duplicated().sum())
    report.add("duplicate_tx_ids_in_features", n_dup)
    if n_dup:
        df = df.drop_duplicates(subset=0, keep="first")
        report.action(f"Dropped {n_dup} duplicate txId rows from the feature table (kept first).")

    # copy() because pandas may hand back a read-only view under copy-on-write,
    # which torch.from_numpy cannot wrap safely.
    tx_ids = df[0].to_numpy(dtype=np.int64).copy()
    time_steps = df[1].to_numpy(dtype=np.int64).copy()
    features = np.ascontiguousarray(df.iloc[:, 2:].to_numpy(dtype=np.float32))
    del df

    # --- non-finite values ------------------------------------------------------
    nan_mask = np.isnan(features)
    inf_mask = np.isinf(features)
    n_nan, n_inf = int(nan_mask.sum()), int(inf_mask.sum())
    report.add("feature_nan_count", n_nan)
    report.add("feature_inf_count", n_inf)

    if n_nan or n_inf:
        bad = nan_mask | inf_mask
        bad_cols = np.unique(np.where(bad)[1]).tolist()
        features[inf_mask] = np.nan
        medians = np.nanmedian(features, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        idx = np.where(np.isnan(features))
        features[idx] = medians[idx[1]].astype(np.float32)
        report.action(
            f"Imputed {n_nan} NaN and {n_inf} infinite feature values with the "
            f"column median across {len(bad_cols)} affected column(s): {bad_cols[:20]}."
        )

    # --- degenerate columns (reported, not removed) -----------------------------
    col_std = features.std(axis=0)
    constant_cols = np.where(col_std == 0)[0].tolist()
    report.add("constant_feature_columns", constant_cols)
    report.add("feature_value_min", float(features.min()))
    report.add("feature_value_max", float(features.max()))

    # --- time step sanity -------------------------------------------------------
    report.add("time_step_min", int(time_steps.min()))
    report.add("time_step_max", int(time_steps.max()))
    report.add("n_time_steps", int(np.unique(time_steps).size))

    logger.info(
        "Features: %d transactions x %d features, time steps %d-%d",
        features.shape[0], features.shape[1], time_steps.min(), time_steps.max(),
    )
    return tx_ids, time_steps, features


def load_labels(
    path: Path, tx_to_idx: dict[int, int], n_nodes: int, report: ValidationReport
) -> np.ndarray:
    """Read the class CSV and return an ``int64`` label vector aligned to node index."""
    logger.info("Reading labels from %s", path.name)
    df = pd.read_csv(path, dtype={"txId": np.int64, "class": str})

    expected = {"txId", "class"}
    if not expected.issubset(df.columns):
        raise ValueError(f"{path.name} must contain columns {expected}, found {list(df.columns)}")

    raw_values = set(df["class"].unique())
    unexpected = raw_values - set(LABEL_MAP)
    report.add("label_raw_values", sorted(raw_values))
    if unexpected:
        raise ValueError(f"Unexpected class values in {path.name}: {sorted(unexpected)}")

    n_dup = int(df["txId"].duplicated().sum())
    report.add("duplicate_tx_ids_in_classes", n_dup)
    if n_dup:
        df = df.drop_duplicates(subset="txId", keep="first")
        report.action(f"Dropped {n_dup} duplicate txId rows from the class table (kept first).")

    # Transactions that have a label but no feature row cannot be nodes.
    known_mask = df["txId"].isin(tx_to_idx)
    n_orphan_labels = int((~known_mask).sum())
    report.add("labels_without_features", n_orphan_labels)
    if n_orphan_labels:
        df = df[known_mask]
        report.action(f"Ignored {n_orphan_labels} label rows whose txId has no feature row.")

    # Default to UNKNOWN so feature rows missing from the class file stay in the graph.
    labels = np.full(n_nodes, UNKNOWN, dtype=np.int64)
    positions = df["txId"].map(tx_to_idx).to_numpy(dtype=np.int64)
    labels[positions] = df["class"].map(LABEL_MAP).to_numpy(dtype=np.int64)

    n_missing = n_nodes - len(positions)
    report.add("features_without_label_row", int(n_missing))
    if n_missing:
        report.action(f"{n_missing} feature rows had no entry in the class file; treated as unknown.")

    report.add("n_illicit", int((labels == ILLICIT).sum()))
    report.add("n_licit", int((labels == LICIT).sum()))
    report.add("n_unknown", int((labels == UNKNOWN).sum()))
    report.add("n_labelled", int((labels != UNKNOWN).sum()))
    report.add(
        "illicit_share_of_labelled",
        float((labels == ILLICIT).sum() / max((labels != UNKNOWN).sum(), 1)),
    )

    logger.info(
        "Labels: %d illicit, %d licit, %d unknown",
        report.stats["n_illicit"], report.stats["n_licit"], report.stats["n_unknown"],
    )
    return labels


def load_edges(
    path: Path, tx_to_idx: dict[int, int], n_nodes: int, report: ValidationReport
) -> np.ndarray:
    """Read the edge list, remap to node indices and return a ``(2, E)`` array."""
    logger.info("Reading edges from %s", path.name)
    df = pd.read_csv(path, dtype={"txId1": np.int64, "txId2": np.int64})

    expected = {"txId1", "txId2"}
    if not expected.issubset(df.columns):
        raise ValueError(f"{path.name} must contain columns {expected}, found {list(df.columns)}")
    report.add("edge_rows_raw", int(df.shape[0]))

    # --- edges pointing at transactions we have no features for ------------------
    valid = df["txId1"].isin(tx_to_idx) & df["txId2"].isin(tx_to_idx)
    n_invalid = int((~valid).sum())
    report.add("invalid_edges", n_invalid)
    if n_invalid:
        df = df[valid]
        report.action(f"Dropped {n_invalid} edges referencing a txId with no feature row.")

    src = df["txId1"].map(tx_to_idx).to_numpy(dtype=np.int64)
    dst = df["txId2"].map(tx_to_idx).to_numpy(dtype=np.int64)
    del df

    # --- self loops --------------------------------------------------------------
    self_loop_mask = src == dst
    n_self_loops = int(self_loop_mask.sum())
    report.add("self_loops", n_self_loops)
    if n_self_loops:
        keep = ~self_loop_mask
        src, dst = src[keep], dst[keep]
        report.action(f"Dropped {n_self_loops} self-loop edges.")

    # --- duplicate directed edges -------------------------------------------------
    # Encode each directed pair as a single int64 key; n_nodes**2 stays well inside
    # the int64 range for this dataset.
    keys = src * np.int64(n_nodes) + dst
    unique_keys, first_pos = np.unique(keys, return_index=True)
    n_duplicates = int(keys.size - unique_keys.size)
    report.add("duplicate_edges", n_duplicates)
    if n_duplicates:
        first_pos.sort()
        src, dst = src[first_pos], dst[first_pos]
        keys = src * np.int64(n_nodes) + dst
        report.action(f"Dropped {n_duplicates} duplicate directed edges.")

    # --- reciprocity: how undirected is this graph already? ----------------------
    reverse_keys = dst * np.int64(n_nodes) + src
    n_reciprocal = int(np.isin(reverse_keys, keys).sum())
    report.add("reciprocal_edge_endpoints", n_reciprocal)

    edge_index = np.vstack([src, dst])
    report.add("n_edges", int(edge_index.shape[1]))
    logger.info("Edges: %d directed edges retained", edge_index.shape[1])
    return edge_index


def check_cross_temporal_edges(
    edge_index: np.ndarray, time_steps: np.ndarray, report: ValidationReport
) -> None:
    """Step 2.5 - quantify edges that span time steps.

    This underpins the temporal methodology: if edges never cross time steps, a
    test-time node can only ever aggregate from contemporaneous neighbours.
    """
    src_t = time_steps[edge_index[0]]
    dst_t = time_steps[edge_index[1]]
    delta = dst_t - src_t

    n_cross = int((delta != 0).sum())
    report.add("cross_temporal_edges", n_cross)
    report.add("cross_temporal_edge_share", float(n_cross / max(edge_index.shape[1], 1)))
    report.add("edge_time_delta_min", int(delta.min()) if delta.size else 0)
    report.add("edge_time_delta_max", int(delta.max()) if delta.size else 0)
    report.add("backward_edges_dst_earlier", int((delta < 0).sum()))
    report.add("forward_edges_dst_later", int((delta > 0).sum()))
    logger.info(
        "Cross-temporal edges: %d of %d (%.4f%%)",
        n_cross, edge_index.shape[1], 100 * n_cross / max(edge_index.shape[1], 1),
    )


def build_data(cfg: Config) -> tuple[Data, ValidationReport]:
    """Build the validated PyG ``Data`` object from the three raw CSVs."""
    raw_dir = Path(cfg.paths["raw_dir"])
    report = ValidationReport()

    features_path = raw_dir / "elliptic_txs_features.csv"
    classes_path = raw_dir / "elliptic_txs_classes.csv"
    edges_path = raw_dir / "elliptic_txs_edgelist.csv"
    for path in (features_path, classes_path, edges_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required dataset file: {path}")

    tx_ids, time_steps, features = load_features(features_path, report)
    n_nodes = tx_ids.shape[0]

    # Contiguous id mapping, plus the reverse mapping the API and demo need.
    tx_to_idx = {int(t): i for i, t in enumerate(tx_ids)}
    report.add("n_nodes", n_nodes)

    labels = load_labels(classes_path, tx_to_idx, n_nodes, report)
    edge_index = load_edges(edges_path, tx_to_idx, n_nodes, report)
    check_cross_temporal_edges(edge_index, time_steps, report)

    if edge_index.size and (edge_index.max() >= n_nodes or edge_index.min() < 0):
        raise ValueError("edge_index contains out-of-range node indices after remapping.")

    data = Data(
        x=torch.from_numpy(features),
        edge_index=torch.from_numpy(edge_index).contiguous(),
        y=torch.from_numpy(labels),
    )
    data.time_step = torch.from_numpy(time_steps)
    data.tx_id = torch.from_numpy(tx_ids)
    data.num_nodes = n_nodes

    # Feature-block provenance, documented rather than invented.
    data.feature_block = ["local"] * N_LOCAL_FEATURES + ["aggregated"] * N_AGGREGATED_FEATURES
    report.add("n_local_features", N_LOCAL_FEATURES)
    report.add("n_aggregated_features", N_AGGREGATED_FEATURES)
    report.add("feature_dim", int(features.shape[1]))
    report.add("nodes_per_time_step", {int(t): int(c) for t, c in zip(*np.unique(time_steps, return_counts=True))})

    data.validate(raise_on_error=True)
    return data, report


def save_processed(data: Data, cfg: Config) -> Path:
    """Persist the graph to ``data/processed/elliptic_pyg.pt``."""
    out_dir = Path(cfg.paths["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "elliptic_pyg.pt"
    torch.save(data, path)
    logger.info("Saved processed graph to %s", path)
    return path


def load_processed(cfg: Config) -> Data:
    """Load the processed graph.

    ``weights_only=False`` is required because we serialise a PyG ``Data``
    object rather than a bare state dict; the file is produced by this project.
    """
    path = Path(cfg.paths["processed_dir"]) / "elliptic_pyg.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/02_load_elliptic.py first."
        )
    return torch.load(path, weights_only=False)


def id_maps(data: Data) -> tuple[dict[int, int], dict[int, int]]:
    """Return ``(tx_id -> node_index, node_index -> tx_id)``."""
    tx = data.tx_id.tolist()
    return {t: i for i, t in enumerate(tx)}, dict(enumerate(tx))
