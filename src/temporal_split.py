"""Strict temporal split, leakage checks and leak-free feature standardisation.

The deployment problem being simulated is *train on the past, score the future*.
A node joins a mask only when both conditions hold:

1. its ``time_step`` falls inside that period, and
2. its label is known (unknown-labelled nodes stay in the graph but never
   contribute to loss or to labelled metrics).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from .config import Config
from .data_loader import UNKNOWN
from .utils import get_logger

logger = get_logger(__name__)

SPLITS = ("train", "val", "test")


def build_masks(data: Data, cfg: Config) -> Data:
    """Attach ``train_mask``/``val_mask``/``test_mask`` (and period masks) to ``data``."""
    time_step = data.time_step
    labelled = data.y != UNKNOWN

    for name in SPLITS:
        lo, hi = cfg.split[name]
        in_period = (time_step >= lo) & (time_step <= hi)
        # Period mask ignores labels - used for graph diagnostics and inference.
        data[f"{name}_period_mask"] = in_period
        # Supervised mask additionally requires a known label.
        data[f"{name}_mask"] = in_period & labelled
        logger.info(
            "%-5s steps %2d-%2d | %6d nodes in period | %6d labelled",
            name, lo, hi, int(in_period.sum()), int((in_period & labelled).sum()),
        )
    return data


def print_mask_stats(data: Data) -> dict[str, dict[str, Any]]:
    """Log the exact class distribution per split, and assert the masks are sound.

    PR-AUC is only interpretable against the prevalence of the split it was
    computed on, so this runs before training and before any metric is read.
    """
    stats: dict[str, dict[str, Any]] = {}
    for name in SPLITS:
        mask = data[f"{name}_mask"]
        y = data.y[mask].cpu().numpy()
        if y.size == 0:
            raise AssertionError(f"{name} mask selects no nodes")

        illicit = int((y == 1).sum())
        licit = int((y == 0).sum())
        assert not (y == UNKNOWN).any(), f"{name} contains unknown labels"
        assert illicit + licit == y.size, f"{name} contains labels outside {{0, 1}}"

        logger.info(
            "%-5s: n=%6d  licit=%6d  illicit=%5d  illicit_rate=%.4f%%",
            name, y.size, licit, illicit, 100 * illicit / y.size,
        )
        stats[name] = {
            "n": int(y.size),
            "n_licit": licit,
            "n_illicit": illicit,
            "illicit_rate": float(illicit / y.size),
        }

    assert not torch.any(data.train_mask & data.val_mask), "train/val masks overlap"
    assert not torch.any(data.train_mask & data.test_mask), "train/test masks overlap"
    assert not torch.any(data.val_mask & data.test_mask), "val/test masks overlap"
    return stats


def check_index_alignment(data: Data, n_preview: int = 20) -> None:
    """Assert features/labels/time steps/tx ids are all indexed by the same node id.

    Every per-node tensor must share ``num_nodes`` as its leading dimension; if
    any one of them were permuted relative to the others, predictions would be
    scored against the wrong rows.
    """
    n = data.num_nodes
    for attr in ("x", "y", "time_step", "tx_id", "train_mask", "val_mask", "test_mask"):
        size = data[attr].size(0)
        assert size == n, f"data.{attr} has leading dim {size}, expected num_nodes={n}"

    test_indices = torch.where(data.test_mask)[0].cpu().numpy()
    logger.info("Node index alignment - first %d test nodes:", n_preview)
    for idx in test_indices[:n_preview]:
        logger.info(
            "  idx=%-6d | txId=%-12d | time=%2d | label=%d",
            int(idx), int(data.tx_id[idx]), int(data.time_step[idx]), int(data.y[idx]),
        )


def run_leakage_checks(data: Data, cfg: Config) -> dict[str, Any]:
    """Assert the split is sound. Raises ``AssertionError`` on any violation."""
    checks: dict[str, Any] = {}
    masks = {name: data[f"{name}_mask"] for name in SPLITS}

    # 1. Mutual exclusivity.
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            overlap = int((masks[a] & masks[b]).sum())
            checks[f"overlap_{a}_{b}"] = overlap
            assert overlap == 0, f"{a} and {b} masks overlap on {overlap} nodes"

    # 2. No unknown labels anywhere in the supervised masks.
    for name, mask in masks.items():
        n_unknown = int((data.y[mask] == UNKNOWN).sum())
        checks[f"unknown_in_{name}"] = n_unknown
        assert n_unknown == 0, f"{name} mask contains {n_unknown} unknown-labelled nodes"

    # 3. Every masked node sits inside its declared period.
    for name, mask in masks.items():
        lo, hi = cfg.split[name]
        steps = data.time_step[mask]
        assert steps.numel() == 0 or (steps.min() >= lo and steps.max() <= hi), (
            f"{name} mask contains nodes outside time steps {lo}-{hi}"
        )
        checks[f"{name}_time_range"] = [int(steps.min()), int(steps.max())]

    # 4. Periods tile the labelled data without gaps or double counting.
    union = masks["train"] | masks["val"] | masks["test"]
    labelled = data.y != UNKNOWN
    checks["labelled_nodes"] = int(labelled.sum())
    checks["labelled_nodes_covered_by_splits"] = int(union.sum())
    checks["labelled_nodes_outside_splits"] = int((labelled & ~union).sum())

    # 5. Temporal ordering: train strictly precedes val, which precedes test.
    train_hi, val_lo = cfg.split["train"][1], cfg.split["val"][0]
    val_hi, test_lo = cfg.split["val"][1], cfg.split["test"][0]
    assert train_hi < val_lo, "train period must end before validation begins"
    assert val_hi < test_lo, "validation period must end before test begins"
    checks["temporal_ordering_ok"] = True

    logger.info("All leakage checks passed.")
    return checks


def graph_connectivity_report(data: Data, cfg: Config) -> dict[str, Any]:
    """Describe what neighbourhood information a test node can actually see.

    We deliberately do *not* delete valid historical edges. This report documents
    how much cross-period information exists so the methodology is auditable.
    """
    src, dst = data.edge_index
    period_of = torch.full((data.num_nodes,), -1, dtype=torch.long)
    for i, name in enumerate(SPLITS):
        period_of[data[f"{name}_period_mask"]] = i

    src_period, dst_period = period_of[src], period_of[dst]
    report: dict[str, Any] = {"edges_total": int(data.edge_index.size(1))}

    for i, a in enumerate(SPLITS):
        for j, b in enumerate(SPLITS):
            count = int(((src_period == i) & (dst_period == j)).sum())
            report[f"edges_{a}_to_{b}"] = count

    # The operationally important quantity: can a test node aggregate from the past?
    test_incoming_from_past = int(
        ((dst_period == 2) & ((src_period == 0) | (src_period == 1))).sum()
    )
    report["edges_into_test_from_train_or_val"] = test_incoming_from_past
    report["future_information_into_train"] = int(
        ((dst_period == 0) & (src_period > 0)).sum()
    )
    return report


def split_statistics(data: Data, cfg: Config) -> dict[str, Any]:
    """Class counts, illicit share and per-timestep node counts for each split."""
    stats: dict[str, Any] = {"splits": {}}
    for name in SPLITS:
        mask = data[f"{name}_mask"]
        y = data.y[mask]
        n_illicit = int((y == 1).sum())
        n_licit = int((y == 0).sum())
        total = n_illicit + n_licit
        lo, hi = cfg.split[name]
        stats["splits"][name] = {
            "time_steps": [lo, hi],
            "n_labelled": total,
            "n_illicit": n_illicit,
            "n_licit": n_licit,
            "illicit_pct": round(100 * n_illicit / total, 4) if total else 0.0,
            "n_in_period_all_nodes": int(data[f"{name}_period_mask"].sum()),
            "n_unknown_in_period": int(
                (data[f"{name}_period_mask"] & (data.y == UNKNOWN)).sum()
            ),
        }

    per_step = {}
    for t in range(int(data.time_step.min()), int(data.time_step.max()) + 1):
        sel = data.time_step == t
        y = data.y[sel]
        per_step[t] = {
            "n_nodes": int(sel.sum()),
            "n_illicit": int((y == 1).sum()),
            "n_licit": int((y == 0).sum()),
            "n_unknown": int((y == UNKNOWN).sum()),
        }
    stats["per_time_step"] = per_step
    return stats


def class_weights(data: Data, device: torch.device | None = None) -> Tensor:
    """Inverse-frequency class weights computed on the **training** split only."""
    y = data.y[data.train_mask]
    counts = torch.bincount(y, minlength=2).float()
    weights = counts.sum() / (2.0 * counts.clamp(min=1))
    return weights.to(device) if device is not None else weights


def standardize_features(data: Data, eps: float = 1e-8) -> Tensor:
    """Z-score features using statistics from **training nodes only**.

    Fitting the scaler on the full graph would leak future distribution
    information into training, so the mean/std come from ``train_mask`` and are
    then applied to every node.
    """
    x = data.x
    train_x = x[data.train_mask]
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, unbiased=False, keepdim=True).clamp(min=eps)
    return (x - mean) / std
