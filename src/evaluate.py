"""Shared evaluation pipeline.

Every model - baseline or GNN - is scored through :func:`evaluate_model`, so the
comparison table cannot drift between model families. The decision threshold is
always chosen on validation and frozen before test metrics are computed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from torch_geometric.data import Data

from .config import Config
from .metrics import (
    alert_curve,
    capacity_analysis,
    curve_points,
    evaluate_predictions,
    precision_recall_f1,
    select_threshold,
)
from .utils import get_logger

logger = get_logger(__name__)


def split_arrays(data: Data, probs: np.ndarray, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_prob)`` for the labelled nodes of one split."""
    mask = data[f"{split}_mask"].numpy()
    return data.y.numpy()[mask], np.asarray(probs)[mask]


def per_timestep_metrics(
    data: Data, probs: np.ndarray, cfg: Config, threshold: float
) -> dict[int, dict[str, float]]:
    """Break test performance down by time step to expose temporal drift."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    lo, hi = cfg.split["test"]
    y_all = data.y.numpy()
    t_all = data.time_step.numpy()
    test_mask = data.test_mask.numpy()
    probs = np.asarray(probs)

    out: dict[int, dict[str, float]] = {}
    for step in range(lo, hi + 1):
        sel = test_mask & (t_all == step)
        n = int(sel.sum())
        if n == 0:
            continue
        y, p = y_all[sel], probs[sel]
        pred = (p >= threshold).astype(int)
        precision, recall, f1 = precision_recall_f1(y, pred)
        both = 0 < int(y.sum()) < n
        out[step] = {
            "n_labelled": n,
            "n_illicit": int(y.sum()),
            "illicit_prevalence": float(y.mean()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
            "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
            "mean_predicted_risk": float(p.mean()),
            "n_alerts": int(pred.sum()),
        }
    return out


def evaluate_model(
    data: Data,
    probs: np.ndarray,
    cfg: Config,
    model_name: str,
    threshold: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one model end to end.

    ``threshold`` is normally left as ``None``, in which case it is selected on
    the validation split using the configured objective. Test labels are only
    ever read after the threshold is fixed.
    """
    y_val, p_val = split_arrays(data, probs, "val")
    y_test, p_test = split_arrays(data, probs, "test")

    if threshold is None:
        selection = select_threshold(y_val, p_val, objective=cfg.eval["threshold_objective"])
        threshold = selection["threshold"]
    else:
        selection = {"threshold": float(threshold), "objective": "provided"}

    k_values = cfg.eval["k_values"]
    test_metrics = evaluate_predictions(
        y_test, p_test, threshold, k_values=k_values,
        calibration_bins=cfg.eval["calibration_bins"],
    )
    val_metrics = evaluate_predictions(
        y_val, p_val, threshold, k_values=k_values,
        calibration_bins=cfg.eval["calibration_bins"],
    )

    record: dict[str, Any] = {
        "model": model_name,
        "threshold_selection": selection,
        "threshold": float(threshold),
        "test": test_metrics,
        "validation": val_metrics,
        "capacity_analysis": capacity_analysis(y_test, p_test, cfg.eval["capacity_fractions"]),
        "per_timestep": per_timestep_metrics(data, probs, cfg, threshold),
        "curves": curve_points(y_test, p_test),
        "alert_curve": alert_curve(y_test, p_test),
    }
    if extra:
        record.update(extra)

    logger.info(
        "%-20s | thr %.4f | test P %.4f R %.4f F1 %.4f | PR-AUC %.4f | ROC-AUC %.4f",
        model_name, threshold, test_metrics["precision"], test_metrics["recall"],
        test_metrics["f1"], test_metrics["pr_auc"], test_metrics["roc_auc"],
    )
    return record


def headline(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten one evaluation record into a single comparison-table row."""
    test = record["test"]
    row = {
        "model": record["model"],
        "threshold": record["threshold"],
        "precision": test["precision"],
        "recall": test["recall"],
        "f1": test["f1"],
        "pr_auc": test["pr_auc"],
        "roc_auc": test["roc_auc"],
        "accuracy": test["accuracy"],
        "brier": test["brier"],
        "ece": test["ece"],
        "n_alerts": test["n_alerts_at_threshold"],
    }
    for k, value in test["precision_at_k"].items():
        row[f"precision_at_{k}"] = value
    for k, value in test["recall_at_k"].items():
        row[f"recall_at_{k}"] = value
    return row


def save_node_predictions(
    data: Data, probs_by_model: dict[str, np.ndarray], cfg: Config, filename: str
) -> Path:
    """Write per-node risk scores for the test period to CSV."""
    test_mask = data.test_mask.numpy()
    frame = pd.DataFrame({
        "node_index": np.where(test_mask)[0],
        "tx_id": data.tx_id.numpy()[test_mask],
        "time_step": data.time_step.numpy()[test_mask],
        "true_label": data.y.numpy()[test_mask],
    })
    for name, probs in probs_by_model.items():
        frame[f"risk_{name}"] = np.asarray(probs)[test_mask]

    out = Path(cfg.paths["results_dir"]) / "predictions" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    logger.info("Wrote %d test predictions to %s", len(frame), out.name)
    return out


def comparison_table(rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> str:
    """Render the model comparison as a GitHub-flavoured markdown table."""
    columns = list(columns or [
        "model", "precision", "recall", "f1", "pr_auc", "roc_auc", "precision_at_1000"
    ])
    header = "| " + " | ".join(c.replace("_", " ").title() for c in columns) + " |"
    align = "|" + "---|" + "---:|" * (len(columns) - 1)

    lines = [header, align]
    for row in rows:
        cells = []
        for col in columns:
            value = row.get(col, "")
            cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
