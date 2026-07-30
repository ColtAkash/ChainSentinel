"""Evaluation metrics focused on the illicit (positive) class.

Accuracy is reported only as a secondary diagnostic; under ~2% illicit
prevalence a trivial all-licit classifier already scores ~98%.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

POSITIVE_LABEL = 1  # illicit


def _as_arrays(y_true: Sequence, y_prob: Sequence) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty set")
    return y_true, y_prob


def _rank_desc(y_prob: np.ndarray) -> np.ndarray:
    """Indices sorted by descending score, ties broken deterministically by index."""
    return np.lexsort((np.arange(y_prob.size), -y_prob))


def precision_at_k(y_true: Sequence, y_prob: Sequence, k: int) -> float:
    """Fraction of the top-``k`` ranked transactions that are truly illicit."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    k = min(int(k), y_true.size)
    if k <= 0:
        return 0.0
    top = _rank_desc(y_prob)[:k]
    return float((y_true[top] == POSITIVE_LABEL).sum() / k)


def recall_at_k(y_true: Sequence, y_prob: Sequence, k: int) -> float:
    """Share of all illicit transactions captured within the top ``k`` alerts."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    n_positive = int((y_true == POSITIVE_LABEL).sum())
    if n_positive == 0:
        return 0.0
    k = min(int(k), y_true.size)
    if k <= 0:
        return 0.0
    top = _rank_desc(y_prob)[:k]
    return float((y_true[top] == POSITIVE_LABEL).sum() / n_positive)


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Positive-class precision, recall and F1 computed from the confusion counts."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return float(precision), float(recall), float(f1)


def select_threshold(
    y_true: Sequence,
    y_prob: Sequence,
    objective: str = "f1",
    target: float | None = None,
) -> dict[str, float]:
    """Choose a decision threshold. **Must only ever be called on validation data.**

    ``objective``:
      * ``"f1"``          - maximise F1.
      * ``"target_recall"``  - cheapest threshold reaching ``target`` recall.
      * ``"target_precision"`` - highest-recall threshold reaching ``target`` precision.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob, pos_label=POSITIVE_LABEL)
    # precision/recall have one more entry than thresholds; drop the trailing point.
    precision, recall = precision[:-1], recall[:-1]
    if thresholds.size == 0:
        return {"threshold": 0.5, "val_precision": 0.0, "val_recall": 0.0, "val_f1": 0.0}

    if objective == "f1":
        denom = precision + recall
        f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
        best = int(np.argmax(f1))
    elif objective == "target_recall":
        if target is None:
            raise ValueError("target must be provided for objective='target_recall'")
        feasible = np.where(recall >= target)[0]
        best = int(feasible[np.argmax(precision[feasible])]) if feasible.size else int(np.argmax(recall))
    elif objective == "target_precision":
        if target is None:
            raise ValueError("target must be provided for objective='target_precision'")
        feasible = np.where(precision >= target)[0]
        best = int(feasible[np.argmax(recall[feasible])]) if feasible.size else int(np.argmax(precision))
    else:
        raise ValueError(f"Unknown threshold objective: {objective}")

    p, r = float(precision[best]), float(recall[best])
    return {
        "threshold": float(thresholds[best]),
        "objective": objective,
        "val_precision": p,
        "val_recall": r,
        "val_f1": float(2 * p * r / (p + r)) if (p + r) else 0.0,
    }


def expected_calibration_error(
    y_true: Sequence, y_prob: Sequence, n_bins: int = 10
) -> tuple[float, dict[str, list[float]]]:
    """Equal-width-bin ECE plus the reliability-diagram data."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    curve = {"bin_center": [], "mean_predicted": [], "observed_frequency": [], "count": []}
    for b in range(n_bins):
        sel = bin_idx == b
        count = int(sel.sum())
        curve["bin_center"].append(float((edges[b] + edges[b + 1]) / 2))
        curve["count"].append(count)
        if count == 0:
            curve["mean_predicted"].append(float("nan"))
            curve["observed_frequency"].append(float("nan"))
            continue
        mean_pred = float(y_prob[sel].mean())
        observed = float((y_true[sel] == POSITIVE_LABEL).mean())
        curve["mean_predicted"].append(mean_pred)
        curve["observed_frequency"].append(observed)
        ece += (count / y_true.size) * abs(observed - mean_pred)
    return float(ece), curve


def evaluate_predictions(
    y_true: Sequence,
    y_prob: Sequence,
    threshold: float,
    k_values: Sequence[int] = (100, 500, 1000),
    calibration_bins: int = 10,
) -> dict[str, Any]:
    """Full metric bundle for one model on one split at a **frozen** threshold."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    precision, recall, f1 = precision_recall_f1(y_true, y_pred)
    n_positive = int((y_true == POSITIVE_LABEL).sum())
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # AUC metrics are undefined when a split contains a single class.
    both_classes = 0 < n_positive < y_true.size
    ece, calibration = expected_calibration_error(y_true, y_prob, calibration_bins)

    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "n_samples": int(y_true.size),
        "n_illicit": n_positive,
        "n_licit": int(y_true.size - n_positive),
        "illicit_prevalence": float(n_positive / y_true.size),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "accuracy": float((y_pred == y_true).mean()),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": ece,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_alerts_at_threshold": int(y_pred.sum()),
        "calibration_curve": calibration,
    }

    metrics["precision_at_k"] = {str(k): precision_at_k(y_true, y_prob, k) for k in k_values}
    metrics["recall_at_k"] = {str(k): recall_at_k(y_true, y_prob, k) for k in k_values}
    return metrics


def capacity_analysis(
    y_true: Sequence, y_prob: Sequence, fractions: Sequence[float]
) -> list[dict[str, Any]]:
    """Operating points expressed as a share of the population an analyst reviews."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * y_true.size)))
        rows.append({
            "capacity_fraction": float(frac),
            "n_alerts": k,
            "precision": precision_at_k(y_true, y_prob, k),
            "recall": recall_at_k(y_true, y_prob, k),
        })
    return rows


def alert_curve(y_true: Sequence, y_prob: Sequence, n_points: int = 200) -> dict[str, list[float]]:
    """Recall (and precision) as a function of how many alerts are reviewed."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    order = _rank_desc(y_prob)
    hits = np.cumsum(y_true[order] == POSITIVE_LABEL)
    n_positive = max(int((y_true == POSITIVE_LABEL).sum()), 1)

    ks = np.unique(np.linspace(1, y_true.size, num=min(n_points, y_true.size)).astype(int))
    return {
        "k": ks.tolist(),
        "recall": (hits[ks - 1] / n_positive).tolist(),
        "precision": (hits[ks - 1] / ks).tolist(),
    }


def curve_points(y_true: Sequence, y_prob: Sequence) -> dict[str, Any]:
    """Raw PR and ROC curve points for plotting."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=POSITIVE_LABEL)
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=POSITIVE_LABEL)
    return {
        "pr": {"precision": precision.tolist(), "recall": recall.tolist()},
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }
