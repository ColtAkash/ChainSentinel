"""Rolling-origin temporal evaluation.

The headline split answers "how does a model trained on 1-34 do on 43-49?".
That is one draw from one regime, so it cannot separate *when* you train from
*how far ahead* you predict. This module re-runs the protocol at many origins.

Two schemes, deliberately different:

* ``expanding`` - train on ``1..origin``. Realistic (you keep all history), but
  training size grows with origin, so "later origin" and "more data" are
  confounded.
* ``sliding``   - train on ``origin-window+1..origin``. Training size is held
  constant, which isolates regime change from data volume.

In both, the horizon is **resolved rather than pooled**: each future step is
scored separately as h = 1, 2, ... steps ahead. Comparing horizons *within* an
origin removes the training-size confound entirely, which is what makes
"performance decays with horizon" a claim rather than an impression.

Validation for threshold selection is always the last ``val_steps`` of the
training span, so no future information is ever used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Data

from .config import Config
from .metrics import precision_at_k, precision_recall_f1, recall_at_k, select_threshold
from .utils import get_logger, set_seed

logger = get_logger(__name__)


@dataclass(frozen=True)
class Origin:
    """One rolling-origin fold."""

    scheme: str
    train_lo: int
    train_hi: int          # inclusive; validation is carved from the tail of this
    val_lo: int
    val_hi: int
    horizons: tuple[int, ...]

    @property
    def label(self) -> str:
        return f"{self.scheme}:{self.train_lo}-{self.val_hi}"


def make_origins(
    scheme: str,
    first_origin: int,
    last_step: int,
    stride: int,
    max_horizon: int,
    val_steps: int,
    window: int | None = None,
) -> Iterator[Origin]:
    """Generate folds. ``origin`` is the last time step visible to the model."""
    for origin in range(first_origin, last_step - max_horizon + 1, stride):
        val_hi = origin
        val_lo = origin - val_steps + 1
        train_hi = val_lo - 1
        train_lo = 1 if scheme == "expanding" else max(1, train_hi - (window or 20) + 1)
        if train_hi - train_lo + 1 < 4:
            continue
        horizons = tuple(h for h in range(1, max_horizon + 1) if origin + h <= last_step)
        if not horizons:
            continue
        yield Origin(scheme, train_lo, train_hi, val_lo, val_hi, horizons)


def _mask(data: Data, lo: int, hi: int, labelled_only: bool = True) -> np.ndarray:
    t = data.time_step.numpy()
    m = (t >= lo) & (t <= hi)
    if labelled_only:
        m &= data.y.numpy() != -1
    return m


def _standardize(x: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    """Fit on the fold's own training rows only - never the whole graph."""
    mu = x[train_rows].mean(axis=0, keepdims=True)
    sd = x[train_rows].std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (x - mu) / sd


def drift_metrics(x: np.ndarray, train_rows: np.ndarray, eval_rows: np.ndarray) -> dict[str, float]:
    """Covariate-shift magnitude between a fold's training and evaluation rows."""
    mu, sd = x[train_rows].mean(0), x[train_rows].std(0) + 1e-9
    shift = np.abs((x[eval_rows].mean(0) - mu) / sd)
    return {
        "mean_abs_standardised_shift": float(shift.mean()),
        "max_abs_standardised_shift": float(shift.max()),
        "n_features_shifted_over_0p5sd": int((shift > 0.5).sum()),
    }


def _score(
    y_true: np.ndarray, prob: np.ndarray, threshold: float, k_values: tuple[int, ...]
) -> dict[str, Any]:
    n_pos = int(y_true.sum())
    both = 0 < n_pos < y_true.size
    precision, recall, f1 = precision_recall_f1(y_true, (prob >= threshold).astype(int))
    out: dict[str, Any] = {
        "n": int(y_true.size),
        "n_illicit": n_pos,
        "prevalence": float(y_true.mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": float(average_precision_score(y_true, prob)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, prob)) if both else float("nan"),
        "mean_predicted_risk": float(prob.mean()),
        # Calibration-in-the-large: predicted mass vs observed mass.
        "calibration_ratio": float(prob.mean() / max(y_true.mean(), 1e-9)),
        "pr_auc_lift_over_random": (
            float(average_precision_score(y_true, prob) / max(y_true.mean(), 1e-9))
            if both else float("nan")
        ),
    }
    for k in k_values:
        if k <= y_true.size:
            out[f"precision_at_{k}"] = precision_at_k(y_true, prob, k)
            out[f"recall_at_{k}"] = recall_at_k(y_true, prob, k)
    return out


def run_origin(
    data: Data,
    cfg: Config,
    origin: Origin,
    models: tuple[str, ...],
    seed: int,
    device: torch.device,
    k_values: tuple[int, ...] = (100, 500),
) -> list[dict[str, Any]]:
    """Train every model on one fold and score each horizon separately."""
    from .models import build_model

    x_raw = data.x.numpy()
    y = data.y.numpy()

    train_m = _mask(data, origin.train_lo, origin.train_hi)
    val_m = _mask(data, origin.val_lo, origin.val_hi)
    train_rows, val_rows = np.where(train_m)[0], np.where(val_m)[0]

    if train_rows.size < 50 or val_rows.size < 20:
        return []
    if len(np.unique(y[train_rows])) < 2 or len(np.unique(y[val_rows])) < 2:
        return []

    xs = _standardize(x_raw, train_rows)
    rows: list[dict[str, Any]] = []

    # In-regime reference: how well does the model do on its *own* validation
    # window? Degradation is measured against this, not against a global number.
    for model_name in models:
        set_seed(seed)
        if model_name == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=200, class_weight="balanced", n_jobs=-1,
                random_state=seed, max_features="sqrt",
            )
            clf.fit(xs[train_rows], y[train_rows])
            prob_all = clf.predict_proba(xs)[:, 1]
        elif model_name == "logistic_regression":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            clf.fit(xs[train_rows], y[train_rows])
            prob_all = clf.predict_proba(xs)[:, 1]
        else:
            prob_all = _train_gnn_fold(
                data, cfg, model_name, xs, train_m, val_m, seed, device
            )

        # Threshold from this fold's validation window only.
        sel = select_threshold(y[val_rows], prob_all[val_rows], "f1")
        threshold = sel["threshold"]
        in_regime = _score(y[val_rows], prob_all[val_rows], threshold, k_values)

        for h in origin.horizons:
            step = origin.val_hi + h
            eval_m = _mask(data, step, step)
            eval_rows = np.where(eval_m)[0]
            if eval_rows.size < 20 or len(np.unique(y[eval_rows])) < 2:
                continue

            scored = _score(y[eval_rows], prob_all[eval_rows], threshold, k_values)
            drift = drift_metrics(x_raw, train_rows, eval_rows)

            rows.append({
                "scheme": origin.scheme,
                "origin": origin.val_hi,
                "train_span": [origin.train_lo, origin.train_hi],
                "val_span": [origin.val_lo, origin.val_hi],
                "n_train": int(train_rows.size),
                "model": model_name,
                "seed": seed,
                "horizon": h,
                "eval_step": step,
                "threshold": threshold,
                "in_regime_pr_auc": in_regime["pr_auc"],
                "in_regime_f1": in_regime["f1"],
                # Degradation relative to this fold's own in-regime performance.
                "pr_auc_retention": (
                    scored["pr_auc"] / in_regime["pr_auc"]
                    if in_regime["pr_auc"] and not np.isnan(scored["pr_auc"]) else float("nan")
                ),
                **{f"eval_{k}": v for k, v in scored.items()},
                **{f"drift_{k}": v for k, v in drift.items()},
            })

    return rows


def _train_gnn_fold(
    data: Data,
    cfg: Config,
    model_name: str,
    xs: np.ndarray,
    train_m: np.ndarray,
    val_m: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = 120,
) -> np.ndarray:
    """Compact GNN training loop for one fold, selected on fold validation PR-AUC."""
    import copy

    import torch.nn.functional as F

    from .models import build_model

    set_seed(seed)
    x = torch.from_numpy(xs).to(device)
    edge_index = data.edge_index.to(device)
    y_t = data.y.to(device)
    tr = torch.from_numpy(train_m).to(device)
    va = torch.from_numpy(val_m).to(device)

    counts = torch.bincount(y_t[tr], minlength=2).float()
    weight = (counts.sum() / (2.0 * counts.clamp(min=1))).to(device)

    model = build_model(model_name, in_channels=x.size(1), cfg=cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train["lr"],
                           weight_decay=cfg.train["weight_decay"])

    best, best_state = -np.inf, None
    y_val_np = data.y.numpy()[val_m]

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, edge_index)[tr], y_t[tr], weight=weight)
        loss.backward()
        opt.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                p = torch.softmax(model(x, edge_index), 1)[:, 1].cpu().numpy()
            pv = p[val_m]
            if 0 < y_val_np.sum() < y_val_np.size:
                score = average_precision_score(y_val_np, pv)
                if score > best:
                    best, best_state = score, copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(x, edge_index), 1)[:, 1].cpu().numpy()
