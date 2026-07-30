"""Feature-only baselines: Logistic Regression and Random Forest.

These establish how much signal the node features already carry, so any GNN gain
can be attributed to relational structure rather than to the features alone.
Hyperparameters are selected on the validation split only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data

from .config import Config
from .temporal_split import standardize_features
from .utils import get_logger

logger = get_logger(__name__)


@dataclass
class BaselineResult:
    model_name: str
    seed: int
    node_probabilities: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)
    val_pr_auc: float = float("nan")
    search: list[dict[str, Any]] = field(default_factory=list)
    train_seconds: float = 0.0
    estimator: Any = None

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "seed": self.seed,
            "selected_params": self.params,
            "val_pr_auc": self.val_pr_auc,
            "validation_search": self.search,
            "train_seconds": round(self.train_seconds, 2),
        }


def _split_arrays(data: Data, standardize: bool = True):
    """Return the full feature matrix plus train/val index arrays and labels."""
    x = (standardize_features(data) if standardize else data.x).numpy()
    y = data.y.numpy()
    train_idx = np.where(data.train_mask.numpy())[0]
    val_idx = np.where(data.val_mask.numpy())[0]
    return x, y, train_idx, val_idx


def train_logistic_regression(data: Data, cfg: Config, seed: int = 42) -> BaselineResult:
    """Logistic Regression with balanced class weights on standardised features."""
    import time

    x, y, train_idx, val_idx = _split_arrays(data)
    params = dict(cfg.baselines["logreg"])
    started = time.perf_counter()

    model = LogisticRegression(
        max_iter=params["max_iter"],
        class_weight=params["class_weight"],
        random_state=seed,
        n_jobs=None,
    )
    model.fit(x[train_idx], y[train_idx])
    elapsed = time.perf_counter() - started

    probs = model.predict_proba(x)[:, 1].astype(np.float64)
    val_pr_auc = float(average_precision_score(y[val_idx], probs[val_idx]))
    logger.info("Logistic Regression trained in %.1fs | val PR-AUC %.4f", elapsed, val_pr_auc)

    return BaselineResult(
        model_name="logistic_regression",
        seed=seed,
        node_probabilities=probs,
        params={**params, "random_state": seed},
        val_pr_auc=val_pr_auc,
        train_seconds=elapsed,
        estimator=model,
    )


def train_random_forest(data: Data, cfg: Config, seed: int = 42) -> BaselineResult:
    """Random Forest with a small validation-only hyperparameter search."""
    import time

    x, y, train_idx, val_idx = _split_arrays(data)
    base = dict(cfg.baselines["random_forest"])
    started = time.perf_counter()

    # Small grid, scored on validation PR-AUC. The test split is never touched.
    grid = [
        {"max_features": "sqrt", "min_samples_leaf": 1},
        {"max_features": "sqrt", "min_samples_leaf": 5},
        {"max_features": 0.3, "min_samples_leaf": 1},
        {"max_features": 0.3, "min_samples_leaf": 5},
    ]

    best_model, best_score, best_params, search = None, -np.inf, None, []
    for candidate in grid:
        model = RandomForestClassifier(
            n_estimators=base["n_estimators"],
            class_weight=base["class_weight"],
            n_jobs=base["n_jobs"],
            random_state=seed,
            max_features=candidate["max_features"],
            min_samples_leaf=candidate["min_samples_leaf"],
        )
        model.fit(x[train_idx], y[train_idx])
        score = float(average_precision_score(y[val_idx], model.predict_proba(x[val_idx])[:, 1]))
        search.append({**candidate, "val_pr_auc": score})
        logger.info(
            "RF candidate max_features=%s min_samples_leaf=%s -> val PR-AUC %.4f",
            candidate["max_features"], candidate["min_samples_leaf"], score,
        )
        if score > best_score:
            best_model, best_score, best_params = model, score, candidate

    elapsed = time.perf_counter() - started
    probs = best_model.predict_proba(x)[:, 1].astype(np.float64)
    logger.info(
        "Random Forest selected %s in %.1fs | val PR-AUC %.4f", best_params, elapsed, best_score
    )

    return BaselineResult(
        model_name="random_forest",
        seed=seed,
        node_probabilities=probs,
        params={**base, **best_params, "random_state": seed},
        val_pr_auc=best_score,
        search=search,
        train_seconds=elapsed,
        estimator=best_model,
    )


def train_xgboost(data: Data, cfg: Config, seed: int = 42) -> BaselineResult:
    """Gradient-boosted trees - the baseline most likely to beat Random Forest.

    Class imbalance is handled with ``scale_pos_weight`` computed from the
    **training** split only. Hyperparameters are selected on validation PR-AUC
    using a grid of comparable size to the Random Forest search, so no baseline
    receives a larger search budget than another.
    """
    import time

    from xgboost import XGBClassifier

    x, y, train_idx, val_idx = _split_arrays(data)
    started = time.perf_counter()

    n_pos = int((y[train_idx] == 1).sum())
    n_neg = int((y[train_idx] == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    grid = [
        {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 400},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 800},
        {"max_depth": 10, "learning_rate": 0.1, "n_estimators": 400},
        {"max_depth": 10, "learning_rate": 0.05, "n_estimators": 800},
    ]

    best_model, best_score, best_params, search = None, -np.inf, None, []
    for candidate in grid:
        model = XGBClassifier(
            **candidate,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(x[train_idx], y[train_idx], verbose=False)
        score = float(average_precision_score(y[val_idx], model.predict_proba(x[val_idx])[:, 1]))
        search.append({**candidate, "val_pr_auc": score})
        logger.info("XGB candidate depth=%d lr=%.3g n=%d -> val PR-AUC %.4f",
                    candidate["max_depth"], candidate["learning_rate"],
                    candidate["n_estimators"], score)
        if score > best_score:
            best_model, best_score, best_params = model, score, candidate

    elapsed = time.perf_counter() - started
    probs = best_model.predict_proba(x)[:, 1].astype(np.float64)
    logger.info("XGBoost selected %s in %.1fs | val PR-AUC %.4f",
                best_params, elapsed, best_score)

    return BaselineResult(
        model_name="xgboost",
        seed=seed,
        node_probabilities=probs,
        params={**best_params, "scale_pos_weight": scale_pos_weight, "random_state": seed},
        val_pr_auc=best_score,
        search=search,
        train_seconds=elapsed,
        estimator=best_model,
    )
