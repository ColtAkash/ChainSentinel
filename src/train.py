"""Full-batch GNN training with validation-driven model selection.

Only labelled training nodes contribute to the loss. Checkpoint selection uses
validation PR-AUC (primary) with validation F1 recorded as a secondary metric.
Test labels are never read here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import Tensor
from torch_geometric.data import Data

from .config import Config
from .metrics import precision_recall_f1
from .models import build_model, count_parameters
from .temporal_split import class_weights, standardize_features
from .utils import get_logger, set_seed

logger = get_logger(__name__)


@dataclass
class TrainResult:
    """Everything a downstream evaluation step needs from one training run."""

    model_name: str
    seed: int
    best_epoch: int
    best_val_score: float
    history: dict[str, list[float]] = field(default_factory=dict)
    node_probabilities: np.ndarray | None = None
    state_dict: dict[str, Any] | None = None
    n_parameters: int = 0
    train_seconds: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "seed": self.seed,
            "best_epoch": self.best_epoch,
            "best_val_pr_auc": self.best_val_score,
            "n_parameters": self.n_parameters,
            "train_seconds": round(self.train_seconds, 2),
        }


def prepare_tensors(
    data: Data, device: torch.device, standardize: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Move features/edges/labels to the device, standardising on train stats."""
    x = standardize_features(data) if standardize else data.x
    return x.to(device), data.edge_index.to(device), data.y.to(device)


@torch.no_grad()
def _evaluate_split(
    logits: Tensor, y: Tensor, mask: Tensor, weight: Tensor
) -> dict[str, float]:
    """Loss / F1@0.5 / PR-AUC on one split. F1@0.5 is a monitoring diagnostic only."""
    loss = F.cross_entropy(logits[mask], y[mask], weight=weight)
    prob = torch.softmax(logits[mask], dim=1)[:, 1]
    y_np = y[mask].detach().cpu().numpy()
    p_np = prob.detach().cpu().numpy()

    if 0 < y_np.sum() < y_np.size:
        pr_auc = float(average_precision_score(y_np, p_np))
    else:
        pr_auc = float("nan")
    _, _, f1 = precision_recall_f1(y_np, (p_np >= 0.5).astype(int))
    return {"loss": float(loss.item()), "f1": f1, "pr_auc": pr_auc}


def train_gnn(
    data: Data,
    cfg: Config,
    model_name: str,
    seed: int,
    device: torch.device,
    edge_index: Tensor | None = None,
    num_layers: int | None = None,
    standardize: bool = True,
    verbose: bool = True,
) -> TrainResult:
    """Train one GNN and return the validation-selected best checkpoint.

    ``edge_index`` may be overridden to run the graph ablations (shuffled
    connectivity, added reverse edges) through this identical training code.
    """
    import time

    set_seed(seed)
    x, default_edges, y = prepare_tensors(data, device, standardize=standardize)
    edges = default_edges if edge_index is None else edge_index.to(device)

    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)
    weight = class_weights(data, device)

    model = build_model(model_name, in_channels=x.size(1), cfg=cfg, num_layers=num_layers).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.train["lr"], weight_decay=cfg.train["weight_decay"]
    )

    epochs = int(cfg.train["epochs"])
    eval_every = int(cfg.train["eval_every"])
    history: dict[str, list[float]] = {
        "epoch": [], "train_loss": [], "val_loss": [], "val_f1": [], "val_pr_auc": []
    }

    best_score, best_epoch, best_state = -np.inf, -1, None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edges)
        loss = F.cross_entropy(logits[train_mask], y[train_mask], weight=weight)
        loss.backward()
        optimizer.step()

        if epoch % eval_every == 0 or epoch == 1 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                eval_logits = model(x, edges)
                val = _evaluate_split(eval_logits, y, val_mask, weight)

            history["epoch"].append(epoch)
            history["train_loss"].append(float(loss.item()))
            history["val_loss"].append(val["loss"])
            history["val_f1"].append(val["f1"])
            history["val_pr_auc"].append(val["pr_auc"])

            score = val["pr_auc"]
            if not np.isnan(score) and score > best_score:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())

            if verbose:
                logger.info(
                    "[%s seed=%d] epoch %3d | train loss %.4f | val loss %.4f | "
                    "val F1 %.4f | val PR-AUC %.4f%s",
                    model_name, seed, epoch, loss.item(), val["loss"], val["f1"],
                    val["pr_auc"], "  <-- best" if epoch == best_epoch else "",
                )

    elapsed = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x, edges), dim=1)[:, 1].detach().cpu().numpy()

    logger.info(
        "[%s seed=%d] done in %.1fs | best epoch %d | val PR-AUC %.4f",
        model_name, seed, elapsed, best_epoch, best_score,
    )
    return TrainResult(
        model_name=model_name,
        seed=seed,
        best_epoch=best_epoch,
        best_val_score=float(best_score),
        history=history,
        node_probabilities=probs,
        state_dict=best_state,
        n_parameters=count_parameters(model),
        train_seconds=elapsed,
    )


def save_checkpoint(result: TrainResult, cfg: Config, tag: str | None = None) -> Path:
    """Persist a trained model's weights under ``results/checkpoints/``."""
    out_dir = Path(cfg.paths["results_dir"]) / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = tag or f"{result.model_name}_seed{result.seed}"
    path = out_dir / f"{name}.pt"
    torch.save(
        {
            "model_name": result.model_name,
            "seed": result.seed,
            "best_epoch": result.best_epoch,
            "best_val_pr_auc": result.best_val_score,
            "state_dict": result.state_dict,
        },
        path,
    )
    return path


def shuffle_edge_index(edge_index: Tensor, num_nodes: int, seed: int) -> Tensor:
    """Graph-shuffle control (Step 7.2).

    A random node relabelling is applied to the edge list. Edge count and the
    degree *sequence* are preserved exactly, but each node's neighbourhood is now
    unrelated to its own features and label. Any performance drop is therefore
    attributable to genuine relational signal rather than to graph size or density.
    """
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_nodes, generator=generator)
    return permutation[edge_index.cpu()].to(edge_index.device)


def add_reverse_edges(edge_index: Tensor) -> Tensor:
    """Edge-direction ablation (Step 7.3): make message passing bidirectional."""
    reversed_edges = edge_index.flip(0)
    combined = torch.cat([edge_index, reversed_edges], dim=1)
    # Drop duplicates introduced where a reciprocal edge already existed.
    keys = combined[0].to(torch.int64) * int(combined.max().item() + 1) + combined[1].to(torch.int64)
    _, keep = np.unique(keys.cpu().numpy(), return_index=True)
    keep = torch.from_numpy(np.sort(keep)).to(combined.device)
    return combined[:, keep].contiguous()
