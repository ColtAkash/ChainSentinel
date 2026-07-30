"""Precomputed inference store.

Loads ``app/artifacts/inference.npz`` once at import time. Every request is then
an array lookup - no GNN forward pass, no PyTorch dependency at serving time.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
LABEL_NAMES = {1: "illicit", 0: "licit", -1: "unknown"}


class InferenceStore:
    """Read-only view over the exported risk scores and adjacency."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR) -> None:
        npz_path = artifact_dir / "inference.npz"
        manifest_path = artifact_dir / "manifest.json"
        if not npz_path.exists() or not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing serving artefacts in {artifact_dir}. "
                "Run scripts/10_export_predictions.py first."
            )

        with open(manifest_path, "r", encoding="utf-8") as fh:
            self.manifest: dict[str, Any] = json.load(fh)

        blob = np.load(npz_path)
        self.tx_id: np.ndarray = blob["tx_id"]
        self.time_step: np.ndarray = blob["time_step"]
        self.y: np.ndarray = blob["y"]
        self.neighbour_targets: np.ndarray = blob["neighbour_targets"]
        self.neighbour_offsets: np.ndarray = blob["neighbour_offsets"]
        self.test_mask: np.ndarray = blob["test_mask"]
        self.val_mask: np.ndarray = blob["val_mask"]
        self.train_mask: np.ndarray = blob["train_mask"]

        self.models: list[str] = list(self.manifest["models"])
        self.risk: dict[str, np.ndarray] = {m: blob[f"risk_{m}"] for m in self.models}

        self.serving_model: str = self.manifest["serving_model"]
        self.threshold: float = float(self.manifest["threshold"])
        self.num_nodes: int = int(self.manifest["num_nodes"])
        self.performance: dict[str, Any] = self.manifest.get("measured_performance", {})

        # txId -> node index, for the "look up a transaction" workflow.
        self._tx_to_node: dict[int, int] = {int(t): i for i, t in enumerate(self.tx_id)}

    # --- lookup ------------------------------------------------------------------

    def resolve(self, identifier: int) -> int | None:
        """Accept either a node index or an Elliptic txId and return a node index.

        txIds are large (>= 7 digits) while node indices are < num_nodes, so a
        value inside the node-index range is treated as a node index first.
        """
        identifier = int(identifier)
        if 0 <= identifier < self.num_nodes:
            return identifier
        return self._tx_to_node.get(identifier)

    def exists(self, node_index: int) -> bool:
        return 0 <= int(node_index) < self.num_nodes

    def split_of(self, node_index: int) -> str:
        if self.test_mask[node_index]:
            return "test"
        if self.val_mask[node_index]:
            return "val"
        if self.train_mask[node_index]:
            return "train"
        return "unlabelled"

    def risk_of(self, node_index: int, model: str | None = None) -> float:
        return float(self.risk[model or self.serving_model][node_index])

    def reliability_of(self, node_index: int) -> dict[str, Any]:
        """How much this particular score should be trusted.

        A risk score means very different things depending on the period it falls
        in: the model retains most of its skill up to the validation window and
        collapses to near-random on the post-shutdown test window. Returning this
        alongside every prediction keeps the demo consistent with the evaluation.
        """
        split = self.split_of(node_index)
        test = self.performance.get("test_43_49", {})
        val = self.performance.get("validation_35_42", {})

        if split == "test":
            return {
                "level": "low",
                "reason": (
                    f"This transaction is in the held-out test window (steps "
                    f"{self.manifest['split']['test'][0]}-{self.manifest['split']['test'][1]}), "
                    f"which follows a dark-market shutdown. The model scores "
                    f"PR-AUC {test.get('pr_auc')} there against a random baseline of "
                    f"{test.get('random_baseline_pr_auc')} - close to no better than chance."
                ),
                "measured_pr_auc": test.get("pr_auc"),
            }
        if split in ("train", "val"):
            return {
                "level": "in-sample" if split == "train" else "selection-biased",
                "reason": (
                    f"This transaction is in the {split} window, which the model was "
                    f"fitted or tuned on (PR-AUC {val.get('pr_auc')} on validation). "
                    f"Performance here is optimistic and is not a forecast."
                ),
                "measured_pr_auc": val.get("pr_auc"),
            }
        return {
            "level": "unlabelled",
            "reason": (
                "This transaction has no ground-truth label, so its score cannot be "
                "checked. Treat it with the caution appropriate to its time period."
            ),
            "measured_pr_auc": None,
        }

    def node_record(self, node_index: int, model: str | None = None) -> dict[str, Any]:
        risk = self.risk_of(node_index, model)
        return {
            "node_id": int(node_index),
            "tx_id": int(self.tx_id[node_index]),
            "time_step": int(self.time_step[node_index]),
            "illicit_probability": round(risk, 6),
            "predicted_class": "illicit" if risk >= self.threshold else "licit",
            "ground_truth": LABEL_NAMES[int(self.y[node_index])],
            "split": self.split_of(node_index),
            "reliability": self.reliability_of(node_index),
        }

    # --- graph -------------------------------------------------------------------

    def neighbours(self, node_index: int) -> np.ndarray:
        start, end = self.neighbour_offsets[node_index], self.neighbour_offsets[node_index + 1]
        return self.neighbour_targets[start:end]

    def k_hop(self, node_index: int, num_hops: int = 2, max_nodes: int = 60) -> dict[str, Any]:
        """Breadth-first expansion, capped so the demo never renders a huge graph."""
        node_index = int(node_index)
        hop_of: dict[int, int] = {node_index: 0}
        frontier = [node_index]

        for hop in range(1, num_hops + 1):
            nxt: list[int] = []
            for node in frontier:
                for neighbour in self.neighbours(node):
                    neighbour = int(neighbour)
                    if neighbour not in hop_of:
                        hop_of[neighbour] = hop
                        nxt.append(neighbour)
            frontier = nxt
            if len(hop_of) >= max_nodes:
                break

        # Keep the centre plus the closest neighbours, ranked by hop then risk.
        risk = self.risk[self.serving_model]
        members = sorted(hop_of, key=lambda n: (hop_of[n], -risk[n]))[:max_nodes]
        truncated = len(members) < len(hop_of)
        member_set = set(members)
        if node_index not in member_set:  # defensive; centre is always hop 0
            members.insert(0, node_index)
            member_set.add(node_index)

        edges = []
        seen: set[tuple[int, int]] = set()
        for node in members:
            for neighbour in self.neighbours(node):
                neighbour = int(neighbour)
                if neighbour in member_set:
                    pair = (min(node, neighbour), max(node, neighbour))
                    if pair not in seen:
                        seen.add(pair)
                        edges.append({"source": pair[0], "target": pair[1]})

        nodes = []
        for node in members:
            record = self.node_record(node)
            record["hop"] = hop_of[node]
            record["is_center"] = node == node_index
            nodes.append(record)

        return {
            "node_id": node_index,
            "num_hops": num_hops,
            "nodes": nodes,
            "edges": edges,
            "truncated": truncated,
            "statistics": self._neighbourhood_stats(nodes),
        }

    def _neighbourhood_stats(self, nodes: list[dict[str, Any]]) -> dict[str, Any]:
        one_hop = [n for n in nodes if n["hop"] == 1]
        two_hop = [n for n in nodes if n["hop"] == 2]
        high = lambda group: sum(1 for n in group if n["illicit_probability"] >= self.threshold)
        return {
            "n_nodes": len(nodes),
            "n_one_hop": len(one_hop),
            "n_one_hop_high_risk": high(one_hop),
            "n_two_hop": len(two_hop),
            "n_two_hop_high_risk": high(two_hop),
            "mean_one_hop_risk": (
                round(float(np.mean([n["illicit_probability"] for n in one_hop])), 6)
                if one_hop else None
            ),
            "n_known_illicit_neighbours": sum(
                1 for n in nodes if not n["is_center"] and n["ground_truth"] == "illicit"
            ),
        }

    # --- sampling helpers for the UI ---------------------------------------------

    def random_high_risk(self, rng: np.random.Generator, split: str = "test") -> int:
        mask = {"test": self.test_mask, "val": self.val_mask}.get(split, self.test_mask)
        risk = self.risk[self.serving_model]
        candidates = np.where(mask & (risk >= self.threshold))[0]
        if candidates.size == 0:  # fall back to the highest-ranked test node
            candidates = np.where(mask)[0][np.argsort(risk[mask])[::-1][:50]]
        return int(rng.choice(candidates))

    def sample_by_label(self, rng: np.random.Generator, label: int, n: int = 5) -> list[int]:
        candidates = np.where(self.test_mask & (self.y == label))[0]
        if candidates.size == 0:
            return []
        return [int(i) for i in rng.choice(candidates, size=min(n, candidates.size), replace=False)]


@lru_cache(maxsize=1)
def get_store() -> InferenceStore:
    """Process-wide singleton, loaded on first use."""
    return InferenceStore()
