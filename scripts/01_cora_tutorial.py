"""Step 1 - PyG toolchain validation on Cora.

This is a sanity check for the environment, not a research contribution. A
standard 2-layer GCN on Cora should land around 78-82% test accuracy.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401  (adds project root to sys.path)

import torch
import torch.nn.functional as F
import torch_geometric
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

from src.config import load_config, results_path
from src.utils import describe_device, get_device, get_logger, save_json, set_seed

logger = get_logger("01_cora")


class GCN(nn.Module):
    def __init__(self, in_channels: int, hidden: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def main() -> None:
    cfg = load_config()
    set_seed(cfg.seed)
    device = get_device()

    logger.info("PyTorch %s | PyG %s | device %s", torch.__version__,
                torch_geometric.__version__, describe_device(device))

    dataset = Planetoid(root=str(cfg.paths["processed_dir"] + "/cora"), name="Cora")
    data = dataset[0].to(device)

    logger.info("Nodes: %d", data.num_nodes)
    logger.info("Edges: %d", data.num_edges)
    logger.info("Node features: %d", dataset.num_node_features)
    logger.info("Classes: %d", dataset.num_classes)

    required = ["x", "edge_index", "y", "train_mask", "val_mask", "test_mask"]
    missing = [f for f in required if getattr(data, f, None) is None]
    if missing:
        raise AssertionError(f"Cora Data object is missing fields: {missing}")
    logger.info("Data object exposes all expected fields: %s", ", ".join(required))

    model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val, best_state = 0.0, None
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                pred = model(data.x, data.edge_index).argmax(dim=1)
                val_acc = float((pred[data.val_mask] == data.y[data.val_mask]).float().mean())
            if val_acc > best_val:
                best_val, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
            logger.info("epoch %3d | train loss %.4f | val acc %.4f", epoch, loss.item(), val_acc)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(dim=1)
        test_acc = float((pred[data.test_mask] == data.y[data.test_mask]).float().mean())

    logger.info("Cora test accuracy: %.4f (expected roughly 0.78-0.82)", test_acc)
    if not 0.70 <= test_acc <= 0.90:
        logger.warning("Test accuracy outside the expected band - check the environment.")

    save_json(
        {
            "torch_version": torch.__version__,
            "pyg_version": torch_geometric.__version__,
            "device": describe_device(device),
            "num_nodes": int(data.num_nodes),
            "num_edges": int(data.num_edges),
            "num_features": int(dataset.num_node_features),
            "num_classes": int(dataset.num_classes),
            "best_val_accuracy": best_val,
            "test_accuracy": test_acc,
        },
        results_path(cfg, "metrics", "00_cora_sanity_check.json"),
    )
    logger.info("Step 1 complete - environment validated.")


if __name__ == "__main__":
    main()
