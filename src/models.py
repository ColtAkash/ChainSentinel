"""GNN architectures: GraphSAGE and GAT.

Both take a ``num_layers`` argument so the depth ablation (Step 7.4) reuses the
exact same code path as the headline models rather than a parallel definition.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GATConv, SAGEConv


class GraphSAGE(nn.Module):
    """GraphSAGE with mean aggregation.

    Default (``num_layers=2``) is ``SAGEConv(165, 128) -> ReLU -> Dropout(0.3)
    -> SAGEConv(128, 2)``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3,
        aggr: str = "mean",
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.dropout = dropout
        self.convs = nn.ModuleList()

        if num_layers == 1:
            self.convs.append(SAGEConv(in_channels, out_channels, aggr=aggr))
        else:
            self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggr))
            for _ in range(num_layers - 2):
                self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
            self.convs.append(SAGEConv(hidden_channels, out_channels, aggr=aggr))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for conv in self.convs[:-1]:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)

    def reset_parameters(self) -> None:
        for conv in self.convs:
            conv.reset_parameters()


class GAT(nn.Module):
    """Graph Attention Network.

    Default (``num_layers=2``) is ``GATConv(165, 32, heads=4) -> ELU ->
    Dropout(0.3) -> GATConv(128, 2, heads=1, concat=False)``, i.e. the first
    layer emits ``32 x 4 = 128`` channels to match GraphSAGE's width.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        out_channels: int = 2,
        heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.dropout = dropout
        self.convs = nn.ModuleList()

        if num_layers == 1:
            self.convs.append(
                GATConv(in_channels, out_channels, heads=1, concat=False, dropout=dropout)
            )
        else:
            self.convs.append(
                GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
            )
            for _ in range(num_layers - 2):
                self.convs.append(
                    GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
                )
            self.convs.append(
                GATConv(
                    hidden_channels * heads, out_channels,
                    heads=1, concat=False, dropout=dropout,
                )
            )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for conv in self.convs[:-1]:
            x = F.elu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)

    def reset_parameters(self) -> None:
        for conv in self.convs:
            conv.reset_parameters()


def build_model(name: str, in_channels: int, cfg, num_layers: int | None = None) -> nn.Module:
    """Instantiate a model by name using the shared config."""
    model_cfg = cfg.model
    layers = num_layers if num_layers is not None else 2
    key = name.lower()

    if key == "graphsage":
        return GraphSAGE(
            in_channels=in_channels,
            hidden_channels=model_cfg["hidden_dim"],
            out_channels=model_cfg["num_classes"],
            num_layers=layers,
            dropout=model_cfg["dropout"],
        )
    if key == "gat":
        return GAT(
            in_channels=in_channels,
            hidden_channels=model_cfg["gat_hidden"],
            out_channels=model_cfg["num_classes"],
            heads=model_cfg["gat_heads"],
            num_layers=layers,
            dropout=model_cfg["dropout"],
        )
    raise ValueError(f"Unknown model name: {name!r} (expected 'graphsage' or 'gat')")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_proba(model: nn.Module, x: Tensor, edge_index: Tensor) -> Tensor:
    """Return the illicit-class probability for every node."""
    model.eval()
    logits = model(x, edge_index)
    return torch.softmax(logits, dim=1)[:, 1]
