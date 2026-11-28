"""Classification heads for gene-pair context KG-SSL pretraining."""

from __future__ import annotations

import torch
from torch import nn


class PairContextMultiHead(nn.Module):
    def __init__(self, input_dim: int, head_num_classes: dict[str, int], hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.head_num_classes = {str(name): int(count) for name, count in head_num_classes.items()}
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(int(input_dim), int(hidden_dim)),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(hidden_dim), int(num_classes)),
                )
                for name, num_classes in self.head_num_classes.items()
            }
        )

    def forward(self, pair_features: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: head(pair_features) for name, head in self.heads.items()}
