from __future__ import annotations

import torch
from torch import nn
from ..hgt import SymmetricPairDecoder

class EdgeRecoveryHead(nn.Module):
    """Predict masked relation type, with an explicit no-type class."""

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(hidden_dim) * 3, int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        return self.net(SymmetricPairDecoder.pair_features(h_src, h_dst))
