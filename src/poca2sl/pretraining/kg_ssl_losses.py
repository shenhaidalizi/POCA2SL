"""Loss helpers for KG self-supervised HGT pretraining."""

from __future__ import annotations

import torch
from torch import nn


def edge_recovery_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return nn.CrossEntropyLoss()(logits, labels.long())


def degree_classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return nn.CrossEntropyLoss()(logits, labels.long())
