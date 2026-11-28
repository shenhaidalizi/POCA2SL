"""Losses and metrics for gene-pair context KG-SSL."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F


def pair_context_loss(
    logits: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    *,
    ignore_index: int = -100,
    head_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    losses: dict[str, torch.Tensor] = {}
    weights: list[torch.Tensor] = []
    for head, value in logits.items():
        if head not in labels:
            continue
        weight = float((head_weights or {}).get(head, 1.0))
        if weight <= 0:
            continue
        losses[head] = F.cross_entropy(value, labels[head].long(), ignore_index=int(ignore_index))
        weights.append(torch.tensor(weight, device=value.device, dtype=losses[head].dtype))
    if not losses:
        device = next(iter(logits.values())).device
        return torch.tensor(0.0, device=device), losses
    stacked_losses = torch.stack(list(losses.values()))
    stacked_weights = torch.stack(weights)
    return (stacked_losses * stacked_weights).sum() / stacked_weights.sum().clamp_min(1e-12), losses


def classification_metrics(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return {"accuracy": math.nan, "macro_f1": math.nan}
    accuracy = float((y_true == y_pred).mean())
    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    f1s = []
    for cls in classes:
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return {"accuracy": accuracy, "macro_f1": float(np.mean(f1s)) if f1s else math.nan}


def head_metrics(true_by_head: dict[str, list[int]], pred_by_head: dict[str, list[int]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for head, values in true_by_head.items():
        metrics = classification_metrics(values, pred_by_head.get(head, []))
        out[f"{head}_accuracy"] = metrics["accuracy"]
        out[f"{head}_macro_f1"] = metrics["macro_f1"]
    return out
