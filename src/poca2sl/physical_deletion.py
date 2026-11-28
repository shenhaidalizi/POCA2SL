"""Physical interventions on an already sampled HGT graph (Game D)."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def filter_message_edges(data, keep_by_relation: Mapping):
    """Clone a sampled graph and remove message-edge columns and aligned attributes."""

    result = data.clone()
    if set(keep_by_relation) != set(data.edge_types):
        raise ValueError("Keep masks must cover exactly the sampled relation types")
    for edge_type in data.edge_types:
        source = data[edge_type]
        destination = result[edge_type]
        n_edges = int(source.edge_index.size(1))
        keep = torch.as_tensor(keep_by_relation[edge_type], device=source.edge_index.device)
        if keep.dtype != torch.bool or keep.ndim != 1 or keep.numel() != n_edges:
            raise ValueError(f"Invalid keep mask for {edge_type}: {tuple(keep.shape)} vs {n_edges}")
        destination.edge_index = source.edge_index[:, keep].clone()
        for key, value in source.items():
            if key == "edge_index":
                continue
            if source.is_edge_attr(key):
                if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.size(0) != n_edges:
                    raise ValueError(f"Cannot align sampled edge attribute {edge_type}/{key}")
                destination[key] = value[keep].clone()
    return result


def flat_keep_to_relation_masks(data, flat_keep, slices):
    if set(slices) != set(data.edge_types):
        raise ValueError("Relation slices do not match sampled graph")
    expected = sum(int(data[edge_type].edge_index.size(1)) for edge_type in data.edge_types)
    if len(flat_keep) != expected:
        raise ValueError(f"Expected {expected} message decisions, got {len(flat_keep)}")
    result = {}
    for edge_type in data.edge_types:
        start, stop = slices[edge_type]
        if stop - start != data[edge_type].edge_index.size(1):
            raise ValueError(f"Misaligned message slice for {edge_type}")
        result[edge_type] = torch.as_tensor(flat_keep[start:stop], device=data[edge_type].edge_index.device).bool()
    return result
