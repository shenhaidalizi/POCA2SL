"""Data helpers for gene-pair context KG-SSL pretraining."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset


PAIR_CONTEXT_HEADS = [
    "shared_pathway",
    "shared_disease",
    "core_common_neighbor",
    "shortest_path",
    "ppi_two_hop",
    "shared_drug_target",
]

PAIR_CONTEXT_LABEL_COLUMNS = {
    "shared_pathway": "shared_pathway_bin",
    "shared_disease": "shared_disease_bin",
    "core_common_neighbor": "core_common_neighbor_bin",
    "shortest_path": "shortest_path_bin",
    "ppi_two_hop": "ppi_two_hop_bin",
    "shared_drug_target": "shared_drug_target_bin",
}

PAIR_CONTEXT_NUM_CLASSES = {
    "shared_pathway": 4,
    "shared_disease": 4,
    "core_common_neighbor": 4,
    "shortest_path": 4,
    "ppi_two_hop": 3,
    "shared_drug_target": 4,
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def available_heads(labels: pd.DataFrame) -> list[str]:
    return [head for head, column in PAIR_CONTEXT_LABEL_COLUMNS.items() if column in labels.columns]


class PairContextDataset(Dataset[dict[str, Any]]):
    def __init__(self, data_dir: Path, split: str) -> None:
        data_dir = Path(data_dir)
        pairs = pd.read_parquet(data_dir / "pair_context_pairs.parquet", engine="pyarrow")
        labels = pd.read_parquet(data_dir / "pair_context_labels.parquet", engine="pyarrow")
        frame = pairs.merge(labels, on="pair_id", how="inner", validate="one_to_one").reset_index(drop=True)
        if "ssl_split" in frame.columns:
            frame = frame[frame["ssl_split"].astype(str) == str(split)].reset_index(drop=True)
        elif str(split) != "train":
            frame = frame.iloc[0:0].copy()
        if frame.empty:
            raise ValueError(f"{data_dir} has no pair-context rows for split={split!r}")
        self.frame = frame
        self.heads = available_heads(frame)
        self.pair_id = torch.tensor(frame["pair_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.gene_a_node_id = torch.tensor(frame["gene_a_node_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.gene_b_node_id = torch.tensor(frame["gene_b_node_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.labels = {
            head: torch.tensor(frame[column].astype("int64").to_numpy(), dtype=torch.long)
            for head, column in PAIR_CONTEXT_LABEL_COLUMNS.items()
            if column in frame.columns
        }

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        idx = int(idx)
        return {
            "idx": idx,
            "pair_id": int(self.pair_id[idx]),
            "src_node_type": "Gene",
            "src_node_id": int(self.gene_a_node_id[idx]),
            "dst_node_type": "Gene",
            "dst_node_id": int(self.gene_b_node_id[idx]),
            "labels": {head: int(values[idx]) for head, values in self.labels.items()},
        }


def pair_context_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    heads = sorted({head for item in items for head in item["labels"]})
    labels = {
        head: torch.tensor([item["labels"][head] for item in items], dtype=torch.long)
        for head in heads
    }
    return {
        "idx": torch.tensor([item["idx"] for item in items], dtype=torch.long),
        "pair_id": torch.tensor([item["pair_id"] for item in items], dtype=torch.long),
        "src_node_type": [item["src_node_type"] for item in items],
        "src_node_id": torch.tensor([item["src_node_id"] for item in items], dtype=torch.long),
        "dst_node_type": [item["dst_node_type"] for item in items],
        "dst_node_id": torch.tensor([item["dst_node_id"] for item in items], dtype=torch.long),
        "labels": labels,
    }


class PersistentPairContextBatchSampler:
    """Memory-resident pair-context mini-batch iterator."""

    def __init__(self, data_dir: Path, *, split: str, batch_size: int, seed: int) -> None:
        self.dataset = PairContextDataset(data_dir, split)
        self.split = str(split)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.idx = torch.arange(len(self.dataset), dtype=torch.long)
        frame = self.dataset.frame
        self.pair_id = torch.tensor(frame["pair_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.src_node_id = torch.tensor(frame["gene_a_node_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.dst_node_id = torch.tensor(frame["gene_b_node_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.labels = {
            head: torch.tensor(frame[column].astype("int64").to_numpy(), dtype=torch.long)
            for head, column in PAIR_CONTEXT_LABEL_COLUMNS.items()
            if column in frame.columns
        }

    def __len__(self) -> int:
        return int((len(self.idx) + max(self.batch_size, 1) - 1) // max(self.batch_size, 1))

    def iter_epoch(self, *, epoch: int, shuffle: bool) -> list[dict[str, Any]]:
        if shuffle:
            order = torch.randperm(len(self.idx), generator=torch.Generator().manual_seed(self.seed + int(epoch)))
        else:
            order = torch.arange(len(self.idx), dtype=torch.long)
        for batch_id, start in enumerate(range(0, len(order), self.batch_size), start=1):
            indices = order[start : start + self.batch_size]
            yield self._batch_from_indices(indices, batch_id)

    def _batch_from_indices(self, indices: torch.Tensor, batch_id: int) -> dict[str, Any]:
        return {
            "idx": self.idx[indices],
            "pair_id": self.pair_id[indices],
            "src_node_type": ["Gene"] * int(indices.numel()),
            "src_node_id": self.src_node_id[indices],
            "dst_node_type": ["Gene"] * int(indices.numel()),
            "dst_node_id": self.dst_node_id[indices],
            "labels": {head: values[indices] for head, values in self.labels.items()},
            "batch_id": int(batch_id),
            "batch_plan_hash": "",
        }
