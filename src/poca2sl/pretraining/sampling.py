"""Persistent CPU-side batch and neighbor sampling helpers for HGT runs.

The helpers in this module keep graph sampling state, candidate tables, and
batch plans resident in memory. They are intentionally conservative: the
benchmark rows, candidate edges, labels, fanout values, and random seeds remain
under caller control, while the expensive Python/Pandas setup work is moved out
of the per-step training path.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader.utils import filter_hetero_data
from torch_geometric.sampler import NeighborSampler, NodeSamplerInput


EdgeType = tuple[str, str, str]


def edge_type_name(edge_type: EdgeType) -> str:
    return "__".join(map(str, edge_type))


def sampled_graph_stats(sampled: HeteroData) -> tuple[int, int, dict[str, int]]:
    total_nodes = int(sum(int(sampled[node_type].num_nodes) for node_type in sampled.node_types))
    edge_counts: dict[str, int] = {}
    for edge_type in sampled.edge_types:
        if "edge_index" not in sampled[edge_type]:
            continue
        count = int(sampled[edge_type].edge_index.size(1))
        if count > 0:
            edge_counts[edge_type_name(edge_type)] = count
    return total_nodes, int(sum(edge_counts.values())), edge_counts


def move_hetero_to_device(sampled: HeteroData, device: torch.device, non_blocking: bool = True) -> HeteroData:
    try:
        return sampled.to(device, non_blocking=bool(non_blocking))
    except TypeError:
        return sampled.to(device)


@dataclass(frozen=True)
class BatchPlanEntry:
    batch_id: int
    split: str
    cv: str
    fold: int
    item_indices: tuple[int, ...]
    num_items: int
    num_unique_seed_nodes: int
    estimated_relation_cost: float
    estimated_sample_cost: float
    random_seed: int
    batch_plan_hash: str


@dataclass(frozen=True)
class SchemaBatchPlanEntry:
    batch_id: int
    split: str
    candidate_edge_indices: tuple[int, ...]
    num_candidate_edges: int
    src_node_types: tuple[str, ...]
    dst_node_types: tuple[str, ...]
    num_seed_node_types: int
    num_unique_seed_nodes: int
    schema_keys: tuple[str, ...]
    estimated_sample_cost: float
    random_seed: int
    batch_plan_hash: str


def _parse_item_indices(value: object) -> tuple[int, ...]:
    if isinstance(value, str):
        parsed = json.loads(value)
    elif isinstance(value, (list, tuple)):
        parsed = value
    else:
        try:
            if pd.isna(value):
                parsed = []
            else:
                parsed = list(value)
        except TypeError:
            parsed = [value]
    return tuple(int(item) for item in parsed)


def _parse_str_list(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = [item for item in value.split("|") if item]
    elif isinstance(value, (list, tuple)):
        parsed = value
    else:
        try:
            if pd.isna(value):
                parsed = []
            else:
                parsed = list(value)
        except TypeError:
            parsed = [value]
    return tuple(str(item) for item in parsed)


def load_batch_plan(path: Path | None, split: str | None = None) -> list[BatchPlanEntry]:
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    if split is not None and "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == str(split)].reset_index(drop=True)
    required = {
        "batch_id",
        "split",
        "cv",
        "fold",
        "item_indices",
        "num_items",
        "num_unique_seed_nodes",
        "estimated_relation_cost",
        "estimated_sample_cost",
        "random_seed",
        "batch_plan_hash",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} missing batch plan columns: {missing}")
    out: list[BatchPlanEntry] = []
    for row in frame.itertuples(index=False):
        values = row._asdict()
        indices = _parse_item_indices(values["item_indices"])
        out.append(
            BatchPlanEntry(
                batch_id=int(values["batch_id"]),
                split=str(values["split"]),
                cv=str(values["cv"]),
                fold=int(values["fold"]),
                item_indices=indices,
                num_items=int(values["num_items"]),
                num_unique_seed_nodes=int(values["num_unique_seed_nodes"]),
                estimated_relation_cost=float(values["estimated_relation_cost"]),
                estimated_sample_cost=float(values["estimated_sample_cost"]),
                random_seed=int(values["random_seed"]),
                batch_plan_hash=str(values["batch_plan_hash"]),
            )
        )
    return out


def load_schema_batch_plan(path: Path | None, split: str | None = None) -> list[SchemaBatchPlanEntry]:
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    if split is not None and "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == str(split)].reset_index(drop=True)
    required = {
        "batch_id",
        "candidate_edge_indices",
        "num_candidate_edges",
        "src_node_types",
        "dst_node_types",
        "num_seed_node_types",
        "num_unique_seed_nodes",
        "schema_keys",
        "estimated_sample_cost",
        "random_seed",
        "batch_plan_hash",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} missing schema-aware batch plan columns: {missing}")
    out: list[SchemaBatchPlanEntry] = []
    for row in frame.itertuples(index=False):
        values = row._asdict()
        indices = _parse_item_indices(values["candidate_edge_indices"])
        out.append(
            SchemaBatchPlanEntry(
                batch_id=int(values["batch_id"]),
                split=str(values.get("split", split or "")),
                candidate_edge_indices=indices,
                num_candidate_edges=int(values["num_candidate_edges"]),
                src_node_types=_parse_str_list(values["src_node_types"]),
                dst_node_types=_parse_str_list(values["dst_node_types"]),
                num_seed_node_types=int(values["num_seed_node_types"]),
                num_unique_seed_nodes=int(values["num_unique_seed_nodes"]),
                schema_keys=_parse_str_list(values["schema_keys"]),
                estimated_sample_cost=float(values["estimated_sample_cost"]),
                random_seed=int(values["random_seed"]),
                batch_plan_hash=str(values["batch_plan_hash"]),
            )
        )
    return out


def _iter_plan_batches(
    plan: list[Any],
    *,
    seed: int,
    epoch: int,
    shuffle_batches: bool,
) -> Iterable[BatchPlanEntry]:
    if not shuffle_batches or not plan:
        yield from plan
        return
    generator = torch.Generator().manual_seed(int(seed) + int(epoch) * 1_000_003)
    order = torch.randperm(len(plan), generator=generator).tolist()
    for idx in order:
        yield plan[int(idx)]


class PersistentPairBatchSampler:
    """Memory-resident pair mini-batch iterator.

    ``item_indices`` in the optional batch plan are relative to the already
    loaded split table, matching ``PairTableDataset`` semantics.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        batch_size: int,
        seed: int,
        split: str,
        cv: str,
        fold: int,
        batch_plan_path: Path | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.split = str(split)
        self.cv = str(cv)
        self.fold = int(fold)
        self.plan = load_batch_plan(batch_plan_path, split=self.split) if batch_plan_path else []
        self.idx = torch.arange(len(dataset), dtype=torch.long)
        self.gene_a_id = dataset.gene_a_id.long()
        self.gene_b_id = dataset.gene_b_id.long()
        self.labels = dataset.labels.float()
        self.confidence = dataset.confidence.float()

    def __len__(self) -> int:
        if self.plan:
            return len(self.plan)
        return int(math.ceil(len(self.dataset) / max(self.batch_size, 1)))

    def iter_epoch(self, *, epoch: int, shuffle: bool) -> Iterable[dict[str, torch.Tensor | int | str]]:
        if self.plan:
            for entry in _iter_plan_batches(self.plan, seed=self.seed, epoch=epoch, shuffle_batches=shuffle):
                indices = torch.tensor(entry.item_indices, dtype=torch.long)
                if indices.numel() == 0:
                    continue
                yield self._batch_from_indices(indices, int(entry.batch_id), entry.batch_plan_hash)
            return

        if shuffle:
            generator = torch.Generator().manual_seed(self.seed + int(epoch))
            order = torch.randperm(len(self.dataset), generator=generator)
        else:
            order = torch.arange(len(self.dataset), dtype=torch.long)
        for batch_id, start in enumerate(range(0, len(order), self.batch_size), start=1):
            yield self._batch_from_indices(order[start : start + self.batch_size], batch_id, "")

    def _batch_from_indices(self, indices: torch.Tensor, batch_id: int, batch_plan_hash: str) -> dict[str, Any]:
        return {
            "idx": self.idx[indices],
            "gene_a_id": self.gene_a_id[indices],
            "gene_b_id": self.gene_b_id[indices],
            "label": self.labels[indices],
            "confidence": self.confidence[indices],
            "batch_id": int(batch_id),
            "batch_plan_hash": str(batch_plan_hash),
        }


class PersistentCandidateEdgeBatchSampler:
    """Memory-resident mini-batch iterator for KG-SSL candidate edges."""

    def __init__(
        self,
        candidate_path: Path,
        relation_to_class: dict[str, int],
        *,
        split: str,
        batch_size: int,
        seed: int,
        batch_plan_path: Path | None = None,
    ) -> None:
        frame_all = pd.read_parquet(candidate_path).reset_index(drop=True)
        frame_all["_candidate_row_index"] = torch.arange(len(frame_all), dtype=torch.long).numpy()
        frame = frame_all
        if "ssl_split" in frame.columns:
            frame = frame[frame["ssl_split"].astype(str) == str(split)].reset_index(drop=True)
        elif str(split) != "train":
            frame = frame.iloc[0:0].copy()
        if frame.empty:
            raise ValueError(f"{candidate_path} has no rows for split={split!r}")
        self.frame = frame
        self.split = str(split)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.plan: list[BatchPlanEntry] = []
        self.schema_plan: list[SchemaBatchPlanEntry] = []
        if batch_plan_path:
            plan_columns = set(pd.read_parquet(batch_plan_path, columns=None).columns)
            if "candidate_edge_indices" in plan_columns:
                self.schema_plan = load_schema_batch_plan(batch_plan_path, split=self.split)
            else:
                self.plan = load_batch_plan(batch_plan_path, split=self.split)
        self.global_to_local = {
            int(row_index): int(local_id) for local_id, row_index in enumerate(frame["_candidate_row_index"].astype("int64").tolist())
        }
        mapping = {str(k): int(v) for k, v in relation_to_class.items()}
        labels = [mapping[str(value)] for value in frame["label_relation_type"].astype(str).tolist()]
        self.idx = torch.arange(len(frame), dtype=torch.long)
        self.candidate_row_index = torch.tensor(frame["_candidate_row_index"].astype("int64").to_numpy(), dtype=torch.long)
        self.candidate_edge_id = torch.tensor(frame["candidate_edge_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.src_node_type = frame["src_node_type"].astype(str).tolist()
        self.dst_node_type = frame["dst_node_type"].astype(str).tolist()
        node_type_names = sorted(set(self.src_node_type) | set(self.dst_node_type))
        self.node_type_names = tuple(node_type_names)
        node_type_to_id = {node_type: idx for idx, node_type in enumerate(self.node_type_names)}
        self.src_type_id = torch.tensor([node_type_to_id[item] for item in self.src_node_type], dtype=torch.long)
        self.dst_type_id = torch.tensor([node_type_to_id[item] for item in self.dst_node_type], dtype=torch.long)
        self.src_node_id = torch.tensor(frame["src_node_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.dst_node_id = torch.tensor(frame["dst_node_id"].astype("int64").to_numpy(), dtype=torch.long)
        self.edge_label = torch.tensor(labels, dtype=torch.long)
        self.relation_type = frame["relation_type"].astype(str).tolist() if "relation_type" in frame.columns else [""] * len(frame)
        self.relation_id = torch.tensor([mapping.get(str(value), -1) for value in self.relation_type], dtype=torch.long)
        self.label_relation_type = frame["label_relation_type"].astype(str).tolist()
        self.is_pseudo_edge = (
            torch.tensor(frame["is_pseudo_edge"].astype(bool).to_numpy(), dtype=torch.bool)
            if "is_pseudo_edge" in frame.columns
            else torch.zeros(len(frame), dtype=torch.bool)
        )
        self.is_masked_true = (
            torch.tensor(frame["is_masked_true"].astype(bool).to_numpy(), dtype=torch.bool)
            if "is_masked_true" in frame.columns
            else torch.zeros(len(frame), dtype=torch.bool)
        )

    def __len__(self) -> int:
        if self.schema_plan:
            return len(self.schema_plan)
        if self.plan:
            return len(self.plan)
        return int(math.ceil(len(self.frame) / max(self.batch_size, 1)))

    def iter_epoch(self, *, epoch: int, shuffle: bool) -> Iterable[dict[str, Any]]:
        if self.schema_plan:
            for entry in _iter_plan_batches(self.schema_plan, seed=self.seed, epoch=epoch, shuffle_batches=shuffle):
                local_indices = [self.global_to_local[int(idx)] for idx in entry.candidate_edge_indices if int(idx) in self.global_to_local]
                if not local_indices:
                    continue
                indices = torch.tensor(local_indices, dtype=torch.long)
                yield self._batch_from_indices(
                    indices,
                    int(entry.batch_id),
                    entry.batch_plan_hash,
                    plan_metadata={
                        "num_seed_node_types": int(entry.num_seed_node_types),
                        "num_unique_seed_nodes": int(entry.num_unique_seed_nodes),
                        "schema_keys": list(entry.schema_keys),
                        "estimated_sample_cost": float(entry.estimated_sample_cost),
                        "random_seed": int(entry.random_seed),
                    },
                )
            return

        if self.plan:
            for entry in _iter_plan_batches(self.plan, seed=self.seed, epoch=epoch, shuffle_batches=shuffle):
                indices = torch.tensor(entry.item_indices, dtype=torch.long)
                if indices.numel() == 0:
                    continue
                yield self._batch_from_indices(indices, int(entry.batch_id), entry.batch_plan_hash)
            return

        if shuffle:
            generator = torch.Generator().manual_seed(self.seed + int(epoch))
            order = torch.randperm(len(self.frame), generator=generator)
        else:
            order = torch.arange(len(self.frame), dtype=torch.long)
        for batch_id, start in enumerate(range(0, len(order), self.batch_size), start=1):
            yield self._batch_from_indices(order[start : start + self.batch_size], batch_id, "")

    def _batch_from_indices(
        self,
        indices: torch.Tensor,
        batch_id: int,
        batch_plan_hash: str,
        plan_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        item_indices = indices.tolist()
        batch = {
            "idx": self.idx[indices],
            "candidate_row_index": self.candidate_row_index[indices],
            "candidate_edge_id": self.candidate_edge_id[indices],
            "src_node_type": [self.src_node_type[int(idx)] for idx in item_indices],
            "src_type_id": self.src_type_id[indices],
            "src_node_id": self.src_node_id[indices],
            "dst_node_type": [self.dst_node_type[int(idx)] for idx in item_indices],
            "dst_type_id": self.dst_type_id[indices],
            "dst_node_id": self.dst_node_id[indices],
            "edge_label": self.edge_label[indices],
            "relation_type": [self.relation_type[int(idx)] for idx in item_indices],
            "relation_id": self.relation_id[indices],
            "label_relation_type": [self.label_relation_type[int(idx)] for idx in item_indices],
            "is_pseudo_edge": self.is_pseudo_edge[indices],
            "is_masked_true": self.is_masked_true[indices],
            "node_type_names": self.node_type_names,
            "batch_id": int(batch_id),
            "batch_plan_hash": str(batch_plan_hash),
        }
        if plan_metadata:
            batch.update(plan_metadata)
        return batch


class PersistentHeteroNeighborSampler:
    """Incoming-neighbor sampler with edge CSC tables cached once per run."""

    def __init__(
        self,
        data: HeteroData,
        fanout: list[int],
        *,
        seed: int = 0,
        fanout_profile: str = "uniform",
    ) -> None:
        self.data = data.cpu()
        self.fanout = [int(value) for value in fanout]
        self.fanout_profile = str(fanout_profile)
        if self.fanout_profile != "uniform":
            raise ValueError("PersistentHeteroNeighborSampler currently preserves uniform fanout only")
        self.generator = torch.Generator().manual_seed(int(seed))
        self.edge_tables: dict[EdgeType, dict[str, torch.Tensor]] = {}
        self.fast_sampler = None
        try:
            self.fast_sampler = NeighborSampler(
                self.data,
                num_neighbors={edge_type: list(self.fanout) for edge_type in self.data.edge_types},
            )
        except Exception:
            self.fast_sampler = None
        for edge_type in self.data.edge_types:
            edge_index = self.data[edge_type].edge_index.cpu().long()
            src = edge_index[0]
            dst = edge_index[1]
            num_dst = int(self.data[edge_type[2]].num_nodes)
            order = torch.argsort(dst * max(int(src.numel()), 1) + torch.arange(src.numel()))
            src = src[order]
            dst = dst[order]
            degree = torch.bincount(dst, minlength=num_dst)
            rowptr = torch.zeros(num_dst + 1, dtype=torch.long)
            rowptr[1:] = torch.cumsum(degree, dim=0)
            self.edge_tables[edge_type] = {"src": src, "dst": dst, "rowptr": rowptr}

    def _select_positions(
        self,
        edge_type: EdgeType,
        frontier: torch.Tensor,
        fanout: int,
        *,
        random_sampling: bool,
    ) -> torch.Tensor:
        table = self.edge_tables[edge_type]
        rowptr = table["rowptr"]
        selected: list[torch.Tensor] = []
        for node in frontier.cpu().long().unique().tolist():
            if node < 0 or node + 1 >= rowptr.numel():
                continue
            start = int(rowptr[node].item())
            end = int(rowptr[node + 1].item())
            degree = end - start
            if degree <= 0:
                continue
            if fanout < 0 or degree <= fanout:
                selected.append(torch.arange(start, end, dtype=torch.long))
            elif random_sampling:
                selected.append(start + torch.randperm(degree, generator=self.generator)[:fanout])
            else:
                selected.append(start + torch.linspace(0, degree - 1, steps=fanout).long())
        if not selected:
            return torch.empty(0, dtype=torch.long)
        return torch.cat(selected).unique()

    def sample(
        self,
        seeds_by_type: dict[str, torch.Tensor],
        *,
        random_sampling: bool,
    ) -> tuple[HeteroData, dict[str, Any]]:
        sample_t0 = time.time()
        if self.fast_sampler is not None and len(seeds_by_type) == 1:
            input_type, values = next(iter(seeds_by_type.items()))
            seed = values.cpu().long().unique()
            out = self.fast_sampler.sample_from_nodes(NodeSamplerInput(None, seed, None, str(input_type)))
            sampled = filter_hetero_data(
                self.data,
                out.node,
                out.row,
                out.col,
                out.edge,
                self.fast_sampler.edge_permutation,
            )
            for key, node in out.node.items():
                if "n_id" not in sampled[key]:
                    sampled[key].n_id = node
            for key, edge in (out.edge or {}).items():
                if edge is not None and "e_id" not in sampled[key]:
                    edge = edge.to(torch.long)
                    perm = self.fast_sampler.edge_permutation
                    if perm is not None and perm.get(key, None) is not None:
                        edge = perm[key][edge]
                    sampled[key].e_id = edge
            total_nodes, total_edges, edge_counts = sampled_graph_stats(sampled)
            profile = {
                "sample_time_sec": float(time.time() - sample_t0),
                "sampled_total_nodes": int(total_nodes),
                "sampled_total_edges": int(total_edges),
                "num_unique_seed_nodes": int(seed.numel()),
                "top_sampled_edge_types": dict(sorted(edge_counts.items(), key=lambda item: item[1], reverse=True)[:20]),
                "sampler_impl": "pyg_neighbor_sampler",
            }
            return sampled, profile

        selected_nodes: dict[str, set[int]] = {node_type: set() for node_type in self.data.node_types}
        frontier_by_type: dict[str, torch.Tensor] = {}
        seed_key_count = 0
        for node_type, values in seeds_by_type.items():
            seed = values.cpu().long().unique()
            seed_key_count += int(seed.numel())
            selected_nodes.setdefault(str(node_type), set()).update(map(int, seed.tolist()))
            frontier_by_type[str(node_type)] = seed
        sampled_edges: dict[EdgeType, list[torch.Tensor]] = {edge_type: [] for edge_type in self.data.edge_types}

        for fanout in self.fanout:
            next_frontier: dict[str, list[int]] = {}
            for edge_type in self.data.edge_types:
                src_type, _, dst_type = edge_type
                frontier = frontier_by_type.get(dst_type)
                if frontier is None or frontier.numel() == 0:
                    continue
                positions = self._select_positions(
                    edge_type,
                    frontier,
                    int(fanout),
                    random_sampling=random_sampling,
                )
                if positions.numel() == 0:
                    continue
                sampled_edges[edge_type].append(positions)
                table = self.edge_tables[edge_type]
                src_nodes = table["src"][positions].cpu().long().unique().tolist()
                dst_nodes = table["dst"][positions].cpu().long().unique().tolist()
                selected_nodes.setdefault(src_type, set()).update(map(int, src_nodes))
                selected_nodes.setdefault(dst_type, set()).update(map(int, dst_nodes))
                next_frontier.setdefault(src_type, []).extend(map(int, src_nodes))
            frontier_by_type = {
                node_type: torch.tensor(sorted(set(nodes)), dtype=torch.long)
                for node_type, nodes in next_frontier.items()
                if nodes
            }
            if not frontier_by_type:
                break

        out = HeteroData()
        local_maps: dict[str, dict[int, int]] = {}
        for node_type, nodes in selected_nodes.items():
            if not nodes:
                continue
            n_id = torch.tensor(sorted(nodes), dtype=torch.long)
            out[node_type].x = self.data[node_type].x[n_id]
            out[node_type].num_nodes = int(n_id.numel())
            out[node_type].n_id = n_id
            local_maps[node_type] = {int(global_id): int(local_id) for local_id, global_id in enumerate(n_id.tolist())}

        for edge_type, pieces in sampled_edges.items():
            if not pieces:
                continue
            src_type, _, dst_type = edge_type
            if src_type not in local_maps or dst_type not in local_maps:
                continue
            positions = torch.unique(torch.cat(pieces))
            table = self.edge_tables[edge_type]
            remapped = [
                (local_maps[src_type].get(int(src)), local_maps[dst_type].get(int(dst)))
                for src, dst in zip(table["src"][positions].tolist(), table["dst"][positions].tolist())
            ]
            remapped = [(src, dst) for src, dst in remapped if src is not None and dst is not None]
            if remapped:
                out[edge_type].edge_index = torch.tensor(remapped, dtype=torch.long).t().contiguous()

        total_nodes, total_edges, edge_counts = sampled_graph_stats(out)
        profile = {
            "sample_time_sec": float(time.time() - sample_t0),
            "sampled_total_nodes": int(total_nodes),
            "sampled_total_edges": int(total_edges),
            "num_unique_seed_nodes": int(seed_key_count),
            "top_sampled_edge_types": dict(sorted(edge_counts.items(), key=lambda item: item[1], reverse=True)[:20]),
        }
        return out, profile

    def sample_gene_pair_batch(
        self,
        batch: dict[str, Any],
        *,
        device: torch.device,
        random_sampling: bool,
        non_blocking: bool = True,
    ) -> tuple[HeteroData, torch.Tensor, torch.Tensor, dict[str, Any]]:
        seeds = torch.unique(torch.cat([batch["gene_a_id"], batch["gene_b_id"]])).cpu()
        sampled, profile = self.sample({"Gene": seeds}, random_sampling=random_sampling)
        gene_a_local, gene_b_local = local_pair_indices(sampled, batch, device)
        sampled = move_hetero_to_device(sampled, device, non_blocking=non_blocking)
        return sampled, gene_a_local, gene_b_local, profile

    def sample_candidate_batch(
        self,
        batch: dict[str, Any],
        *,
        device: torch.device,
        random_sampling: bool,
        non_blocking: bool = True,
    ) -> tuple[HeteroData, dict[str, Any], dict[str, Any]]:
        seeds_by_type = endpoint_seed_dict(batch)
        sampled, profile = self.sample(seeds_by_type, random_sampling=random_sampling)
        sampled = move_hetero_to_device(sampled, device, non_blocking=non_blocking)
        return sampled, seeds_by_type, profile


class MultiTypeFastPathUnionSampler:
    """Sample multi-type candidate-edge batches via per-node-type PyG fast paths.

    PyG's fast NeighborSampler path is efficient for one input node type at a
    time. KG-SSL candidate batches can contain endpoints from many node types,
    so this sampler groups seeds by node type, samples each group separately
    with the single-type fast path, then unions the sampled node and edge IDs
    into one ``HeteroData`` object. It intentionally avoids HGTSampler and
    ``torch-sparse``.
    """

    def __init__(
        self,
        data: HeteroData,
        fanout: list[int],
        *,
        seed: int = 0,
        fanout_profile: str = "uniform",
    ) -> None:
        self.data = data.cpu()
        self.fanout = [int(value) for value in fanout]
        self.fanout_profile = str(fanout_profile)
        if self.fanout_profile != "uniform":
            raise ValueError("MultiTypeFastPathUnionSampler preserves uniform fanout only")
        self.seed = int(seed)
        self.edge_index_dict = {edge_type: self.data[edge_type].edge_index.cpu().long() for edge_type in self.data.edge_types}
        self.node_counts = {node_type: int(self.data[node_type].num_nodes) for node_type in self.data.node_types}
        self.fast_sampler = NeighborSampler(
            self.data,
            num_neighbors={edge_type: list(self.fanout) for edge_type in self.data.edge_types},
        )

    def _edge_ids_from_fast_sampler(self, raw_edges: dict[EdgeType, torch.Tensor] | None) -> dict[EdgeType, torch.Tensor]:
        edge_ids_by_type: dict[EdgeType, torch.Tensor] = {}
        if not raw_edges:
            return edge_ids_by_type
        permutation = self.fast_sampler.edge_permutation
        for edge_type, edge_ids in raw_edges.items():
            if edge_ids is None:
                continue
            ids = edge_ids.cpu().long()
            if permutation is not None and permutation.get(edge_type, None) is not None:
                ids = permutation[edge_type][ids]
            if ids.numel() > 0:
                edge_ids_by_type[edge_type] = ids
        return edge_ids_by_type

    def _sample_seed_type(
        self,
        node_type: str,
        seed: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[EdgeType, torch.Tensor], float]:
        t0 = time.time()
        seed = seed.cpu().long().unique()
        out = self.fast_sampler.sample_from_nodes(NodeSamplerInput(None, seed, None, str(node_type)))
        nodes_by_type = {str(key): value.cpu().long() for key, value in out.node.items() if value is not None}
        edge_ids_by_type = self._edge_ids_from_fast_sampler(out.edge)
        return nodes_by_type, edge_ids_by_type, float(time.time() - t0)

    def _merge_sampled_ids(
        self,
        seeds_by_type: dict[str, torch.Tensor],
        node_pieces: dict[str, list[torch.Tensor]],
        edge_pieces: dict[EdgeType, list[torch.Tensor]],
    ) -> tuple[HeteroData, dict[str, torch.Tensor], float]:
        t0 = time.time()
        for node_type, seed in seeds_by_type.items():
            if seed.numel() > 0:
                node_pieces.setdefault(str(node_type), []).append(seed.cpu().long().unique())

        out = HeteroData()
        dense_maps: dict[str, torch.Tensor] = {}
        for node_type in self.data.node_types:
            pieces = [piece for piece in node_pieces.get(str(node_type), []) if piece.numel() > 0]
            if not pieces:
                continue
            n_id = torch.unique(torch.cat(pieces).long(), sorted=True)
            n_id = n_id[(n_id >= 0) & (n_id < self.node_counts[str(node_type)])]
            if n_id.numel() == 0:
                continue
            out[node_type].x = self.data[node_type].x[n_id]
            out[node_type].num_nodes = int(n_id.numel())
            out[node_type].n_id = n_id
            dense = torch.full((self.node_counts[str(node_type)],), -1, dtype=torch.long)
            dense[n_id] = torch.arange(n_id.numel(), dtype=torch.long)
            dense_maps[str(node_type)] = dense

        for edge_type in self.data.edge_types:
            pieces = [piece for piece in edge_pieces.get(edge_type, []) if piece.numel() > 0]
            if not pieces:
                continue
            src_type, _, dst_type = edge_type
            if str(src_type) not in dense_maps or str(dst_type) not in dense_maps:
                continue
            e_id = torch.unique(torch.cat(pieces).long(), sorted=True)
            edge_index = self.edge_index_dict[edge_type][:, e_id]
            src_local = dense_maps[str(src_type)][edge_index[0]]
            dst_local = dense_maps[str(dst_type)][edge_index[1]]
            keep = (src_local >= 0) & (dst_local >= 0)
            if bool(keep.any()):
                out[edge_type].edge_index = torch.stack([src_local[keep], dst_local[keep]], dim=0).contiguous()
                out[edge_type].e_id = e_id[keep]

        return out, dense_maps, float(time.time() - t0)

    @staticmethod
    def _map_batch_endpoints(
        batch: dict[str, Any],
        dense_maps: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src_local = torch.full_like(batch["src_node_id"].cpu().long(), -1)
        dst_local = torch.full_like(batch["dst_node_id"].cpu().long(), -1)
        if "src_type_id" in batch and "dst_type_id" in batch and "node_type_names" in batch:
            node_type_names = tuple(str(item) for item in batch["node_type_names"])
            src_type_id = batch["src_type_id"].cpu().long()
            dst_type_id = batch["dst_type_id"].cpu().long()
            for type_id in torch.unique(src_type_id, sorted=True).tolist():
                node_type = node_type_names[int(type_id)]
                indices = (src_type_id == int(type_id)).nonzero(as_tuple=False).flatten()
                node_ids = batch["src_node_id"][indices].cpu().long()
                dense = dense_maps.get(str(node_type))
                if dense is None:
                    continue
                valid = (node_ids >= 0) & (node_ids < dense.numel())
                mapped = torch.full_like(node_ids, -1)
                mapped[valid] = dense[node_ids[valid]]
                src_local[indices] = mapped
            for type_id in torch.unique(dst_type_id, sorted=True).tolist():
                node_type = node_type_names[int(type_id)]
                indices = (dst_type_id == int(type_id)).nonzero(as_tuple=False).flatten()
                node_ids = batch["dst_node_id"][indices].cpu().long()
                dense = dense_maps.get(str(node_type))
                if dense is None:
                    continue
                valid = (node_ids >= 0) & (node_ids < dense.numel())
                mapped = torch.full_like(node_ids, -1)
                mapped[valid] = dense[node_ids[valid]]
                dst_local[indices] = mapped
            if bool((src_local < 0).any()) or bool((dst_local < 0).any()):
                bad = int((src_local < 0).sum().item() + (dst_local < 0).sum().item())
                raise RuntimeError(f"sampled subgraph missed {bad} KG-SSL candidate endpoints")
            return src_local, dst_local
        for node_type in sorted(set(batch["src_node_type"])):
            indices = torch.tensor([idx for idx, value in enumerate(batch["src_node_type"]) if value == node_type], dtype=torch.long)
            node_ids = batch["src_node_id"][indices].cpu().long()
            dense = dense_maps.get(str(node_type))
            if dense is None:
                continue
            valid = (node_ids >= 0) & (node_ids < dense.numel())
            mapped = torch.full_like(node_ids, -1)
            mapped[valid] = dense[node_ids[valid]]
            src_local[indices] = mapped
        for node_type in sorted(set(batch["dst_node_type"])):
            indices = torch.tensor([idx for idx, value in enumerate(batch["dst_node_type"]) if value == node_type], dtype=torch.long)
            node_ids = batch["dst_node_id"][indices].cpu().long()
            dense = dense_maps.get(str(node_type))
            if dense is None:
                continue
            valid = (node_ids >= 0) & (node_ids < dense.numel())
            mapped = torch.full_like(node_ids, -1)
            mapped[valid] = dense[node_ids[valid]]
            dst_local[indices] = mapped
        if bool((src_local < 0).any()) or bool((dst_local < 0).any()):
            bad = int((src_local < 0).sum().item() + (dst_local < 0).sum().item())
            raise RuntimeError(f"sampled subgraph missed {bad} KG-SSL candidate endpoints")
        return src_local, dst_local

    def sample_candidate_batch(
        self,
        batch: dict[str, Any],
        *,
        device: torch.device,
        random_sampling: bool,
        non_blocking: bool = True,
    ) -> tuple[HeteroData, dict[str, Any], dict[str, Any]]:
        del random_sampling  # PyG NeighborSampler controls stochastic sampling internally.
        sample_t0 = time.time()
        seeds_by_type = endpoint_seed_dict(batch)
        node_pieces: dict[str, list[torch.Tensor]] = {}
        edge_pieces: dict[EdgeType, list[torch.Tensor]] = {}
        sampler_core_time = 0.0
        for node_type, seed in sorted(seeds_by_type.items()):
            if seed.numel() == 0:
                continue
            nodes_by_type, edge_ids_by_type, elapsed = self._sample_seed_type(str(node_type), seed)
            sampler_core_time += float(elapsed)
            for key, value in nodes_by_type.items():
                node_pieces.setdefault(str(key), []).append(value)
            for key, value in edge_ids_by_type.items():
                edge_pieces.setdefault(key, []).append(value)

        sampled, dense_maps, merge_time = self._merge_sampled_ids(seeds_by_type, node_pieces, edge_pieces)
        src_local, dst_local = self._map_batch_endpoints(batch, dense_maps)
        batch["src_local_id"] = src_local
        batch["dst_local_id"] = dst_local

        device_t0 = time.time()
        sampled = move_hetero_to_device(sampled, device, non_blocking=non_blocking)
        to_device_time = float(time.time() - device_t0)
        total_nodes, total_edges, edge_counts = sampled_graph_stats(sampled)
        profile = {
            "sample_time_sec": float(time.time() - sample_t0),
            "sampler_core_time_sec": float(sampler_core_time),
            "merge_time_sec": float(merge_time),
            "to_device_time_sec": float(to_device_time),
            "sampled_total_nodes": int(total_nodes),
            "sampled_total_edges": int(total_edges),
            "num_seed_node_types": int(len(seeds_by_type)),
            "num_unique_seed_nodes": int(sum(int(v.numel()) for v in seeds_by_type.values())),
            "top_sampled_edge_types": dict(sorted(edge_counts.items(), key=lambda item: item[1], reverse=True)[:20]),
            "sampler_impl": "per_type_fastpath_union",
        }
        return sampled, seeds_by_type, profile


def local_pair_indices(
    sampled: HeteroData,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_id = sampled["Gene"].n_id.cpu() if "n_id" in sampled["Gene"] else torch.arange(sampled["Gene"].num_nodes)
    lookup = {int(node_id): int(local_id) for local_id, node_id in enumerate(n_id.tolist())}
    missing = sorted(
        {
            int(node_id)
            for node_id in torch.cat([batch["gene_a_id"], batch["gene_b_id"]]).tolist()
            if int(node_id) not in lookup
        }
    )
    if missing:
        raise RuntimeError(f"sampled subgraph missed target Gene nodes: {missing[:20]}")
    gene_a_local = torch.tensor([lookup[int(v)] for v in batch["gene_a_id"].tolist()], dtype=torch.long, device=device)
    gene_b_local = torch.tensor([lookup[int(v)] for v in batch["gene_b_id"].tolist()], dtype=torch.long, device=device)
    return gene_a_local, gene_b_local


def endpoint_seed_dict(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "src_type_id" in batch and "dst_type_id" in batch and "node_type_names" in batch:
        node_type_names = tuple(str(item) for item in batch["node_type_names"])
        src_type_id = batch["src_type_id"].cpu().long()
        dst_type_id = batch["dst_type_id"].cpu().long()
        type_ids = torch.unique(torch.cat([src_type_id, dst_type_id]), sorted=True)
        seeds: dict[str, torch.Tensor] = {}
        for type_id in type_ids.tolist():
            src_mask = src_type_id == int(type_id)
            dst_mask = dst_type_id == int(type_id)
            pieces = []
            if bool(src_mask.any()):
                pieces.append(batch["src_node_id"][src_mask])
            if bool(dst_mask.any()):
                pieces.append(batch["dst_node_id"][dst_mask])
            if pieces:
                seeds[node_type_names[int(type_id)]] = torch.cat(pieces).unique()
        return seeds
    seeds: dict[str, list[torch.Tensor]] = {}
    for node_type in sorted(set(batch["src_node_type"]) | set(batch["dst_node_type"])):
        src_mask = torch.tensor([item == node_type for item in batch["src_node_type"]], dtype=torch.bool)
        dst_mask = torch.tensor([item == node_type for item in batch["dst_node_type"]], dtype=torch.bool)
        pieces = []
        if src_mask.any():
            pieces.append(batch["src_node_id"][src_mask])
        if dst_mask.any():
            pieces.append(batch["dst_node_id"][dst_mask])
        if pieces:
            seeds[str(node_type)] = torch.cat(pieces).unique()
    return seeds
