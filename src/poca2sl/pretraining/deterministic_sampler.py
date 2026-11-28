"""Seed-addressable neighbor sampling with auditable global ID registries."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from .sampling import MultiTypeFastPathUnionSampler, move_hetero_to_device

from .tensor_hashing import canonical_json_sha256, ndarray_sha256


def stable_seed(*parts: object, modulus: int = 2**63 - 1) -> int:
    payload = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % int(modulus)


def _batch_identity(batch: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in (
        "pair_id",
        "candidate_edge_id",
        "idx",
        "src_node_id",
        "dst_node_id",
        "gene_a_node_id",
        "gene_b_node_id",
    ):
        value = batch.get(key)
        if value is None:
            continue
        digest.update(key.encode("utf-8"))
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
        else:
            array = np.asarray(value)
        digest.update(np.ascontiguousarray(array).view(np.uint8).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class DirectedNodeRegistry:
    node_types: tuple[str, ...]
    offsets: dict[str, int]
    counts: dict[str, int]

    @classmethod
    def from_graph(cls, graph: HeteroData) -> "DirectedNodeRegistry":
        offset = 0
        offsets: dict[str, int] = {}
        counts: dict[str, int] = {}
        node_types = tuple(graph.node_types)
        for node_type in node_types:
            offsets[node_type] = offset
            count = int(graph[node_type].num_nodes)
            counts[node_type] = count
            offset += count
        return cls(node_types=node_types, offsets=offsets, counts=counts)

    @property
    def total_nodes(self) -> int:
        return int(sum(self.counts.values()))

    def global_ids(self, node_type: str, local_ids: torch.Tensor) -> torch.Tensor:
        return local_ids.detach().cpu().long() + int(self.offsets[node_type])

    def to_dict(self) -> dict[str, Any]:
        rows = [
            {
                "node_type_id": index,
                "node_type": node_type,
                "offset": self.offsets[node_type],
                "count": self.counts[node_type],
            }
            for index, node_type in enumerate(self.node_types)
        ]
        return {
            "definition": "global node ID = node-type offset in canonical kg_hetero.node_types order + canonical per-type local node ID; validated against canonical node-table row order",
            "n_node_types": len(rows),
            "n_nodes": self.total_nodes,
            "rows": rows,
            "registry_hash": canonical_json_sha256(rows),
        }


@dataclass(frozen=True)
class DirectedEdgeRegistry:
    edge_types: tuple[tuple[str, str, str], ...]
    offsets: dict[tuple[str, str, str], int]
    counts: dict[tuple[str, str, str], int]

    @classmethod
    def from_graph(cls, graph: HeteroData) -> "DirectedEdgeRegistry":
        offset = 0
        offsets: dict[tuple[str, str, str], int] = {}
        counts: dict[tuple[str, str, str], int] = {}
        edge_types = tuple(graph.edge_types)
        for edge_type in edge_types:
            offsets[edge_type] = offset
            count = int(graph[edge_type].edge_index.size(1))
            counts[edge_type] = count
            offset += count
        return cls(edge_types=edge_types, offsets=offsets, counts=counts)

    @property
    def total_edges(self) -> int:
        return int(sum(self.counts.values()))

    def global_ids(self, edge_type: tuple[str, str, str], local_ids: torch.Tensor) -> torch.Tensor:
        return local_ids.detach().cpu().long() + int(self.offsets[edge_type])

    def to_dict(self) -> dict[str, Any]:
        rows = []
        for index, edge_type in enumerate(self.edge_types):
            rows.append(
                {
                    "relation_type_id": index,
                    "edge_type": list(edge_type),
                    "offset": self.offsets[edge_type],
                    "count": self.counts[edge_type],
                }
            )
        return {
            "definition": "directed hetero global edge ID = edge-type offset in canonical kg_hetero.edge_types order + canonical per-edge-type index",
            "n_edge_types": len(rows),
            "n_directed_edges": self.total_edges,
            "rows": rows,
            "registry_hash": canonical_json_sha256(rows),
        }


@dataclass(frozen=True)
class CanonicalDirectedEdgeRegistry:
    """Map graph-local edges back to canonical edge-table rows and direction."""

    edge_types: tuple[tuple[str, str, str], ...]
    canonical_row_ids: dict[tuple[str, str, str], torch.Tensor]
    direction_ids: dict[tuple[str, str, str], int]
    relation_type_ids: dict[tuple[str, str, str], int]
    canonical_edge_table_sha256: str | None = None

    @classmethod
    def from_graph_and_edge_table(
        cls,
        graph: HeteroData,
        edge_table: pd.DataFrame,
        relation_vocab: Mapping[str, int] | None = None,
        *,
        canonical_edge_table_sha256: str | None = None,
    ) -> "CanonicalDirectedEdgeRegistry":
        table = edge_table.reset_index(names="canonical_edge_row_id")
        grouped = {
            (str(head), str(relation), str(tail)): group["canonical_edge_row_id"].to_numpy(dtype=np.int64)
            for (head, relation, tail), group in table.groupby(
                ["head_type", "relation", "tail_type"], sort=True
            )
        }
        row_ids: dict[tuple[str, str, str], torch.Tensor] = {}
        directions: dict[tuple[str, str, str], int] = {}
        relation_ids: dict[tuple[str, str, str], int] = {}
        relation_vocab = {str(key): int(value) for key, value in (relation_vocab or {}).items()}
        for graph_index, edge_type in enumerate(graph.edge_types):
            src_type, relation, dst_type = map(str, edge_type)
            reverse = relation.startswith("rev__")
            base_relation = relation.removeprefix("rev__")
            canonical_key = (
                (dst_type, base_relation, src_type)
                if reverse
                else (src_type, base_relation, dst_type)
            )
            values = grouped.get(canonical_key)
            if values is None:
                raise ValueError(f"graph edge type has no canonical edge-table group: {edge_type}")
            if len(values) != int(graph[edge_type].edge_index.size(1)):
                raise ValueError(
                    f"canonical edge group count differs for {edge_type}: "
                    f"{len(values)} vs {graph[edge_type].edge_index.size(1)}"
                )
            row_ids[edge_type] = torch.from_numpy(values.copy()).long()
            directions[edge_type] = int(reverse)
            vocab_key = "__".join(edge_type)
            relation_ids[edge_type] = relation_vocab.get(vocab_key, graph_index)
        return cls(
            edge_types=tuple(graph.edge_types),
            canonical_row_ids=row_ids,
            direction_ids=directions,
            relation_type_ids=relation_ids,
            canonical_edge_table_sha256=canonical_edge_table_sha256,
        )

    @property
    def total_edges(self) -> int:
        return int(sum(value.numel() for value in self.canonical_row_ids.values()))

    def global_ids(self, edge_type: tuple[str, str, str], local_ids: torch.Tensor) -> torch.Tensor:
        rows = self.canonical_row_ids[edge_type][local_ids.detach().cpu().long()]
        return rows * 2 + int(self.direction_ids[edge_type])

    def canonical_rows(self, edge_type: tuple[str, str, str], local_ids: torch.Tensor) -> torch.Tensor:
        return self.canonical_row_ids[edge_type][local_ids.detach().cpu().long()]

    def to_dict(self) -> dict[str, Any]:
        rows = [
            {
                "relation_type_id": self.relation_type_ids[edge_type],
                "edge_type": list(edge_type),
                "direction": "reverse" if self.direction_ids[edge_type] else "forward",
                "count": int(self.canonical_row_ids[edge_type].numel()),
                "canonical_row_min": int(self.canonical_row_ids[edge_type].min()),
                "canonical_row_max": int(self.canonical_row_ids[edge_type].max()),
            }
            for edge_type in self.edge_types
        ]
        return {
            "definition": "canonical directed global edge ID = 2 * canonical kg_edge_table row ID + direction bit (0=forward, 1=generated reverse)",
            "n_edge_types": len(rows),
            "n_directed_edges": self.total_edges,
            "canonical_edge_table_sha256": self.canonical_edge_table_sha256,
            "rows": rows,
            "registry_hash": canonical_json_sha256(rows),
        }


class DeterministicTrainingSampler:
    """Wrap the historical sampler with explicit per-call CPU RNG seeds."""

    def __init__(
        self,
        graph: HeteroData,
        fanout: list[int],
        *,
        seed: int,
        trace_dir: Path | None = None,
        save_exact_ids: bool = False,
    ) -> None:
        torch.set_num_threads(1)
        self.graph = graph
        self.fanout = [int(value) for value in fanout]
        self.seed = int(seed)
        self.inner = MultiTypeFastPathUnionSampler(
            graph, self.fanout, seed=self.seed, fanout_profile="uniform"
        )
        self.node_registry = DirectedNodeRegistry.from_graph(graph)
        self.registry = DirectedEdgeRegistry.from_graph(graph)
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.save_exact_ids = bool(save_exact_ids)
        self.context = {"split": "unset", "epoch": -1}
        self.call_index = 0
        self.records: list[dict[str, Any]] = []

    def set_context(self, *, split: str, epoch: int) -> None:
        self.context = {"split": str(split), "epoch": int(epoch)}
        self.call_index = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "fanout": list(self.fanout),
            "context": dict(self.context),
            "call_index": int(self.call_index),
            "n_records": len(self.records),
            "edge_registry_hash": self.registry.to_dict()["registry_hash"],
            "node_registry_hash": self.node_registry.to_dict()["registry_hash"],
        }

    def _trace_sample(
        self,
        sampled: HeteroData,
        *,
        sample_seed: int,
        batch_hash: str,
    ) -> dict[str, Any]:
        node_arrays = []
        edge_arrays = []
        payload: dict[str, np.ndarray] = {}
        for node_index, node_type in enumerate(self.graph.node_types):
            if node_type not in sampled.node_types:
                continue
            local_ids = sampled[node_type].n_id.detach().cpu().long()
            global_ids = self.node_registry.global_ids(node_type, local_ids).numpy()
            node_arrays.append(np.asarray(global_ids, dtype=np.int64))
            if self.save_exact_ids:
                payload[f"node_local_{node_index:03d}"] = local_ids.numpy().astype(np.int64)
                payload[f"node_global_{node_index:03d}"] = np.asarray(global_ids, dtype=np.int64)
        relation_type_ids = []
        for edge_index, edge_type in enumerate(self.graph.edge_types):
            if edge_type not in sampled.edge_types or "e_id" not in sampled[edge_type]:
                continue
            local_ids = sampled[edge_type].e_id.detach().cpu().long()
            global_ids = self.registry.global_ids(edge_type, local_ids).numpy()
            edge_arrays.append(np.asarray(global_ids, dtype=np.int64))
            relation_type_ids.append(edge_index)
            if self.save_exact_ids:
                payload[f"edge_local_{edge_index:03d}"] = local_ids.numpy().astype(np.int64)
                payload[f"edge_global_{edge_index:03d}"] = np.asarray(global_ids, dtype=np.int64)
        all_nodes = np.concatenate(node_arrays) if node_arrays else np.empty(0, np.int64)
        all_edges = np.concatenate(edge_arrays) if edge_arrays else np.empty(0, np.int64)
        record = {
            "split": self.context["split"],
            "epoch": self.context["epoch"],
            "call_index": self.call_index,
            "sample_seed": int(sample_seed),
            "batch_identity_sha256": batch_hash,
            "n_sampled_nodes": int(sum(array.size for array in node_arrays)),
            "n_sampled_edges": int(sum(array.size for array in edge_arrays)),
            "n_relation_types": len(relation_type_ids),
            "sampled_node_ids_sha256": ndarray_sha256(all_nodes),
            "sampled_global_edge_ids_sha256": ndarray_sha256(all_edges),
            "relation_type_ids": json.dumps(relation_type_ids, separators=(",", ":")),
        }
        if self.trace_dir is not None and self.save_exact_ids:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            path = self.trace_dir / (
                f"{self.context['split']}_epoch_{self.context['epoch']:03d}_"
                f"call_{self.call_index:05d}.npz"
            )
            _atomic_npz(path, payload)
            record["exact_ids_path"] = str(path)
        self.records.append(record)
        self.call_index += 1
        return record

    def sample_candidate_batch(
        self,
        batch: dict[str, Any],
        *,
        device: torch.device,
        random_sampling: bool,
        non_blocking: bool = True,
    ):
        del random_sampling
        batch_hash = _batch_identity(batch)
        sample_seed = stable_seed(
            "CSKGSL_REPRODUCIBLE_KGSSL_ENCODER_v2",
            self.seed,
            self.context["split"],
            self.context["epoch"],
            self.call_index,
            batch_hash,
        )
        cpu_state = torch.get_rng_state()
        try:
            torch.manual_seed(sample_seed)
            sampled, seeds, profile = self.inner.sample_candidate_batch(
                batch,
                device=torch.device("cpu"),
                random_sampling=True,
                non_blocking=False,
            )
        finally:
            torch.set_rng_state(cpu_state)
        trace = self._trace_sample(
            sampled, sample_seed=sample_seed, batch_hash=batch_hash
        )
        profile.update(trace)
        sampled = move_hetero_to_device(sampled, device, non_blocking=non_blocking)
        return sampled, seeds, profile


class DeterministicGeneSampler:
    """One-gene-at-a-time sampler independent of order, batching, and workers."""

    def __init__(
        self,
        graph: HeteroData,
        fanout: list[int],
        *,
        experiment_id: str,
        canonical_edge_table: pd.DataFrame | None = None,
        relation_vocab: Mapping[str, int] | None = None,
        canonical_edge_table_sha256: str | None = None,
    ) -> None:
        torch.set_num_threads(1)
        self.graph = graph.cpu()
        self.fanout = [int(value) for value in fanout]
        self.experiment_id = str(experiment_id)
        self.inner = MultiTypeFastPathUnionSampler(
            self.graph, self.fanout, seed=0, fanout_profile="uniform"
        )
        self.node_registry = DirectedNodeRegistry.from_graph(self.graph)
        self.edge_registry = (
            CanonicalDirectedEdgeRegistry.from_graph_and_edge_table(
                self.graph,
                canonical_edge_table,
                relation_vocab,
                canonical_edge_table_sha256=canonical_edge_table_sha256,
            )
            if canonical_edge_table is not None
            else DirectedEdgeRegistry.from_graph(self.graph)
        )
        self.contract = {
            "experiment_id": self.experiment_id,
            "implementation": "per-gene single-thread PyG NeighborSampler fast-path with isolated CPU RNG state",
            "node_seed_type": "Gene",
            "num_hops": len(self.fanout),
            "fanout": list(self.fanout),
            "global_node_ids": "canonical node table row/global_node_index; per-type local n_id retained",
            "node_registry_hash": self.node_registry.to_dict()["registry_hash"],
            "global_edge_ids": self.edge_registry.to_dict()["definition"],
            "edge_registry_hash": self.edge_registry.to_dict()["registry_hash"],
            "gene_seed_formula": "SHA256(experiment_id, canonical global node ID, sampler contract hash) mod (2^63-1)",
        }
        self.contract["sampler_contract_hash"] = canonical_json_sha256(self.contract)

    def gene_seed(self, gene_local_id: int) -> int:
        global_node_id = int(self.node_registry.offsets["Gene"] + int(gene_local_id))
        return stable_seed(
            self.experiment_id,
            global_node_id,
            self.contract["sampler_contract_hash"],
        )

    def sample(self, gene_local_id: int) -> tuple[HeteroData, dict[str, Any]]:
        local_id = int(gene_local_id)
        seed = self.gene_seed(local_id)
        cpu_state = torch.get_rng_state()
        try:
            torch.manual_seed(seed)
            nodes, edges, sampler_time = self.inner._sample_seed_type(
                "Gene", torch.tensor([local_id], dtype=torch.long)
            )
            sampled, _, merge_time = self.inner._merge_sampled_ids(
                {"Gene": torch.tensor([local_id], dtype=torch.long)},
                {key: [value] for key, value in nodes.items()},
                {key: [value] for key, value in edges.items()},
            )
        finally:
            torch.set_rng_state(cpu_state)
        record = subgraph_record(
            sampled,
            graph=self.graph,
            node_registry=self.node_registry,
            edge_registry=self.edge_registry,
            gene_local_id=local_id,
            gene_seed=seed,
            sampler_time=sampler_time,
            merge_time=merge_time,
            fanout=self.fanout,
        )
        record["global_node_id"] = int(self.node_registry.offsets["Gene"] + local_id)
        return sampled, record


def subgraph_record(
    sampled: HeteroData,
    *,
    graph: HeteroData,
    node_registry: DirectedNodeRegistry,
    edge_registry: DirectedEdgeRegistry | CanonicalDirectedEdgeRegistry,
    gene_local_id: int,
    gene_seed: int,
    sampler_time: float,
    merge_time: float,
    fanout: list[int],
) -> dict[str, Any]:
    node_arrays: list[np.ndarray] = []
    edge_arrays: list[np.ndarray] = []
    relation_ids = []
    label_like_edge_count = 0
    label_pattern = re.compile(r"(^|[^a-z])(synthetic.?lethal|non.?sl|sl|sr)([^a-z]|$)", re.I)
    for node_type in graph.node_types:
        if node_type in sampled.node_types:
            local_ids = sampled[node_type].n_id.cpu().long()
            node_arrays.append(node_registry.global_ids(node_type, local_ids).numpy())
    for relation_id, edge_type in enumerate(graph.edge_types):
        if edge_type in sampled.edge_types and "e_id" in sampled[edge_type]:
            local_ids = sampled[edge_type].e_id.cpu().long()
            edge_arrays.append(edge_registry.global_ids(edge_type, local_ids).numpy())
            relation_ids.append(int(getattr(edge_registry, "relation_type_ids", {}).get(edge_type, relation_id)))
            if label_pattern.search(str(edge_type[1]).replace("rev__", "")):
                label_like_edge_count += int(local_ids.numel())
    nodes = np.concatenate(node_arrays) if node_arrays else np.empty(0, np.int64)
    edges = np.concatenate(edge_arrays) if edge_arrays else np.empty(0, np.int64)
    structure_payload = {
        "gene_local_id": int(gene_local_id),
        "gene_seed": int(gene_seed),
        "node_hash": ndarray_sha256(nodes),
        "edge_hash": ndarray_sha256(edges),
        "relation_type_ids": relation_ids,
    }
    return {
        "gene_local_id": int(gene_local_id),
        "gene_seed": int(gene_seed),
        "hop": len(fanout),
        "fanout": json.dumps(fanout, separators=(",", ":")),
        "n_nodes": int(sum(array.size for array in node_arrays)),
        "n_edges": int(sum(array.size for array in edge_arrays)),
        "n_relation_types": len(relation_ids),
        "relation_type_ids": json.dumps(relation_ids, separators=(",", ":")),
        "node_ids_sha256": structure_payload["node_hash"],
        "global_edge_ids_sha256": structure_payload["edge_hash"],
        "subgraph_hash": canonical_json_sha256(structure_payload),
        "sampler_time_sec": float(sampler_time),
        "merge_time_sec": float(merge_time),
        "label_like_edge_count": int(label_like_edge_count),
    }


def _atomic_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".npz", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_subgraph(
    path: Path,
    sampled: HeteroData,
    graph: HeteroData,
    *,
    edge_registry: DirectedEdgeRegistry | CanonicalDirectedEdgeRegistry | None = None,
) -> None:
    payload: dict[str, np.ndarray] = {}
    node_registry = DirectedNodeRegistry.from_graph(graph)
    edge_registry = edge_registry or DirectedEdgeRegistry.from_graph(graph)
    for node_index, node_type in enumerate(graph.node_types):
        if node_type in sampled.node_types:
            local_ids = sampled[node_type].n_id.cpu().long()
            payload[f"node_local_{node_index:03d}"] = local_ids.numpy().astype(np.int64)
            payload[f"node_global_{node_index:03d}"] = (
                node_registry.global_ids(node_type, local_ids).numpy().astype(np.int64)
            )
    for edge_index, edge_type in enumerate(graph.edge_types):
        if edge_type in sampled.edge_types and "e_id" in sampled[edge_type]:
            local_ids = sampled[edge_type].e_id.cpu().long()
            payload[f"edge_local_{edge_index:03d}"] = local_ids.numpy().astype(np.int64)
            payload[f"edge_global_{edge_index:03d}"] = (
                edge_registry.global_ids(edge_type, local_ids).numpy().astype(np.int64)
            )
            if isinstance(edge_registry, CanonicalDirectedEdgeRegistry):
                payload[f"edge_canonical_row_{edge_index:03d}"] = (
                    edge_registry.canonical_rows(edge_type, local_ids).numpy().astype(np.int64)
                )
                payload[f"edge_direction_{edge_index:03d}"] = np.full(
                    local_ids.numel(), edge_registry.direction_ids[edge_type], dtype=np.uint8
                )
    _atomic_npz(path, payload)


def load_subgraph(path: Path, graph: HeteroData) -> HeteroData:
    arrays = np.load(path, allow_pickle=False)
    out = HeteroData()
    dense_maps: dict[str, torch.Tensor] = {}
    for node_index, node_type in enumerate(graph.node_types):
        key = f"node_local_{node_index:03d}"
        if key not in arrays:
            continue
        n_id = torch.from_numpy(arrays[key].astype(np.int64, copy=True)).long()
        out[node_type].x = graph[node_type].x[n_id]
        out[node_type].num_nodes = int(n_id.numel())
        out[node_type].n_id = n_id
        dense = torch.full((int(graph[node_type].num_nodes),), -1, dtype=torch.long)
        dense[n_id] = torch.arange(n_id.numel(), dtype=torch.long)
        dense_maps[node_type] = dense
    for edge_index, edge_type in enumerate(graph.edge_types):
        key = f"edge_local_{edge_index:03d}"
        if key not in arrays:
            continue
        src_type, _, dst_type = edge_type
        e_id = torch.from_numpy(arrays[key].astype(np.int64, copy=True)).long()
        original = graph[edge_type].edge_index[:, e_id]
        src = dense_maps[src_type][original[0]]
        dst = dense_maps[dst_type][original[1]]
        keep = (src >= 0) & (dst >= 0)
        if bool(keep.any()):
            out[edge_type].edge_index = torch.stack([src[keep], dst[keep]], dim=0)
            out[edge_type].e_id = e_id[keep]
    return out
