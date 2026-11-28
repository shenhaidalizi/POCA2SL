"""Restore the released, compact endpoint subgraphs without the original repo."""

import re
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .train_pan import file_sha256


def gene_symbol(value):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", ".."}:
        raise ValueError(f"Invalid gene symbol: {value!r}")
    return value


class GraphAssets:
    def __init__(self, root):
        self.root = root
        self.registry = self.graph = self.edges = None

    def path(self, gene):
        packed = self.root / "genes" / f"{gene_symbol(gene)}.pt"
        if packed.is_file():
            return packed
        if self.registry is None:
            path = self.root / "gene_registry.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"No prepared graph for {gene}: {packed}")
            self.registry = pd.read_parquet(path).set_index("gene_symbol", verify_integrity=True)
        if gene not in self.registry.index:
            raise ValueError(f"No prepared graph for {gene} in the release registry")
        base = (self.root / "subgraphs").resolve()
        path = (base / self.registry.at[gene, "subgraph_path"]).resolve()
        if not path.is_relative_to(base) or path.suffix != ".npz":
            raise ValueError(f"Invalid subgraph path for {gene}")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def fingerprint(self, gene):
        path = self.path(gene)
        result = file_sha256(path)
        if path.suffix == ".npz" and "subgraph_file_sha256" in self.registry.columns:
            if result != self.registry.at[gene, "subgraph_file_sha256"]:
                raise ValueError(f"Corrupt subgraph file for {gene}")
        return result

    def _canonical(self, rows):
        if self.edges is None:
            self.edges = pq.ParquetFile(self.root / "canonical_edges.parquet")
            self.row_starts = np.cumsum([0] + [
                self.edges.metadata.row_group(i).num_rows for i in range(self.edges.num_row_groups)])
        rows_by_group, records = {}, {}
        for cid in set(rows):
            group = bisect_right(self.row_starts, cid) - 1
            if not 0 <= group < self.edges.num_row_groups:
                raise ValueError(f"Unknown canonical edge row: {cid}")
            rows_by_group.setdefault(group, []).append(cid)
        columns = ("head_id", "head_name", "relation", "tail_id", "tail_name", "source")
        for group, ids in rows_by_group.items():
            selected = self.edges.read_row_group(group, columns=columns).take(
                pa.array([cid - int(self.row_starts[group]) for cid in ids]))
            records.update(zip(ids, selected.to_pylist(), strict=True))
        return records

    def load(self, gene, *, include_messages=True):
        path = self.path(gene)
        if path.suffix == ".pt":
            return torch.load(path, map_location="cpu", weights_only=True)
        if self.graph is None:
            # The separately distributed canonical PyG graph is a trusted input.
            self.graph = torch.load(self.root / "kg_hetero.pt", map_location="cpu", weights_only=False)
        graph = self.graph
        nodes, dense, edges = {}, {}, []
        pending = []
        with np.load(path, allow_pickle=False) as stored:
            for index, kind in enumerate(graph.node_types):
                field = f"node_local_{index:03d}"
                if field not in stored:
                    continue
                ids = torch.as_tensor(stored[field], dtype=torch.long)
                nodes[kind] = {"x": graph[kind].x[ids], "n_id": ids}
                mapping = torch.full((graph[kind].num_nodes,), -1, dtype=torch.long)
                mapping[ids] = torch.arange(ids.numel(), dtype=torch.long)
                dense[kind] = mapping
            for index, rel in enumerate(graph.edge_types):
                field = f"edge_local_{index:03d}"
                if field not in stored:
                    continue
                edge_ids = torch.as_tensor(stored[field], dtype=torch.long)
                source, target = graph[rel].edge_index[:, edge_ids]
                source, target = dense[rel[0]][source], dense[rel[-1]][target]
                keep = (source >= 0) & (target >= 0)
                if keep.any():
                    edges.append((rel, {"edge_index": torch.stack([source[keep], target[keep]])}))
                    if include_messages:
                        ids = stored[f"edge_canonical_row_{index:03d}"][keep.numpy()].tolist()
                        pending.extend((rel, cid) for cid in ids)
        canonical = self._canonical(cid for _, cid in pending) if pending else {}
        messages = []
        for rel, cid in pending:
            row = canonical[cid]
            reverse = rel[1].startswith("rev__")
            if row["relation"] != rel[1].removeprefix("rev__"):
                raise ValueError("Subgraph and canonical edge table disagree")
            messages.append({
                "binding_id": cid, "global_edge_id": 2 * cid + int(reverse),
                "directed_relation": rel[1], "relation": row["relation"],
                "source_id": row["head_id"], "source": row["head_name"],
                "target_id": row["tail_id"], "target": row["tail_name"],
                "direction": "reverse" if reverse else "forward", "source_database": row["source"],
            })
        return {"nodes": nodes, "edges": edges, "messages": messages,
                "gene_local_id": int(self.registry.at[gene, "gene_local_id"])}
