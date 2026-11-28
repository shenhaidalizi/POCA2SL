"""Generate PAN explanation evidence from a frozen head and endpoint subgraphs."""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from .archive_batch import ArchiveBatchReplayAdapter
from .budget import exact_select, integers
from .hgt import HGTKGEncoder
from .graph_assets import GraphAssets
from .hgt_intervention import (
    flat_mask_slices,
    masked_encoder_forward_dtype,
    unmasked_encoder_forward_dtype,
)
from .pan import NaiveNoESMModel
from .physical_deletion import filter_message_edges, flat_keep_to_relation_masks
from .reproduce import FEATURES, FOLDS, SETTINGS, _fold_dir, _restore_pan_features
from .shapley import coalition_membership, exact_group_shapley
from .train_pan import _loader, _reference, file_sha256

SCHEMA = "poca2sl-explanation-v1"
ROLES = ("A", "B")
MODALITIES = ("kg", "tcga", "poe", "ppi", "pathway", "depmap")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _precision(device, tf32):
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32


@dataclass
class Endpoint:
    graph: HeteroData
    seed: int
    rows: list
    slices: dict

    @classmethod
    def load(cls, root, gene, device, *, include_messages=True):
        assets = root if isinstance(root, GraphAssets) else GraphAssets(root)
        packed = assets.load(gene, include_messages=include_messages)
        graph = HeteroData()
        for node, fields in packed["nodes"].items():
            for key, tensor in fields.items():
                graph[node][key] = tensor
        observed = []
        for rel, fields in packed["edges"]:
            for key, tensor in fields.items():
                graph[tuple(rel)][key] = tensor
            observed.extend([tuple(rel)] * fields["edge_index"].shape[1])
        rows = packed["messages"] if include_messages else []
        if include_messages and [rel[1] for rel in observed] != [row["directed_relation"] for row in rows]:
            raise ValueError(f"Misaligned message metadata for {gene}")
        rows = [{**row, "source_type": dst if row.get("direction") == "reverse" else src,
                 "target_type": src if row.get("direction") == "reverse" else dst}
                for row, (src, _, dst) in zip(rows, observed)] if include_messages else []
        positions = (graph["Gene"].n_id == packed["gene_local_id"]).nonzero().flatten()
        if len(positions) != 1:
            raise ValueError(f"Expected exactly one seed node for {gene}")
        return cls(graph.to(device), int(positions.item()), rows, flat_mask_slices(graph)[1])


def _project_non_graph(model, a, b, features):
    poe, _, _ = model.tcga_poe(a, b, features)
    return {
        "tcga": model.tcga(a, b, features["tcga"]),
        "poe": poe,
        "ppi": model.ppi(a, b, features["ppi"]),
        "pathway": model.pathway(a, b, features["pathway"]),
        "depmap": model.depmap(a, b, features["depmap"]),
    }


def load_encoder(graph_dir, checkpoint, device):
    graph = read_json(graph_dir / "encoder.json")
    encoder = HGTKGEncoder(
        (graph["node_types"], [tuple(rel) for rel in graph["edge_types"]]),
        graph["node_counts"], **graph["parameters"],
    )
    encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return encoder.to(device).eval().requires_grad_(False)


class PairRuntime:
    def __init__(self, assets, genes, cv, fold, device, archive_row, *,
                 head_dir=None, kg_cache=None, encoder_checkpoint=None):
        self.device = device
        self.fold_dir = head_dir or _fold_dir(assets, "PAN", cv, fold)
        config = read_json(self.fold_dir / "head.json")
        if config.get("CV", cv) != cv or config.get("fold", fold) != fold:
            raise ValueError("The supplied head belongs to a different CV split or fold")
        feature_dir = assets / "pan_features"
        index_file = feature_dir / "gene_index.parquet"
        if "index_sha256" in config and config["index_sha256"] != file_sha256(index_file):
            raise ValueError("The supplied gene index differs from the one used to train the head")
        index = pd.read_parquet(index_file).sort_values("row_id")
        if (not np.array_equal(index["row_id"], np.arange(len(index)))
                or not index["gene_symbol"].is_unique):
            raise ValueError("PAN gene index must be unique and contiguous")
        self.index = index.set_index("gene_symbol")["row_id"]
        if any(gene not in self.index for gene in genes):
            raise ValueError(f"Both genes must occur in the frozen feature index: {genes}")
        cache = kg_cache or feature_dir / "kg.npy"
        graph_dir = assets / "graph"
        checkpoint = encoder_checkpoint or graph_dir / "encoder.pt"
        if ("kg_sha256" in config and file_sha256(cache) != config["kg_sha256"]
                or "encoder_sha256" in config and file_sha256(checkpoint) != config["encoder_sha256"]):
            raise ValueError("The supplied KG cache or encoder differs from the one used to train the head")
        if kg_cache is not None and "encoder_sha256" not in config:
            raise ValueError("A custom KG cache requires a head trained with its encoder metadata")
        if encoder_checkpoint is not None and "encoder_sha256" not in config:
            raise ValueError("A custom encoder requires a matching KG cache and trained head")
        raw = {name: np.asarray(np.load(cache if name == "kg" else feature_dir / f"{name}.npy", mmap_mode="r"),
                               dtype=np.float32) for name in FEATURES}
        self.features = _restore_pan_features(raw, config, device)
        self.head = NaiveNoESMModel(config["dims"], config["source_slices"]).to(device)
        self.head.load_state_dict(torch.load(self.fold_dir / "head.pt", map_location=device,
                                             weights_only=True))
        self.head.eval().requires_grad_(False)
        frame = pd.read_parquet(self.fold_dir / "split.parquet")
        matches = (frame.gene_a.eq(genes[0]) & frame.gene_b.eq(genes[1])) | (
            frame.gene_a.eq(genes[1]) & frame.gene_b.eq(genes[0]))
        positions = np.flatnonzero(matches.to_numpy())
        if archive_row is None and len(positions) > 1:
            raise ValueError("Multiple split rows match; supply --archive-row")
        if archive_row is None and len(positions) == 1:
            archive_row = int(positions[0])
        if archive_row is not None:
            if archive_row not in positions:
                raise ValueError("Requested archive row does not contain this gene pair")
            genes = tuple(frame.iloc[archive_row][["gene_a", "gene_b"]])
        else:
            frame = pd.DataFrame([dict(zip(("gene_a", "gene_b"), genes))])
        self.genes = genes
        graphs = GraphAssets(graph_dir)
        self.identity = {
            "cohort": "PAN", "CV": cv, "fold": fold,
            "head_sha256": file_sha256(self.fold_dir / "head.pt"),
            "head_config_sha256": file_sha256(self.fold_dir / "head.json"),
            "encoder_sha256": file_sha256(checkpoint),
            "kg_sha256": file_sha256(cache),
            "features_sha256": {
                name: file_sha256(feature_dir / f"{name}.npy")
                for name in FEATURES if name != "kg"
            },
            "index_sha256": file_sha256(index_file),
            "graph_inputs_sha256": {
                gene: graphs.fingerprint(gene) for gene in genes
            },
        }
        self.archive_row = archive_row
        self.archived_logit = None
        if archive_row is not None and (self.fold_dir / "saved.parquet").is_file():
            saved = pd.read_parquet(self.fold_dir / "saved.parquet", columns=["pair_key", "logit"])
            if saved.iloc[archive_row].pair_key != frame.iloc[archive_row].pair_key:
                raise ValueError("Archived prediction and split pairs do not match")
            self.archived_logit = float(saved.iloc[archive_row].logit)
        row = archive_row if archive_row is not None else 0
        batch_size = config.get("evaluation_batch_size", 2048)
        self.native = ArchiveBatchReplayAdapter(
            self.head, self.features, frame, self.index, row, config["scalers"]["kg"], device,
            batch_size=batch_size,
        )
        self.encoder = load_encoder(graph_dir, checkpoint, device)
        self.endpoints = {role: Endpoint.load(graphs, gene, device)
                          for role, gene in zip(ROLES, genes, strict=True)}
        self.layers = len(self.encoder.convs)
        if self.layers != 2:
            raise ValueError("The paper uses a two-layer encoder")
        self.encoder64 = copy.deepcopy(self.encoder).double()
        a, b = self.native.gene_a, self.native.gene_b
        _precision(device, False)
        with torch.no_grad():
            self.static64 = {key: value.double() for key, value in
                             _project_non_graph(self.head, a, b, self.features).items()}
        self.high_precision = ArchiveBatchReplayAdapter(
            copy.deepcopy(self.head).double(),
            {key: value.double() if value.is_floating_point() else value
             for key, value in self.features.items()},
            frame, self.index, row, config["scalers"]["kg"], device, batch_size=batch_size,
        )

    def gated(self, role, mask):
        endpoint = self.endpoints[role]
        return masked_encoder_forward_dtype(
            self.encoder64, endpoint.graph, mask, endpoint.slices
        )["Gene"][endpoint.seed]

    def deleted(self, role, removed):
        endpoint = self.endpoints[role]
        keep = torch.ones(len(endpoint.rows), dtype=torch.bool, device=self.device)
        keep[list(removed)] = False
        masks = flat_keep_to_relation_masks(endpoint.graph, keep, endpoint.slices)
        graph = filter_message_edges(endpoint.graph, masks)
        _precision(self.device, False)
        return unmasked_encoder_forward_dtype(self.encoder, graph)["Gene"][endpoint.seed]

    @torch.no_grad()
    def modality_contributions(self):
        reference_path = self.fold_dir / "modality_reference.pt"
        train_path = self.fold_dir / "train.parquet"
        if reference_path.is_file():
            reference = torch.load(reference_path, map_location=self.device, weights_only=True)
        elif train_path.is_file():
            train = pd.read_parquet(train_path, columns=["gene_a", "gene_b", "label"])
            loader = _loader(train, self.index, 2048, self.device)
            reference = {k: v.to(self.device) for k, v in
                         _reference(self.head, loader, self.features, self.device).items()}
        else:
            return None
        a, b = self.native.gene_a, self.native.gene_b
        position = self.native.position
        _precision(self.device, True)
        branches = _project_non_graph(self.head, a, b, self.features)
        branches["kg"] = self.head.kg(a, b, self.features["kg"])
        example = torch.stack([branches[k][position] for k in MODALITIES])
        baseline = torch.stack([reference[k] for k in MODALITIES])
        masks = torch.from_numpy(coalition_membership(len(MODALITIES))).to(self.device)
        mixed = torch.where(masks.unsqueeze(-1), example, baseline)
        kg, tcga, poe, ppi, pathway, depmap = mixed.unbind(dim=1)
        values = self.head.decoder(torch.cat(
            [kg, tcga, poe, torch.zeros_like(kg), ppi, pathway, depmap], dim=1
        )).squeeze(-1).cpu().numpy()
        scores = exact_group_shapley(values, n_groups=len(MODALITIES))
        return {"reference": "train_fold_projected_mean", "base_logit": float(values[0]),
                "full_logit": float(values[-1]), "signed_shapley": dict(zip(MODALITIES, scores))}


def _attribution(runtime, steps):
    _precision(runtime.device, False)
    zero = {role: torch.zeros(len(ep.rows), dtype=torch.float64, device=runtime.device)
            for role, ep in runtime.endpoints.items()}
    with torch.no_grad():
        partners = {role: [runtime.gated(role, mask) for mask in (z, z + 1)]
                    for role, z in zero.items()}
        states = {f"f{i}{j}": float(runtime.high_precision.forward_high_precision(
            a, b, runtime.static64
        )) for i, a in enumerate(partners["A"]) for j, b in enumerate(partners["B"])}
    result = {}
    for role, mask_zero in zero.items():
        opposite = partners["B" if role == "A" else "A"]

        def score(mask):
            own = runtime.gated(role, mask)
            values = [(own, other) if role == "A" else (other, own) for other in opposite]
            return 0.5 * sum(runtime.high_precision.forward_high_precision(
                a, b, runtime.static64) for a, b in values)

        total = torch.zeros_like(mask_zero)
        if total.numel():
            for index in range(steps):
                mask = torch.full_like(total, (index + 0.5) / steps).requires_grad_()
                total += torch.autograd.grad(score(mask), mask)[0].detach() / steps
            one = torch.ones_like(total).requires_grad_()
            gradient = torch.autograd.grad(score(one), one)[0].detach()
        else:
            gradient = total
        gap = (0.5 * (states["f10"] - states["f00"] + states["f11"] - states["f01"])
               if role == "A" else
               0.5 * (states["f01"] - states["f00"] + states["f11"] - states["f10"]))
        if not (torch.isfinite(total).all() and torch.isfinite(gradient).all()
                and math.isfinite(gap)):
            raise FloatingPointError(f"Non-finite attribution for endpoint {role}")
        result[role] = (total.cpu().tolist(), gradient.cpu().tolist(), float(total.sum()) - gap, gap)
    return result, states


def candidate_groups(messages, layers=2, budget=10, top=32):
    bound = defaultdict(list)
    for index, message in enumerate(messages):
        bound[(message["endpoint"], int(message["binding_id"]))].append(index)
    groups = {f"{role}:{gid:012d}": members for (role, gid), members in bound.items()}
    ids = sorted(gid for gid, members in groups.items() if len(members) * layers <= budget)
    costs = {gid: len(groups[gid]) * layers for gid in ids}
    candidates = set()
    for field in ("ig_average", "gradient_times_mask"):
        weights, _ = integers([row[field] for row in messages])
        utility = {gid: sum(weights[i] for i in groups[gid]) for gid in ids}
        best = exact_select(ids, [costs[g] for g in ids], [utility[g] for g in ids], budget)
        candidates.update(sorted(ids, key=lambda gid: (-utility[gid], gid))[:top])
        if best is not None:
            candidates.update(best[1])
    return groups, costs, sorted(candidates)


def explain(runtime, steps=1024, budget=10):
    if steps < 1 or budget < 1:
        raise ValueError("Integration steps and message budget must be positive")
    attr, states = _attribution(runtime, steps)
    messages = []
    for role, endpoint in runtime.endpoints.items():
        for index, row in enumerate(endpoint.rows):
            messages.append({**row, "id": f"{role}:{index}", "endpoint": role, "index": index,
                             "ig_average": attr[role][0][index],
                             "gradient_times_mask": attr[role][1][index]})
    groups, costs, pool = candidate_groups(messages, runtime.layers, budget)
    cache = {}

    def bound(ids):
        removed = {role: set() for role in ROLES}
        for gid in ids:
            for index in groups[gid]:
                message = messages[index]
                removed[message["endpoint"]].add(message["index"])
        return removed

    @torch.no_grad()
    def score(removal):
        embeddings = []
        for role in ROLES:
            key = role, tuple(sorted(removal[role]))
            if key not in cache:
                cache[key] = runtime.deleted(*key)
            embeddings.append(cache[key])
        _precision(runtime.device, True)
        return float(runtime.native.forward(*embeddings))

    full = score(bound([]))
    single = {gid: full - score(bound([gid])) for gid in pool}
    weights, _ = integers(list(single.values()))
    picked = exact_select(pool, [costs[g] for g in pool], weights, budget)
    if picked is None:
        raise ValueError(f"No exact B={budget} message set is feasible")
    selected = picked[1]
    removal = bound(selected)
    all_indices = {role: set(range(len(ep.rows))) for role, ep in runtime.endpoints.items()}
    kept = score({role: all_indices[role] - removal[role] for role in ROLES})
    deleted, empty = score(removal), score(all_indices)
    _precision(runtime.device, True)
    with torch.no_grad():
        cached = float(runtime.native.forward())
    return {
        "schema": SCHEMA,
        "genes": list(runtime.genes),
        "archive_row": runtime.archive_row,
        "method": "Final-D-local", "steps": steps, "budget": budget,
        "layers": runtime.layers, "identity": runtime.identity,
        "budget_unit": "directed message occurrences across HGT layers",
        "modality_attribution": runtime.modality_contributions(),
        "endpoint_topology": {"gated_logits": states,
                              "signed_contribution": {role: attr[role][3] for role in ROLES}},
        "ig_completeness_residual": {role: attr[role][2] for role in ROLES},
        "prediction": {"cached_logit": cached, "full_logit": full,
                       "deleted_logit": deleted, "kept_logit": kept, "empty_logit": empty,
                       "deletion_signed": full - deleted,
                       "archived_logit": runtime.archived_logit,
                       "archive_logit_error": None if runtime.archived_logit is None
                       else abs(full - runtime.archived_logit)},
        "messages": messages,
        "candidates": [{"id": gid, "cost": costs[gid], "deletion_signed": single[gid],
                        "message_ids": [messages[i]["id"] for i in groups[gid]]}
                       for gid in pool],
        "selected_groups": list(selected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gene_a")
    parser.add_argument("gene_b")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cv", choices=SETTINGS, required=True)
    parser.add_argument("--fold", choices=FOLDS, type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--archive-row", type=int)
    parser.add_argument("--head-dir", type=Path)
    parser.add_argument("--kg-cache", type=Path)
    parser.add_argument("--encoder-checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--agent-case", type=Path,
                        help="Also create an input directory for poca2sl-agent run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    if args.agent_case is not None and args.agent_case.exists():
        parser.error("--agent-case already exists")
    runtime = PairRuntime(args.assets, (args.gene_a, args.gene_b), args.cv, args.fold,
                          torch.device(args.device), args.archive_row, head_dir=args.head_dir,
                          kg_cache=args.kg_cache, encoder_checkpoint=args.encoder_checkpoint)
    evidence = explain(runtime, args.steps, args.budget)
    evidence.update(CV=args.cv, fold=args.fold)
    write_json(args.output, evidence)
    if args.agent_case is not None:
        from cskgsl_explain_agent.portable_evidence import pack
        pack(args.output, args.agent_case, args.assets)
    print(args.output)


if __name__ == "__main__":
    main()
