from __future__ import annotations

import json
import math
import resource
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn

from .kg_ssl_pair_context import HGTKGPairContextPretrainModel
from .kg_ssl_losses import edge_recovery_loss
from .kg_ssl_pair_context_losses import classification_metrics, head_metrics, pair_context_loss
from .sampling import MultiTypeFastPathUnionSampler, PersistentCandidateEdgeBatchSampler, sampled_graph_stats

def make_relation_mapping(candidate_path: Path, min_edge_class_count: int) -> dict[str, int]:
    labels = pd.read_parquet(candidate_path, columns=["label_relation_type"])["label_relation_type"].astype(str)
    counts = labels.value_counts()
    classes = []
    use_other = False
    for label, count in counts.items():
        if label == "no-type":
            continue
        if int(count) < int(min_edge_class_count):
            use_other = True
        else:
            classes.append(str(label))
    classes = sorted(classes)
    if use_other:
        classes.append("other-relation")
    classes.append("no-type")
    mapping = {label: idx for idx, label in enumerate(classes)}
    for label, count in counts.items():
        label = str(label)
        if label in mapping:
            continue
        if label != "no-type":
            mapping[label] = mapping["other-relation"]
    return mapping


def gather_endpoint_embeddings(h_dict: dict[str, torch.Tensor], sampled, batch: dict[str, Any], device: torch.device):
    if "src_local_id" in batch and "dst_local_id" in batch:
        src_local = batch["src_local_id"].to(device, non_blocking=True).long()
        dst_local = batch["dst_local_id"].to(device, non_blocking=True).long()
    else:
        lookup = {
            kind: {int(node): pos for pos, node in enumerate(
                sampled[kind].n_id.tolist() if "n_id" in sampled[kind]
                else range(sampled[kind].num_nodes))}
            for kind in sampled.node_types
        }
        src_local, dst_local = (
            torch.tensor([lookup[str(kind)][int(node)] for kind, node in
                          zip(batch[f"{side}_node_type"], batch[f"{side}_node_id"].tolist())],
                         dtype=torch.long, device=device)
            for side in ("src", "dst")
        )
    if "src_type_id" in batch and "dst_type_id" in batch and "node_type_names" in batch:
        node_type_names = tuple(str(item) for item in batch["node_type_names"])
        template = next(iter(h_dict.values()))
        h_src = template.new_empty((int(src_local.numel()), int(template.size(-1))))
        h_dst = template.new_empty((int(dst_local.numel()), int(template.size(-1))))
        src_type_id = batch["src_type_id"].cpu().long()
        dst_type_id = batch["dst_type_id"].cpu().long()
        for type_id in torch.unique(src_type_id, sorted=True).tolist():
            node_type = node_type_names[int(type_id)]
            indices_cpu = (src_type_id == int(type_id)).nonzero(as_tuple=False).flatten()
            indices = indices_cpu.to(device, non_blocking=True)
            h_src[indices] = h_dict[str(node_type)][src_local[indices]]
        for type_id in torch.unique(dst_type_id, sorted=True).tolist():
            node_type = node_type_names[int(type_id)]
            indices_cpu = (dst_type_id == int(type_id)).nonzero(as_tuple=False).flatten()
            indices = indices_cpu.to(device, non_blocking=True)
            h_dst[indices] = h_dict[str(node_type)][dst_local[indices]]
        return h_src, h_dst
    src_chunks = []
    dst_chunks = []
    for idx, node_type in enumerate(batch["src_node_type"]):
        src_chunks.append(h_dict[str(node_type)][src_local[idx]])
    for idx, node_type in enumerate(batch["dst_node_type"]):
        dst_chunks.append(h_dict[str(node_type)][dst_local[idx]])
    return torch.stack(src_chunks, dim=0), torch.stack(dst_chunks, dim=0)


def cpu_rss_mb() -> float:
    try:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return float("nan")


def edge_iterator(
    batcher: PersistentCandidateEdgeBatchSampler | None,
    *,
    epoch: int,
    shuffle: bool,
) -> Iterable[dict[str, Any]]:
    if batcher is None:
        return iter(())
    return batcher.iter_epoch(epoch=epoch, shuffle=shuffle)


def next_or_restart(
    state: dict[str, Any],
    batcher: PersistentCandidateEdgeBatchSampler | None,
    *,
    epoch: int,
    shuffle: bool,
) -> dict[str, Any] | None:
    if batcher is None:
        return None
    iterator = state.get("iterator")
    if iterator is None:
        iterator = iter(edge_iterator(batcher, epoch=epoch, shuffle=shuffle))
        state["iterator"] = iterator
    try:
        return next(iterator)
    except StopIteration:
        iterator = iter(edge_iterator(batcher, epoch=epoch + 10_000, shuffle=shuffle))
        state["iterator"] = iterator
        try:
            return next(iterator)
        except StopIteration:
            return None


def pair_embeddings(h_dict: dict[str, torch.Tensor], batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    src_local = batch["src_local_id"].to(device, non_blocking=True).long()
    dst_local = batch["dst_local_id"].to(device, non_blocking=True).long()
    h_gene = h_dict["Gene"]
    return h_gene[src_local], h_gene[dst_local]


def run_epoch(
    *,
    model: HGTKGPairContextPretrainModel,
    sampler: MultiTypeFastPathUnionSampler,
    pair_loader,
    edge_batcher: PersistentCandidateEdgeBatchSampler | None,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    config: dict[str, Any],
    device: torch.device,
    max_batches: int,
    epoch: int,
    split: str,
    profile_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    train = optimizer is not None
    model.train(mode=train)
    pair_loss_sum = 0.0
    per_head_loss_sum: dict[str, float] = {}
    edge_loss_sum = 0.0
    total_loss_sum = 0.0
    n_pairs = 0
    n_batches = 0
    n_edge_batches = 0
    gradient_norms: list[float] = []
    nonfinite_gradient_norm_count = 0
    true_by_head: dict[str, list[int]] = {}
    pred_by_head: dict[str, list[int]] = {}
    pred_rows: list[pd.DataFrame] = []
    edge_state: dict[str, Any] = {}
    edge_true: list[int] = []
    edge_pred: list[int] = []

    for batch_idx, batch in enumerate(pair_loader, start=1):
        if int(max_batches) > 0 and batch_idx > int(max_batches):
            break
        sample_t0 = time.time()
        sampled, _, sample_profile = sampler.sample_candidate_batch(
            batch,
            device=device,
            random_sampling=train,
            non_blocking=bool(config.get("non_blocking_transfer", True)),
        )
        sample_elapsed = time.time() - sample_t0
        if not sample_profile:
            n_nodes, n_edges, edge_counts = sampled_graph_stats(sampled)
            sample_profile = {
                "sample_time_sec": sample_elapsed,
                "sampled_total_nodes": int(n_nodes),
                "sampled_total_edges": int(n_edges),
                "top_sampled_edge_types": dict(sorted(edge_counts.items(), key=lambda item: item[1], reverse=True)[:20]),
            }
        labels = {head: value.to(device, non_blocking=True).long() for head, value in batch["labels"].items()}
        if train:
            optimizer.zero_grad(set_to_none=True)
        grad_context = torch.enable_grad() if train else torch.no_grad()
        forward_t0 = time.time()
        with grad_context:
            with torch.amp.autocast("cuda", enabled=bool(config["amp"] and device.type == "cuda")):
                h_dict = model.encode(sampled)
                h_a, h_b = pair_embeddings(h_dict, batch, device)
                logits = model.pair_context_heads(model.pair_features(h_a, h_b))
                p_loss, per_head_loss = pair_context_loss(
                    logits,
                    labels,
                    head_weights=config.get("head_weights") or None,
                )
                e_loss = torch.tensor(0.0, device=device)
                edge_batch = next_or_restart(edge_state, edge_batcher, epoch=epoch, shuffle=train)
                if edge_batch is not None and float(config["lambda_edge"]) > 0 and model.edge_head is not None:
                    edge_sampled, _, _ = sampler.sample_candidate_batch(
                        edge_batch,
                        device=device,
                        random_sampling=train,
                        non_blocking=bool(config.get("non_blocking_transfer", True)),
                    )
                    edge_h = model.encode(edge_sampled)
                    h_src, h_dst = gather_endpoint_embeddings(edge_h, edge_sampled, edge_batch, device)
                    edge_logits = model.edge_head(h_src, h_dst)
                    edge_labels = edge_batch["edge_label"].to(device, non_blocking=True).long()
                    e_loss = edge_recovery_loss(edge_logits, edge_labels)
                    edge_true.extend(edge_labels.detach().cpu().tolist())
                    edge_pred.extend(edge_logits.argmax(dim=-1).detach().cpu().tolist())
                    n_edge_batches += 1
                loss = float(config["lambda_pair_context"]) * p_loss + float(config["lambda_edge"]) * e_loss
        forward_elapsed = time.time() - forward_t0
        if train:
            backward_t0 = time.time()
            scaler.scale(loss).backward()
            gradient_norm = None
            if float(config["gradient_clip"]) > 0:
                scaler.unscale_(optimizer)
                gradient_norm = nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["gradient_clip"])
                )
            backward_elapsed = time.time() - backward_t0
            optimizer_t0 = time.time()
            scaler.step(optimizer)
            scaler.update()
            optimizer_elapsed = time.time() - optimizer_t0
            if gradient_norm is not None:
                gradient_value = float(gradient_norm.detach().cpu())
                if math.isfinite(gradient_value):
                    gradient_norms.append(gradient_value)
                else:
                    nonfinite_gradient_norm_count += 1
        else:
            backward_elapsed = 0.0
            optimizer_elapsed = 0.0

        batch_size = int(batch["pair_id"].numel())
        n_batches += 1
        n_pairs += batch_size
        pair_loss_sum += float(p_loss.detach().cpu()) * batch_size
        for head, head_loss in per_head_loss.items():
            per_head_loss_sum[head] = per_head_loss_sum.get(head, 0.0) + (
                float(head_loss.detach().cpu()) * batch_size
            )
        edge_loss_sum += float(e_loss.detach().cpu())
        total_loss_sum += float(loss.detach().cpu()) * batch_size
        for head, value in logits.items():
            pred = value.argmax(dim=-1).detach().cpu().tolist()
            true = labels[head].detach().cpu().tolist()
            true_by_head.setdefault(head, []).extend(true)
            pred_by_head.setdefault(head, []).extend(pred)
        if not train:
            row_payload: dict[str, Any] = {"pair_id": batch["pair_id"].cpu().numpy()}
            for head, value in logits.items():
                probs = torch.softmax(value.detach().float().cpu(), dim=-1)
                row_payload[f"{head}_true"] = labels[head].detach().cpu().numpy()
                row_payload[f"{head}_pred"] = probs.argmax(dim=-1).numpy()
                row_payload[f"{head}_confidence"] = probs.max(dim=-1).values.numpy()
            pred_rows.append(pd.DataFrame(row_payload))
        if int(config.get("profile_steps_every", 0)) > 0 and batch_idx % int(config.get("profile_steps_every", 0)) == 0:
            step_time = sample_elapsed + forward_elapsed + backward_elapsed + optimizer_elapsed
            profile_rows.append(
                {
                    "epoch": int(epoch),
                    "split": str(split),
                    "step": int(batch_idx),
                    "num_pairs": batch_size,
                    "sample_time_sec": float(sample_elapsed),
                    "forward_time_sec": float(forward_elapsed),
                    "backward_time_sec": float(backward_elapsed),
                    "optimizer_time_sec": float(optimizer_elapsed),
                    "step_time_sec": float(step_time),
                    "sample_time_fraction": float(sample_elapsed / max(step_time, 1e-9)),
                    "sampled_total_nodes": int(sample_profile.get("sampled_total_nodes", 0)),
                    "sampled_total_edges": int(sample_profile.get("sampled_total_edges", 0)),
                    "gpu_max_allocated_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0,
                    "cpu_rss_mb": cpu_rss_mb(),
                    "top_sampled_edge_types": json.dumps(sample_profile.get("top_sampled_edge_types", {}), sort_keys=True),
                    "batch_plan_hash": str(batch.get("batch_plan_hash", "")),
                }
            )

    metrics = head_metrics(true_by_head, pred_by_head)
    if "core_common_neighbor_accuracy" in metrics:
        metrics["common_neighbor_accuracy"] = metrics["core_common_neighbor_accuracy"]
    if "core_common_neighbor_macro_f1" in metrics:
        metrics["common_neighbor_macro_f1"] = metrics["core_common_neighbor_macro_f1"]
    if edge_true:
        edge_metrics = classification_metrics(edge_true, edge_pred)
        metrics["edge_recovery_accuracy"] = edge_metrics["accuracy"]
        metrics["edge_recovery_macro_f1"] = edge_metrics["macro_f1"]
    metrics.update(
        {
            "pair_context_loss": pair_loss_sum / max(n_pairs, 1),
            "edge_recovery_loss": edge_loss_sum / max(n_edge_batches, 1) if n_edge_batches else 0.0,
            "loss": total_loss_sum / max(n_pairs, 1),
            "n_pairs": int(n_pairs),
            "n_batches": int(n_batches),
            "n_edge_batches": int(n_edge_batches),
            "gradient_norm_mean": (
                float(np.mean(gradient_norms)) if gradient_norms else 0.0
            ),
            "gradient_norm_max": (
                float(np.max(gradient_norms)) if gradient_norms else 0.0
            ),
            "nonfinite_gradient_norm_count": int(nonfinite_gradient_norm_count),
            "predictions": pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame(),
            **{
                f"{head}_loss": value / max(n_pairs, 1)
                for head, value in sorted(per_head_loss_sum.items())
            },
        }
    )
    return metrics
