from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .checkpoint_manager import atomic_json, atomic_torch_save, checkpoint_payload, restore_rng_state
from .deterministic_sampler import DeterministicTrainingSampler
from .epoch import make_relation_mapping, run_epoch
from .kg_ssl_pair_context import HGTKGPairContextPretrainModel
from .kg_ssl_pair_context_data import PAIR_CONTEXT_NUM_CLASSES, PersistentPairContextBatchSampler
from .sampling import PersistentCandidateEdgeBatchSampler
from .tensor_hashing import sha256_file, state_dict_sha256, state_dict_tensor_hashes

def num_nodes_by_type(data) -> dict[str, int]:
    return {node_type: int(data[node_type].num_nodes) for node_type in data.node_types}


def atomic_csv(frame: pd.DataFrame, path: Path, *, sep: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False, sep=sep or ("\t" if path.suffix == ".tsv" else ","))
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def seed_everything(config: dict[str, Any], seed: int) -> dict[str, Any]:
    settings = config["determinism"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.backends.cudnn.deterministic = bool(settings["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(settings["cudnn_benchmark"])
    torch.backends.cuda.matmul.allow_tf32 = bool(settings["allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(settings["allow_tf32"])
    deterministic_requested = bool(settings["deterministic_algorithms"])
    torch.use_deterministic_algorithms(deterministic_requested, warn_only=True)
    return {
        "seed": int(seed),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": deterministic_requested,
        "deterministic_algorithms_warn_only": True,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "torch_num_threads": torch.get_num_threads(),
        "sampler_parallelism": "single-thread C++ neighbor sampling",
    }


def build_components(
    config: dict[str, Any],
    *,
    device: torch.device,
    trace_dir: Path | None,
    exact_trace: bool,
) -> dict[str, Any]:
    contract = config["historical_contract"]
    graph = torch.load(
        Path(config["paths"]["canonical_graph"]),
        map_location="cpu",
        weights_only=False,
    )
    pair_dir = Path(config["paths"]["pair_context_dir"])
    edge_dir = Path(config["paths"]["edge_data_dir"])
    relation_mapping = make_relation_mapping(
        edge_dir / "kg_ssl_candidate_edges.parquet", 100
    )
    mapping_path = config["paths"].get("relation_mapping")
    if mapping_path is not None:
        reference = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
        if relation_mapping != reference:
            raise ValueError("Computed relation classes do not match the supplied contract")
    train_pairs = PersistentPairContextBatchSampler(
        pair_dir,
        split="train",
        batch_size=int(contract["pair_batch_size"]),
        seed=int(config["seed"]),
    )
    val_pairs = PersistentPairContextBatchSampler(
        pair_dir,
        split="val",
        batch_size=int(contract["pair_batch_size"]),
        seed=int(config["seed"]),
    )
    plan = edge_dir / "kg_ssl_schema_aware_batch_plan.parquet"
    edge_train = PersistentCandidateEdgeBatchSampler(
        edge_dir / "kg_ssl_candidate_edges.parquet",
        relation_mapping,
        split="train",
        batch_size=int(contract["edge_batch_size"]),
        seed=int(config["seed"]),
        batch_plan_path=plan,
    )
    edge_val = PersistentCandidateEdgeBatchSampler(
        edge_dir / "kg_ssl_candidate_edges.parquet",
        relation_mapping,
        split="val",
        batch_size=int(contract["edge_batch_size"]),
        seed=int(config["seed"]),
        batch_plan_path=plan,
    )
    head_names = sorted(train_pairs.labels)
    head_classes = {name: PAIR_CONTEXT_NUM_CLASSES[name] for name in head_names}
    model = HGTKGPairContextPretrainModel(
        graph.metadata(),
        num_nodes_by_type(graph),
        hidden_dim=int(contract["hidden_dim"]),
        num_layers=int(contract["num_layers"]),
        num_heads=int(contract["num_heads"]),
        dropout=float(contract["dropout"]),
        use_node_id_embedding=bool(contract["use_node_id_embedding"]),
        node_id_scale=float(contract["node_id_scale"]),
        node_id_dropout=float(contract["node_id_dropout"]),
        head_num_classes=head_classes,
        edge_num_classes=len(set(relation_mapping.values())),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(contract["learning_rate"]),
        weight_decay=float(contract["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(contract["scheduler_factor"]),
        patience=int(contract["scheduler_patience"]),
        min_lr=float(contract["minimum_learning_rate"]),
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(contract["amp"] and device.type == "cuda")
    )
    sampler = DeterministicTrainingSampler(
        graph,
        list(contract["fanout"]),
        seed=int(config["seed"]),
        trace_dir=trace_dir,
        save_exact_ids=exact_trace,
    )
    return {
        "graph": graph,
        "relation_mapping": relation_mapping,
        "head_classes": head_classes,
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "edge_train": edge_train,
        "edge_val": edge_val,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "sampler": sampler,
    }


def training_runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    value = config["historical_contract"]
    return {
        "amp": bool(value["amp"]),
        "gradient_clip": float(value["gradient_clip"]),
        "lambda_pair_context": float(value["pair_context_weight"]),
        "lambda_edge": float(value["edge_recovery_weight"]),
        "head_weights": {},
        "non_blocking_transfer": True,
        "profile_steps_every": 50,
    }


def run_training(
    config: dict[str, Any],
    *,
    output: Path,
    epochs: int,
    max_train_batches: int,
    max_val_batches: int,
    resume: bool,
    exact_trace: bool,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    deterministic_settings = seed_everything(config, seed)
    atomic_json(output / "determinism_settings.json", deterministic_settings)
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    components = build_components(
        config,
        device=device,
        trace_dir=output / "sampled_ids",
        exact_trace=exact_trace,
    )
    model = components["model"]
    optimizer = components["optimizer"]
    scheduler = components["scheduler"]
    scaler = components["scaler"]
    sampler = components["sampler"]
    runtime_config = training_runtime_config(config)
    history: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    best_metric = math.inf
    best_epoch = -1
    patience_counter = 0
    start_epoch = 1
    last_state = output / "last_full_training_state.pt"
    if resume and last_state.exists():
        payload = torch.load(last_state, map_location="cpu", weights_only=False)
        if payload["config"] != config:
            raise ValueError("Resume with the same data, device and training configuration")
        if int(payload["patience_counter"]) >= int(config["historical_contract"]["patience"]):
            raise ValueError("The saved run reached its early-stopping limit")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if payload.get("scheduler_state_dict"):
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("amp_scaler_state_dict"):
            scaler.load_state_dict(payload["amp_scaler_state_dict"])
        restore_rng_state(payload["rng_states"])
        history = list(payload.get("history", []))
        best_metric = float(payload["best_metric"])
        best_epoch = int(payload["best_epoch"])
        patience_counter = int(payload["patience_counter"])
        start_epoch = int(payload["epoch"]) + 1
        sampler_trace_path = output / "sampler_trace.csv"
        if sampler_trace_path.exists():
            sampler.records = pd.read_csv(sampler_trace_path).to_dict("records")
        profile_path = output / "pretraining_step_profile.csv"
        if profile_path.exists():
            profile_rows = pd.read_csv(profile_path).to_dict("records")

    started = time.time()
    unsupported_deterministic_operators: list[str] = []
    for epoch in range(start_epoch, int(epochs) + 1):
        epoch_started = time.time()
        try:
            with warnings.catch_warnings(record=True) as deterministic_warnings:
                warnings.simplefilter("always")
                sampler.set_context(split="train", epoch=epoch)
                train_metrics = run_epoch(
                    model=model,
                    sampler=sampler,
                    pair_loader=components["train_pairs"].iter_epoch(epoch=epoch, shuffle=True),
                    edge_batcher=components["edge_train"],
                    optimizer=optimizer,
                    scaler=scaler,
                    config=runtime_config,
                    device=device,
                    max_batches=int(max_train_batches),
                    epoch=epoch,
                    split="train",
                    profile_rows=profile_rows,
                )
                sampler.set_context(split="validation", epoch=epoch)
                validation_metrics = run_epoch(
                    model=model,
                    sampler=sampler,
                    pair_loader=components["val_pairs"].iter_epoch(epoch=epoch, shuffle=False),
                    edge_batcher=components["edge_val"],
                    optimizer=None,
                    scaler=scaler,
                    config=runtime_config,
                    device=device,
                    max_batches=int(max_val_batches),
                    epoch=epoch,
                    split="validation",
                    profile_rows=profile_rows,
                )
            unsupported_deterministic_operators.extend(
                str(item.message)
                for item in deterministic_warnings
                if "deterministic" in str(item.message).lower()
            )
        except RuntimeError as exc:
            if "deterministic" not in str(exc).lower():
                raise
            unsupported_deterministic_operators.append(str(exc))
            raise RuntimeError("deterministic operator failure was not downgradable: " + str(exc)) from exc

        current = float(validation_metrics["pair_context_loss"])
        row = {
            "epoch": epoch,
            "epoch_shuffle_seed": seed + epoch,
            "train_pair_context_loss": train_metrics["pair_context_loss"],
            "train_edge_recovery_loss": train_metrics["edge_recovery_loss"],
            "train_total_loss": train_metrics["loss"],
            "validation_pair_context_loss": current,
            "validation_edge_recovery_loss": validation_metrics["edge_recovery_loss"],
            "validation_total_loss": validation_metrics["loss"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_seconds": float(time.time() - epoch_started),
            "train_sampled_calls": int(train_metrics["n_batches"] + train_metrics["n_edge_batches"]),
            "validation_sampled_calls": int(validation_metrics["n_batches"] + validation_metrics["n_edge_batches"]),
        }
        for key, value in validation_metrics.items():
            if key.endswith("_accuracy") or key.endswith("_macro_f1"):
                row[f"validation_{key}"] = value
        history.append(row)
        improved = current < best_metric
        if improved:
            best_metric = current
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        scheduler.step(current)
        payload = checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_metric=best_metric,
            best_epoch=best_epoch,
            patience_counter=patience_counter,
            config=config,
            sampler_state=sampler.state_dict(),
            history=history,
        )
        atomic_torch_save(last_state, payload)
        atomic_torch_save(output / "last_encoder_state_dict.pt", model.encoder.state_dict())
        if improved:
            atomic_torch_save(output / "best_full_training_state.pt", payload)
            atomic_torch_save(output / "best_encoder_state_dict.pt", model.encoder.state_dict())
            predictions = validation_metrics["predictions"]
            if not predictions.empty:
                atomic_parquet(
                    predictions,
                    output / "pretraining_predictions/best_validation_predictions.parquet",
                )
        atomic_csv(pd.DataFrame(history), output / "pretraining_metrics.csv")
        atomic_csv(pd.DataFrame(sampler.records), output / "sampler_trace.csv")
        if profile_rows:
            atomic_csv(pd.DataFrame(profile_rows), output / "pretraining_step_profile.csv")
        atomic_json(
            output / "status.json",
            {
                "status": "running",
                "current_epoch": epoch,
                "best_epoch": best_epoch,
                "best_metric": best_metric,
                "patience_counter": patience_counter,
            },
        )
        if patience_counter >= int(config["historical_contract"]["patience"]):
            break

    final_epoch = int(history[-1]["epoch"]) if history else start_epoch - 1
    best_state = torch.load(
        output / "best_full_training_state.pt", map_location="cpu", weights_only=False
    )
    atomic_torch_save(output / "optimizer_state.pt", best_state["optimizer_state_dict"])
    atomic_torch_save(output / "scheduler_state.pt", best_state["scheduler_state_dict"])
    atomic_torch_save(output / "rng_states.pt", best_state["rng_states"])
    state_dict_tensor_hashes(best_state["encoder_state_dict"]).to_csv(
        output / "state_dict_tensor_hashes.tsv", sep="\t", index=False
    )
    try:
        from safetensors.torch import save_file

        save_file(
            {key: value.contiguous() for key, value in best_state["encoder_state_dict"].items()},
            str(output / "best_encoder.safetensors"),
        )
    except Exception as exc:
        atomic_json(output / "safetensors_status.json", {"saved": False, "reason": str(exc)})
    summary = {
        "status": "finished",
        "epochs_completed": len(history),
        "final_epoch": final_epoch,
        "best_epoch": best_epoch,
        "best_validation_pair_context_loss": best_metric,
        "right_censored_at_epoch_budget": bool(
            best_epoch == int(epochs)
            and patience_counter < int(config["historical_contract"]["patience"])
        ),
        "training_determinism_level": (
            "bitwise_candidate" if not unsupported_deterministic_operators else "limited"
        ),
        "unsupported_deterministic_operators": unsupported_deterministic_operators,
        "encoder_state_dict_sha256": state_dict_sha256(best_state["encoder_state_dict"]),
        "runtime_seconds": float(time.time() - started),
        "peak_gpu_memory_gb": (
            float(torch.cuda.max_memory_allocated(device) / 1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "label_free": True,
        "pan_or_sl_labels_used": False,
        "old_cache_used_for_loss_or_selection": False,
    }
    atomic_json(output / "status.json", summary)
    atomic_json(output / "run_manifest.json", {
        "config": config,
        "summary": summary,
        "best_full_training_state_sha256": sha256_file(output / "best_full_training_state.pt"),
        "best_encoder_state_dict_sha256": sha256_file(output / "best_encoder_state_dict.pt"),
    })
    return summary
