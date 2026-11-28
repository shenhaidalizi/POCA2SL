"""Atomic checkpointing and complete random-state capture."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .tensor_hashing import sha256_file, state_dict_sha256


def atomic_torch_save(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
        encoding="utf-8",
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_rng_state(sampler_state: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "sampler_rng_state": dict(sampler_state or {}),
    }


def restore_rng_state(payload: Mapping[str, Any]) -> None:
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_cpu_rng_state"])
    if torch.cuda.is_available() and payload.get("torch_cuda_rng_states"):
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_states"])


def checkpoint_payload(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_metric: float,
    best_epoch: int,
    patience_counter: int,
    config: Mapping[str, Any],
    sampler_state: Mapping[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "format_version": "CSKGSL_REPRODUCIBLE_KGSSL_ENCODER_v2.full_state.1",
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": model.encoder.state_dict(),
        "pair_context_head_state_dict": model.pair_context_heads.state_dict(),
        "edge_head_state_dict": (
            model.edge_head.state_dict() if model.edge_head is not None else None
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "amp_scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "patience_counter": int(patience_counter),
        "config": dict(config),
        "history": list(history),
        "rng_states": capture_rng_state(sampler_state),
        "encoder_state_dict_sha256": state_dict_sha256(model.encoder.state_dict()),
    }


def _command(command: list[str], cwd: Path) -> tuple[int, str]:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
        return int(result.returncode), result.stdout
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}\n"


def capture_environment(project_root: Path, output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    try:
        import torch_geometric

        records["torch_geometric"] = torch_geometric.__version__
    except Exception as exc:
        records["torch_geometric"] = f"unavailable: {exc}"

    commands = {
        "pip_freeze.txt": [sys.executable, "-m", "pip", "freeze"],
        "conda_environment_export.txt": ["conda", "env", "export"],
        "nvidia_smi.txt": ["nvidia-smi"],
        "git_commit.txt": ["git", "rev-parse", "HEAD"],
        "git_diff.patch": ["git", "diff", "--no-ext-diff"],
    }
    command_status = {}
    for filename, command in commands.items():
        returncode, output = _command(command, Path(project_root))
        (output_dir / filename).write_text(output, encoding="utf-8")
        command_status[filename] = {"command": command, "returncode": returncode}
    records["commands"] = command_status
    atomic_json(output_dir / "environment.json", records)
    return records


def replicate_readonly_checkpoint(
    source: Path, primary: Path, archive: Path
) -> dict[str, Any]:
    source = Path(source)
    primary = Path(primary)
    archive = Path(archive)
    primary.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != primary.resolve():
        shutil.copy2(source, primary)
    shutil.copy2(primary, archive)
    source_hash = sha256_file(source)
    primary_hash = sha256_file(primary)
    archive_hash = sha256_file(archive)
    os.chmod(primary, 0o444)
    os.chmod(archive, 0o444)
    return {
        "source": str(source),
        "primary": str(primary),
        "archive": str(archive),
        "source_sha256": source_hash,
        "primary_sha256": primary_hash,
        "archive_sha256": archive_hash,
        "hashes_match": source_hash == primary_hash == archive_hash,
        "primary_readonly": (primary.stat().st_mode & 0o222) == 0,
        "archive_readonly": (archive.stat().st_mode & 0o222) == 0,
        "independent_filesystem": primary.stat().st_dev != archive.stat().st_dev,
    }
