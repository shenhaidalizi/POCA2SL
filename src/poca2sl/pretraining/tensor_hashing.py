"""Stable file and tensor hashes used by the reproducible KG-SSL pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(value.view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def ndarray_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(value.view(np.uint8).tobytes(order="C"))
    return digest.hexdigest()


def state_dict_tensor_hashes(state_dict: Mapping[str, torch.Tensor]) -> pd.DataFrame:
    rows = []
    for name in sorted(state_dict):
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            continue
        rows.append(
            {
                "tensor_name": name,
                "dtype": str(value.dtype),
                "shape": json.dumps(list(value.shape), separators=(",", ":")),
                "numel": int(value.numel()),
                "sha256": tensor_sha256(value),
            }
        )
    return pd.DataFrame(rows)


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    frame = state_dict_tensor_hashes(state_dict)
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_manifest(paths: list[Path], *, root: Path | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted({Path(item).resolve() for item in paths}):
        if not path.is_file():
            rows.append(
                {
                    "path": str(path),
                    "exists": False,
                    "size": None,
                    "sha256": None,
                }
            )
            continue
        display = str(path)
        if root is not None:
            try:
                display = str(path.relative_to(Path(root).resolve()))
            except ValueError:
                pass
        rows.append(
            {
                "path": display,
                "exists": True,
                "size": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    return pd.DataFrame(rows)
