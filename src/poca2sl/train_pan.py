"""Train the paper's PAN prediction head on one prepared fold."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .pan import NaiveNoESMModel
from .reproduce import FEATURES, FOLDS, SETTINGS, _fold_dir, _metrics, _restore_pan_features


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fold_seed(cv, fold):
    parts = (20260810, 2026081017, "balanced",
             "PANV2_CSKGSL_MM_NAIVE_NO_ESM_v1", cv, fold)
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _loader(frame, index, batch_size, device, *, seed=None):
    endpoints = []
    for name in ("gene_a", "gene_b"):
        rows = frame[name].map(index)
        if rows.isna().any():
            raise ValueError(f"{name} contains genes outside the supplied feature index")
        endpoints.append(torch.from_numpy(rows.to_numpy(dtype=np.int64)))
    if set(frame.label) != {0, 1}:
        raise ValueError("Each split must contain both binary classes")
    y = torch.tensor(frame.label.to_numpy(), dtype=torch.float32)
    return DataLoader(TensorDataset(*endpoints, y), batch_size=batch_size,
                      shuffle=seed is not None, pin_memory=device.type == "cuda",
                      generator=torch.Generator().manual_seed(seed) if seed is not None else None)


@torch.inference_mode()
def _predict(model, loader, features, device):
    model.eval()
    logits = np.concatenate([
        model(a.to(device), b.to(device), features)["logit"].cpu().numpy()
        for a, b, _ in loader
    ]).astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite prediction logits")
    return logits, 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def _project(model, a, b, features):
    return {**{name: getattr(model, name)(a, b, features[name]) for name in FEATURES},
            "poe": model.tcga_poe(a, b, features)[0]}


@torch.inference_mode()
def _reference(model, loader, features, device):
    model.eval()
    values = {}
    for a, b, _ in loader:
        for name, tensor in _project(model, a.to(device), b.to(device), features).items():
            values.setdefault(name, []).append(tensor.cpu().numpy())
    return {name: torch.from_numpy(np.concatenate(blocks).mean(axis=0, dtype=np.float64)
                                   .astype(np.float32))
            for name, blocks in values.items()}


def train(assets, output, cv, fold, split_dir, device, epochs, patience, batch_size,
          seed, kg_cache=None):
    if min(epochs, patience, batch_size) < 1:
        raise ValueError("Training settings must be positive")
    if output.exists():
        raise FileExistsError(output)
    source = _fold_dir(assets, "PAN", cv, fold)
    splits = split_dir or source
    frames = {k: pd.read_parquet(splits / v) for k, v in dict(
        train="train.parquet", validation="validation.parquet", test="split.parquet").items()}
    ids = [set(frame.pair_key) for frame in frames.values()]
    if any(len(frame) != len(unique) for frame, unique in zip(frames.values(), ids)):
        raise ValueError("Duplicate pair keys within the supplied splits")
    if sum(map(len, ids)) != len(set.union(*ids)):
        raise ValueError("Pair overlap across the supplied train, validation and test splits")
    feature_dir = assets / "pan_features"
    genes = pd.read_parquet(feature_dir / "gene_index.parquet").sort_values("row_id")
    if not genes.gene_symbol.is_unique or not np.array_equal(genes.row_id, np.arange(len(genes))):
        raise ValueError("PAN gene index must be unique and contiguous")
    index = genes.set_index("gene_symbol").row_id
    feature_paths = {name: feature_dir / f"{name}.npy" for name in FEATURES}
    if kg_cache is not None:
        feature_paths["kg"] = kg_cache
    raw = {name: np.asarray(np.load(path, mmap_mode="r", allow_pickle=False), dtype=np.float32)
           for name, path in feature_paths.items()}
    if any(values.ndim != 2 or len(values) != len(genes) for values in raw.values()):
        raise ValueError("Feature arrays do not match the gene index")
    descriptor = feature_dir / "tcga_source_slices.json"
    if descriptor.is_file():
        slices = json.loads(descriptor.read_text(encoding="utf-8"))
    else:
        slices = json.loads((source / "head.json").read_text(encoding="utf-8"))["source_slices"]
    if not slices or any(not 0 <= begin < begin + 8 < end <= raw["tcga"].shape[1]
                         for begin, end in slices.values()):
        raise ValueError("Invalid TCGA source offsets")
    train_frame = frames["train"]
    train_genes = sorted(set(train_frame.gene_a) | set(train_frame.gene_b))
    train_ids = index.reindex(train_genes)
    if train_ids.isna().any():
        raise ValueError("Training genes do not match the feature index")
    train_ids = train_ids.to_numpy(dtype=np.int64)
    scalers = {}
    for name, values in raw.items():
        mean = values[train_ids].mean(axis=0, dtype=np.float64)
        scale = values[train_ids].std(axis=0, dtype=np.float64)
        scale[~np.isfinite(scale) | (scale < 1e-8)] = 1
        mean[~np.isfinite(mean)] = 0
        scalers[name] = {"mean": mean.astype(np.float32).tolist(),
                         "scale": scale.astype(np.float32).tolist()}
    config = {"dims": {k: v.shape[1] for k, v in raw.items()}, "source_slices": slices,
              "scalers": scalers, "seed": seed, "CV": cv, "fold": fold,
              "evaluation_batch_size": batch_size * 2,
              "kg_sha256": file_sha256(feature_paths["kg"]),
              "index_sha256": file_sha256(feature_dir / "gene_index.parquet")}
    cache_metadata = feature_paths["kg"].with_suffix(".meta.json")
    if cache_metadata.is_file():
        metadata = json.loads(cache_metadata.read_text(encoding="utf-8"))
        if (metadata["kg_sha256"] != config["kg_sha256"]
                or metadata["index_sha256"] != config["index_sha256"]):
            raise ValueError("KG cache or gene index does not match its metadata")
        config["encoder_sha256"] = metadata["encoder_sha256"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    features = _restore_pan_features(raw, config, device)
    train_loader = _loader(train_frame, index, batch_size, device, seed=seed)
    val_loader = _loader(frames["validation"], index, batch_size * 2, device)
    test_loader = _loader(frames["test"], index, batch_size * 2, device)
    ref_loader = _loader(train_frame, index, batch_size * 2, device)
    model = NaiveNoESMModel(config["dims"], slices).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    history = []
    best, state, stale = -np.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for a, b, label in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(a.to(device), b.to(device), features)
            loss = criterion(prediction["logit"], label.to(device)) + 0.001 * prediction["kl"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        _, scores = _predict(model, val_loader, features, device)
        ap = _metrics(frames["validation"].assign(score=scores))["AUPR"]
        history.append({"epoch": epoch, "validation_AUPR": ap})
        if ap > best + 1e-8:
            best, stale = ap, 0
            state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
            config["best_epoch"] = epoch
        else:
            stale += 1
        if stale >= patience:
            break
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    logits, scores = _predict(model, test_loader, features, device)
    predicted = frames["test"].assign(logit=logits, score=scores)
    output.mkdir(parents=True)
    (output / "head.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    torch.save(state, output / "head.pt")
    torch.save(_reference(model, ref_loader, features, device), output / "modality_reference.pt")
    frames["test"].to_parquet(output / "split.parquet", index=False)
    predicted.to_parquet(output / "saved.parquet", index=False)
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(_metrics(predicted)) + "\n", encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cv", choices=SETTINGS, required=True)
    parser.add_argument("--fold", choices=FOLDS, type=int, required=True)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--kg-cache", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    train(args.assets, args.output, args.cv, args.fold, args.split_dir,
          torch.device(args.device), args.epochs, args.patience, args.batch_size,
          fold_seed(args.cv, args.fold) if args.seed is None else args.seed, args.kg_cache)


if __name__ == "__main__":
    main()
