"""Score one or more PAN gene pairs using a released or newly trained head."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .pan import NaiveNoESMModel
from .reproduce import FEATURES, FOLDS, SETTINGS, _fold_dir, _restore_pan_features, _sigmoid
from .train_pan import file_sha256


@torch.inference_mode()
def predict(assets, head_dir, pairs, device, kg_cache=None):
    config = json.loads((head_dir / "head.json").read_text(encoding="utf-8"))
    features_dir = assets / "pan_features"
    index_path = features_dir / "gene_index.parquet"
    index = pd.read_parquet(index_path).sort_values("row_id")
    if not index.gene_symbol.is_unique or not np.array_equal(index.row_id, np.arange(len(index))):
        raise ValueError("PAN gene index must be unique and contiguous")
    if config.get("index_sha256") and config["index_sha256"] != file_sha256(index_path):
        raise ValueError("PAN gene index does not match the head")
    lookup = index.set_index("gene_symbol").row_id
    endpoints = [pairs[name].map(lookup) for name in ("gene_a", "gene_b")]
    if any(rows.isna().any() for rows in endpoints):
        unknown = (set(pairs.gene_a) | set(pairs.gene_b)) - set(lookup.index)
        raise ValueError("Genes absent from the feature index: " + ", ".join(sorted(map(str, unknown))))
    kg = kg_cache or features_dir / "kg.npy"
    if kg_cache is not None and "kg_sha256" not in config:
        raise ValueError("The released head requires its released KG cache")
    if config.get("kg_sha256") and file_sha256(kg) != config["kg_sha256"]:
        raise ValueError("KG feature cache does not match the head")
    raw = {name: np.asarray(np.load(kg if name == "kg" else features_dir / f"{name}.npy",
                                  mmap_mode="r"), dtype=np.float32) for name in FEATURES}
    features = _restore_pan_features(raw, config, device)
    model = NaiveNoESMModel(config["dims"], config["source_slices"]).to(device)
    model.load_state_dict(torch.load(head_dir / "head.pt", map_location=device, weights_only=True))
    model.eval()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    a, b = [torch.as_tensor(rows.to_numpy(dtype=np.int64), device=device) for rows in endpoints]
    steps = config.get("evaluation_batch_size", 2048)
    logits = np.concatenate([model(left, right, features)["logit"].cpu().numpy()
                             for left, right in zip(a.split(steps), b.split(steps))]).astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite prediction logits")
    return pairs.assign(logit=logits, score=[_sigmoid(value) for value in logits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--pair", nargs=2, metavar=("GENE_A", "GENE_B"))
    input_group.add_argument("--pairs", type=Path, help="CSV with gene_a and gene_b columns")
    parser.add_argument("--cv", choices=SETTINGS, default="CV3")
    parser.add_argument("--fold", type=int, choices=FOLDS, default=3)
    parser.add_argument("--head-dir", type=Path)
    parser.add_argument("--kg-cache", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="New CSV output; defaults to stdout")
    args = parser.parse_args()
    try:
        pairs = (pd.read_csv(args.pairs, dtype={"gene_a": str, "gene_b": str}) if args.pairs
                 else pd.DataFrame([args.pair], columns=["gene_a", "gene_b"]))
        if pairs.empty or not {"gene_a", "gene_b"}.issubset(pairs):
            raise ValueError("Provide at least one pair with gene_a and gene_b columns")
        directory = args.head_dir or _fold_dir(args.assets, "PAN", args.cv, args.fold)
        result = predict(args.assets, directory, pairs, torch.device(args.device), args.kg_cache)
        if args.output:
            result.to_csv(args.output, index=False, mode="x")
        else:
            print(result.to_csv(index=False), end="")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
