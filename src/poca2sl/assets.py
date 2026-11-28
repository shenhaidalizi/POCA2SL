"""Check the external asset layout and optionally verify its SHA-256 manifest."""

import argparse
from itertools import product
from pathlib import Path

from .graph_assets import GraphAssets
from .reproduce import FEATURES, FOLDS, SETTINGS, _fold_dir
from .train_pan import file_sha256


def verify_checksums(root):
    manifest = root / "SHA256SUMS"
    entries = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or name in entries:
            raise ValueError("Invalid or duplicate manifest path: " + name)
        if file_sha256(path) != digest:
            raise ValueError("Checksum mismatch: " + name)
        entries.add(name)
    if not entries:
        raise ValueError("Checksum manifest is empty")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--for", dest="stage", choices=("predict", "train", "explain", "pretrain", "all"),
                        default="all")
    parser.add_argument("--cv", choices=SETTINGS, default="CV3")
    parser.add_argument("--fold", choices=FOLDS, type=int, default=3)
    parser.add_argument("--genes", nargs="+", default=[])
    parser.add_argument("--checksums", action="store_true")
    args = parser.parse_args()
    root = args.assets
    paths = []
    if args.stage != "pretrain":
        paths += ["pan_features/gene_index.parquet", *(f"pan_features/{name}.npy" for name in FEATURES)]
    folds = list(product(SETTINGS, FOLDS)) if args.stage == "all" else [(args.cv, args.fold)]
    for cv, fold in folds:
        path = _fold_dir(root, "PAN", cv, fold).relative_to(root)
        if args.stage in ("all", "train"):
            paths += [path / name for name in ("train.parquet", "validation.parquet", "split.parquet")]
            descriptor = "pan_features/tcga_source_slices.json"
            if not (root / descriptor).is_file():
                paths += [path / "head.json"]
        if args.stage in ("all", "explain", "predict"):
            paths += [path / name for name in ("head.json", "head.pt")]
        if args.stage in ("all", "explain"):
            paths.append(path / "split.parquet")
    if args.stage in ("all", "pretrain"):
        paths += ["graph/kg_hetero.pt",
                  "pretraining/pair_context/pair_context_pairs.parquet",
                  "pretraining/pair_context/pair_context_labels.parquet",
                  "pretraining/edge_recovery/kg_ssl_candidate_edges.parquet",
                  "pretraining/edge_recovery/kg_ssl_schema_aware_batch_plan.parquet"]
    paths = set(map(Path, paths))
    if args.stage in ("all", "explain"):
        paths.update((Path("graph/encoder.json"), Path("graph/encoder.pt")))
        graph = GraphAssets(root / "graph")
        if (root / "graph/gene_registry.parquet").is_file():
            paths.update((Path("graph/kg_hetero.pt"), Path("graph/canonical_edges.parquet")))
        try:
            genes = list(args.genes)
            if args.stage == "all":
                import pandas as pd
                genes += pd.read_parquet(root / "pan_features/gene_index.parquet",
                                         columns=["gene_symbol"]).gene_symbol.tolist()
            for gene in set(genes):
                graph.path(gene)
        except (OSError, KeyError, ValueError) as exc:
            parser.exit(2, f"Invalid graph assets: {exc}\n")
    missing = [str(path) for path in sorted(paths) if not (root / path).is_file()]
    if missing:
        parser.exit(2, "Missing assets:\n" + "\n".join(missing) + "\n")
    if args.checksums:
        try:
            print(f"Verified {verify_checksums(root)} asset checksums")
        except (OSError, ValueError) as exc:
            parser.exit(2, f"{exc}\n")
    print(f"Assets ready for {args.stage}")


if __name__ == "__main__":
    main()
