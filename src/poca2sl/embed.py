"""Build a PAN KG feature cache from a compatible encoder and gene subgraphs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .explain import Endpoint, load_encoder, write_json
from .graph_assets import GraphAssets
from .hgt_intervention import unmasked_encoder_forward_dtype
from .train_pan import file_sha256


@torch.inference_mode()
def build_cache(assets, checkpoint, output, device):
    metadata = output.with_suffix(".meta.json")
    if output.suffix != ".npy" or output.exists() or metadata.exists():
        raise ValueError("Use a new .npy file for the cache")
    index_path = assets / "pan_features" / "gene_index.parquet"
    index = pd.read_parquet(index_path).sort_values("row_id")
    if (index.empty or not index.gene_symbol.is_unique
            or not np.array_equal(index.row_id, np.arange(len(index)))):
        raise ValueError("PAN gene index must be nonempty, unique and contiguous")
    graph = assets / "graph"
    model = load_encoder(graph, checkpoint, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    vectors = []
    graphs = GraphAssets(graph)
    for gene in index.gene_symbol:
        endpoint = Endpoint.load(graphs, gene, device, include_messages=False)
        value = unmasked_encoder_forward_dtype(model, endpoint.graph)["Gene"][endpoint.seed]
        vectors.append(value.float().cpu().numpy())
    cache = np.stack(vectors)
    if not np.isfinite(cache).all():
        raise ValueError("Nonfinite graph embeddings")
    with output.open("xb") as stream:
        np.save(stream, cache, allow_pickle=False)
    write_json(metadata, {"encoder_sha256": file_sha256(checkpoint),
                          "index_sha256": file_sha256(index_path),
                          "kg_sha256": file_sha256(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build_cache(args.assets, args.encoder_checkpoint, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
