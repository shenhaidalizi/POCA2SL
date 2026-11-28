# POCA2SL

[简体中文](README.zh-CN.md)

POCA2SL connects synthetic lethality prediction, intervention-aligned graph
explanation, and literature-assisted interpretation. This repository contains
code, configuration, and examples. Data and model weights are available
separately on Zenodo.

## View example results

The [three gene-pair examples](examples/README.md) show saved model explanations,
graph diagrams, and Agent reports. You can read them without installing the
package, downloading the assets, or configuring an API key.

## Download data and models

Use the [Zenodo record (DOI: 10.5281/zenodo.24618967)](https://doi.org/10.5281/zenodo.24618967)
to cite the asset bundle.

- [`POCA2SL_assets_v1.zip` (1.4 GB)](https://zenodo.org/records/24618967/files/POCA2SL_assets_v1.zip?download=1)
- [SHA-256 checksum file](https://zenodo.org/records/24618967/files/POCA2SL_assets_v1.zip.sha256?download=1)

The bundle includes prepared graph pretraining inputs, a pretrained graph
encoder, pan-cancer gene features and data splits, 15 trained pan-cancer
prediction heads, and gene subgraphs. You can run pan-cancer prediction and
explanation without retraining. It does not include loadable cancer-specific
prediction heads or complete Agent replay archives.

Download both files to the same directory, outside the Git checkout. From
that directory, verify and extract the archive, then set `ASSETS`:

```bash
sha256sum -c POCA2SL_assets_v1.zip.sha256 &&
  unzip POCA2SL_assets_v1.zip &&
  export ASSETS="$PWD/POCA2SL_assets_v1"
```

## Install

From the repository root, in the same shell:

```bash
python -m pip install '.[workflow]'
poca2sl-assets --assets "$ASSETS" --checksums
```

Use a PyTorch and PyG installation appropriate to your device. The graph
pretraining sampler additionally requires `pyg-lib` built for that installation.
The Agent uses a POSIX file lock. Commands default to CPU unless a device is
specified.

## Quick start: predict, explain, and generate a report

```bash
poca2sl-predict-pan --assets "$ASSETS" --pair FANCD2 PARP1
poca2sl-explain FANCD2 PARP1 --assets "$ASSETS" --cv CV3 --fold 3 \
  --output explanation.json --agent-case agent-case
poca2sl-agent build-evidence --case agent-case --output agent-evidence
```

These commands are offline. They use the supplied PAN head and graph assets,
write the explanation, and validate the Agent inputs without an API key.
For another pair, substitute its two gene symbols. For batch prediction, pass
`--pairs pairs.csv` with `gene_a,gene_b` columns instead of `--pair`.
Prediction needs only the feature arrays and head, not endpoint subgraphs.
Use `poca2sl-assets --for explain --genes GENE_A GENE_B --assets "$ASSETS"`
to check the inputs for a particular case.
For a quick CPU check, use the smaller pair `XKRY GAGE12I` with `--steps 8`.
Use the default 1024 integration steps for analysis and `--device cuda`
for large neighborhoods. A pair without an exact feasible set requires
an explicit alternative `--budget`; the command does not change it silently.

To generate the report rather than just validate its input, configure your
own provider and run:

```bash
export POCA2SL_LLM_URL='https://your-provider.example/v1'
export POCA2SL_LLM_MODEL='your-model'
read -rs POCA2SL_LLM_API_KEY
export POCA2SL_LLM_API_KEY
poca2sl-agent run --case agent-case --output new-report
```

The provider must support native tool calls and usage reporting. New cases
use the Responses protocol by default; select `--api chat_completions` for
a compatible provider with that protocol. Evidence is sent to the provider,
and literature queries are sent to Europe PMC. The same original Agent
workflow performs retrieval, evidence and citation checks, model readback
and revision, and rendering. No project credentials are included.

## Train the pan-cancer model

Use the released pretrained encoder and its matching `pan_features/kg.npy`
to skip graph pretraining. To train the encoder yourself, run:

```bash
PYTHONHASHSEED=20260623 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  poca2sl-pretrain --assets "$ASSETS" --output pretrained --device cuda
PYTHONHASHSEED=20260623 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  poca2sl-pretrain --assets "$ASSETS" --output pretrained \
    --resume --epochs 80 --device cuda
poca2sl-embed --assets "$ASSETS" \
  --encoder-checkpoint pretrained/best_encoder_state_dict.pt --output kg-retrained.npy --device cuda
```

Pretraining uses pair-context supervision and relation recovery derived from
the KG, with no SL labels. The continuation restores the last training state
including the optimizer, scheduler, and RNG state. Download the prepared
pretraining assets rather than pointing the command at raw source tables.
Only load trusted graph assets and full training checkpoints: the PyG graph
and optimizer/RNG state use PyTorch serialization with Python objects.

```bash
poca2sl-train-pan --assets "$ASSETS" --cv CV3 --fold 3 --output pan-cv3-f3 --device cuda
```

This command fits feature scalers on training genes and selects the head by
validation AUPR before evaluating the test fold. For a retrained encoder,
also pass `--kg-cache kg-retrained.npy`. The matching metadata file written by
`poca2sl-embed` must accompany that cache.

## Explain a gene pair

```bash
poca2sl-explain FANCD2 PARP1 --assets "$ASSETS" --cv CV3 --fold 3 \
  --head-dir pan-cv3-f3 --output explanation.json --device cuda
```

Omit `--head-dir` to use a released prediction head. For a retrained encoder,
also pass `--kg-cache kg-retrained.npy` and
`--encoder-checkpoint pretrained/best_encoder_state_dict.pt`. Both genes must
be in the feature index and have prepared endpoint subgraphs. The pair need not
occur in the test fold. A pair found in the fold is interpreted in its original
batch; a pair outside the fold is scored on its own.

The command computes modality Shapley values from the head's
`modality_reference.pt` or its training fold, graph endpoint contributions, message IG and
Gradient x Mask, and Final-D-local selection. It groups linked messages,
forms the attribution candidate union, scores candidates by physical
deletion with attention recomputed, and measures joint responses at the
selected message budget. The defaults are 1024 midpoint steps and a message
budget of 10. It evaluates the two partner contexts, but exports the average
message scores rather than all context-specific traces. The evaluation
runner cached first-layer message tensors for IG; the public CLI recomputes
the gated encoder at each integration point. The CLI does not
compute the paper's feature-level and pair-operator attribution or rerun
the complete comparison and resampling studies. Embedding export operates
on prepared per-gene subgraphs; regenerated caches and new training runs
have not been checked for bitwise equivalence with the release.

## Reuse explanation evidence

If you already saved an explanation from this release, use
`poca2sl-agent pack-explanation --input explanation.json --assets "$ASSETS" --output agent-case`
instead of rerunning the graph model. The input records identify the
actual model and encoder used for the pair; they are not labeled as paper
archive results. Agent inputs include available ontology definitions from
the asset bundle, and record missing evidence rather than inventing it.
For paper archives, `poca2sl-agent replay --case /path/to/archived-run --output paper-report`
replays the complete saved run without API access.

The Agent implementation is in [`src/poca2sl/agent`](src/poca2sl/agent). The
`evidence_to_claim` package checks report claims against recorded evidence,
`prediction` relates attributions to model scores, and `interpretation` builds
the graph-based report. These workflows share the Europe PMC retrieval code in
`literature`.

## Recompute archived results

```bash
poca2sl-reproduce pan-replay --assets /path/to/assets --output results
poca2sl-reproduce main-table --assets /path/to/assets --output results
poca2sl-reproduce explanation-tables --assets /path/to/assets --output results
```

The first command reruns PAN inference with released heads. The second
recomputes POCA2SL metrics from saved PAN and eight-cancer predictions.
The third recomputes explanation table means from saved interventions.
They do not retrain the comparison baselines and ablations, train the
cancer-specific models, or regenerate the full explanation benchmarks.

## External assets

```text
pretraining/pair_context/{pair_context_pairs,pair_context_labels}.parquet
pretraining/edge_recovery/{kg_ssl_candidate_edges,kg_ssl_schema_aware_batch_plan}.parquet
pan_features/{gene_index.parquet,tcga_source_slices.json,kg.npy,tcga.npy,ppi.npy,pathway.npy,depmap.npy}
graph/{encoder.json,encoder.pt,kg_hetero.pt,canonical_edges.parquet,gene_registry.parquet}
graph/subgraphs/<shard>/<gene>.npz
knowledge/{terms.json,raw/<record>.json}             # optional ontology definitions
predictions/PAN/<CV>/fold_<0-4>/{train.parquet,validation.parquet,split.parquet,head.json,head.pt}
predictions/PAN/<CV>/fold_<0-4>/modality_reference.pt # optional training reference
predictions/<cohort>/<CV>/fold_<0-4>/saved.parquet
explanation/{deletion_logits.parquet,coalition_responses.parquet}
```

The three split tables contain `pair_key`, `gene_a`, `gene_b` and binary `label`.
Use `--split-dir` to supply a fold in a separate location. The graph bundle
contains the encoder state dictionary and its architecture metadata, plus
ordered graph messages and provenance for each supported gene. Check the
external bundle against its provided checksums before use.
