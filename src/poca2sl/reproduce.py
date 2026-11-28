"""Replay frozen PAN heads and recompute the main-table POCA2SL rows."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .pan import NaiveNoESMModel


SETTINGS = ("CV1", "CV2", "CV3")
FOLDS = range(5)
CANCERS = ("BRCA", "CESC", "COAD", "KIRC", "LAML", "LUAD", "OV", "SKCM")
FEATURES = ("kg", "tcga", "ppi", "pathway", "depmap")
METRICS = ("AUPR", "AUROC")


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    labels = frame["label"].to_numpy()
    scores = frame["score"].to_numpy(dtype=np.float64)
    if set(labels) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Each fold must contain both classes and finite scores")
    return {
        "AUPR": float(average_precision_score(labels, scores)),
        "AUROC": float(roc_auc_score(labels, scores)),
    }


def _fold_dir(root: Path, cohort: str, cv: str, fold: int) -> Path:
    return root / "predictions" / cohort / cv / f"fold_{fold}"


def prediction_table(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cohort, cv, fold in product(("PAN", *CANCERS), SETTINGS, FOLDS):
        frame = pd.read_parquet(_fold_dir(root, cohort, cv, fold) / "saved.parquet")
        rows.append({"cohort": cohort, "CV": cv, "fold": fold, **_metrics(frame)})
    by_fold = pd.DataFrame(rows)
    by_cohort = by_fold.groupby(["cohort", "CV"])[list(METRICS)].agg(["mean", "std"])
    by_cohort.columns = [f"{metric}_{stat}" for metric, stat in by_cohort.columns]
    by_cohort = by_cohort.reset_index()
    cancer_macro = (
        by_cohort[by_cohort["cohort"].isin(CANCERS)]
        .groupby("CV")[[f"{metric}_mean" for metric in METRICS]]
        .mean()
        .assign(cohort="Cancer macro")
        .reset_index()
    )
    return by_fold, pd.concat([by_cohort, cancer_macro], ignore_index=True)


def _hierarchical_mean(frame, keys, values):
    by_target = frame.groupby([*keys, "CV", "fold", "target_id"])[values].mean()
    by_fold = by_target.groupby(level=[*keys, "CV", "fold"]).mean()
    by_cv = by_fold.groupby(level=[*keys, "CV"]).mean()
    if not by_cv.groupby(level=keys).size().eq(len(SETTINGS)).all():
        raise ValueError("Explanation summaries require all three CV settings")
    return by_cv.groupby(level=keys).mean().reset_index()


def _sigmoid(value):
    return (1 / (1 + math.exp(-value)) if value >= 0
            else math.exp(value) / (1 + math.exp(value)))


def explanation_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute descriptive means from archived interventions, not new masks."""
    directory = root / "explanation"
    deletion = pd.read_parquet(directory / "deletion_logits.parquet")
    sign = np.where(deletion["z_clean"] >= 0, 1, -1)
    probabilities = {
        name: np.array([_sigmoid(x) for x in sign * deletion[name]])
        for name in ("z_clean", "z_delete", "z_keep")
    }
    deletion["Comprehensiveness"] = probabilities["z_clean"] - probabilities["z_delete"]
    deletion["Fid_plus_prob"] = deletion["Comprehensiveness"].abs()
    deletion["Fid_minus_prob"] = np.abs(probabilities["z_clean"] - probabilities["z_keep"])
    fidelity = _hierarchical_mean(
        deletion, ["panel", "game", "budget", "method"],
        ["Fid_plus_prob", "Fid_minus_prob", "Comprehensiveness"],
    )
    response = pd.read_parquet(directory / "coalition_responses.parquet")
    error = response["predicted"] - response["response"]
    response["MAE"] = error.abs()
    response["MSE"] = error.pow(2)
    transfer = _hierarchical_mean(response, ["game", "budget", "method"], ["MAE", "MSE"])
    return fidelity, transfer


def _restore_pan_features(raw, config, device):
    scaled = {}
    for name, values in raw.items():
        scaler = config["scalers"][name]
        scaled[name] = torch.from_numpy(np.nan_to_num(
            (values - np.asarray(scaler["mean"], dtype=np.float32))
            / np.asarray(scaler["scale"], dtype=np.float32),
            nan=0.0, posinf=0.0, neginf=0.0,
        )).to(device)
    # The ordering of these slices also defines the ordering of the PoE inputs.
    scaled["tcga_available"] = torch.from_numpy(np.stack([
        raw["tcga"][:, start + 8] > 0.5
        for start, _ in config["source_slices"].values()
    ], axis=1)).to(device)
    return scaled


@torch.inference_mode()
def replay_pan(root: Path, device: torch.device) -> pd.DataFrame:
    if device.type == "cuda":
        # Match the precision of the archived PAN inference run.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    feature_dir = root / "pan_features"
    index = pd.read_parquet(feature_dir / "gene_index.parquet").sort_values("row_id")
    if (not np.array_equal(index["row_id"], np.arange(len(index)))
            or not index["gene_symbol"].is_unique):
        raise ValueError("PAN gene index must contain unique genes and contiguous row IDs")
    gene_to_row = index.set_index("gene_symbol")["row_id"]
    raw = {
        name: np.asarray(np.load(feature_dir / f"{name}.npy", mmap_mode="r"),
                         dtype=np.float32)
        for name in FEATURES
    }
    if any(len(values) != len(index) for values in raw.values()):
        raise ValueError("PAN feature arrays do not align with the gene index")
    rows = []
    for cv, fold in product(SETTINGS, FOLDS):
        fold_dir = _fold_dir(root, "PAN", cv, fold)
        config = json.loads((fold_dir / "head.json").read_text(encoding="utf-8"))
        features = _restore_pan_features(raw, config, device)
        model = NaiveNoESMModel(config["dims"], config["source_slices"]).to(device).eval()
        model.load_state_dict(torch.load(fold_dir / "head.pt", map_location=device,
                                         weights_only=True))
        split = pd.read_parquet(fold_dir / "split.parquet")
        saved = pd.read_parquet(fold_dir / "saved.parquet")
        columns = ["pair_key", "label"]
        if not split[columns].equals(saved[columns]):
            raise ValueError(f"PAN {cv}/{fold}: split and saved prediction rows differ")
        a, b = (torch.as_tensor(split[name].map(gene_to_row).to_numpy(dtype=np.int64),
                               device=device) for name in ("gene_a", "gene_b"))
        logits = np.concatenate([
            model(left, right, features)["logit"].cpu().numpy()
            for left, right in zip(a.split(2048), b.split(2048), strict=True)
        ]).astype(np.float64)
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        reproduced = _metrics(split.assign(score=scores))
        archived = _metrics(saved)
        rows.append({
            "CV": cv, "fold": fold, "n_pairs": len(split), **reproduced,
            "max_abs_logit_error": float(np.abs(logits - saved["logit"]).max()),
            "max_abs_probability_error": float(np.abs(scores - saved["score"]).max()),
            **{f"{metric}_delta": reproduced[metric] - archived[metric] for metric in METRICS},
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("main-table", "pan-replay", "explanation-tables"))
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="pan-replay device (cpu or cuda)")
    args = parser.parse_args()
    if args.stage == "main-table":
        folds, summary = prediction_table(args.assets)
        outputs = {"prediction_by_fold.csv": folds, "prediction_summary.csv": summary}
    elif args.stage == "pan-replay":
        outputs = {"pan_replay_by_fold.csv": replay_pan(args.assets, torch.device(args.device))}
    else:
        fidelity, transfer = explanation_tables(args.assets)
        outputs = {"deletion_summary.csv": fidelity, "response_summary.csv": transfer}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        path = args.output / name
        frame.to_csv(path, index=False, mode="x")
        print(path)


if __name__ == "__main__":
    main()
