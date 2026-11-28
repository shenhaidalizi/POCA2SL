"""Train the HGT encoder from prepared graph self-supervision assets."""

import argparse
from pathlib import Path

import yaml

from .pipeline import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="Root of the prepared external asset bundle")
    parser.add_argument("--config", type=Path, help="Override pretraining configuration")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-batches", type=int, default=0)
    parser.add_argument("--validation-batches", type=int, default=0)
    args = parser.parse_args()
    if args.assets is None and args.config is None:
        parser.error("Supply --assets for the release bundle or --config for a custom dataset")
    config_file = args.config or Path(__file__).with_name("defaults.yaml")
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    base = args.assets.resolve() if args.assets is not None else config_file.resolve().parent
    for name in ("canonical_graph", "pair_context_dir", "edge_data_dir", "relation_mapping"):
        if name in config["paths"]:
            path = base / config["paths"][name]
            if not path.exists():
                parser.error(f"Missing {name}: {path}")
            config["paths"][name] = str(path.resolve())
    plan = Path(config["paths"]["edge_data_dir"]) / "kg_ssl_schema_aware_batch_plan.parquet"
    if not plan.is_file():
        parser.error(f"Missing pretraining edge batch plan: {plan}")
    if args.resume and not (args.output / "last_full_training_state.pt").is_file():
        parser.error("--resume requires an existing checkpoint in --output")
    if not args.resume and args.output.exists():
        parser.error("--output already exists; use --resume or a new output directory")
    config["device"] = args.device
    epochs = args.epochs if args.epochs is not None else config["historical_contract"]["epochs"]
    if epochs < 1 or min(args.train_batches, args.validation_batches) < 0:
        parser.error("Epochs must be positive and batch caps nonnegative")
    if (args.train_batches == 0) != (args.validation_batches == 0):
        parser.error("Supply both batch caps for a diagnostic, or neither for full training")
    run_training(config, output=args.output, epochs=epochs,
                 max_train_batches=args.train_batches, max_val_batches=args.validation_batches,
                 resume=args.resume, exact_trace=False)
    print(args.output / "best_encoder_state_dict.pt")


if __name__ == "__main__":
    main()
