"""Train one fresh OpenSARShip CNN or CNN-LSTM on the ordered entire-training partition."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .training.config import load_config, require_legacy_config
from .training.experiment import train_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", help="New, exclusive run directory")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--max-epochs", type=int, help="Override the configuration epoch cap"
    )
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--cache-samples", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    require_legacy_config(config)
    execution = replace(
        config.execution,
        **{
            key: getattr(args, key)
            for key in vars(config.execution)
            if getattr(args, key) is not None
        },
    )
    protocol = config.protocol
    if args.max_epochs is not None:
        protocol = replace(protocol, max_epochs=args.max_epochs)
    summary = train_experiment(
        replace(config, execution=execution, protocol=protocol),
        args.dataset_root,
        args.archive_root,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
