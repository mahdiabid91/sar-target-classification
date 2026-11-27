"""Fit a fresh, corrected schema-v2 OpenSARShip experiment."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .training.config import load_config, require_corrected_config
from .training.corrected_experiment import train_corrected_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Schema-v2 JSON configuration"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", help="New, exclusive run directory")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--max-epochs", type=int, help="Override the configured epoch cap"
    )
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction)
    parser.add_argument("--cache-samples", action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        require_corrected_config(config)
        overrides = {
            key: value
            for key, value in {
                "output_dir": args.output_dir,
                "seed": args.seed,
                "device": args.device,
                "workers": args.workers,
                "deterministic": args.deterministic,
                "cache_samples": args.cache_samples,
            }.items()
            if value is not None
        }
        execution = replace(config.execution, **overrides)
        protocol = config.protocol
        if args.max_epochs is not None:
            protocol = replace(protocol, max_epochs=args.max_epochs)
        summary = train_corrected_experiment(
            replace(config, execution=execution, protocol=protocol),
            args.dataset_root,
            args.archive_root,
        )
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
