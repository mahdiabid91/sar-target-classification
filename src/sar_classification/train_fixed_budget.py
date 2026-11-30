"""Fit a fresh, fixed-budget OpenSARShip experiment."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .training.corrected_artifacts import read_record, require
from .training.fixed_budget_config import load_fixed_budget_config
from .training.fixed_budget_experiment import train_fixed_budget_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Fixed-budget JSON")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", help="New, exclusive run directory")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    try:
        config = load_fixed_budget_config(args.config)
        overrides = {
            key: getattr(args, key)
            for key in ("output_dir", "seed", "device", "workers")
            if getattr(args, key) is not None
        }
        result = train_fixed_budget_experiment(
            replace(config, execution=replace(config.execution, **overrides)),
            args.dataset_root,
            args.archive_root,
        )
        summary = read_record(result.checkpoint_path.parent / "summary.json")
        require(
            summary.get("status") == "completed", "Fitting did not publish completion"
        )
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
