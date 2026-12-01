"""Score one fixed-budget run (low-level evaluation, independent of study authorization)."""

import argparse
import json
from pathlib import Path
from pickle import UnpicklingError

from .training.fixed_budget_evaluation import evaluate_fixed_budget_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--device", help="Override the fitting device request")
    parser.add_argument("--workers", type=int, help="Override the fitting worker count")
    parser.add_argument("--batch-size", type=int, default=32, help="Test batch size")
    args = parser.parse_args(argv)
    try:
        report = evaluate_fixed_budget_experiment(
            args.run_dir,
            args.dataset_root,
            args.archive_root,
            device=args.device,
            workers=args.workers,
            batch_size=args.batch_size,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        FloatingPointError,
        UnpicklingError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
