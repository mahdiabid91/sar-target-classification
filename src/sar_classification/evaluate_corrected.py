"""Score the selected checkpoint of a completed corrected run on test data."""

import argparse
import json
from pathlib import Path
from pickle import UnpicklingError

from .training.corrected_experiment import evaluate_corrected_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="Completed corrected run"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--device", help="Override the recorded device request (dtype is preserved)"
    )
    parser.add_argument(
        "--workers", type=int, help="Override the recorded worker count"
    )
    args = parser.parse_args(argv)
    try:
        report = evaluate_corrected_experiment(
            args.run_dir,
            args.dataset_root,
            args.archive_root,
            device=args.device,
            workers=args.workers,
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
