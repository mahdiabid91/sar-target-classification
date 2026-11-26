"""Evaluate a completed run's selected parameter checkpoint on ordered test data."""

import argparse
import json
from pathlib import Path

from .training.experiment import evaluate_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--device",
        help="Evaluation device (default: CPU for CNN-LSTM, recorded device for CNN)",
    )
    parser.add_argument(
        "--workers", type=int, help="Override the recorded worker count"
    )
    args = parser.parse_args(argv)
    report = evaluate_experiment(
        args.run_dir,
        args.dataset_root,
        args.archive_root,
        device=args.device,
        workers=args.workers,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
