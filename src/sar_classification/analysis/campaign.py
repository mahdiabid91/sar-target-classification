"""Analyze a completed campaign and its saved predictions offline."""

import argparse
import csv
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from .._campaign_artifacts import fingerprint
from ..training.checkpoint import new_directory, write_json
from ..training.runtime import _git_info
from .artifacts import load_campaign
from .reference import load_reference
from .statistics import (
    CLASS_METRICS,
    RUN_METRICS,
    aggregate,
    historical_comparison,
    historical_observations,
    representative_summary,
    select_representative,
)


def _write_runs(path, runs, class_order):
    # Numeric class column prefixes are indexed by class_order in aggregate_statistics.json.
    class_columns = [
        f"class_{index}_{key}"
        for index in range(len(class_order))
        for key in CLASS_METRICS
    ]
    columns = ["seed", "attempt", "stopping_reason", "samples", *RUN_METRICS]
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*columns, *class_columns])
        for run in runs:
            writer.writerow(
                [
                    *(getattr(run, key) for key in columns),
                    *(
                        run.per_class[label][key]
                        for label in class_order
                        for key in CLASS_METRICS
                    ),
                ]
            )


def analyze(campaign_dir, historical_reference, output_dir, *, figures=False):
    campaign_dir = Path(campaign_dir).resolve()
    historical_reference = Path(historical_reference).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Analysis output directory already exists: {output}")
    if output.resolve().is_relative_to(campaign_dir):
        raise ValueError(
            "Analysis output must be outside the read-only campaign directory"
        )

    reference = load_reference(historical_reference)
    runs, metadata = load_campaign(campaign_dir, reference)
    historical = historical_observations(reference)
    selected = select_representative(runs)
    summary = aggregate(runs, reference)
    representative = representative_summary(runs, reference, historical, selected)
    comparison = historical_comparison(runs, reference, historical)
    provenance = {
        "schema_version": 1,
        **metadata,
        "historical_reference_schema_version": reference["schema_version"],
        "historical_reference_sha256": fingerprint(historical_reference),
        "analysis_code": {
            "git": _git_info(),
            "analysis_source_file_sha256": {
                path.name: fingerprint(path)
                for path in sorted(Path(__file__).parent.glob("*.py"))
            },
            "python": platform.python_version(),
        },
    }
    if figures:
        try:
            from .figures import generate_figures
        except ImportError as exc:
            raise ValueError(
                'Figure generation requires the analysis extra: pip install -e ".[analysis]"'
            ) from exc
        provenance["analysis_code"]["matplotlib"] = version("matplotlib")

    output = new_directory(output, campaign_dir)
    _write_runs(output / "per_run_results.csv", runs, reference["class_order"])
    for name, data in (
        ("aggregate_statistics.json", summary),
        ("historical_comparison.json", comparison),
        ("representative_experiment.json", representative),
        ("provenance.json", provenance),
    ):
        write_json(output / name, data)
    if figures:
        generate_figures(output / "figures", runs, historical, selected, summary)
    return provenance["validation"], selected.seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign-dir", type=Path, required=True, help="Completed campaign directory"
    )
    parser.add_argument(
        "--historical-reference",
        type=Path,
        required=True,
        help="Historical reference JSON",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New analysis output directory"
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Generate PNG and SVG figures (requires Matplotlib)",
    )
    args = parser.parse_args(argv)
    try:
        validated, seed = analyze(
            args.campaign_dir,
            args.historical_reference,
            args.output_dir,
            figures=args.figures,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as exc:
        print(f"Analysis error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Validated {validated['successful_attempts']} successful attempts, "
        f"{validated['matched_training_artifact_hashes']} training hashes and "
        f"{validated['validated_evaluations']} evaluations "
        f"({validated['predictions_per_evaluation']} predictions each). "
        f"Representative seed: {seed}. Results: {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
