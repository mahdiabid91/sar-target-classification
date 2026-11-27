"""Compare the four historical and reproduced OpenSARShip experiment groups."""

import argparse
import csv
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path

from .._campaign_artifacts import fingerprint
from ..training.checkpoint import new_directory, write_json
from ..training.runtime import _git_info, ordered_identifier_digest
from .artifacts import load_campaign_records
from .comparison_report import render_report
from .comparison_statistics import (
    HISTORICAL_TIMING,
    METRICS,
    REPRODUCED_TIMING,
    compare_efficiency,
    compare_reproduced_classes,
    make_groups,
    reproduction_fidelity,
    summarize_group,
    training_dynamics,
)
from .reference import load_reference, require
from .statistics import CLASS_METRICS, SHORT_RUN_EPOCHS

_DATASET = "OpenSARShip"
_CLASS_SUPPORT = {"Cargo": 31, "Bulk Carrier": 105, "Container Ship": 33}
_SEEDS = list(range(42, 57))
_ARCHITECTURES = {
    "TraditionalCNN": ("dfbae12f3a3df3017214ada9c6cdcecd21563ecd", 11, "cuda"),
    "HybridCNNLSTM": ("e5a26be88dab87c091cff8ed9657f4c29cbda6ca", 6, "cpu"),
}
_CHECKPOINT_POLICY = "training_loss_less_or_equal"


def _validate_references(references):
    cnn, hybrid = references.values()
    for expected, reference in references.items():
        revision, historical_run, _ = _ARCHITECTURES[expected]
        require(
            reference["schema_version"] == 2,
            "Comparison requires references with schema version 2",
        )
        require(
            reference["dataset"] == _DATASET, f"Expected {_DATASET} historical dataset"
        )
        require(
            reference["architecture"] == expected,
            f"Expected {expected} historical architecture",
        )
        require(
            reference["campaign"]["experiment_revision"] == revision,
            f"Unexpected {expected} frozen revision",
        )
        require(
            reference["campaign"]["seeds"] == _SEEDS,
            f"Unexpected {expected} reproduction seeds",
        )
        require(
            len(reference["runs"]) == len(_SEEDS),
            f"Expected 15 {expected} historical runs",
        )
        representative = reference["representative"]
        require(
            representative["run"] == historical_run
            and "confusion_matrix" in representative,
            f"Expected validated {expected} historical representative run {historical_run} with confusion counts",
        )
    require(
        cnn["class_order"] == hybrid["class_order"] == list(_CLASS_SUPPORT),
        "Incompatible OpenSARShip class order",
    )
    require(
        cnn["test_class_support"] == hybrid["test_class_support"] == _CLASS_SUPPORT,
        "Incompatible OpenSARShip test class supports",
    )


def _check_campaign(architecture, metadata, spec):
    _, _, expected_eval = _ARCHITECTURES[architecture]
    training = metadata["training_environment"]["device"]
    evaluation = metadata["evaluation_environment"]["device"]
    require(
        training.startswith("cuda:"), f"Expected {architecture} CUDA training device"
    )
    require(
        evaluation == "cpu"
        if expected_eval == "cpu"
        else evaluation.startswith("cuda:"),
        f"Unexpected {architecture} evaluation device",
    )
    campaign = spec["provenance"]
    train = campaign["input"]
    require(
        train["partition"] == "entire_train" and train["samples"] == 673,
        f"Unexpected {architecture} OpenSARShip training partition or sample count",
    )
    inventory = campaign["dataset_inventory_sha256"]
    require(
        isinstance(inventory, str) and re.fullmatch(r"[0-9a-f]{64}", inventory),
        f"Invalid {architecture} OpenSARShip dataset inventory digest",
    )
    return {
        "schema_version": spec["schema_version"],
        "seeds": spec["seeds"],
        "model": spec["effective_single_run"]["model"],
        "protocol": spec["effective_single_run"]["protocol"],
        "configuration_sha256": campaign.get("configuration_sha256"),
        "dataset_inventory_sha256": inventory,
        "training_partition": train["partition"],
        "training_samples": train["samples"],
        "training_ordered_identifiers_sha256": train["ordered_identifiers_sha256"],
    }


def _load_inputs(campaigns, reference_paths):
    references = {
        model: load_reference(path) for model, path in reference_paths.items()
    }
    _validate_references(references)
    runs, groups, provenance = {}, {}, {}
    shared_identifiers = shared_targets = shared_training = None
    for model, reference in references.items():
        runs[model], metadata, (identifiers, targets), spec = load_campaign_records(
            campaigns[model], reference
        )
        campaign = _check_campaign(model, metadata, spec)
        training = (
            campaign["dataset_inventory_sha256"],
            campaign["training_ordered_identifiers_sha256"],
        )
        if shared_identifiers is None:
            shared_identifiers, shared_targets, shared_training = (
                identifiers,
                targets,
                training,
            )
        else:
            require(
                identifiers == shared_identifiers,
                "Ordered test identifiers differ between campaigns",
            )
            require(
                targets == shared_targets,
                "Ordered test targets differ between campaigns",
            )
            require(
                training == shared_training,
                "Dataset inventory or ordered training identifiers differ between campaigns",
            )
        groups.update(make_groups(runs[model], reference))
        provenance[model] = {
            **metadata,
            "campaign_specification": campaign,
            "historical_reference": {
                "schema_version": reference["schema_version"],
                "sha256": fingerprint(reference_paths[model]),
                "provenance": reference["provenance"],
                "training_accuracy_samples": reference["training_accuracy_samples"],
            },
        }
    return (
        runs,
        groups,
        provenance,
        {
            "samples": len(shared_identifiers),
            "ordered_identifiers_sha256": ordered_identifier_digest(shared_identifiers),
            "ordered_targets_sha256": ordered_identifier_digest(
                map(str, shared_targets)
            ),
            "matched_ordered_identifiers_and_targets_between_campaigns": True,
            "class_order": list(_CLASS_SUPPORT),
            "class_support": _CLASS_SUPPORT,
        },
    )


def _write_rows(path, groups):
    identifiers = (
        "group",
        "architecture",
        "provenance_category",
        "run_identifier_type",
        "run_identifier",
        "samples",
    )
    class_columns = [
        f"class_{index}_{metric}"
        for index in range(len(_CLASS_SUPPORT))
        for metric in CLASS_METRICS
    ]
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*identifiers, *METRICS, *class_columns])
        for group in groups.values():
            for row in group["rows"]:
                by_class = row["per_class"] or {}
                writer.writerow(
                    [
                        *(row[key] for key in (*identifiers, *METRICS)),
                        *(
                            by_class.get(label, {}).get(metric)
                            for label in _CLASS_SUPPORT
                            for metric in CLASS_METRICS
                        ),
                    ]
                )


def _statistics(groups):
    summaries = {
        key: summarize_group(group, _CLASS_SUPPORT) for key, group in groups.items()
    }
    return {
        "schema_version": 1,
        "dataset": _DATASET,
        "class_order": list(_CLASS_SUPPORT),
        "test_class_support": _CLASS_SUPPORT,
        "groups": summaries,
        "reproduction_fidelity": {
            model: reproduction_fidelity(
                summaries[f"historical_{model}"], summaries[f"reproduced_{model}"]
            )
            for model in _ARCHITECTURES
        },
        "architecture_efficiency": {
            category: {
                "environment_scope": scope,
                "timing_boundary": boundary,
                **compare_efficiency(
                    summaries[f"{category}_TraditionalCNN"],
                    summaries[f"{category}_HybridCNNLSTM"],
                ),
            }
            for category, scope, boundary in (
                (
                    "historical",
                    "Original OpenSARShip experiment environment",
                    HISTORICAL_TIMING,
                ),
                (
                    "reproduced",
                    "Modern DGX Spark training environment",
                    REPRODUCED_TIMING,
                ),
            )
        },
        "reproduced_class_comparison": compare_reproduced_classes(
            summaries["reproduced_TraditionalCNN"],
            summaries["reproduced_HybridCNNLSTM"],
            _CLASS_SUPPORT,
        ),
    }


def analyze(
    cnn_campaign_dir,
    cnn_lstm_campaign_dir,
    cnn_reference,
    cnn_lstm_reference,
    output_dir,
    *,
    figures=False,
):
    """Validate both backups and write the comparison into a fresh directory."""
    campaigns = {
        "TraditionalCNN": Path(cnn_campaign_dir).resolve(),
        "HybridCNNLSTM": Path(cnn_lstm_campaign_dir).resolve(),
    }
    references = {
        "TraditionalCNN": Path(cnn_reference).resolve(),
        "HybridCNNLSTM": Path(cnn_lstm_reference).resolve(),
    }
    output = Path(output_dir)
    protected = (*campaigns.values(), *references.values())
    resolved = output.resolve()
    require(
        not any(
            resolved.is_relative_to(path) or path.is_relative_to(resolved)
            for path in protected
        ),
        "Comparison output overlaps a read-only input",
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Comparison output directory already exists: {output}")

    runs, groups, sources, test_partition = _load_inputs(campaigns, references)
    stats = _statistics(groups)
    representatives = {
        "schema_version": 1,
        "groups": {key: group["representative"] for key, group in groups.items()},
    }
    dynamics = {"schema_version": 1, **training_dynamics(groups, runs)}
    provenance = {
        "schema_version": 1,
        "dataset": _DATASET,
        "sources": sources,
        "shared_reproduced_test_partition": test_partition,
        "selection_rules": {
            "historical": "Verified historical notebook representatives by run number",
            "reproduced": representatives["groups"]["reproduced_TraditionalCNN"][
                "selection"
            ]["method"],
            "checkpoint_policy": _CHECKPOINT_POLICY,
            "stopping_regime_threshold_epochs": SHORT_RUN_EPOCHS,
        },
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
            from .comparison_figures import generate_figures
        except ImportError as exc:
            raise ValueError(
                'Figure generation requires the analysis extra: pip install -e ".[analysis]"'
            ) from exc
        provenance["analysis_code"]["matplotlib"] = version("matplotlib")

    report = render_report(stats, representatives, dynamics, provenance)
    output = new_directory(resolved, *protected)
    _write_rows(output / "comparative_per_run.csv", groups)
    for name, data in (
        ("comparative_statistics.json", stats),
        ("representative_comparison.json", representatives),
        ("training_dynamics.json", dynamics),
        ("provenance.json", provenance),
    ):
        write_json(output / name, data)
    (output / "comparative_report.md").write_text(report, encoding="utf-8")
    if figures:
        generate_figures(output / "figures", groups, stats, representatives)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cnn-campaign-dir",
        "cnn-lstm-campaign-dir",
        "cnn-reference",
        "cnn-lstm-reference",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--figures", action="store_true", help="Generate headless PNG and SVG figures"
    )
    args = parser.parse_args(argv)
    try:
        provenance = analyze(
            args.cnn_campaign_dir,
            args.cnn_lstm_campaign_dir,
            args.cnn_reference,
            args.cnn_lstm_reference,
            args.output_dir,
            figures=args.figures,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        print(f"Comparison error: {exc}", file=sys.stderr)
        return 1
    for model, source in provenance["sources"].items():
        validated = source["validation"]
        print(
            f"{model}: {validated['successful_attempts']} runs, "
            f"{validated['matched_training_artifact_hashes']} training hashes, "
            f"{validated['validated_evaluations']} evaluations."
        )
    print(f"Comparison written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
