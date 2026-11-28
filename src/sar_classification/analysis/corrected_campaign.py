"""Aggregate selected-checkpoint validation from a completed corrected campaign offline."""

import argparse
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath

from sar_classification import campaign as shared
from sar_classification._campaign_artifacts import fingerprint
from sar_classification.campaign_corrected import (
    CAMPAIGN_SCHEMA_VERSION,
    read_specification,
)
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training.checkpoint import new_directory, write_json
from sar_classification.training.corrected_artifacts import (
    read_record,
    require,
    required_file,
    same_record,
)
from sar_classification.training.corrected_validation import validate_corrected_run
from sar_classification.training.runtime import _git_info

from .statistics import describe

_SCHEMA_VERSION = 1
_SCORE_FIELDS = {
    "unweighted_cross_entropy": "cross_entropy",
    "accuracy_pct": "percent",
    "macro_f1": "proportion",
    "balanced_accuracy": "proportion",
}
_RUN_METRICS = {
    "selected_epoch": "epochs",
    "selected_monitor_value": "cross_entropy",
    "stopping_epoch": "epochs",
    **{f"validation_{key}": value for key, value in _SCORE_FIELDS.items()},
    "training_seconds": "seconds",
    "epoch_validation_seconds": "seconds",
    "selected_validation_seconds": "seconds",
    "validation_seconds": "seconds",
    "total_fitting_seconds": "seconds",
    "parameter_count": "parameters",
    "checkpoint_bytes": "bytes",
}


@dataclass(frozen=True)
class CompletedCampaign:
    specification: dict
    specification_sha256: str
    status: dict
    status_sha256: str
    attempts: dict


def _per_run(seed, attempt, checked, config):
    selected = checked["selected_checkpoint"]
    validation = checked["selected_validation"]
    validation_seconds = None
    if validation is not None:
        validation_seconds = (
            checked["epoch_validation_seconds"] + checked["selected_validation_seconds"]
        )
    return {
        "seed": seed,
        "attempt": attempt["attempt"],
        "architecture": config.model.architecture,
        "policies": checked["effective_config"]["policies"],
        "dtype": config.execution.dtype,
        "weighting": config.loss.weighting,
        "weighting_exponent": config.loss.exponent,
        "selected_epoch": selected["epoch"],
        "selected_monitor": selected["monitor"],
        "selected_monitor_source": selected["monitor_source"],
        "selected_monitor_value": selected["monitor_value"],
        "stopping_epoch": checked["completed_epochs"],
        **{
            f"validation_{key}": validation[key] if validation is not None else None
            for key in (*_SCORE_FIELDS, "per_class")
        },
        "validation_seconds": validation_seconds,
        **{
            key: checked[key]
            for key in (
                "stopping_reason",
                "training_seconds",
                "epoch_validation_seconds",
                "selected_validation_seconds",
                "total_fitting_seconds",
                "parameter_count",
                "checkpoint_bytes",
            )
        },
    }


def _aggregate(rows):
    return {
        "schema_version": _SCHEMA_VERSION,
        "seeds": [row["seed"] for row in rows],
        "run_metrics": {
            key: describe((row[key] for row in rows), unit)
            for key, unit in _RUN_METRICS.items()
        },
        "per_class": {
            label: {
                metric: describe(
                    (
                        row["validation_per_class"][label][metric]
                        for row in rows
                        if row["validation_per_class"] is not None
                    ),
                    unit,
                )
                for metric, unit in (
                    ("support", "samples"),
                    ("correct", "predictions"),
                    ("precision", "proportion"),
                    ("recall", "proportion"),
                    ("f1", "proportion"),
                )
            }
            for label in OPENSARSHIP_CLASSES
        },
    }


def _validated_attempts(root, status, frozen, config, seeds):
    original = frozen["campaign_directory"]
    original_root = (
        PureWindowsPath(original)
        if PureWindowsPath(original).is_absolute()
        else PurePosixPath(original)
    )
    attempts = {}
    for seed in seeds:
        attempt = status["runs"][str(seed)][-1]
        relative = shared._attempt_paths(seed, attempt["attempt"])
        expected_output = original_root.joinpath(*relative.parts)
        try:
            checked = shared._check_completed_attempt(
                root,
                seed,
                attempt,
                config,
                frozen["provenance"],
                partial(
                    validate_corrected_run,
                    tensors=False,
                    expected_output=expected_output,
                ),
            )
        except shared._ARTIFACT_ERRORS as exc:
            raise ValueError(
                f"Seed {seed}: completed-run validation failed: {exc}"
            ) from exc
        attempts[seed] = checked
    return attempts


def load_completed_campaign(campaign_dir):
    """Validate a relocated campaign and return its CPU-checked attempt records."""
    root = Path(campaign_dir).resolve()
    spec_path = required_file(root, "campaign.json")
    status_path = required_file(root, "status.json")
    spec_hash, status_hash = fingerprint(spec_path), fingerprint(status_path)
    frozen, config, seeds = read_specification(root)
    status = read_record(status_path)
    shared._validate_status(status, CAMPAIGN_SCHEMA_VERSION, spec_hash, seeds)
    incomplete = [
        seed
        for seed in seeds
        if not status["runs"][str(seed)]
        or status["runs"][str(seed)][-1]["status"] != "completed"
    ]
    require(
        not incomplete,
        f"Incomplete corrected campaign. Missing completed seeds: {incomplete}",
    )
    require(
        status.get("status") == "training_complete"
        and same_record(status.get("completed_seeds"), list(seeds))
        and "invalid_seed" in status
        and status["invalid_seed"] is None
        and "error" in status
        and status["error"] is None,
        "Campaign status does not confirm a valid completed campaign",
    )

    attempts = _validated_attempts(root, status, frozen, config, seeds)
    require(
        fingerprint(spec_path) == spec_hash and fingerprint(status_path) == status_hash,
        "Campaign metadata changed during offline validation",
    )
    return CompletedCampaign(frozen, spec_hash, status, status_hash, attempts), config


def analyze(campaign_dir, output_dir):
    """Read only complete campaign artifacts and publish results in a fresh directory."""
    root = Path(campaign_dir).resolve()
    completed, config = load_completed_campaign(root)
    frozen = completed.specification
    rows, attempts = [], []
    for seed, checked in completed.attempts.items():
        attempt = completed.status["runs"][str(seed)][-1]
        rows.append(_per_run(seed, attempt, checked, config))
        attempts.append(
            {
                "seed": seed,
                "attempt": attempt["attempt"],
                "run_dir": attempt["run_dir"],
                "artifact_sha256": checked["artifact_sha256"],
            }
        )
    provenance = {
        "schema_version": _SCHEMA_VERSION,
        "analysis_code": {
            "git": _git_info(),
            "sha256": {
                name: fingerprint(Path(__file__).parents[1] / name)
                for name in (
                    "_campaign_artifacts.py",
                    "campaign.py",
                    "campaign_corrected.py",
                    "analysis/corrected_campaign.py",
                    "analysis/statistics.py",
                    "training/control.py",
                    "training/corrected_artifacts.py",
                    "training/corrected_history.py",
                    "training/corrected_validation.py",
                )
            },
        },
        "campaign_directory": str(root),
        "original_campaign_directory": frozen["campaign_directory"],
        "campaign_specification_sha256": completed.specification_sha256,
        "campaign_status_sha256": completed.status_sha256,
        "campaign_inputs": {
            "dataset_inventory_sha256": frozen["provenance"][
                "dataset_inventory_sha256"
            ],
            "inputs": frozen["provenance"]["inputs"],
        },
        "checkpoint_validation": "metadata_and_sha256",
        "completed_attempts": attempts,
    }
    statistics = _aggregate(rows)
    output = new_directory(output_dir, root)
    write_json(
        output / "per_run.json", {"schema_version": _SCHEMA_VERSION, "runs": rows}
    )
    write_json(output / "validation_statistics.json", statistics)
    write_json(output / "provenance.json", provenance)
    return statistics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        stats = analyze(args.campaign_dir, args.output_dir)
    except shared._ARTIFACT_ERRORS as exc:
        print(f"Corrected campaign analysis error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Validated {len(stats['seeds'])} completed seeds. Results written to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
