"""Validate portable campaign records without loading data or model weights."""

import csv
import math
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from statistics import mean
from types import SimpleNamespace

from .._campaign_artifacts import _ARTIFACTS, _validate_history, fingerprint
from ..campaign import _artifact_locations, _attempt_paths
from ..training.config import Execution, validate_device
from ..training.metrics import classification_metrics
from ..training.runtime import ordered_identifier_digest
from .reference import nonnegative, read_record, require, text_field

ACCURACY_TOLERANCE_PP = 1e-5
RATIO_TOLERANCE = 1e-9
_RATIOS = ("precision", "recall", "f1")
_SUMMARY_FIELDS = (
    "completed_epochs",
    "best_epoch",
    "best_loss",
    "final_train_loss",
    "stopping_reason",
    "training_seconds",
)
_REPORT_FIELDS = {
    "status",
    "checkpoint",
    "best_epoch",
    "best_training_loss",
    "test_cross_entropy",
    "accuracy_pct",
    "samples",
    "correct",
    "class_order",
    "confusion_matrix",
    "per_class",
    "input",
    "execution",
    "environment",
}
_INPUT_FIELDS = {
    "dataset_root",
    "archive_root",
    "partition",
    "samples",
    "ordered_identifiers_sha256",
}


@dataclass(frozen=True)
class Run:
    seed: int
    attempt: int
    stopping_reason: str
    stopping_epoch: int
    best_epoch: int
    best_training_loss: float
    training_seconds: float
    correct: int
    samples: int
    accuracy_pct: float
    test_cross_entropy: float
    macro_precision: float
    macro_f1: float
    balanced_accuracy: float
    per_class: dict
    confusion_matrix: list
    history: tuple


def _close(value, expected, tolerance, *, maximum):
    if expected is None:
        return value is None
    return (
        nonnegative(value)
        and value <= maximum
        and math.isclose(value, expected, abs_tol=tolerance, rel_tol=0)
    )


def _attempt(root, seed, attempts):
    require(isinstance(attempts, list) and attempts, "Missing attempt records")
    for number, attempt in enumerate(attempts, 1):
        require(
            isinstance(attempt, dict)
            and type(attempt.get("seed")) is int
            and attempt["seed"] == seed
            and type(attempt.get("attempt")) is int
            and attempt["attempt"] == number,
            f"Invalid attempt record at position {number}",
        )
        if number < len(attempts):
            require(
                attempt.get("status") in ("failed", "interrupted"),
                "Only the final attempt may be successful",
            )
    require(
        attempt.get("status") == "completed"
        and type(attempt.get("returncode")) is int
        and attempt["returncode"] == 0
        and attempt.get("error") is None,
        "Final attempt is incomplete or unsuccessful",
    )
    relative = _attempt_paths(seed, len(attempts))
    require(
        all(
            attempt.get(key) == value
            for key, value in _artifact_locations(relative).items()
        ),
        "Attempt artifact locations disagree with the campaign layout",
    )
    run = root / relative
    require(
        run.resolve() == run and run.is_dir(), "Missing or relocated attempt directory"
    )
    return run, attempt


def _training(run, attempt, effective, provenance, seed, parameters):
    recorded = attempt.get("artifact_sha256")
    require(
        isinstance(recorded, dict) and set(recorded) == set(_ARTIFACTS),
        "Missing or unexpected recorded training artifact hashes",
    )
    for name in _ARTIFACTS:
        path = run / name
        require(
            path.resolve() == path and path.is_file() and path.stat().st_size,
            f"Missing, relocated or empty training artifact {name}",
        )
        require(fingerprint(path) == recorded[name], f"SHA-256 mismatch for {name}")

    config = read_record(run / "config.json")
    execution = config["execution"]
    settings = Execution(**execution)
    original_output = settings.output_dir
    require(
        PurePosixPath(original_output.replace("\\", "/")).parts[-2:]
        == (run.parent.name, run.name),
        "Training config names a different attempt directory",
    )
    require(
        settings.seed == seed
        and config
        == {
            **effective,
            "execution": {
                **effective["execution"],
                "seed": seed,
                "output_dir": original_output,
            },
        },
        "Run configuration disagrees with the frozen campaign",
    )
    environment = read_record(run / "environment.json")
    require(
        environment
        == attempt.get("environment")
        == {
            **provenance["environment"],
            "input": provenance["input"],
        },
        "Training environment or input provenance disagrees with the campaign",
    )
    summary = read_record(run / "summary.json")
    require(
        summary["status"] == "completed"
        and type(summary["seed"]) is int
        and summary["seed"] == seed,
        "Training summary is incomplete or names a different seed",
    )
    require(
        type(summary["parameter_count"]) is int
        and summary["parameter_count"] == parameters,
        "Unexpected trainable parameter count",
    )
    require(
        all(summary[field] == attempt[field] for field in _SUMMARY_FIELDS),
        "Training summary disagrees with attempt bookkeeping",
    )
    history = run / "history.csv"
    _validate_history(
        history,
        summary,
        SimpleNamespace(**effective["protocol"]),
        architecture=effective["model"]["architecture"],
        dataset_size=provenance["input"]["samples"],
    )
    with history.open(newline="", encoding="utf-8") as handle:
        curves = tuple(
            (float(row["train_loss"]), float(row["train_accuracy_pct"]))
            for row in csv.DictReader(handle)
        )
    require(all(loss >= 0 for loss, _ in curves), "Negative training cross-entropy")
    return summary, execution, curves


def _read_predictions(path, samples, class_count):
    require(
        path.resolve() == path and path.is_file(),
        "Missing or relocated predictions.csv",
    )
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, strict=True)
        require(
            next(reader, None) == ["identifier", "target", "prediction"],
            "Invalid predictions.csv header",
        )
        identifiers, targets, predictions = [], [], []
        for number, row in enumerate(reader, 1):
            require(number <= samples, f"Expected exactly {samples} predictions")
            require(
                len(row) == 3
                and text_field(row[0])
                and not any(c in row[0] for c in "\r\n\0"),
                f"Invalid prediction row {number}",
            )
            try:
                target, prediction = map(int, row[1:])
            except ValueError as exc:
                raise ValueError(
                    f"Expected integer class indices at prediction row {number}"
                ) from exc
            require(
                0 <= target < class_count and 0 <= prediction < class_count,
                f"Invalid class index at prediction row {number}",
            )
            identifiers.append(row[0])
            targets.append(target)
            predictions.append(prediction)
    require(len(identifiers) == samples, f"Expected exactly {samples} predictions")
    require(
        len(set(identifiers)) == samples,
        "Duplicate test identifiers in predictions.csv",
    )
    return identifiers, targets, predictions


def _check_class_metrics(report, rebuilt, support):
    require(
        report["class_order"] == rebuilt["class_order"],
        "Incorrect evaluation class order",
    )
    matrix = report["confusion_matrix"]
    require(
        isinstance(matrix, list)
        and all(
            isinstance(row, list) and all(type(count) is int for count in row)
            for row in matrix
        )
        and matrix == rebuilt["confusion_matrix"],
        "Confusion matrix disagrees with predictions",
    )
    reported = report["per_class"]
    require(
        isinstance(reported, dict) and set(reported) == set(support),
        "Invalid evaluation per-class metric names",
    )
    for label, expected in rebuilt["per_class"].items():
        require(
            expected["support"] == support[label],
            f"Unexpected test support for {label}",
        )
        observed = reported[label]
        require(
            isinstance(observed, dict) and set(observed) == set(expected),
            f"Invalid metric schema for {label}",
        )
        for key in ("support", "correct"):
            require(
                type(observed[key]) is int and observed[key] == expected[key],
                f"Evaluation {key} disagrees with predictions for {label}",
            )
        for key in _RATIOS:
            require(
                _close(observed[key], expected[key], RATIO_TOLERANCE, maximum=1),
                f"Evaluation {key} disagrees with predictions for {label}",
            )


def _evaluation(run, summary, training_execution, git, classes, support):
    report_path = run / "evaluation" / "evaluation.json"
    csv_path = report_path.with_name("predictions.csv")
    report = read_record(report_path)
    require(
        set(report) == _REPORT_FIELDS and report["status"] == "completed",
        "Evaluation report is incomplete or has an invalid schema",
    )
    require(
        report["checkpoint"] == "best_model.pt"
        and type(report["best_epoch"]) is int
        and report["best_epoch"] == summary["best_epoch"]
        and nonnegative(report["best_training_loss"])
        and report["best_training_loss"] == summary["best_loss"],
        "Evaluation checkpoint metadata disagrees with the training summary",
    )
    require(nonnegative(report["test_cross_entropy"]), "Invalid test cross-entropy")
    execution = report["execution"]
    settings = Execution(**execution)
    # The evaluator permits overriding device and worker count after training.
    require(
        execution
        == {
            **training_execution,
            "device": settings.device,
            "workers": settings.workers,
        },
        "Evaluation execution settings disagree with training",
    )
    environment = report["environment"]
    require(
        environment["git"] == git,
        "Evaluation experiment revision disagrees with training",
    )
    device = environment["device"]
    validate_device(device)
    require(
        device not in ("auto", "cuda")
        and (
            settings.device in ("auto", device)
            or (settings.device == "cuda" and device.startswith("cuda:"))
        ),
        "Evaluation environment device disagrees with execution settings",
    )
    samples = sum(support.values())
    identifiers, targets, predictions = _read_predictions(
        csv_path, samples, len(classes)
    )
    input_record = report["input"]
    digest = ordered_identifier_digest(identifiers)
    require(
        set(input_record) == _INPUT_FIELDS
        and input_record["partition"] == "test"
        and type(input_record["samples"]) is int
        and input_record["samples"] == samples
        and all(
            text_field(input_record[key]) for key in ("dataset_root", "archive_root")
        ),
        "Invalid evaluation test input record",
    )
    require(
        input_record["ordered_identifiers_sha256"] == digest,
        "Evaluation ordered identifier digest disagrees with predictions.csv",
    )
    correct = sum(
        target == prediction
        for target, prediction in zip(targets, predictions, strict=True)
    )
    accuracy = 100 * correct / samples
    require(
        type(report["samples"]) is int
        and report["samples"] == samples
        and type(report["correct"]) is int
        and report["correct"] == correct
        and _close(
            report["accuracy_pct"], accuracy, ACCURACY_TOLERANCE_PP, maximum=100
        ),
        "Evaluation samples, correct count or accuracy disagree with predictions",
    )
    rebuilt = classification_metrics(targets, predictions, classes)
    _check_class_metrics(report, rebuilt, support)
    metrics = rebuilt["per_class"]
    result = {
        "correct": correct,
        "samples": samples,
        "accuracy_pct": accuracy,
        "test_cross_entropy": report["test_cross_entropy"],
        "macro_precision": mean(
            metric["precision"] or 0 for metric in metrics.values()
        ),
        "macro_f1": mean(metric["f1"] for metric in metrics.values()),
        "balanced_accuracy": mean(metric["recall"] for metric in metrics.values()),
        "per_class": metrics,
        "confusion_matrix": rebuilt["confusion_matrix"],
    }
    hashes = {path.name: fingerprint(path) for path in (report_path, csv_path)}
    shared = (
        identifiers,
        targets,
        input_record,
        environment,
        settings.device,
        settings.workers,
    )
    return result, hashes, shared


def load_campaign(root, reference):
    runs, metadata, _, _ = load_campaign_records(root, reference)
    return runs, metadata


def load_campaign_records(root, reference):
    """Also return the validated ordered test partition and campaign specification."""
    spec_path = root / "campaign.json"
    spec = read_record(spec_path)
    status = read_record(root / "status.json")
    require(
        all(
            type(record.get("schema_version")) is int and record["schema_version"] == 1
            for record in (spec, status)
        ),
        "Unsupported campaign/status schema_version",
    )
    require(
        status.get("status") == "training_complete"
        and status.get("error") is None
        and status.get("invalid_seed") is None,
        "Campaign is not training_complete",
    )
    spec_hash = fingerprint(spec_path)
    require(
        status.get("specification_sha256") == spec_hash,
        "Campaign specification SHA-256 mismatch",
    )
    expected = reference["campaign"]
    seeds = expected["seeds"]
    require(
        spec.get("seeds") == seeds
        and status.get("completed_seeds") == seeds
        and all(
            type(seed) is int
            for record in (spec["seeds"], status["completed_seeds"])
            for seed in record
        )
        and isinstance(status.get("runs"), dict)
        and set(status["runs"]) == set(map(str, seeds)),
        "Campaign expected and completed seeds disagree with the reference",
    )
    require(
        all(
            spec.get(flag) is True
            for flag in ("sequential", "fresh_initialization", "training_only")
        ),
        "Unexpected campaign execution mode",
    )
    effective, provenance = spec["effective_single_run"], spec["provenance"]
    classes, support = reference["class_order"], reference["test_class_support"]
    require(
        effective["model"]["architecture"] == reference["architecture"]
        and effective["model"]["num_classes"] == len(classes),
        "Campaign architecture or number of classes disagrees with the reference",
    )
    git = {"commit": expected["experiment_revision"], "dirty": False}
    require(
        provenance["git"] == git and provenance["environment"]["git"] == git,
        "Campaign experiment revision disagrees with the reference",
    )
    training_input = provenance["input"]
    require(
        set(training_input) == _INPUT_FIELDS
        and training_input["partition"] == effective["protocol"]["partition"]
        and type(training_input["samples"]) is int
        and training_input["samples"] > 0
        and all(
            text_field(training_input[key]) for key in ("dataset_root", "archive_root")
        )
        and re.fullmatch(r"[0-9a-f]{64}", training_input["ordered_identifiers_sha256"]),
        "Invalid campaign training input provenance",
    )
    require(
        effective["protocol"]["checkpoint_policy"] == "training_loss_less_or_equal",
        "Training history replay requires the training_loss_less_or_equal checkpoint policy",
    )

    runs, eval_hashes = [], {}
    shared = None
    for seed in sorted(seeds):
        try:
            run_dir, attempt = _attempt(root, seed, status["runs"][str(seed)])
            summary, execution, curves = _training(
                run_dir,
                attempt,
                effective,
                provenance,
                seed,
                reference["representative"]["trainable_parameters"],
            )
            result, hashes, current = _evaluation(
                run_dir, summary, execution, git, classes, support
            )
            if shared is None:
                shared = current
            else:
                require(
                    current[:2] == shared[:2],
                    "Ordered test identifiers or targets differ across seeds",
                )
                require(
                    current[2:] == shared[2:],
                    "Evaluation provenance differs across seeds",
                )
            runs.append(
                Run(
                    seed,
                    attempt["attempt"],
                    summary["stopping_reason"],
                    summary["completed_epochs"],
                    summary["best_epoch"],
                    summary["best_loss"],
                    summary["training_seconds"],
                    **result,
                    history=curves,
                )
            )
            eval_hashes[str(seed)] = hashes
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            csv.Error,
        ) as exc:
            raise ValueError(f"Seed {seed}: {exc}") from exc

    identifiers, targets, test_input, eval_environment, eval_device, eval_workers = (
        shared
    )
    metadata = {
        "experiment_revision": git["commit"],
        "campaign_specification_sha256": spec_hash,
        "campaign_status_sha256": fingerprint(root / "status.json"),
        "test_ordered_identifiers_sha256": test_input["ordered_identifiers_sha256"],
        "evaluation_file_sha256_observed": eval_hashes,
        "evaluation_environment": eval_environment,
        "evaluation_device_requested": eval_device,
        "evaluation_workers": eval_workers,
        "training_environment": provenance["environment"],
        "docker_image_id": provenance.get("docker_image_id"),
        "validation": {
            "successful_attempts": len(runs),
            "matched_training_artifact_hashes": len(runs) * len(_ARTIFACTS),
            "validated_evaluations": len(runs),
            "predictions_per_evaluation": sum(support.values()),
            "matched_ordered_identifiers_and_targets": True,
            "test_accuracy_absolute_tolerance_percentage_points": ACCURACY_TOLERANCE_PP,
            "per_class_absolute_tolerance_proportion": RATIO_TOLERANCE,
        },
    }
    return runs, metadata, (identifiers, targets), spec
