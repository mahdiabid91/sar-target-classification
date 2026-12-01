"""Records for completed fixed-budget test scoring and metadata-only validation."""

from dataclasses import asdict, replace

from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data.manifests import validate_unique
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES, sample_reference

from .config import LossConfig, _integer
from .corrected_artifacts import finite_number, read_record, require, required_file
from .corrected_history import VALIDATION_FIELDS, csv_int, csv_rows, validate_scoring
from .engine import ExecutionPolicy
from .runtime import ordered_identifier_digest, test_loader_seed
from .runtime_records import (
    absolute_path,
    match_fields,
    require_fields,
    validate_runtime,
)

EVALUATION_SCHEMA_VERSION = 2
EVALUATION_DIRECTORY = "evaluation"
EVALUATION_FILENAME = "evaluation.json"
PREDICTIONS_FILENAME = "predictions.csv"
TEST_POLICY = ExecutionPolicy()


def scoring_protocol(config, checkpoint, hashes):
    return {
        "artifact_schema_version": EVALUATION_SCHEMA_VERSION,
        "status": "completed",
        "phase": "test",
        "fitting_mode": config.fitting_mode,
        "selected_checkpoint": checkpoint,
        "fitting_artifact_sha256": hashes,
        "policy": asdict(TEST_POLICY),
        "loss": asdict(LossConfig()),
    }


def evaluation_execution(config, overrides):
    require_fields(overrides, {"device", "workers"}, "evaluation overrides")
    return replace(
        config.execution,
        **{key: value for key, value in overrides.items() if value is not None},
    )


def validate_prediction_rows(path, inputs, report):
    """Reconstruct true-row counts and return ordered identifier/label/prediction rows."""
    identifiers, labels, predictions = [], [], []
    for identifier, target, prediction in csv_rows(
        path, ("identifier", "target", "prediction")
    ):
        sample_reference(identifier)
        target, prediction = csv_int(target), csv_int(prediction)
        require(
            target < len(OPENSARSHIP_CLASSES) and prediction < len(OPENSARSHIP_CLASSES),
            "Invalid test prediction class index",
        )
        identifiers.append(identifier)
        labels.append(target)
        predictions.append(prediction)
        require(
            len(identifiers) <= inputs["samples"], "Unexpected extra test prediction"
        )
    validate_unique(identifiers, partition="test predictions")
    match_fields(
        inputs,
        {
            "samples": len(identifiers),
            "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
            "ordered_identifier_labels_sha256": ordered_identifier_digest(
                f"{identifier}\t{label}"
                for identifier, label in zip(identifiers, labels, strict=True)
            ),
        },
        "test prediction identifiers, labels or order",
    )
    matrix = [[0] * len(OPENSARSHIP_CLASSES) for _ in OPENSARSHIP_CLASSES]
    for target, prediction in zip(labels, predictions, strict=True):
        matrix[target][prediction] += 1
    match_fields(
        report, {"confusion_matrix": matrix}, "test predictions and confusion matrix"
    )
    return tuple(zip(identifiers, labels, predictions, strict=True))


def validate_evaluation_directory(out, config, checkpoint, fitting_hashes):
    """Validate a test completion record and predictions without opening its data."""
    require(
        out.resolve() == out
        and out.is_dir()
        and {path.name for path in out.iterdir()}
        == {EVALUATION_FILENAME, PREDICTIONS_FILENAME},
        "Unsafe or incomplete fixed-budget evaluation directory",
    )
    path = out / EVALUATION_FILENAME
    report = read_record(path)
    expected = scoring_protocol(config, checkpoint, fitting_hashes)
    require_fields(
        report,
        expected.keys()
        | VALIDATION_FIELDS
        | {
            "input",
            "scoring_seconds",
            "requested_overrides",
            "execution",
            "environment",
            "predictions_sha256",
        },
        "fixed-budget evaluation",
    )
    match_fields(report, expected, "evaluation protocol or fitting checkpoint identity")
    settings = evaluation_execution(config, report["requested_overrides"])
    match_fields(
        report, {"execution": asdict(settings)}, "effective evaluation execution"
    )
    validate_runtime(report["environment"], settings)
    require(finite_number(report["scoring_seconds"]), "Invalid test scoring duration")

    inputs = report["input"]
    loader = {
        "partition": "test",
        "loader_seed": test_loader_seed(settings.seed),
        "shuffle": False,
        "drop_last": False,
    }
    require_fields(
        inputs,
        loader.keys()
        | {
            "batch_size",
            "dataset_root",
            "archive_root",
            "samples",
            "class_counts",
            "ordered_identifiers_sha256",
            "ordered_identifier_labels_sha256",
        },
        "test input",
    )
    match_fields(inputs, loader, "test loader settings")
    _integer("test batch_size", inputs["batch_size"])
    _integer("test samples", inputs["samples"])
    require(
        all(absolute_path(inputs[key]) for key in ("dataset_root", "archive_root")),
        "Invalid recorded test input roots",
    )
    predictions = required_file(out, PREDICTIONS_FILENAME)
    digest = fingerprint(predictions)
    match_fields(report, {"predictions_sha256": digest}, "predictions SHA-256")
    validate_prediction_rows(predictions, inputs, report)
    counts = [sum(row) for row in report["confusion_matrix"]]
    match_fields(inputs, {"class_counts": counts}, "test class counts")
    validate_scoring(report, inputs, phase_name="test")
    return report, {
        EVALUATION_FILENAME: fingerprint(path),
        PREDICTIONS_FILENAME: digest,
    }
