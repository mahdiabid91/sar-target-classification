"""Normalize offline-validated test scores without changing their source schemas."""

from dataclasses import asdict, dataclass

from .._campaign_artifacts import fingerprint
from ..training.checkpoint_resolution import verify_fitting_identity
from ..training.config import LossConfig
from ..training.corrected_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    CHECKPOINT_NAME,
    finite_number,
    read_record,
    require,
    required_file,
)
from ..training.corrected_history import VALIDATION_FIELDS, validate_scoring
from ..training.evaluation_artifacts import (
    EVALUATION_DIRECTORY,
    EVALUATION_FILENAME,
    PREDICTIONS_FILENAME,
    validate_prediction_rows,
)
from ..training.runtime import test_loader_seed
from ..training.runtime_records import match_fields, require_fields, validate_runtime
from ._portable_campaign import local_directory, original_path

_TEST_FIELDS = {
    "dataset_root",
    "archive_root",
    "partition",
    "samples",
    "loader_seed",
    "ordered_identifiers_sha256",
    "ordered_identifier_labels_sha256",
}


@dataclass(frozen=True)
class TestEvaluation:
    metrics: dict
    test_input: dict
    ordered_predictions: tuple
    runtime: dict
    execution: dict
    policy: dict
    loss: dict
    scoring_seconds: float
    artifact_sha256: dict
    fitting_artifact_sha256: dict
    artifact_schema_version: int
    batch_size: int
    requested_overrides: dict | None = None


def _normalized(out, report, hashes, fitting_hashes, batch_size):
    inputs = report["input"]
    for key in ("dataset_root", "archive_root"):
        original_path(inputs[key])
    predictions = required_file(out, PREDICTIONS_FILENAME)
    rows = validate_prediction_rows(predictions, inputs, report)
    verify_fitting_identity(out, hashes)
    return TestEvaluation(
        metrics={key: report[key] for key in sorted(VALIDATION_FIELDS)},
        test_input={key: inputs[key] for key in sorted(_TEST_FIELDS)}
        | {
            "class_counts": [sum(row) for row in report["confusion_matrix"]],
            "class_order": report["class_order"],
        },
        ordered_predictions=rows,
        runtime=report["environment"],
        execution=report["execution"],
        policy=report["policy"],
        loss=asdict(LossConfig()),
        scoring_seconds=report["scoring_seconds"],
        artifact_sha256={
            f"{EVALUATION_DIRECTORY}/{key}": value for key, value in hashes.items()
        },
        fitting_artifact_sha256=fitting_hashes,
        artifact_schema_version=report["artifact_schema_version"],
        batch_size=batch_size,
        requested_overrides=report.get("requested_overrides"),
    )


def validate_corrected_test_evaluation(
    run, config, checked, *, fitting_hashes, output_dir=None
):
    """Validate schema-v1 scoring against an independently registered fitting run.

    The legacy schema records effective settings and runtime requests, while
    the fitting registry supplies the external binding to all fitting hashes.
    """
    run = local_directory(run)
    verify_fitting_identity(run, fitting_hashes)
    selected = checked["selected_checkpoint"]
    match_fields(checked, {"artifact_sha256": fitting_hashes}, "fitting registry")
    require(
        selected["file"] == CHECKPOINT_NAME
        and selected["monitor"] == "validation_loss"
        and selected["sha256"] == fitting_hashes[CHECKPOINT_NAME],
        "Corrected test scoring requires the registered validation-selected checkpoint",
    )
    out = local_directory(
        run / EVALUATION_DIRECTORY if output_dir is None else output_dir
    )
    require(
        {path.name for path in out.iterdir()}
        == {EVALUATION_FILENAME, PREDICTIONS_FILENAME},
        "Unexpected or incomplete corrected test evaluation directory",
    )
    path = required_file(out, EVALUATION_FILENAME)
    digest = fingerprint(path)
    report = read_record(path)
    require_fields(
        report,
        VALIDATION_FIELDS
        | {
            "artifact_schema_version",
            "status",
            "phase",
            "selected_checkpoint",
            "policy",
            "input",
            "scoring_seconds",
            "execution",
            "environment",
            "predictions_sha256",
        },
        "corrected test evaluation",
    )
    match_fields(
        report,
        {
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "status": "completed",
            "phase": "test",
            "selected_checkpoint": selected,
            "policy": asdict(config.execution_policy("test")),
            "execution": asdict(config.execution),
        },
        "corrected test protocol, execution or selected checkpoint",
    )
    validate_runtime(report["environment"], config.execution)
    require(finite_number(report["scoring_seconds"]), "Invalid test scoring duration")
    inputs = report["input"]
    require_fields(inputs, _TEST_FIELDS, "corrected test input")
    match_fields(
        inputs,
        {
            "partition": "test",
            "loader_seed": test_loader_seed(config.execution.seed),
            "samples": 169,
        },
        "corrected test partition, sample count or loader seed",
    )
    predictions = required_file(out, PREDICTIONS_FILENAME)
    pred_hash = fingerprint(predictions)
    match_fields(report, {"predictions_sha256": pred_hash}, "predictions SHA-256")
    normalized = _normalized(
        out,
        report,
        {
            EVALUATION_FILENAME: digest,
            PREDICTIONS_FILENAME: pred_hash,
        },
        fitting_hashes,
        config.protocol.batch_size,
    )
    validate_scoring(report, normalized.test_input, phase_name="test")
    return normalized


def normalize_fixed_budget_evaluation(run, checked, *, output_dir=None):
    """Normalize the evaluation returned by the post-evaluation fitting validator."""
    report = checked["evaluation"]
    return _normalized(
        run / EVALUATION_DIRECTORY if output_dir is None else output_dir,
        report,
        checked["evaluation_artifact_sha256"],
        checked["artifact_sha256"],
        report["input"]["batch_size"],
    )
