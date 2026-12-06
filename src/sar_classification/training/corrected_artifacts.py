"""Artifact format and evaluation eligibility for corrected single runs."""

import csv
import json
import math
import re
from collections import deque
from pathlib import Path

from sar_classification._campaign_artifacts import fingerprint

from .config import (
    _reject_constant,
    _unique_object,
    load_config,
    require_corrected_config,
)

ARTIFACT_SCHEMA_VERSION = 1
CHECKPOINT_NAME = "best_model.pt"
VALIDATION_PREDICTIONS = "validation/predictions.csv"
MONITOR_SOURCES = {
    "training_loss": "training_mode_pre_update_batches",
    "validation_loss": "epoch_end_validation",
}
_FITTING_FILES = (
    "config.json",
    "environment.json",
    "resolved_loss.json",
    "history.csv",
    CHECKPOINT_NAME,
)
_VALIDATION_FILES = (
    "validation_history.jsonl",
    "validation/evaluation.json",
    VALIDATION_PREDICTIONS,
)

HISTORY_FIELDS = (
    "epoch",
    "optimization_objective",
    "objective_numerator",
    "objective_denominator",
    "unweighted_training_ce",
    "unweighted_ce_numerator",
    "unweighted_ce_denominator",
    "processed_samples",
    "expected_samples",
    "correct_predictions",
    "train_accuracy_pct",
    "validation_ce",
    "validation_accuracy_pct",
    "validation_macro_f1",
    "validation_balanced_accuracy",
    "monitor",
    "monitored_loss",
    "learning_rate",
    "best_epoch",
    "best_loss",
    "patience_reference_loss",
    "stale_before",
    "stale_after",
    "checkpoint_updated",
    "patience_reset",
    "lr_reduced",
    "should_stop",
    "run_stop_reason",
    "training_seconds",
    "validation_seconds",
    "epoch_seconds",
)


def _fitting_files(config):
    if config.protocol.validation_partition is not None:
        return _FITTING_FILES + _VALIDATION_FILES
    return _FITTING_FILES


def fitting_fingerprints(run, config):
    return {name: fingerprint(run / name) for name in _fitting_files(config)}


def write_predictions(path, identifiers, result):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["identifier", "target", "prediction"])
        writer.writerows(
            zip(identifiers, result.targets, result.predictions, strict=True)
        )
    return fingerprint(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value, minimum=0):
    return type(value) in (int, float) and minimum <= value < math.inf


def sha256_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def same_record(left, right):
    # JSON equality distinguishes Booleans, integers and floating-point values.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def decode_record(content):
    data = json.loads(
        content, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )
    require(isinstance(data, dict), "Expected a JSON object")
    # Also reject overflowing literals such as 1e400.
    json.dumps(data, allow_nan=False)
    return data


def read_record(path):
    path = Path(path)
    required_file(path.parent, path.name)
    try:
        return decode_record(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid record {path}: {exc}") from exc


def required_file(run, name):
    path = run / name
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, relocated or empty fitting artifact: {name}")
    return path


def _last_epoch(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = deque(csv.DictReader(handle), maxlen=1)
    return rows[0] if rows else {}


def load_completed_run(run: Path, *, verify_predictions=True):
    """Verify published fitting artifacts before constructing a model or opening test data."""
    run = run.resolve()
    summary = read_record(required_file(run, "summary.json"))
    version = summary.get("artifact_schema_version")
    if type(version) is not int or version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported corrected run artifact schema version: {version!r}"
        )
    if summary.get("status") != "completed":
        raise ValueError("Corrected evaluation requires a completed fitting run")
    config = load_config(required_file(run, "config.json"))
    require_corrected_config(config)
    config_version = summary.get("config_schema_version")
    if type(config_version) is not int or config_version != config.schema_version:
        raise ValueError(
            "Fitting summary configuration version does not match config.json"
        )
    if type(summary.get("seed")) is not int or summary["seed"] != config.execution.seed:
        raise ValueError("Fitting summary seed does not match config.json")

    hashes = summary.get("artifact_sha256")
    if not isinstance(hashes, dict) or hashes.keys() != set(_fitting_files(config)):
        raise ValueError("Missing or unexpected fitting artifact fingerprints")
    for name, digest in hashes.items():
        if not verify_predictions and name == VALIDATION_PREDICTIONS:
            continue
        if fingerprint(required_file(run, name)) != digest:
            raise ValueError(f"SHA-256 mismatch for fitting artifact: {name}")

    selected = summary.get("selected_checkpoint")
    if not isinstance(selected, dict):
        raise TypeError("Fitting summary is missing selected checkpoint metadata")
    epochs = summary.get("completed_epochs")
    epoch = selected.get("epoch")
    value = selected.get("monitor_value")
    monitor = config.protocol.monitor
    if (
        type(epochs) is not int
        or type(epoch) is not int
        or not 1 <= epoch <= epochs <= config.protocol.max_epochs
        or type(value) not in (int, float)
        or not 0 <= value < math.inf
        or selected.get("monitor") != monitor
        or selected.get("monitor_source") != MONITOR_SOURCES[monitor]
        or selected.get("file") != CHECKPOINT_NAME
        or selected.get("sha256") != hashes[CHECKPOINT_NAME]
    ):
        raise ValueError("Invalid selected checkpoint metadata")
    last = _last_epoch(run / "history.csv")
    if (
        last.get("epoch") != str(epochs)
        or last.get("best_epoch") != str(epoch)
        or last.get("best_loss") != str(value)
        or last.get("monitor") != monitor
        or last.get("run_stop_reason") != summary.get("stopping_reason")
    ):
        raise ValueError("Selected checkpoint metadata disagrees with fitting history")
    if config.protocol.validation_partition is not None:
        validation = read_record(run / "validation/evaluation.json")
        if (
            validation.get("selected_checkpoint") != selected
            or validation.get("predictions_sha256") != hashes[VALIDATION_PREDICTIONS]
        ):
            raise ValueError(
                "Validation artifacts disagree with the selected checkpoint"
            )
    return config, selected
