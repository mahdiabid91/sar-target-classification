"""Artifact format and evaluation eligibility for corrected single runs."""

import csv
import math
from collections import deque
from pathlib import Path

from sar_classification._campaign_artifacts import fingerprint, json_record

from .config import load_config, require_corrected_config

ARTIFACT_SCHEMA_VERSION = 1
CHECKPOINT_NAME = "best_model.pt"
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
    "validation/predictions.csv",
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


def _required_file(run, name):
    path = run / name
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, relocated or empty fitting artifact: {name}")
    return path


def _last_epoch(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = deque(csv.DictReader(handle), maxlen=1)
    return rows[0] if rows else {}


def load_completed_run(run: Path):
    """Verify published fitting artifacts before constructing a model or opening test data."""
    run = run.resolve()
    summary = json_record(_required_file(run, "summary.json"))
    version = summary.get("artifact_schema_version")
    if type(version) is not int or version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported corrected run artifact schema version: {version!r}"
        )
    if summary.get("status") != "completed":
        raise ValueError("Corrected evaluation requires a completed fitting run")
    config = load_config(_required_file(run, "config.json"))
    require_corrected_config(config)
    config_version = summary.get("config_schema_version")
    if type(config_version) is not int or config_version != config.schema_version:
        raise ValueError(
            "Fitting summary configuration version does not match config.json"
        )
    if summary.get("seed") != config.execution.seed:
        raise ValueError("Fitting summary seed does not match config.json")

    hashes = summary.get("artifact_sha256")
    if not isinstance(hashes, dict) or hashes.keys() != set(_fitting_files(config)):
        raise ValueError("Missing or unexpected fitting artifact fingerprints")
    for name, digest in hashes.items():
        if fingerprint(_required_file(run, name)) != digest:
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
        validation = json_record(run / "validation/evaluation.json")
        if (
            validation.get("selected_checkpoint") != selected
            or validation.get("predictions_sha256")
            != hashes["validation/predictions.csv"]
        ):
            raise ValueError(
                "Validation artifacts disagree with the selected checkpoint"
            )
    return config, selected
