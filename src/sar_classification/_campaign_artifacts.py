"""Check the existing single-run artifacts before counting a seed as complete."""

import csv
import hashlib
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import torch

from .training.checkpoint import restore_checkpoint
from .training.config import load_config
from .training.control import LossControl
from .training.metrics import expected_recurrent_training_samples

_ARTIFACTS = (
    "config.json",
    "environment.json",
    "history.csv",
    "summary.json",
    "best_model.pt",
)
_HISTORY_COLUMNS = {
    "epoch",
    "train_loss",
    "train_accuracy_pct",
    "processed_samples",
    "correct",
    "learning_rate",
    "epoch_seconds",
    "training_seconds",
    "stale_before",
    "lr_reduced",
    "checkpoint_updated",
    "stale_after",
    "best_epoch",
    "best_loss",
}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_sha256(record):
    """Fingerprint a JSON record independently of formatting and line endings."""
    return hashlib.sha256(
        json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def json_record(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return record


def _validate_history(path, summary, protocol, *, architecture, dataset_size):
    processed = dataset_size
    if architecture == "HybridCNNLSTM":
        processed = expected_recurrent_training_samples(
            dataset_size, protocol.batch_size
        )
    control = LossControl(
        protocol.lr_patience, protocol.lr_factor, protocol.stop_patience
    )
    optimizer = SimpleNamespace(param_groups=[{"lr": protocol.learning_rate}])
    completed = summary["completed_epochs"]
    if type(completed) is not int or not 1 <= completed <= protocol.max_epochs:
        raise ValueError("Invalid completed epoch count")
    epoch = elapsed = loss = 0
    with path.open(newline="", encoding="utf-8") as handle:
        history = csv.DictReader(handle)
        if (
            len(history.fieldnames or ()) != len(_HISTORY_COLUMNS)
            or set(history.fieldnames) != _HISTORY_COLUMNS
        ):
            raise ValueError("Invalid history columns")
        for epoch, row in enumerate(history, 1):
            if epoch > completed or control.should_stop or set(row) != _HISTORY_COLUMNS:
                raise ValueError(f"Unexpected history row at epoch {epoch}")
            previous = elapsed
            loss = float(row["train_loss"])
            elapsed = float(row["training_seconds"])
            duration = float(row["epoch_seconds"])
            accuracy = float(row["train_accuracy_pct"])
            correct = int(row["correct"])
            stale = control.stale_epochs
            reduced = control.begin_epoch(optimizer)
            updated = control.record(epoch, loss)
            if not (
                int(row["epoch"]) == epoch
                and int(row["processed_samples"]) == processed
                and 0 <= correct <= processed
                and 0 <= accuracy <= 100
                and math.isclose(accuracy, 100 * correct / processed, abs_tol=1e-5)
                and math.isfinite(elapsed)
                and math.isfinite(duration)
                and elapsed >= previous
                and duration >= 0
                and math.isclose(elapsed - previous, duration, abs_tol=1e-8)
                and float(row["learning_rate"]) == optimizer.param_groups[0]["lr"]
                and int(row["stale_before"]) == stale
                and row["lr_reduced"] == str(reduced)
                and row["checkpoint_updated"] == str(updated)
                and int(row["stale_after"]) == control.stale_epochs
                and int(row["best_epoch"]) == control.best_epoch
                and float(row["best_loss"]) == control.best_loss
            ):
                raise ValueError(f"Inconsistent training history at epoch {epoch}")
    stopping_reason = "early_stopping" if control.should_stop else "max_epochs"
    if not (
        epoch == completed
        and (control.should_stop or completed == protocol.max_epochs)
        and summary["stopping_reason"] == stopping_reason
        and type(summary["best_epoch"]) is int
        and summary["best_epoch"] == control.best_epoch
        and all(
            type(summary[key]) in (float, int)
            for key in ("best_loss", "final_train_loss", "training_seconds")
        )
        and summary["best_loss"] == control.best_loss
        and summary["final_train_loss"] == loss
        and summary["training_seconds"] == elapsed
    ):
        raise ValueError("Training summary disagrees with history")


def validate_artifacts(run, config, seed, provenance, recorded_hashes=None):
    for name in _ARTIFACTS:
        path = run / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty training artifact: {path}")
    hashes = {name: fingerprint(run / name) for name in _ARTIFACTS}
    if recorded_hashes is not None and hashes != recorded_hashes:
        raise ValueError(f"Completed training artifacts have changed: {run}")

    expected = replace(
        config, execution=replace(config.execution, seed=seed, output_dir=str(run))
    )
    if load_config(run / "config.json") != expected:
        raise ValueError(f"Run configuration disagrees with campaign: {run}")
    environment = json_record(run / "environment.json")
    if environment != {**provenance["environment"], "input": provenance["input"]}:
        raise ValueError(f"Run environment or input disagrees with campaign: {run}")
    summary = json_record(run / "summary.json")
    if (
        summary.get("status") != "completed"
        or type(summary.get("seed")) is not int
        or summary["seed"] != seed
    ):
        raise ValueError(f"Run summary is incomplete or names the wrong seed: {run}")
    _validate_history(
        run / "history.csv",
        summary,
        config.protocol,
        architecture=config.model.architecture,
        dataset_size=provenance["input"]["samples"],
    )

    model = config.model.build()
    restore_checkpoint(run / "best_model.pt", model)
    if not all(
        torch.isfinite(tensor).all().item() for tensor in model.state_dict().values()
    ):
        raise ValueError(f"Nonfinite checkpoint tensor: {run}")
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if (
        type(summary.get("parameter_count")) is not int
        or summary["parameter_count"] != parameter_count
    ):
        raise ValueError(f"Unexpected parameter count: {run}")
    return {
        "environment": environment,
        "artifact_sha256": hashes,
        **{
            key: summary[key]
            for key in (
                "completed_epochs",
                "best_epoch",
                "best_loss",
                "final_train_loss",
                "stopping_reason",
                "training_seconds",
            )
        },
    }
