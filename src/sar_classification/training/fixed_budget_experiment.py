"""Fit to a verified fixed budget and publish the terminal parameter state."""

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch

from sar_classification._campaign_artifacts import fingerprint

from .checkpoint import new_directory, save_checkpoint, write_json
from .corrected_artifacts import require, same_record
from .engine import train_epoch_with_policy
from .fixed_budget_artifacts import (
    COMPLETION_REASON,
    TERMINAL_CHECKPOINT_NAME,
    _validate_completed_records,
    artifact_version,
    fitting_fingerprints,
    fitting_input_record,
    parameter_count,
)
from .fixed_budget_config import FixedBudgetConfig
from .fixed_budget_history import (
    FixedBudgetEpoch,
    persist_epoch,
    start_history,
    validate_epoch,
)
from .losses import resolve_fitting_loss
from .precision import model_dtype, resolve_dtype
from .runtime import (
    configure_execution,
    corrected_environment,
    execution_clock,
    make_dataset,
    make_loader,
    make_optimizer,
)


@dataclass(frozen=True)
class FixedBudgetResult:
    checkpoint_role: Literal["terminal"]
    checkpoint_path: Path
    terminal_epoch: int
    optimizer_updates: int
    processed_observations: int
    training_seconds: float
    total_fitting_seconds: float
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    history: tuple[FixedBudgetEpoch, ...]


def _require_constant_lr(optimizer, expected):
    if not optimizer.param_groups:
        raise ValueError("Fixed-budget optimizer has no parameter groups")
    for index, group in enumerate(optimizer.param_groups):
        if group["lr"] != expected:
            raise ValueError(
                f"Learning rate in optimizer group {index} is {group['lr']!r}, "
                f"expected {expected}"
            )


def _fit(config, loader, model, criterion, device, record_epoch):
    protocol = config.protocol
    optimizer = make_optimizer(model, protocol)
    learning_rate = protocol.learning_rate
    tail_size = protocol.fitting_samples % protocol.batch_size or protocol.batch_size
    history = []
    updates = observations = 0

    def step_optimizer(optimizer, batch_size):
        nonlocal epoch_updates
        if epoch_updates >= protocol.batches_per_epoch:
            raise ValueError(f"Unexpected additional fitting batch at epoch {epoch}")
        expected_size = (
            tail_size
            if epoch_updates == protocol.batches_per_epoch - 1
            else protocol.batch_size
        )
        if batch_size != expected_size:
            raise ValueError(
                f"Fitting batch has {batch_size} observations, expected {expected_size}"
            )
        _require_constant_lr(optimizer, learning_rate)
        optimizer.step()
        epoch_updates += 1
        _require_constant_lr(optimizer, learning_rate)

    for epoch in range(1, protocol.complete_epochs + 1):
        epoch_updates = 0
        start = execution_clock(device)
        metrics = train_epoch_with_policy(
            model,
            loader,
            criterion,
            optimizer,
            device,
            policy=config.policy,
            step_optimizer=step_optimizer,
        )
        elapsed = execution_clock(device) - start
        if epoch_updates != protocol.batches_per_epoch:
            raise ValueError(
                f"Epoch {epoch} performed {epoch_updates} successful optimizer updates, "
                f"expected {protocol.batches_per_epoch}"
            )
        if metrics.samples != protocol.fitting_samples:
            raise ValueError(
                f"Epoch {epoch} processed {metrics.samples} observations, "
                f"expected {protocol.fitting_samples}"
            )
        if not (math.isfinite(metrics.loss) and math.isfinite(metrics.accuracy_pct)):
            raise FloatingPointError(f"Nonfinite fitting metrics at epoch {epoch}")
        _require_constant_lr(optimizer, learning_rate)
        updates += epoch_updates
        observations += metrics.samples
        accounting = metrics.accounting
        require(accounting is not None, "Missing fitting CE accounting")
        row = FixedBudgetEpoch(
            epoch=epoch,
            optimizer_updates=epoch_updates,
            cumulative_optimizer_updates=updates,
            processed_observations=metrics.samples,
            cumulative_processed_observations=observations,
            fitting_ce=metrics.loss,
            fitting_accuracy_pct=metrics.accuracy_pct,
            learning_rate=learning_rate,
            training_seconds=elapsed,
            correct_predictions=metrics.correct,
            fitting_ce_numerator=accounting.weighted_loss_sum,
            fitting_ce_denominator=accounting.loss_denominator,
        )
        validate_epoch(row, protocol, epoch)
        record_epoch(row)
        history.append(row)

    if (len(history), updates, observations) != (
        protocol.complete_epochs,
        protocol.optimizer_updates,
        protocol.processed_observations,
    ):
        raise ValueError("Completed fitting disagrees with the configured budget")
    return tuple(history)


def _publish_terminal(run, model, protocol, history, device, start):
    for name, tensor in model.state_dict().items():
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"Nonfinite terminal model state: {name}")

    path = run / TERMINAL_CHECKPOINT_NAME
    # Stage and fingerprint on the same filesystem, then publish without replacement.
    with TemporaryDirectory(dir=run, ignore_cleanup_errors=True) as temporary:
        staged = Path(temporary) / path.name
        save_checkpoint(staged, model)
        terminal = history[-1]
        digest, size = fingerprint(staged), staged.stat().st_size
        result = FixedBudgetResult(
            checkpoint_role=protocol.checkpoint_role,
            checkpoint_path=path,
            terminal_epoch=terminal.epoch,
            optimizer_updates=terminal.cumulative_optimizer_updates,
            processed_observations=terminal.cumulative_processed_observations,
            training_seconds=math.fsum(row.training_seconds for row in history),
            total_fitting_seconds=execution_clock(device) - start,
            checkpoint_sha256=digest,
            checkpoint_size_bytes=size,
            history=history,
        )
        os.link(staged, path)
    return result


def train_fixed_budget_experiment(
    config: FixedBudgetConfig, dataset_root, archive_root
) -> FixedBudgetResult:
    """Fit a fresh model and publish a validated completed-run artifact set."""
    if not isinstance(config, FixedBudgetConfig):
        raise TypeError("Fixed-budget fitting requires FixedBudgetConfig")
    run = new_directory(config.execution.output_dir, dataset_root, archive_root)
    start = time.perf_counter()
    summary_path = run / "summary.json"
    summary = {
        **artifact_version(),
        "config_schema_version": config.schema_version,
        "status": "running",
        "seed": config.execution.seed,
        "completed_epochs": 0,
    }
    try:
        write_json(summary_path, summary)
        effective = asdict(config)
        write_json(run / "config.json", effective)
        device = configure_execution(config.execution)
        require(
            not torch.is_autocast_enabled(device.type),
            "Fixed-budget fitting requires AMP disabled",
        )
        dtype = resolve_dtype(config.execution.dtype)
        model = config.model.build(dtype=dtype)
        actual_dtype = model_dtype(model)
        require(
            actual_dtype == dtype, "Actual model dtype differs from execution.dtype"
        )
        model.to(device)
        protocol = config.protocol
        dataset = make_dataset(
            config,
            dataset_root,
            archive_root,
            protocol.partition,
            require_historical_count=False,
        )
        require(
            len(dataset) == protocol.fitting_samples,
            f"Fitting partition has {len(dataset)} samples, expected {protocol.fitting_samples}",
        )
        labels = tuple(dataset.label_at(i) for i in range(len(dataset)))
        resolved = resolve_fitting_loss(config.loss, labels, len(dataset), actual_dtype)
        criterion = resolved.make_criterion(device=device)
        loader = make_loader(dataset, config)
        fitting = fitting_input_record(
            config, dataset_root, archive_root, dataset, loader, labels, resolved
        )
        write_json(
            run / "resolved_loss.json",
            {**artifact_version(), "fitting_input": fitting, **asdict(resolved)},
        )
        environment = {
            **corrected_environment(config.execution, device, actual_dtype),
            "inputs": {"fitting": fitting},
        }
        write_json(run / "environment.json", environment)
        with (run / "history.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = start_history(stream)

            def record_epoch(row):
                persist_epoch(writer, stream, row)
                summary["completed_epochs"] = row.epoch

            history = _fit(config, loader, model, criterion, device, record_epoch)

        result = _publish_terminal(run, model, protocol, history, device, start)
        hashes = fitting_fingerprints(run)
        completed = {
            **summary,
            "status": "completed",
            "expected_optimizer_updates": protocol.optimizer_updates,
            "observed_optimizer_updates": result.optimizer_updates,
            "expected_processed_observations": protocol.processed_observations,
            "observed_processed_observations": result.processed_observations,
            "completion_reason": COMPLETION_REASON,
            "parameter_count": parameter_count(model),
            "training_seconds": result.training_seconds,
            "total_fitting_seconds": result.total_fitting_seconds,
            "terminal_checkpoint": {
                "role": result.checkpoint_role,
                "filename": result.checkpoint_path.name,
                "terminal_epoch": result.terminal_epoch,
                "sha256": result.checkpoint_sha256,
                "serialized_size_bytes": result.checkpoint_size_bytes,
            },
            "artifact_sha256": hashes,
        }
        _, checked = _validate_completed_records(run, completed, hashes)
        require(
            same_record(checked["effective_config"], effective)
            and same_record(checked["environment"], environment)
            and checked["history"] == history,
            "Persisted records disagree with the fitting execution",
        )
        write_json(summary_path, completed)
    except BaseException as exc:
        summary.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        try:
            write_json(summary_path, summary)
        except Exception as recording_error:
            raise exc from recording_error
        raise
    return result
