"""Fit to a verified fixed budget and publish the terminal parameter state."""

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch

from sar_classification._campaign_artifacts import fingerprint

from .checkpoint import new_directory, save_checkpoint
from .engine import _retains_ordered_samples, train_epoch_with_policy
from .fixed_budget_config import FixedBudgetConfig
from .losses import resolve_fitting_loss
from .precision import model_dtype, resolve_dtype
from .runtime import (
    configure_execution,
    execution_clock,
    make_dataset,
    make_loader,
    make_optimizer,
)

TERMINAL_CHECKPOINT_NAME = "terminal_model.pt"


@dataclass(frozen=True)
class FixedBudgetEpoch:
    epoch: int
    optimizer_updates: int
    cumulative_optimizer_updates: int
    processed_observations: int
    cumulative_processed_observations: int
    fitting_ce: float
    fitting_accuracy_pct: float
    learning_rate: float
    training_seconds: float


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


def _fit(config, loader, model, criterion, device):
    protocol = config.protocol
    if (
        not _retains_ordered_samples(loader)
        or loader.batch_sampler.batch_size != protocol.batch_size
        or len(loader.dataset) != protocol.fitting_samples
    ):
        raise ValueError("Fixed-budget fitting requires the configured ordered batches")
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
        history.append(
            FixedBudgetEpoch(
                epoch,
                epoch_updates,
                updates,
                metrics.samples,
                observations,
                metrics.loss,
                metrics.accuracy_pct,
                learning_rate,
                elapsed,
            )
        )

    if (len(history), updates, observations) != (
        protocol.complete_epochs,
        protocol.optimizer_updates,
        protocol.processed_observations,
    ):
        raise ValueError("Completed fitting disagrees with the configured budget")
    return tuple(history)


def train_fixed_budget_experiment(
    config: FixedBudgetConfig, dataset_root, archive_root
) -> FixedBudgetResult:
    """Fit a fresh model on the configured partition and return its terminal result."""
    if not isinstance(config, FixedBudgetConfig):
        raise TypeError("Fixed-budget fitting requires FixedBudgetConfig")
    run = new_directory(config.execution.output_dir, dataset_root, archive_root)
    start = time.perf_counter()
    device = configure_execution(config.execution)
    dtype = resolve_dtype(config.execution.dtype)
    model = config.model.build(dtype=dtype)
    if model_dtype(model) != dtype:
        raise ValueError("Actual model dtype differs from execution.dtype")
    model.to(device)
    protocol = config.protocol
    dataset = make_dataset(
        config,
        dataset_root,
        archive_root,
        protocol.partition,
        require_historical_count=False,
    )
    if len(dataset) != protocol.fitting_samples:
        raise ValueError(
            f"Fitting partition has {len(dataset)} samples, expected {protocol.fitting_samples}"
        )
    labels = (dataset.label_at(i) for i in range(len(dataset)))
    criterion = resolve_fitting_loss(
        config.loss, labels, len(dataset), dtype
    ).make_criterion(device=device)
    loader = make_loader(dataset, config)
    history = _fit(config, loader, model, criterion, device)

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
            training_seconds=sum(row.training_seconds for row in history),
            total_fitting_seconds=execution_clock(device) - start,
            checkpoint_sha256=digest,
            checkpoint_size_bytes=size,
            history=history,
        )
        os.link(staged, path)
    return result
