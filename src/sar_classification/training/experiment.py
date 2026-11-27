"""Fit one fresh OpenSARShip model and evaluate its selected checkpoint separately."""

import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn

from sar_classification.data.dataset import OpenSARShipDataset
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES

from .checkpoint import new_directory, restore_checkpoint, save_checkpoint, write_json
from .config import load_config, require_legacy_config
from .control import LossControl
from .engine import evaluate, evaluate_recurrent, train_epoch, train_recurrent_epoch
from .metrics import classification_metrics
from .runtime import (
    configure_execution,
    environment,
    make_loader,
    ordered_identifier_digest,
)


def _dataset(config, dataset_root, archive_root, partition):
    return OpenSARShipDataset(
        dataset_root,
        archive_root,
        partition=partition,
        channels=config.model.in_channels,
        validate_all_splits=False,
    )


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _input_record(dataset_root, archive_root, dataset):
    return {
        "dataset_root": str(Path(dataset_root).resolve()),
        "archive_root": str(Path(archive_root).resolve()),
        "partition": dataset.partition,
        "samples": len(dataset),
        "ordered_identifiers_sha256": ordered_identifier_digest(dataset.identifiers),
    }


def train_experiment(config, dataset_root, archive_root):
    require_legacy_config(config)
    run = new_directory(config.execution.output_dir, dataset_root, archive_root)
    summary = {
        "status": "running",
        "completed_epochs": 0,
        "seed": config.execution.seed,
    }
    write_json(run / "summary.json", summary)
    try:
        write_json(run / "config.json", asdict(config))
        device = configure_execution(config.execution)
        dataset = _dataset(
            config, dataset_root, archive_root, config.protocol.partition
        )
        env = environment(device)
        env["input"] = _input_record(dataset_root, archive_root, dataset)
        write_json(run / "environment.json", env)
        loader = make_loader(dataset, config)
        model = config.model.build().to(device)
        train_one_epoch = (
            train_recurrent_epoch
            if config.model.architecture == "HybridCNNLSTM"
            else train_epoch
        )
        summary["parameter_count"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        p = config.protocol
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=p.learning_rate,
            betas=p.betas,
            eps=p.epsilon,
            weight_decay=p.weight_decay,
            amsgrad=p.amsgrad,
            foreach=False,
            fused=False,
        )
        control = LossControl(p.lr_patience, p.lr_factor, p.stop_patience)
        criterion = nn.CrossEntropyLoss()
        with (run / "history.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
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
                ]
            )
            start = previous = _clock(device)
            for epoch in range(1, p.max_epochs + 1):
                stale = control.stale_epochs
                reduced = control.begin_epoch(optimizer)
                try:
                    metrics = train_one_epoch(
                        model, loader, criterion, optimizer, device
                    )
                except FloatingPointError as exc:
                    raise FloatingPointError(f"Epoch {epoch}: {exc}") from exc
                end = _clock(device)
                updated = control.record(epoch, metrics.loss)
                if updated:
                    save_checkpoint(run / "best_model.pt", model)
                writer.writerow(
                    [
                        epoch,
                        metrics.loss,
                        metrics.accuracy_pct,
                        metrics.samples,
                        metrics.correct,
                        optimizer.param_groups[0]["lr"],
                        end - previous,
                        end - start,
                        stale,
                        reduced,
                        updated,
                        control.stale_epochs,
                        control.best_epoch,
                        control.best_loss,
                    ]
                )
                handle.flush()
                previous = end
                summary.update(
                    completed_epochs=epoch,
                    best_epoch=control.best_epoch,
                    best_loss=control.best_loss,
                    final_train_loss=metrics.loss,
                    training_seconds=end - start,
                )
                if control.should_stop:
                    break
        summary.update(
            status="completed",
            stopping_reason="early_stopping" if control.should_stop else "max_epochs",
        )
    except BaseException as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(run / "summary.json", summary)
        raise
    write_json(run / "summary.json", summary)
    return summary


def evaluate_experiment(run, dataset_root, archive_root, *, device=None, workers=None):
    run = Path(run)
    if any(
        run.resolve().is_relative_to(Path(root).resolve())
        for root in (dataset_root, archive_root)
    ):
        raise ValueError("Run directory is inside a read-only input root")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise ValueError("Evaluation requires a completed training run")
    config = load_config(run / "config.json")
    require_legacy_config(config)
    recurrent = config.model.architecture == "HybridCNNLSTM"
    if recurrent and device is None:
        device = "cpu"
    overrides = {
        k: v for k, v in {"device": device, "workers": workers}.items() if v is not None
    }
    config = replace(config, execution=replace(config.execution, **overrides))
    selected_device = configure_execution(config.execution)
    model = config.model.build()
    restore_checkpoint(run / "best_model.pt", model)
    model.to(selected_device)
    dataset = _dataset(config, dataset_root, archive_root, "test")
    out = run / "evaluation"
    if out.exists():
        raise FileExistsError(f"Evaluation directory already exists: {out}")
    evaluate_model = evaluate_recurrent if recurrent else evaluate
    result = evaluate_model(
        model, make_loader(dataset, config), nn.CrossEntropyLoss(), selected_device
    )
    out = new_directory(out, dataset_root, archive_root)
    with (out / "predictions.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["identifier", "target", "prediction"])
        writer.writerows(
            zip(dataset.identifiers, result.targets, result.predictions, strict=True)
        )
    report = {
        "status": "completed",
        "checkpoint": "best_model.pt",
        "best_epoch": summary["best_epoch"],
        "best_training_loss": summary["best_loss"],
        "test_cross_entropy": result.metrics.loss,
        "accuracy_pct": result.metrics.accuracy_pct,
        "samples": result.metrics.samples,
        "correct": result.metrics.correct,
        **classification_metrics(
            result.targets, result.predictions, OPENSARSHIP_CLASSES
        ),
        "input": _input_record(dataset_root, archive_root, dataset),
        "execution": asdict(config.execution),
        "environment": environment(selected_device),
    }
    write_json(out / "evaluation.json", report)
    return report
