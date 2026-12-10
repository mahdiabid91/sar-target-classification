"""Fit and score one schema-v2 OpenSARShip experiment."""

import csv
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import torch
from torch import nn

from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data.manifests import find_partition_overlaps
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES

from .checkpoint import new_directory, restore_checkpoint, save_checkpoint, write_json
from .checkpoint_resolution import resolve_checkpoint
from .config import require_corrected_config
from .corrected_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    CHECKPOINT_NAME,
    HISTORY_FIELDS,
    MONITOR_SOURCES,
    fitting_fingerprints,
    write_predictions,
)
from .engine import (
    ExecutionPolicy,
    evaluate_with_policy,
    require_weighted_training_policy,
    train_epoch_with_policy,
)
from .losses import resolve_fitting_loss
from .metrics import classification_metrics
from .precision import model_dtype, resolve_dtype
from .runtime import (
    configure_execution,
    corrected_environment,
    execution_clock,
    input_record,
    make_dataset,
    make_loader,
    make_optimizer,
    ordered_identifier_digest,
    test_loader_seed,
)


def _phase_input(dataset_root, archive_root, dataset, loader_seed=None):
    labels = tuple(dataset.label_at(i) for i in range(len(dataset)))
    record = {
        **input_record(dataset_root, archive_root, dataset),
        "ordered_identifier_labels_sha256": ordered_identifier_digest(
            f"{identifier}\t{label}"
            for identifier, label in zip(dataset.identifiers, labels, strict=True)
        ),
    }
    if loader_seed is not None:
        record["loader_seed"] = loader_seed
    return record, labels


def _build_model(config):
    model = config.build_model()
    dtype = model_dtype(model)
    if dtype != resolve_dtype(config.execution.dtype):
        raise ValueError("Actual model dtype differs from execution.dtype")
    return model, dtype


def _score(model, loader, device, policy, expected_labels):
    result = evaluate_with_policy(
        model, loader, nn.CrossEntropyLoss(), device, policy=policy
    )
    if tuple(result.targets) != expected_labels:
        raise ValueError("Scoring targets differ from the ordered manifest labels")
    metrics = result.metrics
    counts = metrics.accounting
    classification = classification_metrics(
        result.targets, result.predictions, OPENSARSHIP_CLASSES
    )
    per_class = classification["per_class"]

    def average(metric):
        defined = [row[metric] for row in per_class.values() if row[metric] is not None]
        return mean(defined) if defined else None

    return result, {
        "unweighted_cross_entropy": metrics.loss,
        "cross_entropy_numerator": counts.weighted_loss_sum,
        "cross_entropy_denominator": counts.loss_denominator,
        "expected_samples": counts.expected_samples,
        "processed_samples": counts.processed_samples,
        "correct_predictions": counts.correct_predictions,
        "accuracy_pct": metrics.accuracy_pct,
        "macro_f1": average("f1"),
        "balanced_accuracy": average("recall"),
        **classification,
    }


def _write_scoring(
    out, phase, dataset, result, metrics, inputs, policy, selected, **extra
):
    report = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "status": "completed",
        "phase": phase,
        "selected_checkpoint": selected,
        "policy": asdict(policy),
        "input": inputs,
        **metrics,
        **extra,
        "predictions_sha256": write_predictions(
            out / "predictions.csv", dataset.identifiers, result
        ),
    }
    write_json(out / "evaluation.json", report)
    return report


def _score_test(
    config,
    model,
    device,
    policy,
    dataset_root,
    archive_root,
    *,
    batch_size=None,
    require_historical_count=None,
):
    with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
        model.to(device)
        dataset = make_dataset(
            config,
            dataset_root,
            archive_root,
            "test",
            require_historical_count=require_historical_count,
        )
        seed = test_loader_seed(config.execution.seed)
        inputs, labels = _phase_input(dataset_root, archive_root, dataset, seed)
        loader = make_loader(
            dataset, config, shuffle=False, seed=seed, batch_size=batch_size
        )
        start = execution_clock(device)
        result, metrics = _score(model, loader, device, policy, labels)
        elapsed = execution_clock(device) - start
    return dataset, result, metrics, inputs, elapsed


def _validate_fitting_policies(config):
    if config.loss.weighting != "none":
        require_weighted_training_policy(config.execution_policy("train"))
    if (
        config.protocol.validation_partition is not None
        and config.execution_policy("validation") != ExecutionPolicy()
    ):
        raise ValueError(
            "Validation requires independent_image, process, processed_samples "
            "and integer_counts"
        )


def _train(
    config,
    train_loader,
    score_validation,
    model,
    criterion,
    device,
    run,
    summary,
    *,
    warm_start=None,
):
    protocol = config.protocol
    optimizer = make_optimizer(model, protocol)
    control = config.make_control()
    policy = config.execution_policy("train")
    fitting_seconds = validation_seconds = 0.0
    selected_validation = None

    with ExitStack() as files:
        history = files.enter_context(
            (run / "history.csv").open("x", newline="", encoding="utf-8")
        )
        writer = csv.DictWriter(history, HISTORY_FIELDS)
        writer.writeheader()
        if score_validation is not None:
            validation_history = files.enter_context(
                (run / "validation_history.jsonl").open("x", encoding="utf-8")
            )
        for epoch in range(1, protocol.max_epochs + 1):
            start = execution_clock(device)
            control.begin_epoch(optimizer)
            training_start = execution_clock(device)
            training = train_epoch_with_policy(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                policy=policy,
                record_unweighted_ce=True,
                step_optimizer=warm_start.step if warm_start is not None else None,
            )
            if warm_start is not None:
                warm_start.finish_epoch(epoch)
            training_end = execution_clock(device)
            training_duration = training_end - training_start
            fitting_seconds += training_duration
            validation, validation_duration = {}, None
            if score_validation is not None:
                result, validation = score_validation()
                validation_duration = execution_clock(device) - training_end
                validation_seconds += validation_duration
            monitored = (
                validation["unweighted_cross_entropy"]
                if protocol.monitor == "validation_loss"
                else training.loss
            )
            if control.record(epoch, monitored):
                save_checkpoint(run / CHECKPOINT_NAME, model)
                if score_validation is not None:
                    selected_validation = result
            epoch_duration = execution_clock(device) - start
            reason = None
            if control.should_stop:
                reason = "early_stopping"
            elif epoch == protocol.max_epochs:
                reason = "max_epochs"

            counts = training.accounting
            ce = training.unweighted_ce
            writer.writerow(
                {
                    **asdict(control.last_decision),
                    "optimization_objective": training.loss,
                    "objective_numerator": counts.weighted_loss_sum,
                    "objective_denominator": counts.loss_denominator,
                    "unweighted_training_ce": ce.loss,
                    "unweighted_ce_numerator": ce.numerator,
                    "unweighted_ce_denominator": ce.denominator,
                    "processed_samples": counts.processed_samples,
                    "expected_samples": counts.expected_samples,
                    "correct_predictions": counts.correct_predictions,
                    "train_accuracy_pct": training.accuracy_pct,
                    "validation_ce": validation.get("unweighted_cross_entropy"),
                    "validation_accuracy_pct": validation.get("accuracy_pct"),
                    "validation_macro_f1": validation.get("macro_f1"),
                    "validation_balanced_accuracy": validation.get("balanced_accuracy"),
                    "monitor": protocol.monitor,
                    "monitored_loss": monitored,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "run_stop_reason": reason,
                    "training_seconds": training_duration,
                    "validation_seconds": validation_duration,
                    "epoch_seconds": epoch_duration,
                }
            )
            history.flush()
            if score_validation is not None:
                validation_history.write(
                    json.dumps({"epoch": epoch, **validation}, allow_nan=False) + "\n"
                )
                validation_history.flush()
            summary["completed_epochs"] = epoch
            if reason:
                break

    summary.update(
        stopping_reason=reason,
        training_seconds=fitting_seconds,
        epoch_validation_seconds=validation_seconds if score_validation else None,
    )
    return control, selected_validation


def train_corrected_experiment(config, dataset_root, archive_root, *, warm_start=None):
    require_corrected_config(config)
    _validate_fitting_policies(config)
    run = new_directory(config.execution.output_dir, dataset_root, archive_root)
    start = time.perf_counter()
    summary = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "config_schema_version": config.schema_version,
        "status": "running",
        "completed_epochs": 0,
        "seed": config.execution.seed,
    }
    write_json(run / "summary.json", summary)
    try:
        write_json(run / "config.json", asdict(config))
        device = configure_execution(config.execution)
        model, dtype = _build_model(config)
        if warm_start is not None:
            warm_start.initialize(model, config)
        model.to(device)
        summary["parameter_count"] = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        protocol = config.protocol
        fitting = make_dataset(config, dataset_root, archive_root, protocol.partition)
        validation = None
        if protocol.validation_partition is not None:
            validation = make_dataset(
                config, dataset_root, archive_root, protocol.validation_partition
            )
            overlaps = find_partition_overlaps(
                {
                    fitting.partition: fitting.identifiers,
                    validation.partition: validation.identifiers,
                }
            )
            if overlaps:
                raise ValueError(
                    f"Fitting and validation identifiers overlap: {overlaps}"
                )
        seed = config.execution.seed
        fitting_input, fitting_labels = _phase_input(
            dataset_root, archive_root, fitting, seed
        )
        resolved = resolve_fitting_loss(
            config.loss, fitting_labels, len(fitting), dtype
        )
        write_json(
            run / "resolved_loss.json",
            {
                "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
                "fitting_input": fitting_input,
                **asdict(resolved),
            },
        )
        criterion = resolved.make_criterion(device=device)
        train_loader = make_loader(fitting, config)
        score_validation = validation_input = None
        if validation is not None:
            validation_seed = (seed + 1) % 2**32
            validation_input, labels = _phase_input(
                dataset_root, archive_root, validation, validation_seed
            )
            validation_loader = make_loader(
                validation, config, shuffle=False, seed=validation_seed
            )
            validation_policy = config.execution_policy("validation")

            def score_validation(scored_model=model):
                return _score(
                    scored_model, validation_loader, device, validation_policy, labels
                )

        write_json(
            run / "environment.json",
            {
                **corrected_environment(config.execution, device, dtype),
                "inputs": {"fitting": fitting_input, "validation": validation_input},
            },
        )
        if warm_start is not None:
            warm_start.before_fit(
                model,
                fitting_input,
                validation_input,
                validation.identifiers,
                score_validation,
                run,
            )
            configure_execution(config.execution)
        control, selected_validation = _train(
            config,
            train_loader,
            score_validation,
            model,
            criterion,
            device,
            run,
            summary,
            warm_start=warm_start,
        )
        selected = {
            "file": CHECKPOINT_NAME,
            "epoch": control.best_epoch,
            "monitor": protocol.monitor,
            "monitor_value": control.best_loss,
            "monitor_source": MONITOR_SOURCES[protocol.monitor],
        }
        selected["sha256"] = fingerprint(run / CHECKPOINT_NAME)
        selected_validation_seconds = None
        if score_validation is not None:
            restore_checkpoint(
                run / CHECKPOINT_NAME, model, finite=warm_start is not None
            )
            scoring_start = execution_clock(device)
            if warm_start is None:
                result, metrics = score_validation()
            else:
                result, metrics = warm_start.selected(
                    model, score_validation, selected, run
                )
            selected_validation_seconds = execution_clock(device) - scoring_start
            tolerance = 1e-6 if dtype == torch.float32 else 1e-12
            if (
                result.targets != selected_validation.targets
                or result.predictions != selected_validation.predictions
                or not math.isclose(
                    result.metrics.loss,
                    selected_validation.metrics.loss,
                    rel_tol=tolerance,
                    abs_tol=tolerance,
                )
            ):
                raise ValueError(
                    "Restored checkpoint validation differs from the selected epoch"
                )
            _write_scoring(
                new_directory(run / "validation", dataset_root, archive_root),
                "validation",
                validation,
                result,
                metrics,
                validation_input,
                validation_policy,
                selected,
                scoring_seconds=selected_validation_seconds,
            )
        hashes = fitting_fingerprints(run, config)
        if hashes[CHECKPOINT_NAME] != selected["sha256"]:
            raise ValueError(
                "Selected checkpoint changed during fitting artifact finalization"
            )
        summary.update(
            selected_checkpoint=selected,
            selected_validation_seconds=selected_validation_seconds,
            artifact_sha256=hashes,
            total_fitting_seconds=execution_clock(device) - start,
            status="completed",
        )
        write_json(run / "summary.json", summary)
    except BaseException as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(run / "summary.json", summary)
        raise
    return summary


def evaluate_corrected_experiment(
    run,
    dataset_root,
    archive_root,
    *,
    device=None,
    workers=None,
    output_dir=None,
    recorded_hashes=None,
):
    run = Path(run).resolve()
    if any(
        run.is_relative_to(Path(root).resolve())
        for root in (dataset_root, archive_root)
    ):
        raise ValueError("Run directory is inside a read-only input root")
    checkpoint = resolve_checkpoint(
        run, expected_mode="corrected", recorded_hashes=recorded_hashes
    )
    config, selected = checkpoint.config, checkpoint.checkpoint_record
    policy = config.execution_policy("test")
    if policy.batch_tail == "skip":
        raise ValueError("Corrected test scoring requires complete coverage")
    overrides = {
        key: value
        for key, value in {"device": device, "workers": workers}.items()
        if value is not None
    }
    settings = replace(config.execution, **overrides)
    config = replace(config, execution=settings)
    output = run / "evaluation" if output_dir is None else Path(output_dir)
    if output.is_symlink():
        raise FileExistsError(f"Evaluation directory already exists: {output}")
    out = new_directory(output, dataset_root, archive_root)
    status = {"artifact_schema_version": ARTIFACT_SCHEMA_VERSION, "phase": "test"}
    write_json(out / "evaluation.json", {**status, "status": "running"})
    try:
        selected_device = configure_execution(settings)
        dataset, result, metrics, inputs, elapsed = _score_test(
            config,
            checkpoint.model,
            selected_device,
            policy,
            dataset_root,
            archive_root,
        )
        return _write_scoring(
            out,
            "test",
            dataset,
            result,
            metrics,
            inputs,
            policy,
            selected,
            scoring_seconds=elapsed,
            execution=asdict(settings),
            environment=corrected_environment(
                settings, selected_device, checkpoint.dtype
            ),
        )
    except BaseException as exc:
        write_json(
            out / "evaluation.json",
            {
                **status,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
