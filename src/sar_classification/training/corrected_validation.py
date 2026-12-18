"""Validate a corrected campaign attempt without interacting with its dataset."""

import math
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch

from sar_classification._campaign_artifacts import fingerprint
from sar_classification.analysis.config_complexity import analyze_config
from sar_classification.data.manifests import validate_unique
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES, sample_reference

from .checkpoint import restore_checkpoint
from .corrected_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    CHECKPOINT_NAME,
    VALIDATION_PREDICTIONS,
    finite_number,
    load_completed_run,
    read_record,
    require,
    same_record,
    sha256_digest,
)
from .corrected_history import (
    VALIDATION_FIELDS,
    csv_int,
    csv_rows,
    float32,
    validate_history,
    validate_scoring,
)
from .runtime import ordered_identifier_digest
from .runtime_records import absolute_path, validate_runtime

_SUMMARY_FIELDS = {
    "artifact_schema_version",
    "config_schema_version",
    "status",
    "completed_epochs",
    "seed",
    "parameter_count",
    "stopping_reason",
    "training_seconds",
    "epoch_validation_seconds",
    "selected_checkpoint",
    "selected_validation_seconds",
    "artifact_sha256",
    "total_fitting_seconds",
}
_SCORE_FIELDS = VALIDATION_FIELDS | {
    "artifact_schema_version",
    "status",
    "phase",
    "selected_checkpoint",
    "policy",
    "input",
    "scoring_seconds",
    "predictions_sha256",
}


def _phase_input(phase, loader_seed):
    if phase is None:
        return None
    return {key: value for key, value in phase.items() if key != "class_counts"} | {
        "loader_seed": loader_seed
    }


def _validate_loss(record, config, fitting, inputs):
    loss = config.loss
    counts, n = fitting["class_counts"], fitting["samples"]
    weighted = loss.weighting == "inverse_frequency_power"
    fields = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "fitting_input": inputs,
        "name": loss.name,
        "strategy": loss.weighting,
        "formula": "(max(N) / N_c) ** exponent" if weighted else "1",
        "exponent": loss.exponent,
        "normalization": loss.normalization,
        "class_order": list(OPENSARSHIP_CLASSES),
        "class_counts": counts,
        "execution_dtype": config.execution.dtype,
    }
    require(
        record.keys()
        == fields.keys()
        | {"raw_weights", "normalized_weights", "execution_weights", "criterion"}
        and all(same_record(record[key], value) for key, value in fields.items()),
        "Resolved loss disagrees with frozen fitting metadata or loss configuration",
    )
    require(
        len(counts) == len(OPENSARSHIP_CLASSES)
        and all(type(count) is int and count >= 0 for count in counts)
        and type(n) is int
        and n > 0
        and sum(counts) == n,
        "Invalid fitting counts for class weights",
    )
    if weighted:
        require(all(counts), "Inverse-frequency weights require all fitting classes")
    raw = [
        (max(counts) / count) ** loss.exponent if weighted else 1.0 for count in counts
    ]
    # Form the weighted mean using counts, independently of the fitting resolver.
    normalizer = math.fsum(count * weight for count, weight in zip(counts, raw)) / n
    normalized = [weight / normalizer for weight in raw]
    tolerance = 8 * math.ulp(1.0)
    for field, expected in (("raw_weights", raw), ("normalized_weights", normalized)):
        values = record[field]
        require(
            isinstance(values, list)
            and len(values) == len(expected)
            and all(
                finite_number(value)
                and value > 0
                and (
                    value == 1.0
                    if not weighted
                    else math.isclose(value, ref, rel_tol=tolerance)
                )
                for value, ref in zip(values, expected)
            ),
            f"Incorrect {field}",
        )
    canonical = record["normalized_weights"]
    require(
        math.isclose(
            math.fsum(count / n * weight for count, weight in zip(counts, canonical)),
            1.0,
            rel_tol=tolerance,
        ),
        "Mean normalized fitting-sample weight must equal one",
    )
    dtype = config.execution.dtype
    cast = float32 if dtype == "float32" else float
    weights = record["execution_weights"]
    require(
        isinstance(weights, list)
        and len(weights) == len(canonical)
        and all(
            finite_number(value) and value > 0 and value == cast(weight)
            for value, weight in zip(weights, canonical)
        ),
        "Incorrect execution-dtype weights",
    )
    criterion = (
        "unweighted_cross_entropy"
        if all(weight == 1 for weight in weights)
        else "sample_mean_weighted_cross_entropy"
    )
    require(record["criterion"] == criterion, "Incorrect resolved training criterion")
    return weights


def _check_checkpoint(run, config, summary, *, tensors):
    if tensors:
        # Construct the CPU model without advancing the supervisor's training RNG.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = config.build_model()
        restore_checkpoint(run / CHECKPOINT_NAME, model, finite=True)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        count = analyze_config(config.model)[0]["trainable_parameters"]
    reported = summary["parameter_count"]
    require(
        type(reported) is int and reported == count, "Invalid model parameter count"
    )


def _check_selected_validation(
    run, config, summary, phase, inputs, selected_epoch, *, verify_predictions
):
    report = read_record(run / "validation" / "evaluation.json")
    expected = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "status": "completed",
        "phase": "validation",
        "selected_checkpoint": summary["selected_checkpoint"],
        "policy": asdict(config.execution_policy("validation")),
        "input": inputs,
        "scoring_seconds": summary["selected_validation_seconds"],
        "predictions_sha256": summary["artifact_sha256"][VALIDATION_PREDICTIONS],
    }
    require(
        report.keys() == _SCORE_FIELDS
        and all(same_record(report[key], value) for key, value in expected.items())
        and finite_number(report["scoring_seconds"]),
        "Invalid selected-checkpoint validation metadata",
    )
    validate_scoring(report, phase)

    if verify_predictions:
        _check_validation_predictions(run, phase, report["confusion_matrix"])
    require(
        report["confusion_matrix"] == selected_epoch["confusion_matrix"],
        "Selected-checkpoint validation differs from its epoch confusion matrix",
    )
    tolerance = 1e-6 if config.execution.dtype == "float32" else 1e-12
    require(
        math.isclose(
            report["unweighted_cross_entropy"],
            selected_epoch["unweighted_cross_entropy"],
            rel_tol=tolerance,
            abs_tol=tolerance,
        ),
        "Selected-checkpoint validation CE differs from its epoch",
    )
    return report


def _check_validation_predictions(run, phase, confusion_matrix):
    rows = []
    pairs = Counter()
    classes = len(OPENSARSHIP_CLASSES)
    path = run / VALIDATION_PREDICTIONS
    for identifier, target, prediction in csv_rows(
        path, ("identifier", "target", "prediction")
    ):
        sample_reference(identifier)
        target, prediction = csv_int(target), csv_int(prediction)
        require(
            target < classes and prediction < classes, "Invalid prediction class index"
        )
        rows.append((identifier, target))
        pairs[target, prediction] += 1
        require(len(rows) <= phase["samples"], "Unexpected extra validation prediction")
    identifiers = [identifier for identifier, _ in rows]
    validate_unique(identifiers, partition="validation predictions")
    require(
        len(rows) == phase["samples"]
        and ordered_identifier_digest(identifiers)
        == phase["ordered_identifiers_sha256"]
        and ordered_identifier_digest(
            f"{identifier}\t{label}" for identifier, label in rows
        )
        == phase["ordered_identifier_labels_sha256"],
        "Validation prediction identifiers, labels or order disagree with frozen inputs",
    )
    matrix = [[pairs[i, j] for j in range(classes)] for i in range(classes)]
    require(
        matrix == confusion_matrix,
        "Validation predictions disagree with reported confusion matrix",
    )


def validate_corrected_run(
    run,
    config,
    seed,
    provenance,
    recorded_hashes=None,
    *,
    tensors=True,
    expected_output=None,
):
    """Check scientific and operational records. Tensor validation is optional offline."""
    run = Path(run)
    require(run.resolve() == run, f"Relocated or unsafe run artifact directory: {run}")
    saved, selected = load_completed_run(run)
    expected = replace(
        config,
        execution=replace(
            config.execution, seed=seed, output_dir=str(expected_output or run)
        ),
    )
    return _validate_corrected_records(
        run, saved, selected, expected, provenance, recorded_hashes, tensors=tensors
    )


def _recorded_phase(inputs, partition, seed, counts, roots):
    require(
        isinstance(inputs, dict)
        and inputs.keys()
        == roots.keys()
        | {
            "partition",
            "samples",
            "loader_seed",
            "ordered_identifiers_sha256",
            "ordered_identifier_labels_sha256",
        }
        and all(absolute_path(inputs[key]) for key in roots)
        and all(same_record(inputs[key], value) for key, value in roots.items())
        and inputs["partition"] == partition
        and same_record(inputs["loader_seed"], seed)
        and type(inputs["samples"]) is int
        and inputs["samples"] > 0
        and sha256_digest(inputs["ordered_identifiers_sha256"])
        and sha256_digest(inputs["ordered_identifier_labels_sha256"])
        and isinstance(counts, list)
        and len(counts) == len(OPENSARSHIP_CLASSES)
        and all(type(count) is int and count >= 0 for count in counts)
        and sum(counts) == inputs["samples"],
        f"Invalid recorded corrected {partition} input",
    )
    return {key: value for key, value in inputs.items() if key != "loader_seed"} | {
        "class_counts": counts
    }


def validate_corrected_checkpoint_run(run, *, verify_predictions=True):
    """Validate a standalone corrected fitting result from its on-disk records."""
    saved, selected = load_completed_run(run, verify_predictions=verify_predictions)
    environment = read_record(run / "environment.json")
    inputs = environment.pop("inputs", None)
    validate_runtime(environment, saved.execution)
    require(
        isinstance(inputs, dict) and inputs.keys() == {"fitting", "validation"},
        "Invalid recorded corrected input phases",
    )
    loss = read_record(run / "resolved_loss.json")
    seed = saved.execution.seed
    fitting = inputs["fitting"]
    require(isinstance(fitting, dict), "Invalid recorded corrected fitting input")
    roots = {key: fitting.get(key) for key in ("dataset_root", "archive_root")}
    fitting = _recorded_phase(
        fitting, saved.protocol.partition, seed, loss.get("class_counts"), roots
    )
    validation = inputs["validation"]
    partition = saved.protocol.validation_partition
    if partition is None:
        require(validation is None, "Unexpected recorded validation input")
    else:
        report = read_record(run / "validation" / "evaluation.json")
        classes = report.get("per_class")
        require(
            isinstance(classes, dict)
            and all(
                isinstance(classes.get(name), dict) for name in OPENSARSHIP_CLASSES
            ),
            "Invalid recorded validation classes",
        )
        validation = _recorded_phase(
            validation,
            partition,
            (seed + 1) % 2**32,
            [classes[name].get("support") for name in OPENSARSHIP_CLASSES],
            roots,
        )
    return saved, _validate_corrected_records(
        run,
        saved,
        selected,
        saved,
        {
            "environment": environment,
            "inputs": {"fitting": fitting, "validation": validation},
        },
        None,
        tensors=False,
        verify_predictions=verify_predictions,
    )


def _validate_corrected_records(
    run,
    saved,
    selected,
    expected,
    provenance,
    recorded_hashes,
    *,
    tensors,
    verify_predictions=True,
):
    seed = expected.execution.seed
    summary_path = run / "summary.json"
    summary = read_record(summary_path)
    require(
        summary.keys() == _SUMMARY_FIELDS
        and type(summary["seed"]) is int
        and summary["seed"] == seed
        and same_record(summary["selected_checkpoint"], selected)
        and selected.keys()
        == {
            "file",
            "epoch",
            "monitor",
            "monitor_value",
            "monitor_source",
            "sha256",
        },
        "Invalid completed corrected fitting summary",
    )
    require(
        same_record(asdict(saved), asdict(expected)),
        "Run configuration disagrees with campaign",
    )
    require(
        same_record(read_record(run / "config.json"), asdict(expected)),
        "Run configuration does not record all effective settings",
    )
    hashes = {**summary["artifact_sha256"], "summary.json": fingerprint(summary_path)}
    if recorded_hashes is not None:
        require(
            same_record(hashes, recorded_hashes),
            "Completed corrected artifacts have changed",
        )

    fitting, validation = (
        provenance["inputs"][phase] for phase in ("fitting", "validation")
    )
    fitting_input = _phase_input(fitting, seed)
    validation_input = _phase_input(validation, (seed + 1) % 2**32)
    environment = read_record(run / "environment.json")
    require(
        same_record(
            environment,
            {
                **provenance["environment"],
                "seed": seed,
                "inputs": {"fitting": fitting_input, "validation": validation_input},
            },
        ),
        "Run environment or input metadata disagrees with the frozen campaign",
    )
    weights = _validate_loss(
        read_record(run / "resolved_loss.json"), saved, fitting, fitting_input
    )
    selected_epoch, epoch_seconds = validate_history(
        run, saved, summary, fitting, validation, weights
    )
    validation_report = None
    if validation is not None:
        validation_report = _check_selected_validation(
            run,
            saved,
            summary,
            validation,
            validation_input,
            selected_epoch,
            verify_predictions=verify_predictions,
        )
    else:
        for name in ("validation_history.jsonl", "validation"):
            path = run / name
            require(
                not (path.is_symlink() or path.exists()),
                f"Unexpected validation artifact: {name}",
            )
        require(
            summary["selected_validation_seconds"] is None,
            "Unexpected selected validation duration",
        )
    total = summary["total_fitting_seconds"]
    measured = epoch_seconds + (summary["selected_validation_seconds"] or 0.0)
    require(
        finite_number(total) and math.isfinite(measured) and total + 1e-9 >= measured,
        "Invalid total fitting wall time",
    )
    _check_checkpoint(run, saved, summary, tensors=tensors)
    return {
        "effective_config": asdict(saved),
        "environment": environment,
        "artifact_sha256": hashes,
        "selected_checkpoint": selected,
        **{
            key: summary[key]
            for key in (
                "completed_epochs",
                "stopping_reason",
                "parameter_count",
                "training_seconds",
                "epoch_validation_seconds",
                "selected_validation_seconds",
                "total_fitting_seconds",
            )
        },
        "checkpoint_bytes": (run / CHECKPOINT_NAME).stat().st_size,
        "selected_validation": (
            {key: validation_report[key] for key in sorted(VALIDATION_FIELDS)}
            if validation_report is not None
            else None
        ),
    }
