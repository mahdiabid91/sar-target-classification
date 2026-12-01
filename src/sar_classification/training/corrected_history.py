"""Replay corrected fitting history and reconstruct validation classification metrics."""

import csv
import math
import re
import struct
from dataclasses import asdict
from statistics import mean
from types import SimpleNamespace

from sar_classification.data.opensarship import OPENSARSHIP_CLASSES

from .corrected_artifacts import HISTORY_FIELDS, decode_record, finite_number, require
from .metrics import expected_recurrent_training_samples

VALIDATION_SCALARS = {
    "validation_ce": "unweighted_cross_entropy",
    "validation_accuracy_pct": "accuracy_pct",
    "validation_macro_f1": "macro_f1",
    "validation_balanced_accuracy": "balanced_accuracy",
}
VALIDATION_FIELDS = set(VALIDATION_SCALARS.values()) | {
    "cross_entropy_numerator",
    "cross_entropy_denominator",
    "expected_samples",
    "processed_samples",
    "correct_predictions",
    "class_order",
    "confusion_matrix",
    "per_class",
}


def float32(value):
    """Round to IEEE binary32 independently of the training tensor operations."""
    return struct.unpack("=f", struct.pack("=f", value))[0]


def csv_rows(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            require(
                next(reader, None) == list(fields), f"Unexpected CSV columns in {path}"
            )
            for row in reader:
                require(len(row) == len(fields), f"Malformed CSV row in {path}")
                yield row
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV in {path}: {exc}") from exc


def csv_int(value):
    require(re.fullmatch(r"0|[1-9][0-9]*", value), f"Invalid CSV integer: {value!r}")
    return int(value)


def _number(value):
    result = float(value)
    require(finite_number(result), f"Invalid nonnegative CSV number: {value!r}")
    return result


def _match_number(actual, expected, field):
    if expected is None:
        require(actual is None, f"{field} must be null")
    else:
        require(finite_number(actual) and actual == expected, f"Inconsistent {field}")


def validate_scoring(record, phase, *, phase_name="validation"):
    """Check ordinary CE accounting and derive metrics from true-row counts."""
    n = phase["samples"]
    for key in ("expected_samples", "processed_samples", "cross_entropy_denominator"):
        require(
            type(record[key]) is int and record[key] == n, f"Invalid {phase_name} {key}"
        )
    numerator = record["cross_entropy_numerator"]
    require(finite_number(numerator), f"Invalid {phase_name} CE numerator")
    _match_number(record["unweighted_cross_entropy"], numerator / n, f"{phase_name} CE")

    classes = OPENSARSHIP_CLASSES
    size = len(classes)
    matrix = record["confusion_matrix"]
    require(record["class_order"] == list(classes), f"Wrong {phase_name} class order")
    require(
        isinstance(matrix, list)
        and len(matrix) == size
        and all(
            isinstance(row, list)
            and len(row) == size
            and all(type(count) is int and count >= 0 for count in row)
            for row in matrix
        ),
        f"Invalid {phase_name} confusion matrix",
    )
    support = [sum(row) for row in matrix]
    require(support == phase["class_counts"], f"Incorrect {phase_name} class supports")
    report = record["per_class"]
    require(
        isinstance(report, dict) and report.keys() == set(classes),
        "Invalid per-class metrics",
    )
    recalls, f1s = [], []
    diagonal = 0
    for i, name in enumerate(classes):
        tp, actual = matrix[i][i], support[i]
        called = sum(row[i] for row in matrix)
        diagonal += tp
        expected = {
            "support": actual,
            "correct": tp,
            "precision": tp / called if called else None,
            "recall": tp / actual if actual else None,
            "f1": 2 * tp / (actual + called) if actual + called else None,
        }
        row = report[name]
        require(
            isinstance(row, dict) and row.keys() == expected.keys(),
            f"Invalid {name} metrics",
        )
        for key in ("support", "correct"):
            require(
                type(row[key]) is int and row[key] == expected[key],
                f"Invalid {name} {key}",
            )
        for key in ("precision", "recall", "f1"):
            _match_number(row[key], expected[key], f"{name} {key}")
        if expected["recall"] is not None:
            recalls.append(expected["recall"])
        if expected["f1"] is not None:
            f1s.append(expected["f1"])
    correct = record["correct_predictions"]
    require(
        type(correct) is int and correct == diagonal,
        f"Invalid {phase_name} correct count",
    )
    _match_number(record["accuracy_pct"], 100 * diagonal / n, f"{phase_name} accuracy")
    _match_number(record["macro_f1"], mean(f1s), f"{phase_name} macro F1")
    _match_number(
        record["balanced_accuracy"], mean(recalls), f"{phase_name} balanced accuracy"
    )


def _validation_history(path, phase, epochs):
    records = []
    with path.open(encoding="utf-8") as stream:
        for epoch, line in enumerate(stream, 1):
            record = decode_record(line)
            require(
                record.keys() == VALIDATION_FIELDS | {"epoch"}
                and type(record["epoch"]) is int
                and record["epoch"] == epoch <= epochs,
                f"Invalid validation history epoch {epoch}",
            )
            try:
                validate_scoring(record, phase)
            except ValueError as exc:
                raise ValueError(f"Validation history epoch {epoch}: {exc}") from exc
            records.append(record)
    require(len(records) == epochs, "Missing validation history records")
    return records


def training_coverage(config, samples):
    policy = config.execution_policy("train")
    processed = (
        expected_recurrent_training_samples(samples, config.protocol.batch_size)
        if policy.batch_tail == "skip"
        else samples
    )
    denominator = samples if policy.loss_denominator == "partition_size" else processed
    return processed, denominator


def _training_metrics(row, samples, processed, denominator, weights, policy, dtype):
    for field, expected in (
        ("expected_samples", samples),
        ("processed_samples", processed),
        ("objective_denominator", denominator),
        ("unweighted_ce_denominator", processed),
    ):
        require(csv_int(row[field]) == expected, f"Incorrect training {field}")
    objective = _number(row["objective_numerator"])
    ce = _number(row["unweighted_ce_numerator"])
    loss = _number(row["optimization_objective"])
    require(loss == objective / denominator, "Inconsistent optimization objective")
    require(
        _number(row["unweighted_training_ce"]) == ce / processed,
        "Inconsistent unweighted training CE",
    )
    if all(weight == 1 for weight in weights):
        require(objective == ce, "Ordinary CE numerators must agree")
    else:
        # Batch CE sums and weighted sample means round at the execution precision.
        relative = 8 * (2**-23 if dtype == "float32" else 2**-52)
        require(
            min(weights) * ce * (1 - relative)
            <= objective
            <= max(weights) * ce * (1 + relative),
            "Weighted objective lies outside class-weight bounds",
        )
    correct = csv_int(row["correct_predictions"])
    require(correct <= processed, "Invalid training correct count")
    accuracy = (
        float32(float32(100 * float32(correct)) / float32(processed))
        if policy.accuracy_arithmetic == "historical_float32"
        else 100 * correct / processed
    )
    require(
        _number(row["train_accuracy_pct"]) == accuracy, "Inconsistent training accuracy"
    )
    return loss


def _check_decision(row, control, optimizer, epoch, monitored, protocol):
    control.begin_epoch(optimizer)
    require(
        _number(row["learning_rate"]) == optimizer.param_groups[0]["lr"],
        "Wrong learning rate at epoch entry",
    )
    control.record(epoch, monitored)
    for name, value in asdict(control.last_decision).items():
        require(row[name] == str(value), f"Controller replay mismatch for {name}")
    if control.should_stop:
        return "early_stopping"
    if epoch == protocol.max_epochs:
        return "max_epochs"
    return ""


def validate_history(run, config, summary, fitting, validation, weights):
    epochs = summary["completed_epochs"]
    scoring = (
        _validation_history(run / "validation_history.jsonl", validation, epochs)
        if validation is not None
        else None
    )
    protocol = config.protocol
    policy = config.execution_policy("train")
    samples = fitting["samples"]
    processed, denominator = training_coverage(config, samples)
    control = config.make_control()
    optimizer = SimpleNamespace(param_groups=[{"lr": protocol.learning_rate}])
    training_seconds = validation_seconds = epoch_seconds = 0.0
    reason = ""
    completed = 0
    for epoch, values in enumerate(csv_rows(run / "history.csv", HISTORY_FIELDS), 1):
        try:
            require(
                not reason and epoch <= epochs, "Extra history after stopping epoch"
            )
            row = dict(zip(HISTORY_FIELDS, values, strict=True))
            loss = _training_metrics(
                row,
                samples,
                processed,
                denominator,
                weights,
                policy,
                config.execution.dtype,
            )
            for column, key in VALIDATION_SCALARS.items():
                expected = scoring[epoch - 1][key] if scoring is not None else None
                if expected is None:
                    require(row[column] == "", f"Unexpected {column}")
                else:
                    require(_number(row[column]) == expected, f"Inconsistent {column}")
            monitored = (
                scoring[epoch - 1]["unweighted_cross_entropy"]
                if protocol.monitor == "validation_loss"
                else loss
            )
            require(
                row["monitor"] == protocol.monitor
                and _number(row["monitored_loss"]) == monitored,
                "Wrong monitored metric or value",
            )
            reason = _check_decision(
                row, control, optimizer, epoch, monitored, protocol
            )
            require(row["run_stop_reason"] == reason, "Incorrect stopping reason")
            train_time = _number(row["training_seconds"])
            validation_time = 0.0
            if scoring is None:
                require(
                    row["validation_seconds"] == "", "Unexpected validation duration"
                )
            else:
                validation_time = _number(row["validation_seconds"])
            epoch_time = _number(row["epoch_seconds"])
            require(
                train_time + validation_time <= epoch_time + 1e-9,
                "Epoch duration is below fitting and validation durations",
            )
            training_seconds += train_time
            validation_seconds += validation_time
            epoch_seconds += epoch_time
            completed = epoch
        except ValueError as exc:
            raise ValueError(f"Training history epoch {epoch}: {exc}") from exc

    require(
        completed == epochs and reason == summary["stopping_reason"] and bool(reason),
        "History does not end at the replayed stopping epoch",
    )
    selected = summary["selected_checkpoint"]
    require(
        selected["epoch"] == control.best_epoch
        and selected["monitor_value"] == control.best_loss,
        "Selected checkpoint disagrees with controller replay",
    )
    for field, calculated in (
        ("training_seconds", training_seconds),
        (
            "epoch_validation_seconds",
            validation_seconds if scoring is not None else None,
        ),
    ):
        value = summary[field]
        if calculated is None:
            require(value is None, f"{field} must be null")
        else:
            require(
                finite_number(value)
                and math.isclose(value, calculated, abs_tol=1e-9, rel_tol=1e-9),
                f"Summary {field} disagrees with epoch durations",
            )
    return scoring[
        selected["epoch"] - 1
    ] if scoring is not None else None, epoch_seconds
