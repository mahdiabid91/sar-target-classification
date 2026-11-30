"""Incremental epoch diagnostics and accounting for complete fixed budgets."""

import csv
from dataclasses import astuple, dataclass, fields

from .corrected_artifacts import finite_number, require
from .corrected_history import csv_int, csv_rows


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
    correct_predictions: int
    fitting_ce_numerator: float
    fitting_ce_denominator: int


HISTORY_FIELDS = tuple(field.name for field in fields(FixedBudgetEpoch))
_HISTORY_PARSERS = tuple(
    csv_int if field.type is int else float for field in fields(FixedBudgetEpoch)
)


def validate_epoch(row, protocol, epoch):
    """Use the same accounting checks before flushing and when reading a row."""
    updates, samples = protocol.batches_per_epoch, protocol.fitting_samples
    for name, expected in (
        ("epoch", epoch),
        ("optimizer_updates", updates),
        ("cumulative_optimizer_updates", epoch * updates),
        ("processed_observations", samples),
        ("cumulative_processed_observations", epoch * samples),
        ("fitting_ce_denominator", samples),
    ):
        value = getattr(row, name)
        require(type(value) is int and value == expected, f"Inconsistent {name}")
    correct = row.correct_predictions
    require(
        type(correct) is int and 0 <= correct <= samples, "Invalid correct_predictions"
    )
    for name in (
        "fitting_ce_numerator",
        "fitting_ce",
        "fitting_accuracy_pct",
        "learning_rate",
        "training_seconds",
    ):
        require(finite_number(getattr(row, name)), f"Invalid {name}")
    require(
        row.fitting_ce == row.fitting_ce_numerator / row.fitting_ce_denominator,
        "Inconsistent fitting_ce",
    )
    require(
        row.fitting_accuracy_pct == 100 * correct / samples,
        "Inconsistent fitting_accuracy_pct",
    )
    require(row.learning_rate == protocol.learning_rate, "Inconsistent learning_rate")


def persist_epoch(writer, stream, row):
    writer.writerow(astuple(row))
    stream.flush()


def read_history(path, protocol):
    history = []
    for epoch, values in enumerate(csv_rows(path, HISTORY_FIELDS), 1):
        require(
            epoch <= protocol.complete_epochs, "Unexpected additional fitting epoch"
        )
        try:
            row = FixedBudgetEpoch(
                *(
                    parse(value)
                    for parse, value in zip(_HISTORY_PARSERS, values, strict=True)
                )
            )
            validate_epoch(row, protocol, epoch)
        except ValueError as exc:
            raise ValueError(f"Fixed-budget history epoch {epoch}: {exc}") from exc
        history.append(row)
    require(len(history) == protocol.complete_epochs, "Incomplete fixed-budget history")
    return tuple(history)


def start_history(stream):
    writer = csv.writer(stream)
    writer.writerow(HISTORY_FIELDS)
    stream.flush()
    return writer
