"""Extract scientific results from validated corrected ablation attempts."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO

from ..data.opensarship import OPENSARSHIP_CLASSES
from ..training.corrected_artifacts import (
    CHECKPOINT_NAME,
    decode_record,
    require,
    required_file,
)
from ..training.corrected_history import float32
from .ablation_provenance import ARMS, CONTRAST_FIELDS, SEEDS
from .statistics import describe

_SCORES = {
    "ce": ("unweighted_cross_entropy", "cross_entropy"),
    "accuracy_pct": ("accuracy_pct", "percent"),
    "macro_f1_proportion": ("macro_f1", "proportion"),
    "balanced_accuracy_proportion": ("balanced_accuracy", "proportion"),
}
_CLASSES = dict(zip(("cargo", "bulk_carrier", "container_ship"), OPENSARSHIP_CLASSES))
_CLASS_SCORES = {
    "precision_proportion": ("precision", "proportion"),
    "recall_proportion": ("recall", "proportion"),
    "f1_proportion": ("f1", "proportion"),
    "support": ("support", "samples"),
    "correct": ("correct", "predictions"),
}
_INTEGER_HISTORY = {
    "epoch",
    "objective_denominator",
    "unweighted_ce_denominator",
    "processed_samples",
    "expected_samples",
    "correct_predictions",
    "best_epoch",
    "stale_before",
    "stale_after",
}
_BOOLEAN_HISTORY = {"checkpoint_updated", "patience_reset", "lr_reduced", "should_stop"}
_TEXT_HISTORY = {"monitor", "run_stop_reason"}
_TIMING = {"training_seconds", "validation_seconds", "epoch_seconds"}
_CONTROLLER = {
    "monitor",
    "monitored_loss",
    "best_epoch",
    "best_loss",
    "patience_reference_loss",
    "stale_before",
    "stale_after",
    "run_stop_reason",
} | _BOOLEAN_HISTORY


def _score_units(prefix):
    return {
        **{f"{prefix}_{name}": unit for name, (_, unit) in _SCORES.items()},
        **{
            f"{prefix}_{slug}_{name}": unit
            for slug in _CLASSES
            for name, (_, unit) in _CLASS_SCORES.items()
        },
        f"{prefix}_correct": "predictions",
        **{
            f"{prefix}_true_{actual}_predicted_{predicted}": "predictions"
            for actual in _CLASSES
            for predicted in _CLASSES
        },
    }


METRIC_UNITS = {
    "fitting_samples": "samples",
    "validation_samples": "samples",
    "selected_epoch": "epochs",
    "stopping_epoch": "epochs",
    "selected_monitored_loss": "cross_entropy",
    "selected_optimization_objective": "cross_entropy",
    "selected_fitting_ce": "cross_entropy",
    "selected_fitting_accuracy_pct": "percent",
    "selected_fitting_correct": "predictions",
    "selected_epoch_validation_ce": "cross_entropy",
    "diagnostic_minimum_epoch": "epochs",
    "epoch_distance_from_diagnostic_minimum": "epochs",
    "selected_minus_diagnostic_validation_ce": "cross_entropy",
    "final_epoch_fitting_ce": "cross_entropy",
    "final_epoch_validation_ce": "cross_entropy",
    **_score_units("validation"),
    **_score_units("diagnostic_minimum_validation"),
    "strict_improvement_count": "events",
    "exact_loss_tie_count": "events",
    "equal_loss_checkpoint_replacement_count": "events",
    "patience_reset_count": "events",
    "zero_loss_epoch_count": "epochs",
    "lr_reduction_count": "events",
    "optimizer_updates": "updates",
    "processed_fitting_observations": "observations",
    "training_seconds": "seconds",
    "epoch_validation_seconds": "seconds",
    "selected_validation_seconds": "seconds",
    "validation_seconds": "seconds",
    "total_fitting_seconds": "seconds",
    "training_seconds_per_epoch": "seconds_per_epoch",
    "fitting_seconds_per_epoch": "seconds_per_epoch",
    "parameter_count": "parameters",
    "checkpoint_bytes": "bytes",
}
PERFORMANCE_DISPLAY = (
    ("validation_ce", "Validation CE", 1),
    ("validation_accuracy_pct", "Accuracy (%)", 1),
    ("validation_macro_f1_proportion", "Macro F1 (%)", 100),
    ("validation_balanced_accuracy_proportion", "Balanced accuracy (%)", 100),
)


@dataclass(frozen=True)
class Run:
    row: dict
    history: list
    validation_history: list
    dynamics: dict
    predictions: bytes
    checked: dict


def _snapshot(root, name, hashes):
    data = required_file(root, name).read_bytes()
    require(
        sha256(data).hexdigest() == hashes[name], f"Validated artifact changed: {name}"
    )
    return data


def _history_value(key, value):
    if key in _INTEGER_HISTORY:
        return int(value)
    if key in _BOOLEAN_HISTORY:
        return value == "True"
    if key in _TEXT_HISTORY:
        return value
    return float(value)


def _validation_scores(prefix, score):
    return {
        **{f"{prefix}_{key}": score[source] for key, (source, _) in _SCORES.items()},
        **{
            f"{prefix}_{slug}_{key}": score["per_class"][label][source]
            for slug, label in _CLASSES.items()
            for key, (source, _) in _CLASS_SCORES.items()
        },
        f"{prefix}_correct": score["correct_predictions"],
        **{
            f"{prefix}_true_{actual}_predicted_{predicted}": count
            for actual, row in zip(_CLASSES, score["confusion_matrix"], strict=True)
            for predicted, count in zip(_CLASSES, row, strict=True)
        },
    }


def _difference(earlier, later, unit):
    if earlier is None or later is None:
        return None
    return (later - earlier) * 100 if unit == "proportion" else later - earlier


def _delta_unit(unit):
    return "percentage_points" if unit in ("percent", "proportion") else unit


def _relative_percent(baseline, comparison):
    return (
        100 * (comparison - baseline) / baseline
        if baseline is not None and baseline > 0 and comparison is not None
        else None
    )


def dynamics(history, scoring, selected_epoch, selected_score, batch_size):
    strict, ties, replacements, resets, lr_reductions, zeros = [], [], [], [], [], []
    best = math.inf
    coverage = Counter()
    accounting = {
        key: math.fsum(epoch[key] for epoch in history)
        for key in ("objective_numerator", "unweighted_ce_numerator")
    }
    updates = 0
    for row in history:
        epoch, loss = row["epoch"], row["monitored_loss"]
        if loss < best:
            strict.append(epoch)
        if loss == best:
            ties.append(epoch)
            if row["checkpoint_updated"]:
                replacements.append(epoch)
        best = row["best_loss"]
        if row["patience_reset"]:
            resets.append(epoch)
        if row["lr_reduced"]:
            lr_reductions.append({"epoch": epoch, "effective_lr": row["learning_rate"]})
        if loss == 0:
            zeros.append(epoch)
        for field in (
            "processed_samples",
            "expected_samples",
            "objective_denominator",
            "unweighted_ce_denominator",
        ):
            coverage[field] += row[field]
        updates += (row["processed_samples"] + batch_size - 1) // batch_size
    chosen = history[selected_epoch - 1]
    minimum = min(scoring, key=lambda score: score["unweighted_cross_entropy"])
    minimum_ce = minimum["unweighted_cross_entropy"]
    selected_ce = selected_score["unweighted_cross_entropy"]
    minimum_metrics = _validation_scores("validation", minimum)
    selected_metrics = _validation_scores("validation", selected_score)
    return {
        "strict_improvement_epochs": strict,
        "equal_best_loss_epochs": ties,
        "equal_loss_checkpoint_replacement_epochs": replacements,
        "patience_reset_epochs": resets,
        "lr_reductions": lr_reductions,
        "zero_monitored_loss_epochs": zeros,
        "monitor_selected_epoch": selected_epoch,
        "stopping_epoch": history[-1]["epoch"],
        "diagnostic_minimum_validation": minimum,
        "diagnostic_minimum_is_selected_epoch": selected_epoch == minimum["epoch"],
        "selected_validation_ce": selected_ce,
        "selected_epoch_validation_ce": scoring[selected_epoch - 1][
            "unweighted_cross_entropy"
        ],
        "selected_minus_diagnostic_validation_ce": selected_ce - minimum_ce,
        "absolute_validation_ce_gap": abs(selected_ce - minimum_ce),
        "selected_minus_diagnostic_validation_ce_relative_pct": _relative_percent(
            minimum_ce, selected_ce
        ),
        "epoch_distance_from_diagnostic_minimum": abs(
            selected_epoch - minimum["epoch"]
        ),
        "selected_minus_diagnostic_classification_metrics": {
            key: {
                "difference": _difference(before, selected_metrics[key], unit),
                "unit": _delta_unit(unit),
            }
            for key, before in minimum_metrics.items()
            if (unit := METRIC_UNITS[key]) != "cross_entropy"
        },
        "selected_epoch_fitting_ce": chosen["unweighted_training_ce"],
        "selected_epoch_optimization_objective": chosen["optimization_objective"],
        "final_epoch_fitting_ce": history[-1]["unweighted_training_ce"],
        "final_epoch_validation_ce": scoring[-1]["unweighted_cross_entropy"],
        "fitting_accounting": {
            **coverage,
            **accounting,
            "batch_size": batch_size,
            "skipped_observations": coverage["expected_samples"]
            - coverage["processed_samples"],
            "complete_coverage": coverage["expected_samples"]
            == coverage["processed_samples"],
            "optimizer_updates": updates,
            "first_epoch_processed_samples": history[0]["processed_samples"],
            "first_epoch_objective_denominator": history[0]["objective_denominator"],
            "first_epoch_unweighted_ce_denominator": history[0][
                "unweighted_ce_denominator"
            ],
        },
    }


def read_run(root, architecture, arm, seed, attempt, checked):
    hashes = checked["artifact_sha256"]
    history = [
        {key: _history_value(key, value) for key, value in row.items()}
        for row in csv.DictReader(
            StringIO(_snapshot(root, "history.csv", hashes).decode("utf-8"), newline="")
        )
    ]
    scoring = [
        decode_record(line)
        for line in _snapshot(root, "validation_history.jsonl", hashes)
        .decode("utf-8")
        .splitlines()
    ]
    predictions = _snapshot(root, "validation/predictions.csv", hashes)
    config = checked["effective_config"]
    selected = checked["selected_checkpoint"]
    score = checked["selected_validation"]
    runs = dynamics(
        history, scoring, selected["epoch"], score, config["protocol"]["batch_size"]
    )
    epoch = history[selected["epoch"] - 1]
    minimum = runs["diagnostic_minimum_validation"]
    return Run(
        row={
            "architecture": architecture,
            "model": config["model"]["architecture"],
            "arm": arm,
            "seed": seed,
            "attempt": attempt,
            "fitting_samples": epoch["expected_samples"],
            "validation_samples": score["expected_samples"],
            **config["policies"]["train"],
            **{
                f"validation_{key}": value
                for key, value in config["policies"]["validation"].items()
            },
            "batch_size": config["protocol"]["batch_size"],
            "fitting_device": config["execution"]["device"],
            "fitting_dtype": config["execution"]["dtype"],
            "deterministic": config["execution"]["deterministic"],
            "workers": config["execution"]["workers"],
            "cache_samples": config["execution"]["cache_samples"],
            "shuffle": config["protocol"]["shuffle"],
            "monitor": selected["monitor"],
            "monitor_source": selected["monitor_source"],
            "checkpoint_comparison": config["protocol"]["checkpoint_comparison"],
            "weighting": config["loss"]["weighting"],
            "weighting_exponent": config["loss"]["exponent"],
            "weighting_normalization": config["loss"]["normalization"],
            "selected_epoch": selected["epoch"],
            "stopping_epoch": checked["completed_epochs"],
            "stopping_reason": checked["stopping_reason"],
            "selected_monitored_loss": selected["monitor_value"],
            "selected_optimization_objective": epoch["optimization_objective"],
            "selected_fitting_ce": epoch["unweighted_training_ce"],
            "selected_fitting_accuracy_pct": epoch["train_accuracy_pct"],
            "selected_fitting_correct": epoch["correct_predictions"],
            "selected_epoch_validation_ce": runs["selected_epoch_validation_ce"],
            **_validation_scores("validation", score),
            "diagnostic_minimum_epoch": minimum["epoch"],
            **_validation_scores("diagnostic_minimum_validation", minimum),
            "epoch_distance_from_diagnostic_minimum": runs[
                "epoch_distance_from_diagnostic_minimum"
            ],
            "selected_minus_diagnostic_validation_ce": runs[
                "selected_minus_diagnostic_validation_ce"
            ],
            "final_epoch_fitting_ce": runs["final_epoch_fitting_ce"],
            "final_epoch_validation_ce": runs["final_epoch_validation_ce"],
            "strict_improvement_count": len(runs["strict_improvement_epochs"]),
            "exact_loss_tie_count": len(runs["equal_best_loss_epochs"]),
            "equal_loss_checkpoint_replacement_count": len(
                runs["equal_loss_checkpoint_replacement_epochs"]
            ),
            "patience_reset_count": len(runs["patience_reset_epochs"]),
            "zero_loss_epoch_count": len(runs["zero_monitored_loss_epochs"]),
            "lr_reduction_count": len(runs["lr_reductions"]),
            "optimizer_updates": runs["fitting_accounting"]["optimizer_updates"],
            "processed_fitting_observations": runs["fitting_accounting"][
                "processed_samples"
            ],
            **{
                key: checked[key]
                for key in (
                    "training_seconds",
                    "epoch_validation_seconds",
                    "selected_validation_seconds",
                    "total_fitting_seconds",
                    "parameter_count",
                    "checkpoint_bytes",
                )
            },
            "validation_seconds": checked["epoch_validation_seconds"]
            + checked["selected_validation_seconds"],
            "training_seconds_per_epoch": checked["training_seconds"]
            / checked["completed_epochs"],
            "fitting_seconds_per_epoch": checked["total_fitting_seconds"]
            / checked["completed_epochs"],
        },
        history=history,
        validation_history=scoring,
        dynamics=runs,
        predictions=predictions,
        checked=checked,
    )


def _statistics(values, unit):
    return {"values_by_seed": values, **describe(values.values(), unit)}


def _totals(rows):
    return {
        "runs": len(rows),
        "stopping_reasons": dict(Counter(row["stopping_reason"] for row in rows)),
        **{
            key: sum(row[key] for row in rows)
            for key in (
                "stopping_epoch",
                "optimizer_updates",
                "processed_fitting_observations",
                "training_seconds",
                "epoch_validation_seconds",
                "selected_validation_seconds",
                "total_fitting_seconds",
            )
        },
    }


def aggregate(groups):
    return {
        "seeds": SEEDS,
        "class_order": OPENSARSHIP_CLASSES,
        "metric_units": METRIC_UNITS,
        "arms": {
            architecture: {
                arm: {
                    key: _statistics(
                        {
                            seed: run.row[key]
                            for seed, run in groups[architecture, arm].items()
                        },
                        unit,
                    )
                    for key, unit in METRIC_UNITS.items()
                }
                for arm in arms
            }
            for architecture, arms in ARMS.items()
        },
        "totals": _totals(
            [run.row for group in groups.values() for run in group.values()]
        ),
        "totals_by_architecture": {
            architecture: _totals(
                [run.row for arm in arms for run in groups[architecture, arm].values()]
            )
            for architecture, arms in ARMS.items()
        },
    }


def paired(earlier, later, *, seeds=SEEDS):
    """Summarize signed changes across corresponding seeds."""
    require(
        set(earlier) == set(later) == set(seeds), "Paired arms require the same seeds"
    )
    deltas, relative = {}, {}
    for key, unit in METRIC_UNITS.items():
        pairs = {seed: (earlier[seed].row[key], later[seed].row[key]) for seed in seeds}
        deltas[key] = _statistics(
            {seed: _difference(*pair, unit) for seed, pair in pairs.items()},
            _delta_unit(unit),
        )
        if unit == "cross_entropy":
            relative[key] = _statistics(
                {seed: _relative_percent(*pair) for seed, pair in pairs.items()},
                "percent",
            )
    cost = {}
    for key in ("total_fitting_seconds", "training_seconds", "optimizer_updates"):
        before = sum(run.row[key] for run in earlier.values())
        after = sum(run.row[key] for run in later.values())
        cost[key] = {
            "earlier_total": before,
            "later_total": after,
            "reduction_from_aggregate_costs_pct": 100 * (1 - after / before)
            if before
            else None,
        }
    return {
        "differences": deltas,
        "relative_ce_changes_pct": relative,
        "aggregate_costs": cost,
    }


def contrasts(groups):
    return {
        "signed_difference": "later minus earlier",
        "relative_ce_change": "100 * (later - earlier) / earlier for each seed with earlier CE > 0",
        "aggregate_cost_reduction": "100 * (1 - sum(later) / sum(earlier)); ratio of sums",
        "adjacent": [
            {
                "architecture": architecture,
                "earlier": earlier,
                "later": later,
                **paired(groups[architecture, earlier], groups[architecture, later]),
            }
            for architecture, earlier, later in CONTRAST_FIELDS
        ],
        "cross_architecture": [
            {
                "arm": arm,
                "earlier": "CNN",
                "later": "CNN-LSTM",
                "interpretation": "Descriptive comparison of models with different dimensions and parameter counts.",
                **paired(groups["CNN", arm], groups["CNN-LSTM", arm]),
            }
            for arm in ("V", "W")
        ],
    }


def _fields(record, prefix):
    for key, value in record.items():
        field = f"{prefix}.{key}"
        if isinstance(value, dict):
            yield from _fields(value, field)
        else:
            yield field, value


def _scientific_fields(history, validation, exclude):
    return {
        **dict(
            _fields({k: v for k, v in history.items() if k not in exclude}, "history")
        ),
        **dict(_fields(validation, "validation")),
    }


def _compare_epochs(earlier, later, exclude):
    first = {}
    for left, right, lv, rv in zip(
        earlier.history,
        later.history,
        earlier.validation_history,
        later.validation_history,
    ):
        before = _scientific_fields(left, lv, exclude)
        after = _scientific_fields(right, rv, exclude)
        for field in sorted(before.keys() | after.keys()):
            if field not in first:
                first[field] = None
            if first[field] is None and (
                before.get(field) != after.get(field)
                or (field in before) != (field in after)
            ):
                first[field] = {
                    "epoch": left["epoch"],
                    "earlier": before.get(field),
                    "later": after.get(field),
                }
    return first


def _exact_pair(earlier, later):
    selected = ("epoch", "monitor", "monitor_value", "monitor_source")
    first = _compare_epochs(earlier, later, _TIMING)
    matched = min(len(earlier.history), len(later.history))
    lengths_equal = len(earlier.history) == len(later.history)
    return {
        "matched_epochs": matched,
        "history_lengths_equal": lengths_equal,
        "exact_scientific_history_agreement": lengths_equal and not any(first.values()),
        "first_difference_by_field": first,
        "exact_loss_ties": [
            earlier.row["exact_loss_tie_count"],
            later.row["exact_loss_tie_count"],
        ],
        "identical_checkpoint_selection": all(
            earlier.checked["selected_checkpoint"][key]
            == later.checked["selected_checkpoint"][key]
            for key in selected
        ),
        "selected_validation_metrics_equal": earlier.checked["selected_validation"]
        == later.checked["selected_validation"],
        "selected_validation_predictions_byte_identical": earlier.predictions
        == later.predictions,
        "checkpoint_file_sha256_equal": earlier.checked["artifact_sha256"][
            CHECKPOINT_NAME
        ]
        == later.checked["artifact_sha256"][CHECKPOINT_NAME],
    }


def _reporting_accuracy(earlier, later, prefix):
    epochs, unexpected = [], []
    for left, right in zip(
        earlier.history[:prefix], later.history[:prefix], strict=True
    ):
        if left["train_accuracy_pct"] == right["train_accuracy_pct"]:
            continue
        counts = (left["correct_predictions"], left["processed_samples"])
        if counts == (right["correct_predictions"], right["processed_samples"]):
            correct, processed = counts
            historic = float32(float32(100 * float32(correct)) / float32(processed))
            if (historic, 100 * correct / processed) == (
                left["train_accuracy_pct"],
                right["train_accuracy_pct"],
            ):
                epochs.append(left["epoch"])
                continue
        unexpected.append(left["epoch"])
    return {
        "historical_float32_vs_integer_counts_epochs": epochs,
        "unexplained_accuracy_difference_epochs": unexpected,
    }


def _monitor_pair(earlier, later, *, cnn):
    first = _compare_epochs(earlier, later, _TIMING | _CONTROLLER)
    divergence = first["history.learning_rate"]
    overlap = min(len(earlier.history), len(later.history))
    prefix = divergence["epoch"] - 1 if divergence else overlap
    reporting = _reporting_accuracy(earlier, later, prefix) if cnn else None
    unexpected = {
        field: event
        for field, event in first.items()
        if event
        and event["epoch"] <= prefix
        and not (cnn and field == "history.train_accuracy_pct")
    }
    if reporting and (epochs := reporting["unexplained_accuracy_difference_epochs"]):
        unexpected["history.train_accuracy_pct"] = {"epoch": epochs[0]}
    diagnostic = earlier.dynamics["diagnostic_minimum_validation"]
    expected_ce = diagnostic["unweighted_cross_entropy"]
    epoch_ce = later.dynamics["selected_epoch_validation_ce"]
    scored_ce = later.row["validation_ce"]
    return {
        "overlap_epochs": overlap,
        "first_effective_learning_rate_divergence": divergence,
        "common_lr_prefix_epochs": prefix,
        "first_difference_by_field": first,
        "unexpected_prefix_differences": unexpected,
        "reporting_only_fitting_accuracy": reporting,
        "validation_selection_vs_training_controlled_diagnostic": {
            "diagnostic_epoch": diagnostic["epoch"],
            "diagnostic_ce": expected_ce,
            "v_selected_epoch": later.row["selected_epoch"],
            "v_selected_epoch_ce": epoch_ce,
            "v_selected_checkpoint_ce": scored_ce,
            "same_epoch": diagnostic["epoch"] == later.row["selected_epoch"],
            "same_epoch_history_ce": expected_ce == epoch_ce,
            "same_selected_checkpoint_ce": expected_ce == scored_ce,
        },
    }


def trajectories(groups):
    return {
        "checkpoint_tensor_equality": "Not evaluated offline",
        "interpretation": "History comparisons concern recorded behavior. Intermediate weights were never inspected.",
        "timing_fields_excluded": sorted(_TIMING),
        "monitor_comparison_controller_fields_excluded": sorted(_CONTROLLER),
        "strictness": {
            architecture: {
                "pairs": {
                    seed: _exact_pair(
                        groups[architecture, "H"][seed], groups[architecture, "S"][seed]
                    )
                    for seed in SEEDS
                },
            }
            for architecture in ARMS
        },
        "monitor": {
            architecture: {
                "earlier": earlier,
                "later": "V",
                "pairs": {
                    seed: _monitor_pair(
                        groups[architecture, earlier][seed],
                        groups[architecture, "V"][seed],
                        cnn=architecture == "CNN",
                    )
                    for seed in SEEDS
                },
            }
            for architecture, earlier in (("CNN", "S"), ("CNN-LSTM", "B"))
        },
    }
