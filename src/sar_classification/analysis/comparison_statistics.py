"""Descriptive statistics, checkpoint replay and rank associations."""

from itertools import groupby, repeat
from math import inf, isclose
from statistics import correlation, mean

from ..training.metrics import classification_metrics
from .reference import require
from .statistics import (
    CLASS_METRICS,
    HISTORICAL_TRAINING_METRICS,
    RUN_METRICS,
    SHORT_RUN_EPOCHS,
    describe,
    historical_observations,
    representative_summary,
    select_representative,
)

METRICS = {
    **RUN_METRICS,
    **HISTORICAL_TRAINING_METRICS,
    "seconds_per_epoch": "seconds_per_epoch",
}
HELD_OUT_METRICS = (
    "test_cross_entropy",
    "macro_precision",
    "macro_f1",
    "balanced_accuracy",
)
CHECKPOINT_AUDIT = {
    "source": "docs/opensarship_offline_analysis.md#source-verification",
    "provenance": "Documented historical audit of original histories and notebook logs",
    "equal_minimum_loss_replacements": {"TraditionalCNN": 1631, "HybridCNNLSTM": 0},
}
HISTORICAL_TIMING = (
    "Final cumulative CSV time through the last training batch, before the terminal "
    "stop check and CSV export."
)
REPRODUCED_TIMING = (
    "Device-synchronized perf_counter elapsed time from just before the epoch loop "
    "through the last training batch. Includes intervening checkpoint saves and history "
    "writes. Excludes setup, final-epoch bookkeeping and held-out evaluation."
)


def make_groups(runs, reference):
    historical = historical_observations(reference)
    selected = select_representative(runs)
    representatives = representative_summary(runs, reference, historical, selected)
    classes = reference["class_order"]
    parameters = reference["representative"]["trainable_parameters"]
    groups = {}
    for category, identifier_type, observations in (
        ("historical", "historical_run_number", historical),
        ("reproduced", "reproduction_seed", [_reproduced_row(run) for run in runs]),
    ):
        group = {
            "architecture": reference["architecture"],
            "provenance_category": category,
            "run_identifier_type": identifier_type,
        }
        key = f"{category}_{reference['architecture']}"
        rows = [
            {
                "group": key,
                **group,
                "run_identifier": row["run" if category == "historical" else "seed"],
                "samples": sum(reference["test_class_support"].values()),
                **{metric: row.get(metric) for metric in METRICS},
                "seconds_per_epoch": row["training_seconds"] / row["stopping_epoch"],
                "per_class": row.get("per_class"),
            }
            for row in observations
        ]
        representative = representatives[category]
        counts = representative["confusion_matrix"]
        if category == "historical":
            representative.update(_historical_class_metrics(counts, classes))
        groups[key] = {
            **group,
            "rows": rows,
            "trainable_parameters": parameters,
            "representative": {
                "group": key,
                **group,
                "run_identifier": representative[
                    "run" if category == "historical" else "seed"
                ],
                "selection": (
                    {"method": "Verified historical notebook representative"}
                    if category == "historical"
                    else representatives["selection"]
                ),
                **{
                    metric: representative[metric]
                    for metric in (
                        "samples",
                        "correct",
                        "accuracy_pct",
                        "test_cross_entropy",
                        "best_training_loss",
                        "best_epoch",
                        "stopping_epoch",
                        "training_seconds",
                        "per_class",
                        "macro_precision",
                        "macro_f1",
                        "balanced_accuracy",
                    )
                },
                "trainable_parameters": parameters,
                "class_order": classes,
                "confusion_matrix": counts,
                "confusion_row_normalized": [
                    [count / sum(row) for count in row] for row in counts
                ],
                "confusion_source": (
                    "Integer counts recovered from notebook output"
                    if category == "historical"
                    else "Integer counts reconstructed from saved hard predictions"
                ),
                "test_cross_entropy_source": (
                    "Historical notebook output, six decimal places"
                    if category == "historical"
                    else "Saved evaluation report"
                ),
            },
        }
    return groups


def _reproduced_row(run):
    return {
        **{key: getattr(run, key) for key in RUN_METRICS},
        "best_train_accuracy_pct": run.history[run.best_epoch - 1][1],
        "final_train_accuracy_pct": run.history[-1][1],
        "per_class": run.per_class,
        "seed": run.seed,
    }


def _historical_class_metrics(counts, classes):
    # Expand cell counts to reuse metric definitions without requiring sample records.
    targets, predictions = [], []
    for actual, row in enumerate(counts):
        for predicted, count in enumerate(row):
            targets.extend(repeat(actual, count))
            predictions.extend(repeat(predicted, count))
    per_class = classification_metrics(targets, predictions, classes)["per_class"]
    return {
        "per_class": per_class,
        "macro_precision": mean(
            metric["precision"] or 0 for metric in per_class.values()
        ),
        "macro_f1": mean(metric["f1"] for metric in per_class.values()),
        "balanced_accuracy": mean(metric["recall"] for metric in per_class.values()),
    }


def _describe_rows(rows):
    return {
        key: describe((row[key] for row in rows), unit) for key, unit in METRICS.items()
    }


def _describe_class(rows, label):
    return {
        metric: describe(
            (
                row["per_class"][label][metric]
                for row in rows
                if row["per_class"] is not None
            ),
            "proportion",
        )
        for metric in CLASS_METRICS
    }


def summarize_group(group, support):
    rows = group["rows"]
    epochs = sum(row["stopping_epoch"] for row in rows)
    seconds = sum(row["training_seconds"] for row in rows)
    metrics = _describe_rows(rows)
    return {
        "architecture": group["architecture"],
        "provenance_category": group["provenance_category"],
        "run_identifier_type": group["run_identifier_type"],
        "experiments": len(rows),
        "run_metrics": metrics,
        "per_class": {
            label: {"support": count, **_describe_class(rows, label)}
            for label, count in support.items()
        },
        "efficiency": {
            "total_epochs": epochs,
            "total_training_seconds": seconds,
            "pooled_seconds_per_epoch": seconds / epochs,
            "per_run_seconds_per_epoch": metrics["seconds_per_epoch"],
            "trainable_parameters": group["trainable_parameters"],
        },
    }


def _difference(left, right):
    unit = left["unit"]
    scale = 100 if unit == "proportion" else 1
    return {
        "unit": "percentage_points" if unit in ("proportion", "percent") else unit,
        **{
            key: (
                (left[key] - right[key]) * scale
                if left[key] is not None and right[key] is not None
                else None
            )
            for key in ("mean", "median", "sample_sd", "minimum", "maximum")
        },
    }


def reproduction_fidelity(historical, reproduced):
    old, new = historical["run_metrics"], reproduced["run_metrics"]
    return {
        "direction": "Reproduced minus historical",
        "metric_differences": {
            key: _difference(new[key], old[key])
            for key in METRICS
            if key not in HELD_OUT_METRICS
        },
        "test_accuracy_ranges_pct": {
            label: {key: metrics["accuracy_pct"][key] for key in ("minimum", "maximum")}
            for label, metrics in (("historical", old), ("reproduced", new))
        },
    }


def compare_efficiency(cnn, hybrid):
    cnn, hybrid = cnn["efficiency"], hybrid["efficiency"]
    require(
        cnn["total_training_seconds"] > 0 and hybrid["total_training_seconds"] > 0,
        "Speedup decomposition requires positive total training times",
    )
    duration = cnn["total_training_seconds"] / hybrid["total_training_seconds"]
    epochs = cnn["total_epochs"] / hybrid["total_epochs"]
    per_epoch = cnn["pooled_seconds_per_epoch"] / hybrid["pooled_seconds_per_epoch"]
    require(
        isclose(duration, epochs * per_epoch, rel_tol=1e-12),
        "Speedup decomposition failed",
    )
    return {
        "cnn_to_hybrid_total_duration_ratio": duration,
        "cnn_to_hybrid_epoch_count_ratio": epochs,
        "cnn_to_hybrid_pooled_seconds_per_epoch_ratio": per_epoch,
        "decomposed_total_duration_ratio": epochs * per_epoch,
        "decomposition_absolute_residual": abs(duration - epochs * per_epoch),
        **{
            label: 100 * (1 - hybrid[key] / cnn[key])
            for key, label in (
                ("total_epochs", "epoch_count_reduction_pct"),
                ("total_training_seconds", "training_duration_reduction_pct"),
                ("trainable_parameters", "parameter_reduction_pct"),
            )
        },
    }


def compare_reproduced_classes(cnn, hybrid, support):
    by_class = {
        label: {
            key: _difference(
                hybrid["per_class"][label][key], cnn["per_class"][label][key]
            )
            for key in CLASS_METRICS
        }
        for label in support
    }
    contributions = {}
    for macro, metric in (("macro_f1", "f1"), ("balanced_accuracy", "recall")):
        changes = {
            label: scores[metric]["mean"] / len(support)
            for label, scores in by_class.items()
        }
        contributions[macro] = {
            "class_contribution_percentage_points": changes,
            "largest_absolute_contributors": sorted(
                changes, key=lambda label: -abs(changes[label])
            ),
        }
    return {
        "direction": "Reproduced HybridCNNLSTM minus reproduced TraditionalCNN",
        "run_metric_differences": {
            key: _difference(hybrid["run_metrics"][key], cnn["run_metrics"][key])
            for key in HELD_OUT_METRICS
        },
        "per_class_differences": by_class,
        "macro_mean_difference_contributions": contributions,
    }


def _checkpoint_replay(run):
    minimum = inf
    improvements = replacements = zeros = 0
    first_zero = best_epoch = None
    for epoch, (loss, _) in enumerate(run.history, 1):
        if loss < minimum:
            improvements += 1
        elif loss == minimum:
            replacements += 1
        if loss <= minimum:
            minimum, best_epoch = loss, epoch
        if loss == 0:
            zeros += 1
            if first_zero is None:
                first_zero = epoch
    require(
        best_epoch == run.best_epoch and minimum == run.best_training_loss,
        f"Checkpoint replay disagrees with validated summary for seed {run.seed}",
    )
    return {
        "run_identifier": run.seed,
        "strict_improvements": improvements,
        "equal_minimum_loss_replacements": replacements,
        "zero_loss_epochs": zeros,
        "first_zero_loss_epoch": first_zero,
        "replayed_best_epoch": best_epoch,
    }


def _ranks(values):
    ranks = [0.0] * len(values)
    indices = sorted(range(len(values)), key=values.__getitem__)
    position = 1
    for _, tied in groupby(indices, key=values.__getitem__):
        members = list(tied)
        rank = position + (len(members) - 1) / 2
        for index in members:
            ranks[index] = rank
        position += len(members)
    return ranks


def _spearman(rows, x, y):
    pairs = [
        (row[x], row[y]) for row in rows if row[x] is not None and row[y] is not None
    ]
    result = {"n": len(pairs), "spearman_rho": None, "unavailable_reason": None}
    if len(pairs) < 2:
        result["unavailable_reason"] = "insufficient paired observations"
    else:
        xs, ys = zip(*pairs, strict=True)
        if len(set(xs)) == 1 or len(set(ys)) == 1:
            result["unavailable_reason"] = "constant variable"
        else:
            result["spearman_rho"] = correlation(_ranks(xs), _ranks(ys))
    return result


def training_dynamics(groups, reproduced_runs):
    regimes, associations, checkpoint = {}, {}, {}
    for key, group in groups.items():
        rows = group["rows"]
        regimes[key] = {}
        for label, members in (
            (
                "short",
                [row for row in rows if row["stopping_epoch"] < SHORT_RUN_EPOCHS],
            ),
            (
                "long",
                [row for row in rows if row["stopping_epoch"] >= SHORT_RUN_EPOCHS],
            ),
        ):
            regimes[key][label] = {
                "n": len(members),
                "available": bool(members),
                "run_identifier_type": group["run_identifier_type"],
                "run_identifiers": [member["run_identifier"] for member in members],
                "run_metrics": _describe_rows(members),
            }
        associations[key] = [
            {"x": x, "y": y, **_spearman(rows, x, y)}
            for x in ("stopping_epoch", "best_training_loss")
            for y in ("accuracy_pct", "test_cross_entropy")
        ]
        if group["provenance_category"] == "reproduced":
            architecture = group["architecture"]
            replayed = [
                _checkpoint_replay(run) for run in reproduced_runs[architecture]
            ]
            totals = {
                metric: sum(record[metric] for record in replayed)
                for metric in (
                    "strict_improvements",
                    "equal_minimum_loss_replacements",
                    "zero_loss_epochs",
                )
            }
            checkpoint[key] = {
                "run_identifier_type": group["run_identifier_type"],
                "runs": replayed,
                "totals": totals,
                "runs_attaining_zero_loss": sum(
                    row["first_zero_loss_epoch"] is not None for row in replayed
                ),
                "equal_replacement_difference_vs_historical_audit": (
                    totals["equal_minimum_loss_replacements"]
                    - CHECKPOINT_AUDIT["equal_minimum_loss_replacements"][architecture]
                ),
            }
    return {
        "regime_threshold_epochs": SHORT_RUN_EPOCHS,
        "regime_definition": "Short < threshold, long >= threshold; retrospective",
        "regimes": regimes,
        "rank_associations": associations,
        "rank_method": "Spearman correlation of average ranks for exact ties; descriptive",
        "checkpoint_rule": (
            "Exact loss <= running minimum, including ties. The first epoch is a "
            "strict improvement from infinity."
        ),
        "reproduced_checkpoint_replay": checkpoint,
        "historical_checkpoint_audit": CHECKPOINT_AUDIT,
    }
