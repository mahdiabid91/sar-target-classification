"""Descriptive statistics for a campaign and its historical reference."""

from statistics import mean, median, stdev

SHORT_RUN_EPOCHS = 300
RUN_METRICS = {
    "stopping_epoch": "epochs",
    "best_epoch": "epochs",
    "best_training_loss": "cross_entropy",
    "training_seconds": "seconds",
    "correct": "predictions",
    "accuracy_pct": "percent",
    "test_cross_entropy": "cross_entropy",
    "macro_precision": "proportion",
    "macro_f1": "proportion",
    "balanced_accuracy": "proportion",
}
CLASS_METRICS = ("precision", "recall", "f1")
HISTORICAL_TRAINING_METRICS = {
    "best_epoch": RUN_METRICS["best_epoch"],
    "best_training_loss": RUN_METRICS["best_training_loss"],
    "training_seconds": RUN_METRICS["training_seconds"],
    "best_train_accuracy_pct": "percent",
    "final_train_accuracy_pct": "percent",
}


def describe(values, unit):
    """Include the number of defined observations and use sample SD (n - 1)."""
    values = [value for value in values if value is not None]
    return {
        "unit": unit,
        "n": len(values),
        "mean": mean(values) if values else None,
        "sample_sd": stdev(values) if len(values) > 1 else None,
        "sample_sd_unit": "percentage_points" if unit == "percent" else unit,
        "median": median(values) if values else None,
        "minimum": min(values, default=None),
        "maximum": max(values, default=None),
    }


def select_representative(runs):
    seed_order = sorted(runs, key=lambda run: run.seed)
    # Integer correct counts give the same ordering as accuracy on the common test set.
    ranked = sorted(seed_order, key=lambda run: run.correct)
    return ranked[len(ranked) // 2]


def historical_observations(reference):
    samples = sum(reference["test_class_support"].values())
    return [
        {**run, "accuracy_pct": 100 * run["correct"] / samples}
        for run in reference["runs"]
    ]


def _run_statistics(runs, metrics):
    return {
        key: describe((getattr(run, key) for run in runs), RUN_METRICS[key])
        for key in metrics
    }


def aggregate(runs, reference):
    epochs = sum(run.stopping_epoch for run in runs)
    seconds = sum(run.training_seconds for run in runs)
    groups = {
        "short": [run for run in runs if run.stopping_epoch < SHORT_RUN_EPOCHS],
        "long": [run for run in runs if run.stopping_epoch >= SHORT_RUN_EPOCHS],
    }
    return {
        "schema_version": 1,
        "dataset": reference["dataset"],
        "architecture": reference["architecture"],
        "experiments": len(runs),
        "successful_attempts": len(runs),
        "stopping_reason_counts": {
            reason: sum(run.stopping_reason == reason for run in runs)
            for reason in sorted({run.stopping_reason for run in runs})
        },
        "total_epochs": epochs,
        "total_training_seconds": seconds,
        "pooled_seconds_per_epoch": seconds / epochs,
        "per_run_seconds_per_epoch": describe(
            (run.training_seconds / run.stopping_epoch for run in runs),
            "seconds_per_epoch",
        ),
        "run_metrics": _run_statistics(runs, RUN_METRICS),
        "test_samples": sum(reference["test_class_support"].values()),
        "class_order": reference["class_order"],
        "per_class": {
            label: {
                "support": reference["test_class_support"][label],
                **{
                    key: describe(
                        (run.per_class[label][key] for run in runs), "proportion"
                    )
                    for key in CLASS_METRICS
                },
            }
            for label in reference["class_order"]
        },
        "exploratory_training_duration_groups": {
            "threshold_epochs": SHORT_RUN_EPOCHS,
            "definition": "Short < threshold; long >= threshold. Retrospective and descriptive.",
            **{
                group: {
                    "seeds": [run.seed for run in members],
                    "run_metrics": _run_statistics(members, RUN_METRICS),
                }
                for group, members in groups.items()
            },
        },
    }


def historical_comparison(runs, reference, historical):
    accuracy = describe((run["accuracy_pct"] for run in historical), "percent")
    reproduced = describe((run.accuracy_pct for run in runs), "percent")
    durations = [run.get("training_seconds") for run in historical]
    return {
        "schema_version": 1,
        "historical_provenance": reference["provenance"],
        "historical_runs": historical,
        "historical_accuracy_pct": accuracy,
        "reproduced_accuracy_pct": reproduced,
        "accuracy_difference_percentage_points": {
            key: reproduced[key] - accuracy[key] for key in ("mean", "median")
        },
        "historical_stopping_epoch": describe(
            (run["stopping_epoch"] for run in historical), "epochs"
        ),
        "historical_total_epochs": sum(run["stopping_epoch"] for run in historical),
        "historical_training_accuracy_samples": reference.get(
            "training_accuracy_samples"
        ),
        **{
            f"historical_{key}": describe((run.get(key) for run in historical), unit)
            for key, unit in HISTORICAL_TRAINING_METRICS.items()
        },
        "historical_total_training_seconds": (
            None if None in durations else sum(durations)
        ),
        "reproduced_total_epochs": sum(run.stopping_epoch for run in runs),
    }


def representative_summary(runs, reference, historical, run):
    old = reference["representative"]
    observed = reference["campaign"]["numpy_selection_observation"]
    median_rank = len(runs) // 2
    return {
        "schema_version": 1,
        "selection": {
            "method": "Stable ascending sort by test correct count after ordering by seed; select index n // 2.",
            "zero_based_index": median_rank,
            "seeds_tied_at_selected_accuracy": sorted(
                other.seed for other in runs if other.correct == run.correct
            ),
            "prior_numpy_observation": observed,
            "matches_prior_numpy_seed": None
            if observed is None
            else run.seed == observed["observed_seed"],
            "purpose": "Descriptive reporting of a test-ranked experiment.",
        },
        "historical": {**old, **historical[old["run"] - 1], "samples": run.samples},
        "reproduced": {
            "seed": run.seed,
            "attempt": run.attempt,
            "stopping_reason": run.stopping_reason,
            "samples": run.samples,
            **{key: getattr(run, key) for key in RUN_METRICS},
            "class_order": reference["class_order"],
            "confusion_matrix": run.confusion_matrix,
            "per_class": run.per_class,
        },
    }
