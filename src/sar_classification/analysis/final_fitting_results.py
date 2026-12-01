"""Descriptive and matched-seed results for a validated final fitting study."""

from ..data.opensarship import OPENSARSHIP_CLASSES
from .ablation_report import _number, _table
from .statistics import CLASS_METRICS, describe

FIT_UNITS = {
    "completed_epochs": "epochs",
    "checkpoint_epoch": "epochs",
    "optimizer_updates": "updates",
    "processed_observations": "observations",
    "checkpoint_optimizer_updates": "updates",
    "checkpoint_processed_observations": "observations",
    "training_seconds": "seconds",
    "total_fitting_seconds": "seconds",
    "attempt_seconds": "seconds",
    "checkpoint_bytes": "bytes",
}
VALIDATION_TIMES = {
    "epoch_validation_seconds": "seconds",
    "selected_validation_seconds": "seconds",
}
SCORES = {
    "unweighted_cross_entropy": "cross_entropy",
    "accuracy_pct": "percent",
    "macro_f1": "proportion",
    "balanced_accuracy": "proportion",
}
CLASS_UNITS = {
    "support": "samples",
    "correct": "predictions",
    **dict.fromkeys(CLASS_METRICS, "proportion"),
}


def score_units(prefix, class_metrics=CLASS_UNITS):
    return {
        **{f"{prefix}.{name}": unit for name, unit in SCORES.items()},
        **{
            f"{prefix}.per_class.{label}.{metric}": unit
            for label in OPENSARSHIP_CLASSES
            for metric, unit in class_metrics.items()
        },
    }


def _value(run, field):
    value = run
    for part in field.split("."):
        if value is None:
            return None
        value = value[part]
    return value


def _describe(values, unit):
    stats = describe(values, unit)
    return {**stats, "undefined": len(values) - stats["n"]}


def summarize(validated):
    """Use sample SD and retain each B-minus-A difference in the study seed order."""
    test = validated.scope == "post_evaluation"
    group_units = FIT_UNITS | VALIDATION_TIMES | score_units("selected_validation")
    test_units = score_units("test", dict.fromkeys(CLASS_METRICS, "proportion"))
    paired_units = dict(FIT_UNITS)
    del paired_units["checkpoint_epoch"]
    if test:
        group_units |= score_units("test") | {"test_scoring_seconds": "seconds"}
        paired_units |= test_units
    groups = []
    for (strategy, candidate), runs in validated.groups.items():
        groups.append(
            {
                "strategy": strategy,
                "candidate_id": candidate,
                "architecture": next(iter(runs.values()))["architecture"],
                "seeds": list(validated.study.seeds),
                "metrics": {
                    key: _describe([_value(run, key) for run in runs.values()], unit)
                    for key, unit in group_units.items()
                },
            }
        )

    pairs, paired = [], []
    for candidate in validated.study.record["models"]:
        a, b = (validated.groups[arm, candidate] for arm in ("A", "B"))
        architecture = next(iter(a.values()))["architecture"]
        metrics = {}
        for key, unit in paired_units.items():
            classification = unit in {"percent", "proportion"}
            difference_unit = "percentage_points" if classification else unit
            differences = []
            for seed in validated.study.seeds:
                earlier, later = _value(a[seed], key), _value(b[seed], key)
                delta = (
                    (later - earlier)
                    if earlier is not None and later is not None
                    else None
                )
                if delta is not None and unit == "proportion":
                    delta *= 100
                differences.append(delta)
                pairs.append(
                    {
                        "candidate_id": candidate,
                        "architecture": architecture,
                        "seed": seed,
                        "attempt_a": a[seed]["attempt"],
                        "attempt_b": b[seed]["attempt"],
                        "metric": key,
                        "value_unit": unit,
                        "a": earlier,
                        "b": later,
                        "b_minus_a": delta,
                        "difference_unit": difference_unit,
                    }
                )
            metrics[key] = _describe(differences, difference_unit)
        paired.append(
            {
                "candidate_id": candidate,
                "architecture": architecture,
                "seeds": list(validated.study.seeds),
                "metrics": metrics,
            }
        )
    return groups, pairs, paired


def flatten_run(row, *, test):
    """Expand metrics for CSV while keeping their structured form in per-run JSON."""
    flat = {
        key: value
        for key, value in row.items()
        if key not in {"selected_validation", "test"}
    }
    fields = score_units("selected_validation")
    if test:
        fields |= score_units("test")
    else:
        del flat["test_scoring_seconds"]
    for phase in ("selected_validation", "test") if test else ("selected_validation",):
        fields |= dict.fromkeys(
            f"{phase}.{key}"
            for key in (
                "correct_predictions",
                "expected_samples",
                "processed_samples",
                "cross_entropy_numerator",
                "cross_entropy_denominator",
            )
        )
    return flat | {name: _value(row, name) for name in fields}


def _statistics_table(metrics):
    return _table(
        (
            "Metric",
            "Unit",
            "Defined",
            "Undefined",
            "Mean",
            "Sample SD",
            "Median",
            "Min",
            "Max",
        ),
        (
            (
                field.replace("_", " "),
                stats["unit"].replace("_", " "),
                stats["n"],
                stats["undefined"],
                *(
                    _number(stats[key])
                    for key in ("mean", "sample_sd", "median", "minimum", "maximum")
                ),
            )
            for field, stats in metrics.items()
        ),
    )


def render_report(validated, groups, paired, figures):
    provenance = validated.provenance
    lines = [
        "# Final fitting study analysis",
        "",
        f"Study **{provenance['study_id']}** ({validated.scope.replace('_', ' ')}).",
        (
            f"Verified {provenance['verified_fitting_artifacts']} registered fitting artifacts "
            f"across {sum(len(group) for group in validated.groups.values())} completed runs."
        ),
        "",
        "## Fitting and comparison definitions",
        "",
        (
            "- Strategy A updates and observations are derived from validated epoch coverage and "
            "batch size. Checkpoint effort ends at the selected epoch and total effort ends at stopping."
        ),
        (
            "- Strategy B records successful Adam steps and processed observations directly. Its "
            "terminal checkpoint and total fitting budgets coincide."
        ),
        (
            "- Training duration sums recorded fitting work. Strategy A records epoch validation "
            "and selected-checkpoint validation separately. The protocols have different total "
            "fitting clock boundaries. Attempt duration covers the campaign subprocess and its "
            "supervisor checks."
        ),
        (
            "- Each comparison pairs the same seed within an architecture. Strategy B uses more "
            "fitting samples and a fixed optimization budget. The protocols also differ in validation "
            "scoring and checkpoint selection, so the comparison cannot isolate a causal effect of "
            "fitting-set size. Shared seeds can produce different optimization trajectories."
        ),
        (
            f"- The {len(validated.study.seeds)} matched seeds per architecture provide descriptive "
            "evidence. Sample SD uses n − 1 and describes variation across recorded seeds."
        ),
        (
            "- Undefined metrics and inapplicable validation fields are null in JSON and empty in CSV. "
            "A paired difference is undefined when either seed value is undefined."
        ),
        "",
        "## Checkpoint identities and fitting effort",
        "",
        *_table(
            (
                "Candidate",
                "Strategy",
                "Seed",
                "Attempt",
                "Role",
                "Epoch",
                "Total epochs",
                "Checkpoint updates",
                "Total updates",
                "Bytes",
                "SHA-256",
            ),
            (
                (
                    run["candidate_id"],
                    run["strategy"],
                    run["seed"],
                    run["attempt"],
                    run["checkpoint_role"],
                    run["checkpoint_epoch"],
                    run["completed_epochs"],
                    run["checkpoint_optimizer_updates"],
                    run["optimizer_updates"],
                    run["checkpoint_bytes"],
                    f"`{run['checkpoint_sha256']}`",
                )
                for group in validated.groups.values()
                for run in group.values()
            ),
        ),
    ]
    if validated.scope == "post_evaluation":
        lines.extend(
            (
                "",
                f"Verified {provenance['verified_evaluation_artifacts']} evaluation artifacts.",
                "The same ordered identifiers and true labels occur in every test evaluation.",
                (
                    "Classification metrics were reconstructed from prediction rows. CE was checked "
                    "against its recorded numerator and denominator. Exact CE reconstruction requires "
                    "logits. File integrity and internal agreement alone cannot establish the authenticity "
                    "of inference or of the independent test inputs."
                ),
            )
        )
    for group in groups:
        lines.extend(
            (
                "",
                f"## {group['candidate_id']} · Strategy {group['strategy']}",
                "",
                *_statistics_table(group["metrics"]),
            )
        )
    for group in paired:
        lines.extend(
            (
                "",
                f"## {group['candidate_id']} · Matched B minus A",
                "",
                *_statistics_table(group["metrics"]),
            )
        )
    lines.extend(
        (
            "",
            (
                "Per-seed values and differences are in `paired_differences.csv`. "
                "Classification differences use percentage points and CE differences use "
                "original loss units. Full-precision run records are in `per_run.json`."
            ),
        )
    )
    if figures:
        lines.extend(
            ("", "Figures show individual seeds. SVG and PNG files are in `figures/`.")
        )
    return "\n".join(lines) + "\n"
