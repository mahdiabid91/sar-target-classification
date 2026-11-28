"""Render the scientific report from validated ablation records."""

from .ablation_provenance import ARMS
from .ablation_results import PERFORMANCE_DISPLAY

_CLASSES = ("cargo", "bulk_carrier", "container_ship")
_CLASS_METRICS = ("precision", "recall", "f1")


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def _number(value, digits=3, *, signed=False):
    if value is None:
        return "undefined"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _mean_sd(record, scale=1, digits=3):
    mean, sd = record["mean"], record["sample_sd"]
    if mean is None:
        return "undefined"
    return (
        f"{mean * scale:.{digits}f} ± {sd * scale:.{digits}f}"
        if sd is not None
        else f"{mean * scale:.{digits}f} (n={record['n']})"
    )


def _arm_tables(runs, stats):
    lines = []
    for architecture, arms in ARMS.items():
        lines += [
            f"### {architecture}",
            "",
            *_table(
                (
                    "Arm",
                    *(label for _, label, _ in PERFORMANCE_DISPLAY),
                    "Selected epoch",
                    "Stopping epoch",
                    "Total fitting s/run",
                ),
                (
                    [
                        arm,
                        *(
                            _mean_sd(stats["arms"][architecture][arm][key], scale)
                            for key, _, scale in PERFORMANCE_DISPLAY
                        ),
                        *(
                            _mean_sd(stats["arms"][architecture][arm][key], digits=1)
                            for key in (
                                "selected_epoch",
                                "stopping_epoch",
                                "total_fitting_seconds",
                            )
                        ),
                    ]
                    for arm in arms
                ),
            ),
            "",
            *_table(
                (
                    "Arm",
                    "Seed",
                    "Selected epoch",
                    "Diagnostic min epoch",
                    "Stop epoch",
                    "Fitting CE at selection",
                    "Validation CE",
                    "Diagnostic min CE",
                    "Accuracy (%)",
                    "Macro F1 (%)",
                    "Balanced accuracy (%)",
                    "Updates",
                    "Total fitting s",
                ),
                (
                    [
                        row["arm"],
                        row["seed"],
                        row["selected_epoch"],
                        row["diagnostic_minimum_epoch"],
                        row["stopping_epoch"],
                        _number(row["selected_fitting_ce"]),
                        _number(row["validation_ce"]),
                        _number(row["diagnostic_minimum_validation_ce"]),
                        _number(row["validation_accuracy_pct"], 2),
                        _number(100 * row["validation_macro_f1_proportion"], 2),
                        _number(
                            100 * row["validation_balanced_accuracy_proportion"], 2
                        ),
                        row["optimizer_updates"],
                        _number(row["total_fitting_seconds"], 2),
                    ]
                    for run in runs
                    if (row := run.row)["architecture"] == architecture
                ),
            ),
            "",
        ]
    return lines


def _contrast_tables(paired):
    headers = (
        "Comparison",
        "Δ CE",
        "Δ accuracy (pp)",
        "Δ macro F1 (pp)",
        "Δ balanced accuracy (pp)",
        "Δ Cargo recall (pp)",
        "Total fitting time reduction (%)",
        "Update reduction (%)",
    )
    parts = []
    for key, title in (
        ("adjacent", "Adjacent arms"),
        ("cross_architecture", "Matching CNN and CNN-LSTM protocols"),
    ):
        rows = []
        for record in paired[key]:
            first, last = record["earlier"], record["later"]
            label = (
                f"{record['architecture']} {first} → {last}"
                if key == "adjacent"
                else f"{first} → {last}, arm {record['arm']}"
            )
            rows.append(
                [
                    label,
                    *(
                        _number(record["differences"][metric]["mean"], signed=True)
                        for metric in (
                            *[field for field, _, _ in PERFORMANCE_DISPLAY],
                            "validation_cargo_recall_proportion",
                        )
                    ),
                    *(
                        _number(
                            record["aggregate_costs"][cost][
                                "reduction_from_aggregate_costs_pct"
                            ],
                            2,
                            signed=True,
                        )
                        for cost in ("total_fitting_seconds", "optimizer_updates")
                    ),
                ]
            )
        parts += [f"### {title}", "", *_table(headers, rows), ""]
    return parts


def _class_table(stats):
    return _table(
        (
            "Model",
            "Arm",
            "Class",
            "Precision (%)",
            "Recall (%)",
            "F1 (%)",
            "Support/run",
            "Mean correct",
        ),
        (
            [
                architecture,
                arm,
                label,
                *(
                    _mean_sd(metrics[f"validation_{slug}_{metric}_proportion"], 100, 2)
                    for metric in _CLASS_METRICS
                ),
                metrics[f"validation_{slug}_support"]["mean"],
                _number(metrics[f"validation_{slug}_correct"]["mean"], 2),
            ]
            for architecture, arms in stats["arms"].items()
            for arm, metrics in arms.items()
            for slug, label in zip(_CLASSES, stats["class_order"], strict=True)
        ),
    )


def _trajectory_tables(matched):
    strictness = []
    for architecture, record in matched["strictness"].items():
        pairs = list(record["pairs"].values())
        strictness.append(
            [
                architecture,
                sum(pair["matched_epochs"] for pair in pairs),
                sum(sum(pair["exact_loss_ties"]) for pair in pairs),
                *(
                    sum(pair[key] for pair in pairs)
                    for key in (
                        "exact_scientific_history_agreement",
                        "identical_checkpoint_selection",
                        "selected_validation_predictions_byte_identical",
                        "checkpoint_file_sha256_equal",
                    )
                ),
            ]
        )
    monitor = []
    for architecture, record in matched["monitor"].items():
        for seed, pair in record["pairs"].items():
            comparison = pair["validation_selection_vs_training_controlled_diagnostic"]
            monitor.append(
                [
                    f"{architecture} {record['earlier']} → V",
                    seed,
                    pair["common_lr_prefix_epochs"],
                    (pair["first_effective_learning_rate_divergence"] or {}).get(
                        "epoch", "—"
                    ),
                    len(
                        (pair["reporting_only_fitting_accuracy"] or {}).get(
                            "historical_float32_vs_integer_counts_epochs", []
                        )
                    ),
                    ", ".join(pair["unexpected_prefix_differences"]) or "None",
                    f"{comparison['diagnostic_epoch']} / {comparison['v_selected_epoch']}",
                    "yes" if comparison["same_selected_checkpoint_ce"] else "no",
                ]
            )
    return [
        *_table(
            (
                "Model",
                "Overlapping epochs",
                "Exact ties",
                "Exact histories / 3",
                "Same selection / 3",
                "Identical prediction bytes / 3",
                "Equal file hashes / 3",
            ),
            strictness,
        ),
        "",
        (
            "The H/S comparison includes controller state and every epoch's validation record. "
            "Checkpoint file hashes describe serialized bytes. The offline analyzer left checkpoint tensors unopened."
        ),
        "",
        *_table(
            (
                "Monitor contrast",
                "Seed",
                "Common LR prefix",
                "First different LR epoch",
                "CNN reporting-only accuracy differences",
                "Unexpected prefix fields",
                "Diagnostic / V epoch",
                "Same validation CE",
            ),
            monitor,
        ),
        "",
        (
            "Prefix comparisons exclude controller state and timings. For CNN they identify exact "
            "float32 versus integer-count fitting accuracy differences using the recorded counts. "
            "The trajectory JSON records the first exact difference for each scientific field."
        ),
    ]


def _dynamics_table(runs):
    rows = []
    for architecture, arms in ARMS.items():
        for arm in arms:
            group = [
                run
                for run in runs
                if (run.row["architecture"], run.row["arm"]) == (architecture, arm)
            ]
            rows.append(
                [
                    architecture,
                    arm,
                    sum(
                        len(run.dynamics["strict_improvement_epochs"]) for run in group
                    ),
                    sum(run.row["exact_loss_tie_count"] for run in group),
                    sum(
                        run.row["equal_loss_checkpoint_replacement_count"]
                        for run in group
                    ),
                    sum(run.row["patience_reset_count"] for run in group),
                    sum(run.row["lr_reduction_count"] for run in group),
                    sum(run.row["zero_loss_epoch_count"] for run in group),
                    sum(
                        run.dynamics["diagnostic_minimum_is_selected_epoch"]
                        for run in group
                    ),
                    group[0].dynamics["fitting_accounting"][
                        "first_epoch_processed_samples"
                    ],
                    group[0].dynamics["fitting_accounting"][
                        "first_epoch_objective_denominator"
                    ],
                ]
            )
    return _table(
        (
            "Model",
            "Arm",
            "Strict improvements",
            "Ties",
            "Tie replacements",
            "Patience resets",
            "LR reductions",
            "Zero monitored epochs",
            "Selected diagnostic minima / 3",
            "Processed/epoch",
            "Objective denominator",
        ),
        rows,
    )


def render_report(runs, stats, paired, matched, provenance):
    totals = stats["totals"]
    config_statuses = [
        check["status"]
        for campaign in provenance["campaigns"]
        for check in campaign["configuration_blobs"].values()
    ]
    verified = config_statuses.count("verified")
    source = provenance["frozen_fitting_provenance"]
    phases = source["inputs"]
    explicit_test = provenance["explicit_test_evaluation_artifacts"]["present"]
    lines = [
        "# Controlled OpenSARShip ablation",
        "",
        (
            f"The study includes {len(provenance['campaigns'])} campaigns and {totals['runs']} completed runs "
            f"at matched seeds {', '.join(map(str, stats['seeds']))}. "
            f"All arms use the same ordered fitting ({phases['fitting']['samples']} images) and validation "
            f"({phases['validation']['samples']} images) partitions. "
            f"Class counts in model order are {phases['fitting']['class_counts']} and "
            f"{phases['validation']['class_counts']}, respectively."
        ),
        "",
        (
            f"The fitting revision is `{source['git']['commit']}` and the recorded image is "
            f"`{source['docker_image_id']}`. The recorded runtime, partition and dataset fingerprints agree "
            "across arms. "
            f"The offline validator verified {provenance['registered_artifact_fingerprints_verified']} "
            f"registered run artifacts and {verified}/{len(config_statuses)} frozen Git config blobs. "
            f"All {len(provenance['verified_configuration_differences'])} adjacent configuration differences "
            "match the frozen protocol. See `provenance.json` for the verification status of each config."
        ),
        "",
        (
            f"Explicit test evaluation artifacts were {'found' if explicit_test else 'absent'} in the "
            "campaign path inventory. This inventory alone cannot rule out historical access outside the artifact record."
        ),
        "",
        "## Validation results",
        "",
        (
            "Arm summaries are mean ± sample SD across three seeds. Selected-checkpoint scores use "
            "unweighted validation CE. Proportions are displayed as percentages in the tables."
        ),
        "",
        *_arm_tables(runs, stats),
        "## Paired changes",
        "",
        (
            "Differences are later minus earlier, paired by seed. Classification changes use percentage "
            "points (pp). Positive cost reductions are computed from the ratio of summed costs. "
            "The paired JSON includes each seed, sample SD, and relative CE changes with a positive baseline."
        ),
        "",
        *_contrast_tables(paired),
        (
            "The cross-architecture rows compare models with different dimensions and parameter counts. "
            "The contrast therefore includes those differences."
        ),
        "",
        "## Per-class validation",
        "",
        (
            "The class statistics summarize individual seed scores. Precision is undefined when a model "
            "makes zero predictions for a class. Cargo recall is shown in the paired table."
        ),
        "",
        *_class_table(stats),
        "",
        "## Training dynamics and coverage",
        "",
        (
            "Controller event counts are summed across seeds. Fitting CE was accumulated during "
            "optimization. The diagnostic minimum is the earliest epoch at the lowest recorded validation "
            "CE. A separate checkpoint exists only for the monitor-selected epoch. The final fitting epoch "
            "records when optimization ended."
        ),
        "",
        *_dynamics_table(runs),
        "",
        "## Matched trajectories",
        "",
        *_trajectory_tables(matched),
        "",
        (
            "Matching histories support agreement in recorded optimization behavior. Verification of "
            "unretained intermediate weights would require those checkpoint tensors."
        ),
        "",
        "## Computational totals",
        "",
        *_table(
            (
                "Model",
                "Runs",
                "Early stops",
                "Epochs",
                "Derived updates",
                "Processed observations",
                "Training s",
                "Epoch validation s",
                "Selected validation s",
                "Total fitting s",
            ),
            (
                [
                    architecture,
                    row["runs"],
                    row["stopping_reasons"].get("early_stopping", 0),
                    row["stopping_epoch"],
                    row["optimizer_updates"],
                    row["processed_fitting_observations"],
                    *(
                        _number(row[key], 2)
                        for key in (
                            "training_seconds",
                            "epoch_validation_seconds",
                            "selected_validation_seconds",
                            "total_fitting_seconds",
                        )
                    ),
                ]
                for architecture, row in {
                    **stats["totals_by_architecture"],
                    "All": totals,
                }.items()
            ),
        ),
        "",
        (
            "Updates are derived as one per processed batch. Total fitting wall time includes setup, "
            "both phases of validation, and artifact work."
        ),
    ]
    figures = provenance["output_schema"]["figures"]
    if figures:
        lines += ["", "## Figures", ""]
        for svg, png in zip(figures[::2], figures[1::2], strict=True):
            label = (
                svg.split("/")[-1].removesuffix(".svg").replace("_", " ").capitalize()
            )
            lines.append(f"- {label} ([SVG]({svg}), [PNG]({png}))")
        lines += [
            "",
            (
                "Confusion panels show the mean of true-class-normalized seed matrices. All three seeds "
                "score the same 135 images, so the panels summarize repeated fits on a shared validation set."
            ),
        ]
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        (
            "- Three matched seeds provide a descriptive comparison. The arms are cumulative and the "
            "design lacks the combinations needed to estimate interactions in a full factorial study."
        ),
        "- Acquisition scenes overlap across the image-level split. Vessel-level leakage remains unresolved.",
        (
            "- H/S/I/B use their actual training-selected checkpoints. V/W use validation CE for selection, "
            "so their scores describe performance conditional on this validation partition."
        ),
        (
            "- I → B changes fitting coverage and loss and accuracy accounting together. Moving to V changes "
            "checkpoint selection, learning-rate decisions and stopping together. CNN S → V also changes "
            "reporting-only fitting accuracy arithmetic. The resulting optimization budgets differ across arms."
        ),
        (
            "- Cross-entropy and classification metrics can move in different directions. CE alone cannot "
            "establish calibration quality."
        ),
        "- The study provides no independent test performance.",
        "",
    ]
    return "\n".join(lines)
