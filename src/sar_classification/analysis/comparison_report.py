"""Render the main scientific results from the structured comparison outputs."""


def _number(value, spec=".3f"):
    return "Unavailable" if value is None else format(value, spec)


def _table(headers, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def _group_label(key):
    category, architecture = key.split("_", 1)
    return f"{category.title()} {architecture}"


def _overview(groups):
    rows = []
    for key, group in groups.items():
        accuracy = group["run_metrics"]["accuracy_pct"]
        epochs = group["run_metrics"]["stopping_epoch"]
        loss = group["run_metrics"]["best_training_loss"]
        rows.append(
            [
                _group_label(key),
                str(group["experiments"]),
                *(
                    _number(accuracy[field])
                    for field in ("mean", "median", "sample_sd")
                ),
                f"{accuracy['minimum']:.3f}–{accuracy['maximum']:.3f}",
                _number(epochs["median"], ".0f"),
                _number(loss["median"], ".4g"),
            ]
        )
    return _table(
        [
            "Group",
            "Runs",
            "Mean accuracy (%)",
            "Median (%)",
            "Sample SD (pp)",
            "Range (%)",
            "Median epochs",
            "Median min. training CE",
        ],
        rows,
    )


def _fidelity(comparison):
    rows = []
    for architecture, result in comparison.items():
        differences = result["metric_differences"]
        accuracy = differences["accuracy_pct"]
        rows.append(
            [
                architecture,
                *(
                    _number(accuracy[key], "+.3f")
                    for key in ("mean", "median", "sample_sd")
                ),
                _number(differences["stopping_epoch"]["median"], "+.0f"),
                _number(differences["best_training_loss"]["median"], "+.4g"),
            ]
        )
    return _table(
        [
            "Architecture",
            "Δ mean accuracy (pp)",
            "Δ median accuracy (pp)",
            "Δ sample SD (pp)",
            "Δ median epochs",
            "Δ median minimum training CE",
        ],
        rows,
    )


def _efficiency(groups, ratios):
    group_table = _table(
        ["Group", "Total epochs", "Training (s)", "Pooled s/epoch", "Parameters"],
        [
            [
                _group_label(key),
                f"{group['efficiency']['total_epochs']:,}",
                f"{group['efficiency']['total_training_seconds']:,.3f}",
                f"{group['efficiency']['pooled_seconds_per_epoch']:.4f}",
                f"{group['efficiency']['trainable_parameters']:,}",
            ]
            for key, group in groups.items()
        ],
    )
    ratio_table = _table(
        [
            "Environment",
            "Epoch ratio",
            "Pooled s/epoch ratio",
            "Duration ratio",
            "Epoch reduction (%)",
            "Duration reduction (%)",
            "Parameter reduction (%)",
        ],
        [
            [
                record["environment_scope"],
                *(
                    _number(record[field])
                    for field in (
                        "cnn_to_hybrid_epoch_count_ratio",
                        "cnn_to_hybrid_pooled_seconds_per_epoch_ratio",
                        "cnn_to_hybrid_total_duration_ratio",
                        "epoch_count_reduction_pct",
                        "training_duration_reduction_pct",
                        "parameter_reduction_pct",
                    )
                ),
            ]
            for record in ratios.values()
        ],
    )
    return "\n\n".join(
        (
            group_table,
            (
                "Within each environment the CNN-to-hybrid epoch ratio multiplied by the "
                "pooled seconds-per-epoch ratio equals the total duration ratio. The calculation uses unrounded totals."
            ),
            ratio_table,
            "Historical timing. " + ratios["historical"]["timing_boundary"],
            "Modern timing. " + ratios["reproduced"]["timing_boundary"],
        )
    )


def _representatives(groups):
    return _table(
        [
            "Group",
            "Identifier",
            "Correct",
            "Accuracy (%)",
            "Test CE",
            "Best training CE",
            "Best epoch",
            "Stopping epoch",
            "Training (s)",
            "Macro F1",
            "Balanced accuracy",
        ],
        [
            [
                _group_label(key),
                f"{'Run' if row['provenance_category'] == 'historical' else 'Seed'} {row['run_identifier']}",
                f"{row['correct']}/{row['samples']}",
                _number(row["accuracy_pct"]),
                _number(row["test_cross_entropy"], ".6f"),
                _number(row["best_training_loss"], ".4g"),
                str(row["best_epoch"]),
                str(row["stopping_epoch"]),
                _number(row["training_seconds"]),
                _number(row["macro_f1"]),
                _number(row["balanced_accuracy"]),
            ]
            for key, row in groups.items()
        ],
    )


def _class_comparison(stats):
    groups = stats["groups"]
    cnn, hybrid = (
        groups["reproduced_TraditionalCNN"],
        groups["reproduced_HybridCNNLSTM"],
    )
    compare = stats["reproduced_class_comparison"]
    metrics = (
        ("test_cross_entropy", "Test CE"),
        ("macro_precision", "Macro precision"),
        ("macro_f1", "Macro F1"),
        ("balanced_accuracy", "Balanced accuracy"),
    )
    overall = _table(
        ["Metric", "CNN mean", "Hybrid mean", "Δ hybrid − CNN", "Δ unit"],
        [
            [
                label,
                _number(cnn["run_metrics"][key]["mean"]),
                _number(hybrid["run_metrics"][key]["mean"]),
                _number(compare["run_metric_differences"][key]["mean"], "+.3f"),
                "CE" if key == "test_cross_entropy" else "pp",
            ]
            for key, label in metrics
        ],
    )
    by_class = _table(
        [
            "Class",
            "Test support",
            "Δ mean precision (pp)",
            "Δ mean recall (pp)",
            "Δ mean F1 (pp)",
        ],
        [
            [
                label,
                str(stats["test_class_support"][label]),
                *(
                    _number(values[metric]["mean"], "+.3f")
                    for metric in ("precision", "recall", "f1")
                ),
            ]
            for label, values in compare["per_class_differences"].items()
        ],
    )
    drivers = compare["macro_mean_difference_contributions"]
    observations = []
    for metric, name in (
        ("macro_f1", "macro F1"),
        ("balanced_accuracy", "balanced accuracy"),
    ):
        driver = drivers[metric]
        label = driver["largest_absolute_contributors"][0]
        contribution = driver["class_contribution_percentage_points"][label]
        observations.append(
            f"{label} had the largest absolute contribution to the mean {name} difference ({contribution:+.3f} pp)."
        )
    return "\n\n".join((overall, by_class, " ".join(observations)))


def _dynamics(dynamics):
    regime_table = _table(
        [
            "Group",
            "Short runs",
            "Short mean accuracy (%)",
            "Long runs",
            "Long mean accuracy (%)",
        ],
        [
            [
                _group_label(key),
                str(row["short"]["n"]),
                _number(row["short"]["run_metrics"]["accuracy_pct"]["mean"]),
                str(row["long"]["n"]),
                _number(row["long"]["run_metrics"]["accuracy_pct"]["mean"]),
            ]
            for key, row in dynamics["regimes"].items()
        ],
    )
    audit = dynamics["historical_checkpoint_audit"]["equal_minimum_loss_replacements"]
    replay_table = _table(
        [
            "Architecture",
            "Strict improvements",
            "Equal replacements",
            "Zero-loss epochs",
            "Runs with zero loss",
            "Historical equal replacements (audit)",
        ],
        [
            [
                key.split("_", 1)[1],
                *(
                    str(row["totals"][metric])
                    for metric in (
                        "strict_improvements",
                        "equal_minimum_loss_replacements",
                        "zero_loss_epochs",
                    )
                ),
                str(row["runs_attaining_zero_loss"]),
                str(audit[key.split("_", 1)[1]]),
            ]
            for key, row in dynamics["reproduced_checkpoint_replay"].items()
        ],
    )
    rank_table = _table(
        [
            "Group",
            "Epoch vs accuracy",
            "Epoch vs test CE",
            "Min. training CE vs accuracy",
            "Min. training CE vs test CE",
        ],
        [
            [
                _group_label(key),
                *(
                    _number(record["spearman_rho"], "+.3f")
                    if record["unavailable_reason"] is None
                    else record["unavailable_reason"].capitalize()
                    for record in records
                ),
            ]
            for key, records in dynamics["rank_associations"].items()
        ],
    )
    return "\n\n".join(
        (
            f"Short runs completed fewer than {dynamics['regime_threshold_epochs']} epochs. The retrospective threshold assigns all other runs to the long regime.",
            regime_table,
            "Checkpoint replay uses exact recorded loss. The historical totals come from the prior documented audit.",
            replay_table,
            "Spearman correlations use average ranks for exact ties. They describe within-group associations on the fixed test set.",
            rank_table,
        )
    )


def render_report(stats, representatives, dynamics, provenance):
    groups = stats["groups"]
    device_notes = []
    for model, source in provenance["sources"].items():
        train = source["training_environment"]["device"]
        evaluation = source["evaluation_environment"]["device"]
        device_notes.append(
            f"{model} used `{train}` for training and `{evaluation}` for evaluation."
        )
    sections = (
        "# OpenSARShip four-way comparison",
        "## Test accuracy and training",
        _overview(groups),
        "The four groups each summarize 15 runs. Changes below are reproduced minus historical. Sample SD uses the run count minus one.",
        _fidelity(stats["reproduction_fidelity"]),
        "## Computational efficiency",
        _efficiency(groups, stats["architecture_efficiency"]),
        " ".join(device_notes),
        "## Representative experiments",
        _representatives(representatives["groups"]),
        "Historical confusion counts were recovered from notebook output, which records test CE to six decimals. Reproduced counts were reconstructed from saved predictions. The representative JSON includes both counts and true-row-normalized matrices, plus class metrics.",
        "## Reproduced class-level performance",
        _class_comparison(stats),
        "Bulk Carrier contributes 105 of the 169 test images, so aggregate accuracy is especially sensitive to its recall. Macro F1 and balanced accuracy weight the three classes equally.",
        "## Exploratory training dynamics",
        _dynamics(dynamics),
        "## Limitations",
        (
            "- The historical image-level split shares acquisition scenes across training and test. "
            "Vessel-level independence and content duplication remain unverified. "
            "Generalization to unseen scenes remains untested.\n"
            "- The original RNG seeds and states are unknown. Historical run numbers and reproduction "
            "seeds have no verified correspondence. Exact full-duration repeatability remains unestablished.\n"
            "- Each reproduced evaluation reuses the same 169 images. The distributions summarize variation "
            "across training runs on this fixed set. Matching historical supports alone leaves per-sample "
            "historical equivalence unverified.\n"
            "- Test-ranked representatives serve descriptive reporting only. The full historical per-run "
            "test CE and class metrics are unavailable. Saved hard predictions provide confusion counts, "
            "while test CE comes from the evaluation report. Test CE alone cannot establish calibration.\n"
            "- The reproduced evaluation devices differ. Hardware, software and timing boundaries limit "
            "historical-to-modern runtime comparisons. Convolution widths, kernel sizes, dense layers, "
            "recurrent components, dropout and batch-tail handling differ. The comparison contains no isolated "
            "LSTM ablation.\n"
            "- Accuracy differences and rank associations are descriptive. Formal statistical equivalence, "
            "significance and causal effects remain unestablished."
        ),
    )
    return "\n\n".join(sections) + "\n"
