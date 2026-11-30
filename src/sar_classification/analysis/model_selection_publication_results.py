"""Descriptive cross-stage statistics and checks of production findings."""

from collections import Counter
from math import fsum, isclose

from ..training.corrected_artifacts import require
from .ablation_results import METRIC_UNITS, _delta_unit, _difference
from .statistics import describe

CE = "validation_ce"
ACCURACY = "validation_accuracy_pct"
F1 = "validation_macro_f1_proportion"
BALANCED_ACCURACY = "validation_balanced_accuracy_proportion"
CARGO_RECALL = "validation_cargo_recall_proportion"
CARGO_PRECISION = "validation_cargo_precision_proportion"
TOTAL_TIME = "total_fitting_seconds"
EPOCH_TIME = "fitting_seconds_per_epoch"
_BUDGET_FIELDS = {
    "epochs": "stopping_epoch",
    "optimizer_updates": "optimizer_updates",
    "processed_fitting_observations": "processed_fitting_observations",
    "training_seconds": "training_seconds",
    "epoch_validation_seconds": "epoch_validation_seconds",
    "selected_validation_seconds": "selected_validation_seconds",
    TOTAL_TIME: TOTAL_TIME,
}


def combination_label(record):
    return f"{record['candidate_id']}-{'V' if record['objective'] == 'unweighted' else 'W'}"


def combination_statistics(replay):
    return {
        combination_label(item): item
        for item in replay.results["candidate_statistics"]["combinations"]
    }


def cross_stage_comparison(screening, confirmation):
    """Compare stage means from disjoint seed sets for every shortlisted V arm."""
    earlier = combination_statistics(screening)
    combinations = []
    for label, after in combination_statistics(confirmation).items():
        if after["objective"] != "unweighted":
            continue
        before = earlier[label]
        require(
            not set(before["seeds"]) & set(after["seeds"]),
            "Cross-stage descriptive comparisons require disjoint seeds",
        )
        metrics = {}
        for key, unit in METRIC_UNITS.items():
            screen = before["metrics"][key]
            confirm = after["metrics"][key]
            metrics[key] = {
                "screening": screen,
                "confirmation": confirm,
                "mean_difference": _difference(screen["mean"], confirm["mean"], unit),
                "difference_unit": _delta_unit(unit),
            }
        combinations.append(
            {
                "candidate_id": after["candidate_id"],
                "family": after["family"],
                "objective": after["objective"],
                "screening_seeds": before["seeds"],
                "confirmation_seeds": after["seeds"],
                "metrics": metrics,
            }
        )
    return {
        "signed_difference": "confirmation mean minus screening mean",
        "comparison": "Descriptive comparison of disjoint fitting seeds on reused validation images",
        "combinations": combinations,
    }


def cross_stage_rows(comparison):
    for item in comparison["combinations"]:
        for metric, record in item["metrics"].items():
            yield {
                "candidate_id": item["candidate_id"],
                "family": item["family"],
                "metric": metric,
                "unit": record["screening"]["unit"],
                "sample_sd_unit": record["screening"]["sample_sd_unit"],
                **{
                    f"{stage}_{key}": record[stage][key]
                    for stage in ("screening", "confirmation")
                    for key in ("n", "mean", "sample_sd")
                },
                "mean_difference": record["mean_difference"],
                "difference_unit": record["difference_unit"],
            }


def _budget(rows):
    epochs = [row["stopping_epoch"] for row in rows]
    costs = {
        output: (fsum if METRIC_UNITS[key] == "seconds" else sum)(
            row[key] for row in rows
        )
        for output, key in _BUDGET_FIELDS.items()
    }
    return {
        "fits": len(rows),
        **costs,
        "pooled_fitting_seconds_per_epoch": costs[TOTAL_TIME] / costs["epochs"],
        "stopping_reason_counts": dict(
            sorted(Counter(row["stopping_reason"] for row in rows).items())
        ),
        "selected_epoch": describe((row["selected_epoch"] for row in rows), "epochs"),
        "stopping_epoch": describe(epochs, "epochs"),
        "stopping_minus_selected_epoch": describe(
            (row["stopping_epoch"] - row["selected_epoch"] for row in rows), "epochs"
        ),
        "exact_monitored_loss_ties": sum(row["exact_loss_tie_count"] for row in rows),
    }


def computational_budgets(screening, confirmation):
    return {
        "timing_scope": "Summed recorded fitting durations in seconds, excluding inter-run and campaign overhead",
        "screening": _budget(screening.rows),
        "confirmation": _budget(confirmation.rows),
        "combined": _budget(screening.rows + confirmation.rows),
    }


def _mean_changes(baseline, comparison):
    return {
        key: {
            "difference": _difference(
                baseline[key]["mean"], comparison[key]["mean"], METRIC_UNITS[key]
            ),
            "unit": _delta_unit(METRIC_UNITS[key]),
        }
        for key in (
            CE,
            ACCURACY,
            F1,
            BALANCED_ACCURACY,
            CARGO_RECALL,
            TOTAL_TIME,
            EPOCH_TIME,
        )
    }


def _check_budgets(budgets):
    for stage, expected in {
        "screening": (32, 1223, 20791, 657974, 707.4900650992058),
        "confirmation": (36, 1370, 23290, 737060, 1098.474866332719),
        "combined": (68, 2593, 44081, 1395034, 1805.9649314319248),
    }.items():
        observed = budgets[stage]
        keys = ("fits", "epochs", "optimizer_updates", "processed_fitting_observations")
        require(
            tuple(observed[key] for key in keys) == expected[:4]
            and isclose(observed[TOTAL_TIME], expected[4], rel_tol=0, abs_tol=1e-9),
            f"Unexpected {stage} computational budget",
        )
    record = budgets["confirmation"]
    lag, stop = record["stopping_minus_selected_epoch"], record["stopping_epoch"]
    require(
        isclose(record["training_seconds"], 937.2097278493457, rel_tol=0, abs_tol=1e-9)
        and lag["minimum"] == lag["maximum"] == 15
        and (stop["minimum"], stop["maximum"]) == (29, 54)
        and record["exact_monitored_loss_ties"] == 0,
        "Unexpected confirmation training time, stopping lag, stopping range or ties",
    )


def verify_findings(screening, confirmation, budgets):
    """Check the production findings against the replay, then return their evidence."""
    screen = combination_statistics(screening)
    confirm = combination_statistics(confirmation)
    results = confirmation.results
    decisions = results["selection_decisions"]["families"]
    eligible = {
        family: [combination_label(record) for record in decision["ce_eligible"]]
        for family, decision in decisions.items()
    }
    selected = {
        family: combination_label(decision["selected"])
        for family, decision in decisions.items()
    }
    require(
        eligible == {"CNN": ["C1-V", "C1-W", "C2-V"], "CNN-LSTM": ["L0-V"]}
        and selected == {"CNN": "C2-V", "CNN-LSTM": "L0-V"}
        and all(
            confirm["C2-V"]["metrics"][F1]["mean"]
            > confirm[label]["metrics"][F1]["mean"]
            for label in ("C1-V", "C1-W")
        ),
        "Unexpected primary confirmation decisions",
    )
    complexity = results["candidate_complexity"]["candidates"]
    reductions = {
        key: 100 * (1 - complexity["C2"][key] / complexity["C0"][key])
        for key in ("trainable_parameters", "macs_per_image")
    }
    c2 = _mean_changes(confirm["C0-V"]["metrics"], confirm["C2-V"]["metrics"])
    require(
        round(reductions["trainable_parameters"], 2) == 62.95
        and round(reductions["macs_per_image"], 2) == 64.00
        and c2[CE]["difference"] < 0 < c2[ACCURACY]["difference"]
        and all(
            c2[key]["difference"] < 0 for key in (F1, BALANCED_ACCURACY, CARGO_RECALL)
        ),
        "Unexpected C2-V versus C0-V comparison",
    )
    l0, l5 = (confirm[label]["metrics"] for label in ("L0-V", "L5-V"))
    l5_changes = _mean_changes(l0, l5)
    l5_ce_by_seed = {
        seed: value - l0[CE]["values_by_seed"][seed]
        for seed, value in l5[CE]["values_by_seed"].items()
    }
    l5_screening_ce = (
        screen["L5-V"]["metrics"][CE]["mean"] - screen["L0-V"]["metrics"][CE]["mean"]
    )
    require(
        l5_screening_ce < 0
        and all(l5_changes[key]["difference"] > 0 for key in (CE, ACCURACY, F1))
        and all(value > 0 for value in l5_ce_by_seed.values())
        and l5_changes[TOTAL_TIME]["difference"] < 0
        and l5_changes[EPOCH_TIME]["difference"] < 0,
        "Unexpected L5-V versus L0-V comparison",
    )
    weighting = {
        item["candidate_id"]: {
            key: item["differences"][key] for key in (CE, F1, CARGO_RECALL)
        }
        for item in results["paired_objective_contrasts"]["paired_architectures"]
    }
    counts = {
        key: sum(records[key]["mean"] > 0 for records in weighting.values())
        for key in (CE, F1, CARGO_RECALL)
    }
    require(
        counts == {CE: 5, F1: 5, CARGO_RECALL: 6}
        and all(value > 0 for value in weighting["C2"][F1]["values_by_seed"].values()),
        "Unexpected weighting effects",
    )
    precision = confirm["C1-V"]["metrics"][CARGO_PRECISION]
    undefined = [
        seed for seed, value in precision["values_by_seed"].items() if value is None
    ]
    require(
        undefined == ["49"] and precision["n"] == 2,
        "Unexpected undefined C1-V Cargo precision",
    )
    frontiers = {
        family: [combination_label(point) for point in points]
        for family, points in results["pareto_frontier"]["families"].items()
    }
    require(
        frontiers
        == {"CNN": ["C1-W", "C2-V", "C2-W"], "CNN-LSTM": ["L0-V", "L0-W", "L5-V"]},
        "Unexpected confirmation Pareto frontiers",
    )
    sensitivity = {
        f"{item['ce_tolerance']:.3f}": {
            family: combination_label(decision["selected"])
            for family, decision in item["families"].items()
        }
        for item in results["sensitivity_analysis"]["hypothetical_decisions"]
    }
    require(
        sensitivity
        == {
            "0.000": {"CNN": "C1-W", "CNN-LSTM": "L0-V"},
            "0.005": {"CNN": "C1-W", "CNN-LSTM": "L0-V"},
            "0.010": selected,
            "0.020": {"CNN": "C2-W", "CNN-LSTM": "L0-W"},
        },
        "Unexpected CE tolerance sensitivity",
    )
    _check_budgets(budgets)
    return {
        "primary_ce_eligible": eligible,
        "selected": selected,
        "c2_vs_c0_complexity_reductions_percent": reductions,
        "c2_v_minus_c0_v_confirmation": c2,
        "l5_v_minus_l0_v_confirmation": l5_changes,
        "l5_v_minus_l0_v_screening_mean_validation_ce": l5_screening_ce,
        "l5_v_minus_l0_v_confirmation_ce_by_seed": l5_ce_by_seed,
        "weighting_architectures_with_increased_means": counts,
        "c2_weighting_macro_f1": weighting["C2"][F1],
        "c1_v_cargo_precision": precision,
        "confirmation_pareto_frontiers": frontiers,
        "confirmation_ce_tolerance_sensitivity": sensitivity,
    }
