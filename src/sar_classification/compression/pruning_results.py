"""Offline matched validation comparisons and five-seed pruning selection."""

from fractions import Fraction
from statistics import mean

from ..analysis.statistics import describe
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..training.corrected_artifacts import require
from .pruning_plan import key
from .structured_pruning import COUNTS, SEEDS

MINORITY = ("Cargo", "Container Ship")
CONTRASTS = (
    "raw_minus_original",
    "tuned_minus_raw",
    "control_minus_original",
    "tuned_minus_control",
    "difference_of_gains",
    "tuned_minus_original",
)


def rates(obs):
    m = obs["metrics"]
    values = {
        "accuracy_pp": m["accuracy_pct"],
        "macro_f1_pp": m["macro_f1"] * 100,
        "balanced_accuracy_pp": m["balanced_accuracy"] * 100,
        "ce": m["unweighted_cross_entropy"],
    }
    for name, row in m["per_class"].items():
        values[f"{name}_tp"] = row["correct"]
        for metric in ("precision", "recall", "f1"):
            values[f"{name}_{metric}_pp"] = (
                None if row[metric] is None else row[metric] * 100
            )
    return values


def subtract(after, before):
    return {
        k: None if a is None or before[k] is None else a - before[k]
        for k, a in after.items()
    }


def contrast(after, before):
    if after is None or before is None:
        return None
    require(
        after["identifiers"] == before["identifiers"]
        and after["targets"] == before["targets"],
        "Mismatched paired validation rows",
    )
    changes = {name: {"lost": [], "gained": []} for name in OPENSARSHIP_CLASSES}
    for i, t, a, b in zip(
        after["identifiers"],
        after["targets"],
        after["predictions"],
        before["predictions"],
        strict=True,
    ):
        if (a == t) != (b == t):
            changes[OPENSARSHIP_CLASSES[t]]["gained" if a == t else "lost"].append(i)
    return {
        "delta": subtract(rates(after), rates(before)),
        "correct_transitions": changes,
    }


def exact_rates(obs):
    matrix = obs["metrics"]["confusion_matrix"]
    recalls, f1s = [], []
    for i, row in enumerate(matrix):
        tp = row[i]
        recalls.append(Fraction(tp, sum(row)))
        f1s.append(Fraction(2 * tp, sum(row) + sum(r[i] for r in matrix)))
    return {
        "macro_f1": mean(f1s),
        "balanced_accuracy": mean(recalls),
        "Cargo_f1": f1s[0],
        "Container Ship_f1": f1s[2],
    }


def qualification_checks(exact, paired, structural, counts, full):
    complete = len(exact) == len(SEEDS)
    checks = {
        "five_valid_pairs": complete,
        "strict_reload_and_input_replay": complete,
        "structural_verification": structural,
        "fewer_parameters": counts[1] < full[1],
        "fewer_macs": counts[2] < full[2],
    }
    for metric, limit in (
        ("macro_f1", -1),
        ("balanced_accuracy", -1),
        ("Cargo_f1", -2),
        ("Container Ship_f1", -2),
    ):
        checks[f"mean_{metric}"] = (
            mean(d[metric] for d in exact) * 100 >= limit if complete else None
        )
    for name in MINORITY:
        checks[f"each_seed_{name}_tp"] = (
            all(
                row["tuned_minus_original"]["delta"][f"{name}_tp"] >= -1
                for row in paired.values()
            )
            if complete
            else None
        )
    return checks


def aggregate(plan, originals, completed, failures, attempts, partial=None):
    candidates, selection = {}, {}
    partial = partial or {}
    observations = {
        k: {"original_fp32": v, "source_checkpoint": plan["sources"][k]}
        for k, v in originals.items()
    }
    for k, data in partial.items():
        observations[k] = {"epoch_zero": data}
    for k, item in completed.items():
        control = k.split("/")[0].endswith("-Control")
        observations[k] = {
            "epoch_zero" if control else "immediately_pruned": item["raw"],
            "unpruned_control" if control else "fine_tuned_pruned": item["tuned"],
            "checkpoint": item["checkpoint"],
            "training_seconds": item["training_seconds"],
        }
    for family in ("C2", "L0"):
        eligible = []
        for level in ("P25", "P50"):
            arm = f"{family}-{level}"
            paired, exact, checkpoints = {}, [], []
            missing, invalid = [], []
            for seed in SEEDS:
                k = key(arm, seed)
                original = originals.get(key(family, seed))
                item = completed.get(k, {})
                raw, tuned = item.get("raw", partial.get(k)), item.get("tuned")
                control = completed.get(key(f"{family}-Control", seed), {}).get("tuned")
                row = {
                    name: contrast(a, b)
                    for name, a, b in (
                        ("raw_minus_original", raw, original),
                        ("tuned_minus_raw", tuned, raw),
                        ("control_minus_original", control, original),
                        ("tuned_minus_control", tuned, control),
                        ("tuned_minus_original", tuned, original),
                    )
                }
                row["difference_of_gains"] = None
                if row["tuned_minus_raw"] and row["control_minus_original"]:
                    row["difference_of_gains"] = {
                        "delta": subtract(
                            row["tuned_minus_raw"]["delta"],
                            row["control_minus_original"]["delta"],
                        )
                    }
                paired[str(seed)] = row
                if tuned is not None and original is not None:
                    exact.append(subtract(exact_rates(tuned), exact_rates(original)))
                    checkpoints.append(item["checkpoint"])
                elif any(
                    failures.get(i, {}).get("status") == "invalid"
                    for i in (k, key(family, seed))
                ):
                    invalid.append(seed)
                else:
                    missing.append(seed)
            statistics = {}
            for name in CONTRASTS:
                deltas = [
                    row[name]["delta"]
                    for row in paired.values()
                    if row[name] is not None
                ]
                statistics[name] = {
                    m: describe(
                        [d[m] for d in deltas],
                        "cross_entropy"
                        if m == "ce"
                        else "images"
                        if m.endswith("_tp")
                        else "percentage_points",
                    )
                    for m in (deltas[0] if deltas else {})
                }
            checks = qualification_checks(
                exact,
                paired,
                arm in plan["structural_verification"]["arms"],
                COUNTS[arm],
                COUNTS[f"{family}-Control"],
            )
            outcome = (
                "invalid"
                if invalid
                else "incomplete"
                if missing
                else "qualified"
                if all(checks.values())
                else "negative"
            )
            candidates[arm] = {
                "status": outcome,
                "checks": checks,
                "invalid_seeds": invalid,
                "missing_seeds": missing,
                "paired": paired,
                "statistics": statistics,
                "checkpoints": checkpoints,
            }
            if outcome == "qualified":
                scores = [completed[key(arm, s)]["tuned"]["metrics"] for s in SEEDS]
                eligible.append(
                    (
                        COUNTS[arm][2],
                        COUNTS[arm][1],
                        -mean(m["macro_f1"] for m in scores),
                        mean(m["unweighted_cross_entropy"] for m in scores),
                        level != "P25",
                        arm,
                    )
                )
        winner = min(eligible)[-1] if eligible else f"{family}-FP32"
        selection[family] = {
            "candidate": winner,
            "checkpoints": candidates[winner]["checkpoints"]
            if eligible
            else [plan["sources"][key(family, s)] for s in SEEDS],
        }
    return {
        "schema_version": 1,
        "observations": observations,
        "candidates": candidates,
        "selection": selection,
        "attempts": attempts,
        "failures": failures,
        "completed_runs": len(completed),
        "pending": [
            k for k in plan["runs"] if k not in completed and k not in failures
        ],
    }


def summary(report):
    lines = [
        "# OpenSARShip structured pruning",
        "",
        f"{report['completed_runs']} of 30 runs have verified selected checkpoints.",
        "",
        "| Candidate | Outcome | Mean paired macro-F1 (pp) | Failed checks |",
        "| --- | --- | ---: | --- |",
    ]
    for arm, row in report["candidates"].items():
        value = (
            row["statistics"]["tuned_minus_original"].get("macro_f1_pp", {}).get("mean")
        )
        disp = "—" if value is None else f"{value:.4f}"
        failed = ", ".join(k for k, v in row["checks"].items() if v is False) or "—"
        lines.append(f"| {arm} | {row['status']} | {disp} | {failed} |")
    lines.extend(["", "Family selections from the available verified evidence", ""])
    lines.extend(
        f"- {f} uses {r['candidate']}." for f, r in report["selection"].items()
    )
    if report["failures"] or report["pending"]:
        lines += [
            "",
            f"{len(report['failures'])} invalid or interrupted records and {len(report['pending'])} pending runs.",
        ]
    return "\n".join(lines) + "\n"
