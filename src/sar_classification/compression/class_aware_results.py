"""Matched objective and width contrasts on the fixed development split."""

from collections import defaultdict
from statistics import mean

from ..analysis.statistics import describe
from ..training.corrected_artifacts import require
from .class_aware_plan import RULES
from .pruning_plan import key
from .pruning_results import (
    contrast,
    exact_rates,
    qualification_checks,
    rates,
    subtract,
)
from .structured_pruning import FOLLOWUP, SEEDS


def statistics(rows):
    units = {
        "ce": "cross_entropy",
        "epoch": "epochs",
        "training_seconds": "seconds",
        "total_fitting_seconds": "seconds",
        "bytes": "bytes",
        "parameters": "parameters",
        "macs": "macs_per_image",
    }
    return {
        m: describe(
            [r.get(m) for r in rows],
            units.get(m, "images" if m.endswith("_tp") else "percentage_points"),
        )
        for m in sorted(set().union(*(r.keys() for r in rows)))
    }


def seed_contrasts(observations):
    pairs = {}

    def direct(name, after, before):
        a, b = (observations.get(i) for i in (after, before))
        result = contrast(a["record"] if a else None, b["record"] if b else None)
        if result:
            result["transitions"] = [
                list(row)
                for row in zip(
                    a["record"]["identifiers"],
                    a["record"]["targets"],
                    b["record"]["predictions"],
                    a["record"]["predictions"],
                    strict=True,
                )
            ]
        pairs[name] = {
            "after": after,
            "before": before,
            "provenance": [a and a["provenance"], b and b["provenance"]],
            "campaigns": sorted(
                {row["provenance"]["campaign"] for row in (a, b) if row}
            ),
            **(result or {"delta": None, "reason": "missing or invalid constituent"}),
        }
        return name

    def interaction(name, left, right):
        a, b = pairs[left], pairs[right]
        delta = subtract(a["delta"], b["delta"]) if a["delta"] and b["delta"] else None
        pairs[name] = {
            "after_pair": left,
            "before_pair": right,
            "provenance": [a["provenance"], b["provenance"]],
            "campaigns": sorted(set(a["campaigns"] + b["campaigns"])),
            "delta": delta,
            **({"reason": "missing or invalid constituent"} if delta is None else {}),
        }

    for p in ("Control", "P12.5", "P25"):
        direct(f"weighting/{p}", p + "-W", p + "-V")
    for obj in ("V", "W"):
        control = direct(f"control_minus_original/{obj}", "Control-" + obj, "original")
        direct(f"intensity/{obj}", "P12.5-" + obj, "P25-" + obj)
        for p in ("P12.5", "P25"):
            arm = p + "-" + obj
            if obj == "V":
                direct("raw_minus_original/" + p, "raw-" + p, "original")
            gain = direct("tuned_minus_raw/" + arm, arm, "raw-" + p)
            direct("tuned_minus_original/" + arm, arm, "original")
            direct("tuned_minus_control/" + arm, arm, "Control-" + obj)
            interaction("difference_of_gains/" + arm, gain, control)
    for p in ("P12.5", "P25"):
        interaction("weighting_by_pruning/" + p, "weighting/" + p, "weighting/Control")
    interaction("difference_in_weighting_effect", "weighting/P12.5", "weighting/P25")
    return pairs


def aggregate(plan, canonical, imports, completed, failures, attempts):
    observations, contrasts, candidates, selection = {}, {}, {}, {}
    obs_stats, pair_stats = defaultdict(list), defaultdict(list)
    for family in ("C2", "L0"):
        eligible = []
        for seed in SEEDS:
            group = key(family, seed)
            rows = {}

            for level in ("Control", "P12.5", "P25"):
                v = f"{family}-{level}-V"
                raw = canonical[key(v, seed)]
                name = "original" if level == "Control" else "raw-" + level
                hist = imports.get(key(v, seed))
                origin = (
                    {
                        "campaign": hist["campaign"],
                        "run": hist["run"],
                        "seal": hist["receipt"],
                    }
                    if hist
                    else {
                        "campaign": plan["study"],
                        "capture": plan["raw"][key(v, seed)],
                    }
                )
                rows[name] = {"record": raw, "provenance": origin}
                if level == "Control":
                    rows[name]["source_checkpoint"] = plan["sources"][group]
                for obj in ("V", "W"):
                    arm = f"{family}-{level}-{obj}"
                    k = key(arm, seed)
                    item = imports.get(k) or completed.get(k)
                    if item:
                        imported = k in imports
                        provenance = (
                            {
                                "campaign": item["campaign"],
                                "run": item["run"],
                                "import": plan["imports"][k],
                            }
                            if imported
                            else {
                                "campaign": plan["study"],
                                "run": k,
                                "completion_sha256": item["completion_sha256"],
                            }
                        )
                        counts = FOLLOWUP[arm].counts
                        rows[level + "-" + obj] = {
                            "record": item["tuned"],
                            "provenance": provenance,
                            "checkpoint": item["checkpoint"],
                            "training_seconds": item["training_seconds"],
                            "total_fitting_seconds": (
                                item["summary"] if imported else item
                            )["total_fitting_seconds"],
                            "parameters": counts[1],
                            "macs": counts[2],
                        }
            observations[group] = rows
            contrasts[group] = seed_contrasts(rows)
            for name, row in rows.items():
                values = rates(row["record"])
                if "checkpoint" in row:
                    values.update(
                        {
                            k: row[k]
                            for k in (
                                "training_seconds",
                                "total_fitting_seconds",
                                "parameters",
                                "macs",
                            )
                        }
                    )
                    values.update({k: row["checkpoint"][k] for k in ("epoch", "bytes")})
                obs_stats[f"{family}/{name}"].append(values)
            for name, row in contrasts[group].items():
                pair_stats[f"{family}/{name}"].append(row["delta"] or {})
        for tie, suffix in enumerate(RULES["tie_order"]):
            arm = f"{family}-{suffix}"
            matched, exact, checkpoints, missing, invalid = {}, [], [], [], []
            for s in SEEDS:
                group = key(family, s)
                rows = observations[group]
                if suffix not in rows:
                    (
                        invalid
                        if failures.get(key(arm, s), {}).get("status") == "invalid"
                        else missing
                    ).append(s)
                    continue
                pair = contrasts[group]["tuned_minus_original/" + suffix]
                matched[str(s)] = {"tuned_minus_original": pair}
                exact.append(
                    subtract(
                        exact_rates(rows[suffix]["record"]),
                        exact_rates(rows["original"]["record"]),
                    )
                )
                checkpoints.append(
                    {
                        "checkpoint": rows[suffix]["checkpoint"],
                        "provenance": rows[suffix]["provenance"],
                    }
                )
            counts = FOLLOWUP[arm].counts
            checks = qualification_checks(
                exact,
                matched,
                arm in plan["structural_verification"]["arms"],
                counts,
                FOLLOWUP[family + "-Control-V"].counts,
            )
            status = (
                "invalid"
                if invalid
                else "incomplete"
                if missing
                else "qualified"
                if all(checks.values())
                else "negative"
            )
            candidates[arm] = {
                "status": status,
                "checks": checks,
                "missing_seeds": missing,
                "invalid_seeds": invalid,
                "paired_groups": [key(family, int(s)) for s in matched],
                "checkpoints": checkpoints,
            }
            if suffix == "P25-V":
                require(
                    all(
                        imports[key(arm, s)]["original_qualification"]
                        == {"status": status, "checks": checks}
                        for s in SEEDS
                    ),
                    "Imported P25-V qualification differs from definitive original",
                )
            if status == "qualified":
                records = [
                    observations[key(family, s)][suffix]["record"] for s in SEEDS
                ]
                eligible.append(
                    (
                        counts[2],
                        counts[1],
                        -mean(exact_rates(r)["macro_f1"] for r in records),
                        mean(r["metrics"]["unweighted_cross_entropy"] for r in records),
                        tie,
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
    pending = sorted(plan["runs"].keys() - completed.keys() - imports.keys())
    return {
        "schema_version": 2,
        "study": plan["study"],
        "complete": not pending
        and not failures
        and len(imports) == 20
        and len(completed) == 40
        and {key(e["arm"], e["seed"]) for e in attempts if e["status"] == "completed"}
        == completed.keys(),
        "imports": len(imports),
        "new_fits": len(completed),
        "attempts": attempts,
        "charged_epochs": 8 * len(attempts),
        "charged_updates": 136 * len(attempts),
        "observations": observations,
        "contrasts": contrasts,
        "observation_statistics": {k: statistics(v) for k, v in obs_stats.items()},
        "contrast_statistics": {k: statistics(v) for k, v in pair_stats.items()},
        "undefined_precision": "No predicted examples for this class in at least one constituent.",
        "candidates": candidates,
        "selection": selection,
        "dynamic_int8": {"C2": "C2-DYN-LIN", "L0": "L0-DYN-LIN"},
        "pending": pending,
        "failures": failures,
    }
