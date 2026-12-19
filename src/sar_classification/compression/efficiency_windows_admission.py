"""Windows admission outcomes from sealed replays (no execution, no I/O).

Each of the 50 admission workers (25 model-seeds at 1 and 4 threads) replays all 135
validation images untimed under the primary schedule (32, 32, 32, 32, 7) and the
singleton schedule (135 x 1). This module checks each replay's internal
consistency and derives the four failure classes of the frozen protocol:

* **hard**: a primary-schedule compatibility failure of any model at the
  registered 4-thread configuration (the platform campaign stops before timing);
* **configuration-specific**: a primary-schedule compatibility failure at 1 thread
  (the model cannot be selected in the 1-thread profiles or in storage; a failing
  reference leaves the 1-thread decisions of its architecture unmade);
* **profile-specific predictive**: a frozen singleton predicate fails for a
  candidate at one configuration (single-image profile at that configuration and
  storage only);
* **missing evidence**: admission evidence absent after the retry cap (at 4 threads
  the campaign is incomplete; at 1 thread the architecture's 1-thread profiles
  stay undecided).

Compatibility compares against the registered Windows reference record: rows,
ordered predictions where the record stores rows (seed-57 C2-DYN-LIN and L0-DYN-LIN
compare confusion and CE only), the confusion matrix and unweighted CE within
1e-6. Fresh C2-FP32 replays are also compared with the combined-campaign capture.

Singleton predicates are the original frozen ones, unchanged: the standalone
INT8 ``dynamic_pilot.qualification`` over the ``campaign_results`` five-seed
aggregation (floating ``1e-12`` tolerance) and the class-aware ``exact_rates`` /
``qualification_checks`` (exact fractions, through
``efficiency_admission.singleton_eligibility``). The historical Windows singleton
records are compared with the fresh 4-thread singleton replays descriptively.
"""

import math

from . import efficiency_matrix as matrix
from . import efficiency_windows_matrix as windows
from .campaign_results import _statistics
from .dynamic_pilot import _MINORITY, metric_deltas, qualification
from .efficiency_admission import CE_TOLERANCE, check_replay, singleton_eligibility

PROFILES = ("single_image", "batch_throughput")


def profile_name(profile, threads):
    return f"{profile}/threads-{threads}"


def runtime_profiles():
    return [profile_name(p, t) for t in windows.THREADS for p in PROFILES]


def compatibility(capture, reference):
    """Primary-schedule compatibility against one registered Windows record."""
    observed = capture["metrics"]["unweighted_cross_entropy"]
    registered = reference["unweighted_cross_entropy"]
    checks = {
        "rows": capture["identifiers"] == reference["identifiers"]
        and capture["targets"] == reference["targets"],
        "predictions": capture["predictions"] == reference["predictions"]
        if reference["row_predictions"]
        else None,
        "confusion_matrix": capture["metrics"]["confusion_matrix"]
        == reference["confusion_matrix"],
        "cross_entropy": math.isclose(
            observed, registered, rel_tol=CE_TOLERANCE, abs_tol=CE_TOLERANCE
        ),
    }
    return {
        "checks": checks,
        "granularity": "rows" if reference["row_predictions"] else "confusion_and_ce",
        "compatible": all(v is not False for v in checks.values()),
        "cross_entropy": {"observed": observed, "registered": registered},
    }


def descriptive_singleton(capture, historical):
    """Fresh 4-thread singleton replay against the historical Windows singleton."""
    rows = historical["row_predictions"]
    differing = (
        sum(a != b for a, b in zip(capture["predictions"], historical["predictions"]))
        if rows
        else None
    )
    return {
        "granularity": "rows" if rows else "confusion_and_ce",
        "differing_predictions": differing,
        "confusion_equal": capture["metrics"]["confusion_matrix"]
        == historical["confusion_matrix"],
        "cross_entropy": {
            "fresh": capture["metrics"]["unweighted_cross_entropy"],
            "historical": historical["unweighted_cross_entropy"],
            "absolute_difference": abs(
                capture["metrics"]["unweighted_cross_entropy"]
                - historical["unweighted_cross_entropy"]
            ),
        },
        "descriptive": "Does not determine eligibility",
    }


def int8_singleton(candidate, singles, inherited):
    """Standalone INT8 predicates on matched singleton replays at one configuration.

    The schedule-dependent predicates use the original five-seed aggregation of
    ``campaign_results`` (means of the rate deltas; minimum true-positive delta)
    and ``dynamic_pilot.qualification`` with its original 1e-12 tolerance. The
    strictly-smaller archive and the restricted reload are schedule-independent
    and inherited unchanged from the registered qualification.
    """
    reference = windows.REFERENCES[candidate[:2]]
    rows, missing = [], []
    for seed in matrix.SEEDS:
        a, b = singles.get((candidate, seed)), singles.get((reference, seed))
        if a is None or b is None:
            missing.append(seed)
            continue
        rows.append(
            {"deltas_vs_matched_fp32": {"1": metric_deltas(a["metrics"], b["metrics"])}}
        )
    if missing:
        return {"status": "missing", "missing_seeds": missing, "eligible": None}
    summary = _statistics(rows, "1")
    checks = qualification(
        {
            **{k: summary[k]["mean"] for k in ("balanced_accuracy", "macro_f1")},
            "per_class": {
                c: {
                    "f1": summary["per_class"][c]["f1"]["mean"],
                    "correct": summary["per_class"][c]["correct"]["minimum"],
                }
                for c in _MINORITY
            },
        },
        int(inherited["smaller_archive"] is True),
        inherited["restricted_reload"] is True,
    )
    return {
        "status": "evaluated",
        "checks": checks,
        "eligible": all(checks.values()),
        "inherited": {
            k: inherited[k] for k in ("smaller_archive", "restricted_reload")
        },
        "means": {
            "macro_f1": summary["macro_f1"]["mean"],
            "balanced_accuracy": summary["balanced_accuracy"]["mean"],
            **{f"{c} F1": summary["per_class"][c]["f1"]["mean"] for c in _MINORITY},
            **{
                f"{c} minimum TP delta": summary["per_class"][c]["correct"]["minimum"]
                for c in _MINORITY
            },
        },
    }


def check_record(record, phase):
    for name, schedule in matrix.ADMISSION_SCHEDULES.items():
        check_replay(record[name], phase, schedule, record["binding"])


def outcomes(plan, workers, exhausted=()):
    """Sealed admission outcome from validated Windows admission records.

    ``workers`` maps ``(model, seed, threads)`` to a validated worker record; a
    missing key is a unit without a completed attempt. ``exhausted`` lists unit
    identifiers whose technical retry is used up (missing evidence after the cap).
    """
    registry = plan["registry"]
    sources = registry["sources"]
    phase = registry["validation_phase"]
    combined = {int(s): row for s, row in registry.get("combined_c2_fp32", {}).items()}
    rows, hard, configuration, singles = {}, [], [], {}
    for unit in windows.admission_units():
        model, seed, threads = unit["model"], unit["seed"], unit["threads"]
        record = workers.get((model, seed, threads))
        if record is None:
            rows[unit["id"]] = {
                "status": "missing",
                "exhausted": unit["id"] in exhausted,
                "threads": threads,
            }
            continue
        entry = sources[f"{model}/{matrix.seed_key(seed)}"]
        check_record(record, phase)
        primary = compatibility(record["primary"], entry["reference"])
        row = {
            "status": "completed",
            "threads": threads,
            "primary_compatibility": primary,
            "state_sha256": record["checkpoint"]["state_sha256"],
        }
        if model == "C2-FP32" and seed in combined:
            agreement = compatibility(record["primary"], combined[seed])
            row["combined_capture_compatibility"] = agreement
            primary["compatible"] = primary["compatible"] and agreement["compatible"]
        if threads == windows.REGISTERED_THREADS:
            row["historical_singleton"] = descriptive_singleton(
                record["singleton"], entry["historical_singleton"]
            )
        rows[unit["id"]] = row
        if not primary["compatible"]:
            (hard if threads == windows.REGISTERED_THREADS else configuration).append(
                unit["id"]
            )
        singles[(model, seed, threads)] = record["singleton"]
    missing = {
        t: [
            u for u, r in rows.items() if r["status"] == "missing" and r["threads"] == t
        ]
        for t in windows.THREADS
    }
    candidates = {}
    for arch, names in windows.CANDIDATES.items():
        for candidate in names:
            per = {}
            for threads in windows.THREADS:
                compatible = all(
                    rows[windows.admission_id(candidate, s, threads)]
                    .get("primary_compatibility", {})
                    .get("compatible")
                    is True
                    for s in matrix.SEEDS
                )
                at = {(m, s): r for (m, s, t), r in singles.items() if t == threads}
                if candidate == "C2-P25-W":
                    structural = sources[
                        f"{candidate}/{matrix.seed_key(matrix.SEEDS[0])}"
                    ]["qualification"]["checks"]["structural_verification"]
                    single = singleton_eligibility(candidate, at, structural)
                else:
                    inherited = sources[
                        f"{candidate}/{matrix.seed_key(matrix.SEEDS[0])}"
                    ]["qualification"]["checks"]
                    single = int8_singleton(candidate, at, inherited)
                per[str(threads)] = {
                    "primary_compatible_all_seeds": compatible,
                    "singleton": single,
                }
            candidates[candidate] = per
    profiles = {}
    for arch, names in windows.CANDIDATES.items():
        reference = windows.REFERENCES[arch]
        profiles[arch] = {}
        for threads in windows.THREADS:
            arch_units = [
                u["id"]
                for u in windows.admission_units()
                if u["family"] == arch and u["threads"] == threads
            ]
            complete = all(rows[u]["status"] == "completed" for u in arch_units)
            reference_admitted = all(
                rows[windows.admission_id(reference, s, threads)]
                .get("primary_compatibility", {})
                .get("compatible")
                is True
                for s in matrix.SEEDS
            )
            for profile in PROFILES:
                eligible, reasons = {}, {}
                for c in names:
                    row = candidates[c][str(threads)]
                    ok = row["primary_compatible_all_seeds"]
                    why = (
                        []
                        if ok
                        else [
                            "primary-schedule compatibility failed at this configuration"
                        ]
                    )
                    if (
                        profile == "single_image"
                        and row["singleton"]["eligible"] is not True
                    ):
                        ok = False
                        why.append("singleton predictive eligibility not met")
                    eligible[c] = bool(ok)
                    if why:
                        reasons[c] = "; ".join(why)
                profiles[arch][profile_name(profile, threads)] = {
                    "threads": threads,
                    "complete": complete,
                    "reference_admitted": reference_admitted,
                    "eligible": eligible,
                    "ineligible_reasons": reasons,
                }
    status = (
        "hard_failure"
        if hard
        else "incomplete"
        if missing[windows.REGISTERED_THREADS]
        else "complete"
    )
    return {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "status": status,
        "hard_failures": hard,
        "configuration_specific_failures": configuration,
        "missing": {str(t): v for t, v in missing.items()},
        "workers": rows,
        "candidates": candidates,
        "profiles": profiles,
        "timing_permitted": status == "complete",
    }
