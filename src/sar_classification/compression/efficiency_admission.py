"""DGX admission outcomes from sealed replays (no execution, no I/O).

Each admission worker replays all 135 validation images untimed under the primary
schedule (32, 32, 32, 32, 7) and the singleton schedule (135 x 1). This module
checks the internal consistency of each replay, applies the hard primary-schedule
compatibility check against the registered reference record, and evaluates the
frozen class-aware singleton predicates through their original functions
(``exact_rates``, ``subtract``, ``contrast`` and ``qualification_checks``) without
changing a threshold. Profile eligibility is kept separate from hard failures.
"""

import math

import torch
from torch.nn.functional import cross_entropy

from ..training.corrected_artifacts import require, same_record
from ..training.corrected_history import validate_scoring
from ..training.metrics import classification_metrics
from ..training.runtime import ordered_identifier_digest
from . import efficiency_matrix as matrix
from .efficiency_statistics import as_text
from .pruning_fit import replay
from .pruning_results import contrast, exact_rates, qualification_checks, subtract
from .structured_pruning import FOLLOWUP

CE_TOLERANCE = 1e-6
REFERENCE = "C2-FP32"
CONTROL = "C2-Control-V"


def check_replay(record, phase, schedule, binding):
    """Structural validity of one replay; the primary schedule also uses ``replay``."""
    if tuple(schedule) == matrix.PRIMARY_SCHEDULE:
        replay(record, phase, binding)
        return
    require(same_record(record["binding"], binding), "Replay binding differs")
    ids, targets = record["identifiers"], record["targets"]
    require(
        len(ids) == len(set(ids)) == len(targets) == phase["samples"]
        and ordered_identifier_digest(ids) == phase["ordered_identifiers_sha256"]
        and ordered_identifier_digest(
            f"{i}\t{t}" for i, t in zip(ids, targets, strict=True)
        )
        == phase["ordered_identifier_labels_sha256"],
        "Replay rows differ from the registered validation phase",
    )
    sizes = record["batch_sizes"]
    logits = torch.tensor(record["logits"], dtype=torch.float32)
    require(
        sizes == list(schedule)
        and logits.shape == (len(ids), 3)
        and bool(torch.isfinite(logits).all())
        and logits.argmax(1).tolist() == record["predictions"],
        "Invalid replay logits, predictions or schedule",
    )
    metrics = record["metrics"]
    validate_scoring(metrics, phase)
    rebuilt = classification_metrics(
        targets, record["predictions"], metrics["class_order"]
    )
    require(
        same_record(metrics["confusion_matrix"], rebuilt["confusion_matrix"]),
        "Replay confusion differs",
    )
    labels = torch.tensor(targets)
    numerator = sum(
        len(x) * cross_entropy(x, y).item()
        for x, y in zip(logits.split(sizes), labels.split(sizes), strict=True)
    )
    require(
        math.isclose(
            numerator / len(ids),
            metrics["unweighted_cross_entropy"],
            rel_tol=CE_TOLERANCE,
            abs_tol=CE_TOLERANCE,
        ),
        "Stored replay CE differs from its logits",
    )


def compatibility(capture, reference):
    """Hard primary-schedule compatibility with the registered reference record."""
    observed = capture["metrics"]["unweighted_cross_entropy"]
    registered = reference["unweighted_cross_entropy"]
    checks = {
        "rows": capture["identifiers"] == reference["identifiers"]
        and capture["targets"] == reference["targets"],
        "predictions": capture["predictions"] == reference["predictions"],
        "confusion_matrix": capture["metrics"]["confusion_matrix"]
        == reference["confusion_matrix"],
        "cross_entropy": math.isclose(
            observed, registered, rel_tol=CE_TOLERANCE, abs_tol=CE_TOLERANCE
        ),
    }
    return {
        "checks": checks,
        "compatible": all(checks.values()),
        "cross_entropy": {"observed": observed, "registered": registered},
    }


def singleton_eligibility(candidate, singles, structural):
    """Frozen class-aware predicates on matched singleton replays (all five seeds)."""
    exact, matched, missing = [], {}, []
    for seed in matrix.SEEDS:
        a, b = singles.get((candidate, seed)), singles.get((REFERENCE, seed))
        if a is None or b is None:
            missing.append(seed)
            continue
        matched[str(seed)] = {"tuned_minus_original": contrast(a, b)}
        exact.append(subtract(exact_rates(a), exact_rates(b)))
    if missing:
        return {"status": "missing", "missing_seeds": missing, "eligible": None}
    checks = qualification_checks(
        exact,
        matched,
        structural,
        FOLLOWUP[candidate].counts,
        FOLLOWUP[CONTROL].counts,
    )
    return {
        "status": "evaluated",
        "checks": checks,
        "eligible": all(checks.values()),
        "exact_deltas": [{k: as_text(v) for k, v in row.items()} for row in exact],
        "tp_deltas": {
            s: {
                name: row["tuned_minus_original"]["delta"][f"{name}_tp"]
                for name in ("Cargo", "Container Ship")
            }
            for s, row in matched.items()
        },
    }


def outcomes(plan, workers):
    """Sealed admission outcome from completed admission worker records.

    ``workers`` maps ``(model, seed)`` to a validated worker record (or is missing
    the key when the unit has no completed attempt).
    """
    sources = plan["registry"]["sources"]
    phase = plan["registry"]["validation_phase"]
    rows, hard, singles = {}, [], {}
    for unit in matrix.dgx_admission_units():
        model, seed = unit["model"], unit["seed"]
        record = workers.get((model, seed))
        if record is None:
            rows[unit["id"]] = {"status": "missing"}
            continue
        entry = sources[f"{model}/{matrix.seed_key(seed)}"]
        for name, schedule in matrix.ADMISSION_SCHEDULES.items():
            check_replay(record[name], phase, schedule, record["binding"])
        primary = compatibility(record["primary"], entry["reference"])
        rows[unit["id"]] = {
            "status": "completed",
            "primary_compatibility": primary,
            "state_sha256": record["checkpoint"]["state_sha256"],
        }
        if not primary["compatible"]:
            hard.append(unit["id"])
        singles[(model, seed)] = record["singleton"]
    complete = all(r["status"] == "completed" for r in rows.values())
    candidates = {}
    for candidate in matrix.DGX_CANDIDATES["C2"]:
        structural = sources[f"{candidate}/{matrix.seed_key(matrix.SEEDS[0])}"][
            "qualification"
        ]["checks"]["structural_verification"]
        compatible = all(
            rows[matrix.admission_id(candidate, s)]
            .get("primary_compatibility", {})
            .get("compatible")
            is True
            for s in matrix.SEEDS
        )
        single = singleton_eligibility(candidate, singles, structural)
        candidates[candidate] = {
            "primary_compatible_all_seeds": compatible,
            "singleton": single,
        }
    reference_admitted = all(
        rows[matrix.admission_id(REFERENCE, s)]
        .get("primary_compatibility", {})
        .get("compatible")
        is True
        for s in matrix.SEEDS
    )
    profiles = {}
    for profile in ("single_image", "batch_throughput"):
        eligible, reasons = {}, {}
        for c, row in candidates.items():
            ok = row["primary_compatible_all_seeds"]
            why = [] if ok else ["primary-schedule compatibility failed"]
            if profile == "single_image" and row["singleton"]["eligible"] is not True:
                ok = False
                why.append("singleton predictive eligibility not met")
            eligible[c] = bool(ok)
            if why:
                reasons[c] = "; ".join(why)
        profiles[profile] = {
            "complete": complete,
            "reference_admitted": reference_admitted,
            "eligible": eligible,
            "ineligible_reasons": reasons,
        }
    status = "hard_failure" if hard else "complete" if complete else "incomplete"
    return {
        "schema_version": matrix.SCHEMA,
        "status": status,
        "hard_failures": hard,
        "workers": rows,
        "candidates": candidates,
        "profiles": profiles,
        "timing_permitted": status == "complete",
    }
