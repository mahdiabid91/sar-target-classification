"""Preregistered deployment selection in exact rational arithmetic (no I/O).

The rule selects one model per platform, architecture and profile. Every threshold is
an exact, inclusive fraction. Missing evidence yields no decision and never defaults
to FP32. Validation scores are never used; the only predictive property in the
ordering is whether predictions depend on batch composition.
"""

from fractions import Fraction

from .efficiency_statistics import as_text, exact_mean

GUARD_SPEED = Fraction(19, 20)
BENEFIT_SPEED = Fraction(11, 10)
GUARD_MEMORY = Fraction(11, 10)
BENEFIT_MEMORY = Fraction(9, 10)
BENEFIT_SIZE = Fraction(9, 10)
DIRECT_FASTER = Fraction(21, 20)
DIRECT_SLOWER = Fraction(20, 21)
DIRECT_SMALLER = Fraction(9, 10)
DIRECT_LARGER = Fraction(10, 9)
THRESHOLDS = {
    "speed_guard": GUARD_SPEED,
    "speed_benefit": BENEFIT_SPEED,
    "memory_guard": GUARD_MEMORY,
    "memory_benefit": BENEFIT_MEMORY,
    "artifact_benefit": BENEFIT_SIZE,
    "direct_faster": DIRECT_FASTER,
    "direct_slower": DIRECT_SLOWER,
    "direct_smaller": DIRECT_SMALLER,
    "direct_larger": DIRECT_LARGER,
}
QUANTITIES = ("speed", "tail", "e2e", "memory")
FIXED_ORDER = ("C2-P25-W", "C2-DYN-LIN")
SEED_COUNT = 5


def _complete(values):
    return (
        values is not None
        and len(values) == SEED_COUNT
        and all(isinstance(v, Fraction) and v > 0 for v in values)
    )


def candidate_outcome(evidence):
    """Guards and meaningful benefits of one candidate against its FP32 reference."""
    speed, tail, e2e, memory = (evidence[q] for q in QUANTITIES)
    means = {q: exact_mean(evidence[q]) for q in QUANTITIES}
    guards = {
        "speed": means["speed"] >= GUARD_SPEED,
        "tail": means["tail"] >= GUARD_SPEED,
        "e2e": means["e2e"] >= GUARD_SPEED,
        "memory": means["memory"] <= GUARD_MEMORY,
    }
    benefits = {
        "speed": means["speed"] >= BENEFIT_SPEED and all(r >= 1 for r in speed),
        "memory": means["memory"] <= BENEFIT_MEMORY and all(r <= 1 for r in memory),
    }
    del tail, e2e
    return {
        "means": {q: as_text(v) for q, v in means.items()},
        "means_float": {q: float(v) for q, v in means.items()},
        "guards": guards,
        "benefits": benefits,
        "passes_guards": all(guards.values()),
        "beneficial": all(guards.values()) and any(benefits.values()),
    }


def _direct(mean_value, a_if, b_if):
    if a_if(mean_value):
        return "A"
    if b_if(mean_value):
        return "B"
    return "tie"


def direct_comparison(direct, bytes_a, bytes_b, mode):
    speed = exact_mean(direct["speed"])
    memory = exact_mean(direct["memory"])
    size = Fraction(bytes_a, bytes_b)
    return {
        "speed": _direct(
            speed, lambda v: v >= DIRECT_FASTER, lambda v: v <= DIRECT_SLOWER
        ),
        "memory": _direct(
            memory, lambda v: v <= DIRECT_SMALLER, lambda v: v >= DIRECT_LARGER
        ),
        "artifact": _direct(
            size, lambda v: v <= DIRECT_SMALLER, lambda v: v >= DIRECT_LARGER
        ),
        "means": {
            "speed": as_text(speed),
            "memory": as_text(memory),
            "artifact": as_text(size),
        },
        "speed_metric": mode,
    }


def _lexicographic(a, b, outcomes, direct, independent):
    """Steps 6.1-6.7 of the frozen decision procedure, with fixed orientation."""
    sa, sb = (outcomes[m]["benefits"]["speed"] for m in (a, b))
    ma, mb = (outcomes[m]["benefits"]["memory"] for m in (a, b))
    pick = {"A": a, "B": b}
    if sa != sb:
        return (a if sa else b), "speed benefit held by only one candidate"
    if sa and sb and direct["speed"] != "tie":
        return pick[direct["speed"]], "direct speed comparison"
    if ma != mb:
        return (a if ma else b), "memory benefit held by only one candidate"
    if direct["memory"] != "tie":
        return pick[direct["memory"]], "direct memory comparison"
    if direct["artifact"] != "tie":
        return pick[direct["artifact"]], "direct artifact-size comparison"
    if independent[a] != independent[b]:
        return (
            (a if independent[a] else b),
            "predictions independent of batch composition",
        )
    return (
        min((a, b), key=FIXED_ORDER.index),
        "fixed order C2-P25-W, then C2-DYN-LIN",
    )


def decide_runtime_profile(profile):
    """Apply the decision procedure to one platform, architecture and runtime profile.

    ``profile`` carries the reference, candidates, admission state, per-candidate
    eligibility, exact seed-level ratios per quantity, reference completeness,
    artifact bytes, batch-composition independence and optional direct ratios.
    """
    reference = profile["reference"]
    admission = profile["admission"]
    result = {
        "profile": profile["name"],
        "reference": reference,
        "candidates": {},
    }
    reasons = []
    if not admission.get("complete"):
        reasons.append("admission evidence missing")
    elif not admission.get("reference_admitted"):
        reasons.append("FP32 reference failed admission at the profile configuration")
    if not profile.get("reference_measurements_complete"):
        reasons.append("FP32 reference measurements missing")
    eligible = []
    for c in profile["candidates"]:
        why = []
        if not profile["original_qualification"].get(c):
            why.append("did not pass its original predictive qualification")
        if admission.get("complete") and not admission["eligible"].get(c):
            why.append(admission["ineligible_reasons"].get(c, "ineligible"))
        row = {"eligible": not why and bool(admission.get("complete")), "why": why}
        if row["eligible"]:
            eligible.append(c)
            missing = [q for q in QUANTITIES if not _complete(profile["ratios"][c][q])]
            if missing:
                row["missing_evidence"] = missing
                reasons.append(
                    f"required efficiency evidence missing for {c}: {missing}"
                )
        result["candidates"][c] = row
    if reasons:
        result.update(decision="no_decision", selected=None, reasons=reasons)
        return result
    outcomes = {}
    for c in eligible:
        outcome = candidate_outcome(profile["ratios"][c])
        outcomes[c] = outcome
        result["candidates"][c].update(outcome)
    beneficial = [c for c in eligible if outcomes[c]["beneficial"]]
    if not beneficial:
        selected, why = reference, "no eligible candidate is beneficial"
    elif len(beneficial) == 1:
        selected, why = beneficial[0], "single beneficial candidate"
    else:
        a, b = FIXED_ORDER
        if set(beneficial) != {a, b}:
            raise ValueError("Direct comparison is registered only for Windows C2")
        direct = direct_comparison(
            profile["direct"],
            profile["bytes"][a],
            profile["bytes"][b],
            profile["speed_metric"],
        )
        result["direct"] = direct
        selected, why = _lexicographic(
            a, b, outcomes, direct, profile["batch_independent"]
        )
    for c, row in result["candidates"].items():
        if c == selected:
            continue
        if not row["eligible"]:
            row["not_selected"] = "ineligible: " + "; ".join(row["why"])
        elif not outcomes[c]["passes_guards"]:
            failed = [k for k, ok in outcomes[c]["guards"].items() if not ok]
            row["not_selected"] = f"failed guards {failed}"
        elif not outcomes[c]["beneficial"]:
            row["not_selected"] = "passes guards without a meaningful benefit"
        else:
            row["not_selected"] = f"lost the direct comparison ({why})"
    result.update(decision="selected", selected=selected, reasons=[why])
    return result


def decide_storage(name, reference, candidates, runtime_results, bytes_, independent):
    """Storage profile: undecided if any runtime profile is undecided."""
    result = {"profile": name, "reference": reference, "candidates": {}}
    undecided = [r["profile"] for r in runtime_results if r["decision"] != "selected"]
    if undecided:
        result.update(
            decision="no_decision",
            selected=None,
            reasons=[f"runtime profiles undecided: {undecided}"],
        )
        return result
    qualified = []
    for c in candidates:
        ratio = Fraction(bytes_[c], bytes_[reference])
        everywhere = all(r["candidates"][c]["eligible"] for r in runtime_results)
        guards = everywhere and all(
            r["candidates"][c]["passes_guards"] for r in runtime_results
        )
        row = {
            "artifact_ratio": as_text(ratio),
            "size_benefit": ratio <= BENEFIT_SIZE,
            "eligible_in_every_runtime_profile": everywhere,
            "passes_guards_in_every_runtime_profile": guards,
        }
        row["qualifies"] = row["size_benefit"] and everywhere and guards
        if row["qualifies"]:
            qualified.append(c)
        result["candidates"][c] = row
    if not qualified:
        selected, why = reference, "no candidate qualifies"
    elif len(qualified) == 1:
        selected, why = qualified[0], "single qualified candidate"
    else:
        a, b = FIXED_ORDER
        size = Fraction(bytes_[a], bytes_[b])
        if size <= DIRECT_SMALLER:
            selected, why = a, "direct artifact-size comparison"
        elif size >= DIRECT_LARGER:
            selected, why = b, "direct artifact-size comparison"
        elif independent[a] != independent[b]:
            selected = a if independent[a] else b
            why = "predictions independent of batch composition"
        else:
            selected, why = a, "fixed order C2-P25-W, then C2-DYN-LIN"
    result.update(decision="selected", selected=selected, reasons=[why])
    return result


def summarize(platform, results):
    """State whether one model wins every runtime profile of an architecture."""
    winners = {}
    for arch, profiles in results.items():
        runtime = [p for p in profiles if p["profile"] != "storage"]
        chosen = {p["selected"] for p in runtime}
        winners[arch] = (
            next(iter(chosen))
            if len(chosen) == 1 and None not in chosen
            else "profile-dependent"
            if None not in chosen
            else "undecided"
        )
    return {"platform": platform, "runtime_profile_winner": winners}
