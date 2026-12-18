"""Exact rational timing summaries, matched ratios and typed verification tolerances.

All decision quantities are exact ``Fraction`` values built from integer nanoseconds,
integer image counts and integer bytes. Floating values exist only for presentation
and for the stored per-worker summaries, which must equal the correctly rounded
binary64 value of the exact rational (protocol, offline verification table).
"""

import math
from fractions import Fraction
from statistics import mean, median, stdev

NS_PER_MS = 10**6
NS_PER_S = 10**9
MIB = 1_048_576
FLOAT_RELATIVE = 1e-12
FLOAT_ABSOLUTE = 1e-12


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_raw(raw, count):
    _require(
        type(raw) is list
        and len(raw) == count
        and all(type(v) is int and v > 0 for v in raw),
        "Raw durations must be positive integer nanoseconds of the registered count",
    )


def exact_summary(raw, processed_images):
    """Median and nearest-rank p95 in ms and serial throughput, as exact rationals."""
    _require(
        type(processed_images) is int and processed_images > 0,
        "Invalid processed image count",
    )
    ordered = sorted(raw)
    n = len(ordered)
    _require(n > 0, "Empty duration sample")
    if n % 2:
        middle = Fraction(ordered[n // 2])
    else:
        middle = Fraction(ordered[n // 2 - 1] + ordered[n // 2], 2)
    rank = -(-95 * n // 100)  # ceil(0.95 n) in integer arithmetic
    return {
        "median_ms": middle / NS_PER_MS,
        "p95_ms": Fraction(ordered[rank - 1], NS_PER_MS),
        "images_per_second": Fraction(processed_images * NS_PER_S, sum(ordered)),
    }


def presentation(summary):
    return {k: float(v) for k, v in summary.items()}


def check_stored_summary(cell, exact, where):
    """Each stored float must equal the correctly rounded binary64 of the rational."""
    for key, value in exact.items():
        stored = cell.get(key)
        _require(
            type(stored) is float and stored == float(value),
            f"Stored {key} is not the correctly rounded exact value in {where}",
        )


def close(a, b):
    """Typed floating tolerance with the absolute term in the quantity's own unit."""
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(FLOAT_RELATIVE * max(abs(a), abs(b)), FLOAT_ABSOLUTE)


def median_of_three(values):
    _require(len(values) == 3, "A seed-level value needs exactly three repetitions")
    return sorted(values)[1]


def exact_mean(values):
    values = list(values)
    _require(values, "Mean of no values")
    return sum(values, Fraction(0)) / len(values)


def block_ratios(candidate, reference):
    """Matched ratios of one block, oriented so that above 1 favours the candidate."""
    return {
        "latency_speedup": reference["median_ms"] / candidate["median_ms"],
        "tail_speedup": reference["p95_ms"] / candidate["p95_ms"],
        "throughput_ratio": candidate["images_per_second"]
        / reference["images_per_second"],
    }


def direct_ratios(a, b):
    """Fixed A-over-B orientation for the direct candidate comparison."""
    return {
        "speed_single_image": b["median_ms"] / a["median_ms"],
        "speed_throughput": a["images_per_second"] / b["images_per_second"],
    }


def seed_levels(per_repetition):
    """Median of three block values for each quantity (exact)."""
    keys = per_repetition[0].keys()
    return {k: median_of_three([row[k] for row in per_repetition]) for k in keys}


def describe_exact(values, unit):
    """Across-seed description of exact values, reported in binary64."""
    floats = [float(v) for v in values if v is not None]
    return {
        "unit": unit,
        "n": len(floats),
        "mean": float(exact_mean(values)) if floats else None,
        "sample_sd": stdev(floats) if len(floats) > 1 else None,
        "median": median(floats) if floats else None,
        "minimum": min(floats, default=None),
        "maximum": max(floats, default=None),
        "seeds_above_one": sum(v > 1 for v in values) if unit == "ratio" else None,
    }


def as_text(value):
    """Lossless textual form of a rational for sealed aggregates."""
    if value is None:
        return None
    value = Fraction(value)
    return f"{value.numerator}/{value.denominator}"


def from_text(text):
    num, den = text.split("/")
    return Fraction(int(num), int(den))


def mib(value):
    return None if value is None else value / MIB


def mean_float(values):
    return mean(values) if values else None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)
