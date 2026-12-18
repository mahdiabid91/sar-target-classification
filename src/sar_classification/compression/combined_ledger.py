"""Immutable campaign records and offline accounting for the five paired seeds."""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .._campaign_artifacts import record_sha256
from ..training.corrected_artifacts import (
    decode_record,
    require,
    required_file,
    same_record,
)
from .combined_results import MODELS, verify_result
from .structured_pruning import SEEDS

BUDGET = {
    "seeds": list(SEEDS),
    "planned_attempts": 5,
    "max_attempts": 7,
    "max_retries": 2,
    "max_retries_per_seed": 1,
    "planned_conversions": 5,
    "planned_reloads": 5,
    "max_conversions": 7,
    "planned_passes_per_schedule": 15,
    "max_passes_per_schedule": 21,
    "training": 0,
    "calibration": 0,
    "benchmarks": 0,
    "held_out": 0,
}
TECHNICAL = ("external_interruption", "recoverable_io")
STEPS = tuple(f"{m}-{s}" for m in MODELS for s in ("32", "1"))


def wire(body):
    return (
        json.dumps(
            {"body": body, "sha256": record_sha256(body)},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def publish(path, body):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "record"
        with staged.open("xb") as stream:
            stream.write(wire(body))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)
    return identity(path)


def read(path):
    data = required_file(path.parent, path.name).read_bytes()
    record = decode_record(data.decode())["body"]
    require(data == wire(record), f"Sealed bytes differ: {path}")
    return record


def identity(path):
    body = read(path)
    return {
        "canonical_sha256": record_sha256(body),
        "file_sha256": sha256(wire(body)).hexdigest(),
    }


def run_dir(root, n):
    return root / "attempts" / f"{n:03}"


def approval(root, plan, reason, operator, reviewer, bindings):
    from ..campaign import _timestamp

    require(
        all(isinstance(s, str) and s.strip() for s in (reason, operator, reviewer))
        and operator.strip().casefold() != reviewer.strip().casefold(),
        "Independent reviewer and reason required",
    )
    return {
        "operator": operator,
        "reviewer": reviewer,
        "reason": reason,
        "date": _timestamp(),
        "plan": identity(root / "plan.json"),
        "runtime_sha256": record_sha256(plan["runtime"]),
        **bindings,
    }


def reserve(
    root, plan, attempts, done, failures, seed, operator, continuation=None, retry=None
):
    require(
        type(seed) is int
        and seed in SEEDS
        and seed == next((s for s in SEEDS if str(s) not in done), None)
        and bool(operator.strip())
        and len(attempts) < 7
        and not set(failures) - {str(seed)},
        "Seed order, attempt budget or operator differs",
    )
    count = sum(a["entry"]["seed"] == seed for a in attempts)
    require(
        (count == 0 and retry is None and str(seed) not in failures)
        or (
            count == 1
            and retry
            and failures[str(seed)]["category"] in TECHNICAL
            and sum(bool(a["entry"]["retry"]) for a in attempts) < 2
            and retry["failure"] == failures[str(seed)]
        ),
        "Retry requires a documented technical failure and remaining budget",
    )
    require(
        (continuation is None) == (seed == 57), "Verified pilot continuation required"
    )
    n = len(attempts) + 1
    entry = {
        "number": n,
        "seed": seed,
        "attempt": count + 1,
        "operator": operator,
        "plan": identity(root / "plan.json"),
        "retry": retry,
        "continuation": continuation,
    }
    run = run_dir(root, n)
    require(not run.exists(), "Attempt directory already exists")
    publish(root / "ledger" / f"{n:03}.json", entry)
    run.mkdir()
    return entry, run


def charge(run, entry, step):
    started, _ = accounting(run, entry)
    order = (*STEPS[:4], "convert", *STEPS[4:])
    require(
        len(started) < len(order) and step == order[len(started)],
        "Invalid execution charge",
    )
    publish(
        run / (step + ".started"), {"entry_sha256": record_sha256(entry), "step": step}
    )


def accounting(run, entry):
    started = set()
    for p in run.glob("*.started"):
        data = read(p)
        step = p.stem
        require(
            step in (*STEPS, "convert")
            and same_record(data, {"entry_sha256": record_sha256(entry), "step": step}),
            "Unregistered scoring charge",
        )
        started.add(step)
    order = [*STEPS[:4], "convert", *STEPS[4:]]
    require(
        started == set(order[: len(started)]), "Incomplete or reordered scoring charges"
    )
    return started, {
        "entry": entry,
        "passes_started": {
            s: sum(x.endswith("-" + s) for x in started) for s in ("32", "1")
        },
        "conversion_started": int("convert" in started),
    }


def scan(root, plan, historical, rows, *, recover=False):
    done, failures, attempts = {}, {}, []
    ledger = root / "ledger"
    paths = sorted(ledger.glob("*.json"))
    first_seeds = []
    require(
        len(paths) <= 7
        and {p.name for p in (root / "attempts").iterdir()} <= {p.stem for p in paths}
        and {p.stem for p in ledger.glob("*.sealed")} <= {p.stem for p in paths},
        "Unreserved attempt or receipt",
    )
    for n, path in enumerate(paths, 1):
        entry = read(path)
        seed = entry["seed"]
        key = str(seed)
        run = run_dir(root, n)
        prior = [a for a in attempts if a["entry"]["seed"] == seed]
        retry = entry["retry"]
        if not prior:
            first_seeds.append(seed)
        require(
            type(seed) is int
            and first_seeds == list(SEEDS)[: len(first_seeds)]
            and seed == first_seeds[-1]
            and entry["number"] == n
            and path.name == f"{n:03}.json"
            and entry["plan"] == identity(root / "plan.json")
            and entry["attempt"] == len(prior) + 1
            and len(prior) < 2
            and sum(bool(a["entry"]["retry"]) for a in attempts) + bool(retry) <= 2
            and entry["operator"].strip(),
            "Invalid attempt ledger",
        )
        if prior:
            previous = failures.pop(key, {})
            require(
                previous.get("category") in TECHNICAL
                and retry["failure"] == previous
                and retry["plan"] == entry["plan"]
                and retry["runtime_sha256"] == record_sha256(plan["runtime"])
                and retry["operator"] == entry["operator"]
                and retry["reviewer"].strip()
                and retry["reviewer"].strip().casefold()
                != entry["operator"].strip().casefold()
                and retry["reason"].strip()
                and retry["date"],
                "Invalid technical retry authorization",
            )
        else:
            require(retry is None, "Uncharged first attempt")
        require(
            entry["continuation"]
            == (identity(root / "release.json") if seed != 57 else None),
            "Reservation continuation differs",
        )
        started, observed = accounting(run, entry)
        marker, receipt, failure = (
            run / "completion.json",
            ledger / f"{n:03}.sealed",
            run / "failure.json",
        )
        if marker.exists():
            try:
                result = read(marker)
                verify_result(result, entry, plan, run, historical, rows)
                require(
                    started == set(STEPS) | {"convert"} and not failure.exists(),
                    "Incomplete or conflicting sealed attempt",
                )
                pointer = identity(marker)
                if recover and not receipt.exists():
                    publish(receipt, pointer)
                if receipt.exists():
                    require(read(receipt) == pointer, "Completion receipt differs")
                    done[key] = result
                    observed["status"] = "complete"
                else:
                    failures[key] = {
                        "category": "awaiting_receipt",
                        "reason": "Complete sealed attempt awaits receipt recovery",
                    }
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
                failures[key] = {"category": "invalid", "reason": str(error)}
        elif receipt.exists():
            failures[key] = {
                "category": "invalid",
                "reason": "Receipt has no sealed evidence",
            }
        elif failure.exists():
            f = read(failure)
            require(
                f["category"] in (*TECHNICAL, "invalid")
                and f["reason"].strip()
                and f["entry_sha256"] == record_sha256(entry),
                "Invalid failure record",
            )
            failures[key] = f
        else:
            failures[key] = {
                "category": "unclassified",
                "reason": "Reservation has no completion or documented failure",
            }
        if key in failures:
            observed.update(status="failed", failure=failures[key])
        attempts.append(observed)
    return done, attempts, failures
