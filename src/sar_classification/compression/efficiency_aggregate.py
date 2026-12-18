"""Schema-4 record validation, exact aggregation and offline verification (DGX).

Validators are shared by the orchestrator, which seals a unit only after all of its
records validate, and by ``verify``, which re-reads every record. Aggregation
reconstructs every per-worker summary as an exact rational from the raw integer
nanoseconds, forms matched block ratios, seed-level medians of three and
across-seed descriptions, and applies the pure selection rule. No sample is
trimmed or excluded. L0-FP32 measurements are descriptive on DGX; L0-FP32 is
selected only when its admission and required reference measurements are complete.

``check_evidence`` is the full consistency check that precedes every charged
invocation and offline verification.
"""

from fractions import Fraction

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import require, same_record
from . import dynamic_benchmark as benchmark
from . import efficiency_authorization as authorization
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_memory as memory
from . import efficiency_runtime as runtime
from . import efficiency_selection as selection
from . import efficiency_statistics as stats
from .combined_ledger import identity, publish, read
from .efficiency_admission import check_replay, outcomes
from .efficiency_sources import check_report

NUMERICS = {
    "matmul_allow_tf32": False,
    "cudnn_allow_tf32": False,
    "deterministic_algorithms": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "float32_matmul_precision": "highest",
    "default_dtype": "torch.float32",
    "autocast_gpu": False,
}
PROFILES = {
    "single_image": {
        "size": "1",
        "speed": "latency_speedup",
        "e2e": "latency_speedup",
        "speed_metric": "single_image",
    },
    "batch_throughput": {
        "size": "32",
        "speed": "throughput_ratio",
        "e2e": "throughput_ratio",
        "speed_metric": "throughput",
    },
}
METRICS = ("median_ms", "p95_ms", "images_per_second")
UNITS = {"median_ms": "ms", "p95_ms": "ms", "images_per_second": "images/s"}


def record_names(unit):
    if unit["kind"] == "timing":
        return [f"member-{i}.json" for i in range(len(unit["members"]))]
    return ["record.json"]


class EvidenceError(ValueError):
    """An invalid worker record: a technical failure (corrupt record) by default."""

    category = "technical"


class ContractEvidenceError(EvidenceError):
    """A record shows a runtime-contract difference: blocking, never retried."""

    category = "runtime_contract"


class SourceEvidenceError(EvidenceError):
    """A record shows a source or checkpoint identity difference: blocking."""

    category = "source_identity"


BLOCKING_EVIDENCE = (ContractEvidenceError, SourceEvidenceError)
SOURCE_FIELDS = ("reviewed_revision", "measurement_source_sha256")
CONTRACT_FIELDS = ("threads", "interop_threads")


def _check(condition, message, error=EvidenceError):
    if not condition:
        raise error(message)


# ------------------------------------------------------------------ validation


def _entry(plan, model, seed):
    return plan["registry"]["sources"][f"{model}/{matrix.seed_key(seed)}"]


def expected_state(plan, admission, model, seed, kind):
    state = _entry(plan, model, seed)["tensor_state_sha256"]
    if state is not None or kind == "admission":
        return state
    require(admission is not None, "Admission record required before timing")
    return admission["workers"][matrix.admission_id(model, seed)]["state_sha256"]


def check_common(record, plan, plan_sha, charge, unit, model, member, admission):
    expected = {
        "schema_version": matrix.SCHEMA,
        "plan_sha256": plan_sha,
        "charge_sequence": charge["sequence"],
        "charge_sha256": record_sha256(charge),
        "unit": unit["id"],
        "attempt": charge["attempt"],
        "member_index": member,
        "model": model,
        "seed": unit.get("seed"),
        "boundary": unit.get("boundary"),
        "workload": unit.get("workload"),
        "repetition": unit.get("repetition"),
        "batch_size": unit.get("batch_size"),
        "threads": matrix.DGX_THREADS,
        "interop_threads": matrix.DGX_INTEROP_THREADS,
        "reviewed_revision": plan["reviewed_revision"],
        "measurement_source_sha256": plan["measurement_source_sha256"],
    }
    differences = {k: v for k, v in expected.items() if record.get(k) != v}
    message = f"Worker identity differs from its plan entry in {unit['id']}"
    _check(
        not differences.keys() & set(SOURCE_FIELDS),
        f"{message}: {differences}",
        SourceEvidenceError,
    )
    _check(
        not differences.keys() & set(CONTRACT_FIELDS),
        f"{message}: {differences}",
        ContractEvidenceError,
    )
    _check(not differences, f"{message}: {differences}")
    _check(
        not runtime.compare(record["runtime"], plan["runtime"]["expected"])
        and record["numerics"] == NUMERICS,
        f"Worker runtime contract differs in {unit['id']}",
        ContractEvidenceError,
    )
    entry = _entry(plan, model, unit["seed"])
    checkpoint = record["checkpoint"]
    state = expected_state(plan, admission, model, unit["seed"], unit["kind"])
    _check(
        (checkpoint["checkpoint_sha256"], checkpoint["epoch"], checkpoint["bytes"])
        == (entry["checkpoint_sha256"], entry["epoch"], entry["bytes"])
        and (state is None or checkpoint["state_sha256"] == state),
        f"Worker checkpoint identity differs in {unit['id']}",
        SourceEvidenceError,
    )
    _check(
        all(type(v) is int and v >= 0 for v in checkpoint["load_ns"].values()),
        f"Worker load durations are invalid in {unit['id']}",
    )


def power_matches(plan, observed):
    keys = ("ac_online", "power_policy", "ac_unavailable_reason")
    return all(observed.get(k) == plan["power"]["observed"].get(k) for k in keys)


def check_timing(record, plan, unit):
    """Validate one timing worker; returns the exact summaries per batch size."""
    require(record["kind"] == "timing_worker", "Not a timing worker record")
    workload = plan["registry"]["workloads"][unit["workload"]]
    cells = record["cells"]
    order = [str(b) for b in matrix.BATCH_SIZES]
    require(
        set(cells) == set(order)
        and all(cells[size]["position"] == i for i, size in enumerate(order)),
        "Timing cells or their execution order differ",
    )
    summaries = {}
    for size in order:
        cell = cells[size]
        scheduled = workload["schedules"][size]
        processed = matrix.IMAGES_PER_WORKER[unit["workload"]][int(size)]
        stats.check_raw(cell["raw_duration_ns"], matrix.TIMED)
        require(
            cell["schedule_sha256"] == scheduled["schedule_sha256"]
            and cell["timed_batch_image_counts"]
            == scheduled["timed_batch_image_counts"]
            and cell["processed_images"]
            == sum(cell["timed_batch_image_counts"])
            == processed
            and cell["warmup_batches"] == matrix.WARMUP
            and cell["timed_batches"] == matrix.TIMED
            and cell["final_logits"]
            == {"shape": [scheduled["timed_batch_image_counts"][-1], 3], "finite": True}
            and power_matches(plan, cell["power_before"])
            and power_matches(plan, cell["power_after"]),
            f"Timing cell B={size} differs from its schedule in {unit['id']}",
        )
        exact = stats.exact_summary(cell["raw_duration_ns"], processed)
        stats.check_stored_summary(cell, exact, f"{unit['id']} B={size}")
        summaries[size] = exact
    return summaries


def check_memory(record, plan, unit):
    require(record["kind"] == "memory_worker", "Not a memory worker record")
    scheduled = plan["registry"]["workloads"][unit["workload"]]["schedules"][
        str(unit["batch_size"])
    ]
    raw = record["raw"]
    memory.check_order(raw["events"], matrix.MEMORY_WARMUP, matrix.MEMORY_OBSERVED)
    # Phase maxima, counts and errors are reconstructed from the stored samples.
    sampling = memory.summarize_samples(raw["sampler_log"])
    derived = memory.derive(raw)
    primary = derived.get("primary_metric", {}).get("bytes")
    batches = matrix.MEMORY_WARMUP + matrix.MEMORY_OBSERVED
    counts = (
        scheduled["warmup_batch_image_counts"] + scheduled["timed_batch_image_counts"]
    )[:batches]
    require(
        len(counts) == batches
        and record["schedule_sha256"] == scheduled["schedule_sha256"]
        and record["batches"]
        == {
            "warmup": matrix.MEMORY_WARMUP,
            "observed": matrix.MEMORY_OBSERVED,
            "image_counts": counts,
        },
        f"Memory batch counts differ from the frozen schedule in {unit['id']}",
    )
    require(
        all(raw[k] == sampling[k] for k in sampling)
        and raw["sampler_interval_s"] == plan["memory"]["sampler_interval_s"],
        f"Stored memory sample summaries differ from the samples in {unit['id']}",
    )
    require(
        same_record(record["derived"], derived)
        and type(primary) is int
        and primary > 0
        and all("allocator" in raw["points"][p] for p in memory.PHASES),
        f"Memory record differs in {unit['id']}",
    )
    return primary


def check_admission(record, plan, unit):
    require(record["kind"] == "admission_worker", "Not an admission worker record")
    phase = plan["registry"]["validation_phase"]
    binding = record["binding"]
    require(
        binding["unit"] == unit["id"]
        and binding["model"] == unit["model"]
        and binding["seed"] == unit["seed"]
        and binding["state_sha256"] == record["checkpoint"]["state_sha256"]
        and binding["checkpoint_sha256"] == record["checkpoint"]["checkpoint_sha256"],
        "Admission binding differs",
    )
    for name, schedule in matrix.ADMISSION_SCHEDULES.items():
        check_replay(record[name], phase, schedule, binding)


def check_self_check(record, contract):
    require(record["kind"] == "cuda_self_check", "Not a self-check record")
    _check(
        not runtime.compare(record["runtime"], contract["expected"])
        and record["numerics"] == NUMERICS,
        "Self-check runtime contract differs",
        ContractEvidenceError,
    )
    result = record["result"]
    evaluation = benchmark.evaluate_self_check(
        result,
        margin_ns=matrix.SELF_CHECK["synchronized_margin_ns"],
        minimum_event_ns=matrix.SELF_CHECK["minimum_median_event_ns"],
    )
    require(
        record["self_check"] == matrix.SELF_CHECK
        and result["executions"]
        == matrix.SELF_CHECK["warmup_executions"]
        + 2 * matrix.SELF_CHECK["measured_executions_per_mode"]
        and len(result["synchronized"]["wall_ns"])
        == len(result["unsynchronized_control"]["wall_ns"])
        == matrix.SELF_CHECK["measured_executions_per_mode"]
        and result["passed"] == evaluation["passed"]
        and result["checks"] == evaluation["checks"],
        "Self-check record differs from its recomputed evaluation",
    )
    return evaluation["passed"]


def check_unit(records, plan, plan_sha, charge, unit, admission):
    """Validate every record of one unit attempt; returns its summary evidence."""
    if unit["kind"] == "timing":
        result = {}
        for i, model in enumerate(unit["members"]):
            record = records[f"member-{i}.json"]
            check_common(record, plan, plan_sha, charge, unit, model, i, admission)
            result[model] = check_timing(record, plan, unit)
        return result
    record = records["record.json"]
    check_common(record, plan, plan_sha, charge, unit, unit["model"], None, admission)
    if unit["kind"] == "memory":
        return check_memory(record, plan, unit)
    check_admission(record, plan, unit)
    return None


# ------------------------------------------------------------------ collection


def load_plan(root):
    path = root / "plan.json"
    plan = read(path)
    return plan, identity(path)["canonical_sha256"]


def unit_records(root, attempt):
    """The sealed records of one completed attempt, bound by its completion."""
    body = attempt["body"]
    directory = ledger.attempt_dir(root, attempt["charge"])
    records = {}
    for name, pointer in body["records"].items():
        path = directory / name
        require(identity(path) == pointer, f"Record differs from its seal: {path}")
        records[name] = read(path)
    return records


def collect(root, upto=None):
    """Plan, ledger scan and validated records of completed units up to ``upto``."""
    plan, plan_sha = load_plan(root)
    scan = ledger.scan(root)
    if upto is not None:
        charges = [c for c in scan["charges"] if c["sequence"] <= upto]
        scan = {
            **scan,
            "charges": charges,
            "totals": ledger.totals(charges),
            "invocations": [c for c in scan["invocations"] if c["sequence"] <= upto],
            "units": {
                u: [a for a in attempts if a["charge"]["sequence"] <= upto]
                for u, attempts in scan["units"].items()
            },
            "self_checks": [
                c for c in scan["self_checks"] if c["charge"]["sequence"] <= upto
            ],
        }
        scan["units"] = {u: a for u, a in scan["units"].items() if a}
    units = matrix.dgx_units()
    admission_path = root / "admission.json"
    admission = None
    if admission_path.exists():
        admission = read(admission_path)
        if upto is not None and admission["sealed_after_sequence"] > upto:
            admission = None
    completed = {}
    position = {u: i for i, u in enumerate(matrix.dgx_execution_order())}
    order = sorted(scan["units"], key=position.__getitem__)
    for uid in order:
        last = scan["units"][uid][-1]
        if last["status"] != "completed":
            continue
        records = unit_records(root, last)
        evidence = check_unit(
            records, plan, plan_sha, last["charge"], units[uid], admission
        )
        completed[uid] = {"records": records, "evidence": evidence}
    return plan, plan_sha, scan, admission, completed


def admission_workers(completed):
    return {
        (u["model"], u["seed"]): completed[u["id"]]["records"]["record.json"]
        for u in matrix.dgx_admission_units()
        if u["id"] in completed
    }


# ------------------------------------------------------------------ aggregation


def campaign_state(scan, admission, completed):
    blocked = [
        u for u, a in scan["units"].items() if ledger.unit_state(a) == "blocked"
    ] + [
        c["charge"]["sequence"]
        for c in scan["self_checks"]
        if c["status"] == "failed" and c["category"] not in ledger.TECHNICAL
    ]
    exhausted = [
        u for u, a in scan["units"].items() if ledger.unit_state(a) == "exhausted"
    ]
    if blocked or (admission and admission["status"] == "hard_failure"):
        state = "failed"
    elif len(completed) == len(matrix.dgx_units()):
        state = "complete"
    else:
        state = "incomplete"
    return {
        "state": state,
        "blocking_failures": blocked,
        "hard_admission_failures": admission["hard_failures"] if admission else [],
        "exhausted_units": exhausted,
        "completed_units": len(completed),
        "planned_units": len(matrix.dgx_units()),
    }


def _timing_tables(completed):
    summaries = {}
    for block in matrix.dgx_timing_blocks():
        item = completed.get(block["id"])
        if item is None:
            continue
        for model, cells in item["evidence"].items():
            for size, exact in cells.items():
                key = (block["seed"], block["boundary"], size, model)
                summaries.setdefault(key, {})[block["repetition"]] = exact
    blocks = {}
    for block in matrix.dgx_timing_blocks():
        item = completed.get(block["id"])
        if item is None:
            continue
        for size in map(str, matrix.BATCH_SIZES):
            ratios = stats.block_ratios(
                item["evidence"]["C2-P25-W"][size], item["evidence"]["C2-FP32"][size]
            )
            key = (block["seed"], block["boundary"], size)
            blocks.setdefault(key, {})[block["repetition"]] = ratios
    return summaries, blocks


def _complete_reps(rows):
    return rows is not None and sorted(rows) == list(range(1, matrix.REPETITIONS + 1))


def _seed_level(rows):
    if not _complete_reps(rows):
        return None
    return stats.seed_levels([rows[r] for r in range(1, matrix.REPETITIONS + 1)])


def _memory_table(completed):
    table = {}
    for unit in matrix.dgx_memory_units():
        item = completed.get(unit["id"])
        if item is not None:
            key = (unit["seed"], unit["boundary"], str(unit["batch_size"]))
            table.setdefault(key, {})[unit["model"]] = item["evidence"]
    return table


def _text(row):
    return None if row is None else {k: stats.as_text(v) for k, v in row.items()}


def original_qualification(plan, candidate):
    """True only if every registered Boolean gate is True at every seed.

    Each gate is evaluated individually; a non-Boolean, False or missing gate,
    or an empty gate set, fails the predicate.
    """
    for seed in matrix.SEEDS:
        checks = _entry(plan, candidate, seed)["qualification"].get("checks")
        if not isinstance(checks, dict) or not checks:
            return False
        if not all(value is True for value in checks.values()):
            return False
    return True


def reference_complete(model, size, seed_absolute, memory_table):
    """The reference's required five-seed evidence at one profile size.

    Required evidence covers primary speed and tail (G-DEV), end-to-end (G-E2E)
    and the primary memory metric (G-DEV), whether or not any candidate is
    eligible.
    """
    timing = all(
        seed_absolute.get((s, b, size, model)) is not None
        for s in matrix.SEEDS
        for b in (matrix.DGX_PURE, matrix.DGX_E2E)
    )
    memory_present = all(
        memory_table.get((s, matrix.DGX_PURE, size), {}).get(model) is not None
        for s in matrix.SEEDS
    )
    return timing and memory_present


def reference_admitted(admission, model):
    """Primary-schedule compatibility of the reference at every seed."""
    if admission is None:
        return False
    workers = admission["workers"]
    return all(
        workers.get(matrix.admission_id(model, s), {})
        .get("primary_compatibility", {})
        .get("compatible")
        is True
        for s in matrix.SEEDS
    )


def _failed(name, reference):
    return {
        "profile": name,
        "reference": reference,
        "decision": "no_decision",
        "selected": None,
        "reasons": ["platform campaign failed (blocking or hard admission failure)"],
        "candidates": {},
    }


L0_NOTE = (
    "L0-FP32 is the only registered DGX L0 variant: it is selected only when its "
    "admission and required reference measurements are complete; its DGX "
    "measurements are descriptive"
)


def _profiles(plan, admission, seed_ratios, seed_absolute, memory_table, state):
    sources = plan["registry"]["sources"]
    bytes_ = {
        m: sources[f"{m}/{matrix.seed_key(57)}"]["bytes"] for m in matrix.DGX_MODELS
    }
    candidate = matrix.DGX_CANDIDATES["C2"][0]
    reference = matrix.DGX_REFERENCES["C2"]
    l0 = matrix.DGX_REFERENCES["L0"]
    qualified = original_qualification(plan, candidate)
    memory_ratios = {
        k: Fraction(v[candidate], v[reference])
        for k, v in memory_table.items()
        if candidate in v and reference in v
    }
    c2, l0_results = [], []
    for name, spec in PROFILES.items():
        size = spec["size"]
        if state == "failed":
            c2.append(_failed(name, reference))
            l0_results.append(_failed(name, l0))
            continue

        def ratio(seed, boundary, quantity, size=size):
            row = seed_ratios.get((seed, boundary, size))
            return None if row is None else row[quantity]

        ratios = {
            candidate: {
                "speed": [ratio(s, "G-DEV", spec["speed"]) for s in matrix.SEEDS],
                "tail": [ratio(s, "G-DEV", "tail_speedup") for s in matrix.SEEDS],
                "e2e": [ratio(s, "G-E2E", spec["e2e"]) for s in matrix.SEEDS],
                "memory": [memory_ratios.get((s, "G-DEV", size)) for s in matrix.SEEDS],
            }
        }
        profile = {
            "name": name,
            "reference": reference,
            "candidates": [candidate],
            "admission": admission["profiles"][name]
            if admission
            else {"complete": False},
            "original_qualification": {candidate: qualified},
            "reference_measurements_complete": reference_complete(
                reference, size, seed_absolute, memory_table
            ),
            "ratios": ratios,
            "bytes": bytes_,
            "batch_independent": {candidate: True, reference: True},
            "speed_metric": spec["speed_metric"],
        }
        decided = selection.decide_runtime_profile(profile)
        decided["evidence"] = {
            q: [stats.as_text(v) for v in values]
            for q, values in ratios[candidate].items()
        }
        c2.append(decided)
        # L0: the same rule with no candidate. Missing admission or reference
        # evidence is no decision; L0-FP32 is never selected by default.
        l0_admission = {
            "complete": bool(admission and admission["profiles"][name]["complete"]),
            "reference_admitted": reference_admitted(admission, l0),
            "eligible": {},
            "ineligible_reasons": {},
        }
        decided = selection.decide_runtime_profile(
            {
                "name": name,
                "reference": l0,
                "candidates": [],
                "admission": l0_admission,
                "original_qualification": {},
                "reference_measurements_complete": reference_complete(
                    l0, size, seed_absolute, memory_table
                ),
                "ratios": {},
                "bytes": bytes_,
                "batch_independent": {l0: True},
                "speed_metric": spec["speed_metric"],
            }
        )
        decided["note"] = L0_NOTE
        l0_results.append(decided)
    if state == "failed":
        c2.append(
            {**_failed("storage", reference), "reasons": ["platform campaign failed"]}
        )
        l0_results.append(
            {**_failed("storage", l0), "reasons": ["platform campaign failed"]}
        )
    else:
        c2.append(
            selection.decide_storage(
                "storage",
                reference,
                [candidate],
                c2,
                bytes_,
                {candidate: True, reference: True},
            )
        )
        storage = selection.decide_storage(
            "storage", l0, [], l0_results, bytes_, {l0: True}
        )
        storage["note"] = L0_NOTE
        l0_results.append(storage)
    selections = {"C2": c2, "L0": l0_results}
    return selections, selection.summarize(matrix.DGX_PLATFORM, selections)


def compute(plan, plan_sha, scan, admission, completed, ledger_sequence):
    state = campaign_state(scan, admission, completed)
    summaries, blocks = _timing_tables(completed)
    seed_ratios = {k: _seed_level(v) for k, v in blocks.items()}
    seed_ratios = {k: v for k, v in seed_ratios.items() if v is not None}
    seed_absolute = {k: _seed_level(v) for k, v in summaries.items()}
    seed_absolute = {k: v for k, v in seed_absolute.items() if v is not None}
    mem = _memory_table(completed)
    memory_ratios = {
        k: Fraction(v["C2-P25-W"], v["C2-FP32"])
        for k, v in mem.items()
        if "C2-P25-W" in v and "C2-FP32" in v
    }
    selections, summary = _profiles(
        plan, admission, seed_ratios, seed_absolute, mem, state["state"]
    )
    absolute = {}
    for model in matrix.DGX_MODELS:
        for boundary in matrix.DGX_BOUNDARIES:
            for size in map(str, matrix.BATCH_SIZES):
                values = [
                    seed_absolute.get((s, boundary, size, model)) for s in matrix.SEEDS
                ]
                present = [v for v in values if v is not None]
                absolute[f"{model}/{boundary}/B={size}"] = {
                    "seeds": len(present),
                    **{
                        m: stats.describe_exact([v[m] for v in present], UNITS[m])
                        for m in METRICS
                    },
                    "seed_level": [_text(v) for v in values],
                    "descriptive": boundary == "G-HOST"
                    or size == "8"
                    or model == "L0-FP32",
                }
    ratios = {}
    for boundary in matrix.DGX_BOUNDARIES:
        for size in map(str, matrix.BATCH_SIZES):
            values = [seed_ratios.get((s, boundary, size)) for s in matrix.SEEDS]
            present = [v for v in values if v is not None]
            ratios[f"C2-P25-W_vs_C2-FP32/{boundary}/B={size}"] = {
                "seeds": len(present),
                **{
                    q: stats.describe_exact([v[q] for v in present], "ratio")
                    for q in ("latency_speedup", "tail_speedup", "throughput_ratio")
                },
                "seed_level": [_text(v) for v in values],
                "blocks": {
                    str(s): {
                        str(r): _text(row)
                        for r, row in sorted(
                            blocks.get((s, boundary, size), {}).items()
                        )
                    }
                    for s in matrix.SEEDS
                },
                "descriptive": boundary == "G-HOST" or size == "8",
            }
    memory_summary = {}
    for (seed, boundary, size), row in sorted(mem.items()):
        for model, value in row.items():
            key = f"{model}/{boundary}/B={size}"
            memory_summary.setdefault(key, {"observation_peak_allocated_bytes": {}})
            memory_summary[key]["observation_peak_allocated_bytes"][str(seed)] = value
    for key, row in memory_summary.items():
        values = list(row["observation_peak_allocated_bytes"].values())
        row["observation_peak_allocated_mib"] = stats.describe_exact(
            [Fraction(v, stats.MIB) for v in values], "MiB"
        )
    memory_ratio_summary = {}
    for boundary in matrix.DGX_MEMORY_BOUNDARIES:
        for size in map(str, matrix.BATCH_SIZES):
            values = [memory_ratios.get((s, boundary, size)) for s in matrix.SEEDS]
            present = [v for v in values if v is not None]
            memory_ratio_summary[f"C2-P25-W_over_C2-FP32/{boundary}/B={size}"] = {
                "seed_level": [stats.as_text(v) for v in values],
                **stats.describe_exact(present, "ratio"),
            }
    repetitions = {
        f"{model}/{matrix.seed_key(s)}/{b}/B={size}": {
            str(r): {m: float(v[m]) for m in METRICS} for r, v in sorted(rows.items())
        }
        for (s, b, size, model), rows in sorted(summaries.items())
    }
    return {
        "schema_version": matrix.SCHEMA,
        "platform": matrix.DGX_PLATFORM,
        "plan_sha256": plan_sha,
        "ledger_sequence": ledger_sequence,
        "campaign": state,
        "totals": scan["totals"],
        "ceilings": matrix.EXPECTED_DGX_BUDGET["ceilings"],
        "admission": None
        if admission is None
        else {
            k: admission[k]
            for k in ("status", "hard_failures", "candidates", "profiles")
        },
        "timing": {
            "absolute": absolute,
            "matched_ratios": ratios,
            "repetitions": repetitions,
        },
        "memory": {
            "primary_metric": "observation-phase peak allocated bytes (PyTorch caching allocator)",
            "scope": "Allocator figures exclude the CUDA context and driver allocations and are never summed with host RSS",
            "per_model": memory_summary,
            "ratios": memory_ratio_summary,
        },
        "selections": selections,
        "summary": summary,
        "thresholds": {k: stats.as_text(v) for k, v in selection.THRESHOLDS.items()},
        "labels": {
            "descriptive": "G-HOST, B=8 and every L0-FP32 value enter no decision",
            "cross_platform": "No ratio is formed across platforms, campaigns or architectures",
        },
    }


def aggregate(root):
    plan, plan_sha, scan, admission, completed = collect(root)
    require(
        not admission_unsealed(admission, completed),
        "Admission complete but not sealed: rerun admit to recover the seal "
        "before aggregating",
    )
    results = compute(plan, plan_sha, scan, admission, completed, len(scan["charges"]))
    digest = record_sha256(results)
    folder = root / "aggregates" / digest
    if not folder.exists():
        folder.mkdir(parents=True)
        publish(folder / "results.json", results)
    pointer = identity(folder / "results.json")
    require(pointer["canonical_sha256"] == digest, "Aggregate identity differs")
    return results, pointer


# ------------------------------------------------------------------ verification

PHASE_COMMANDS = {"admission": "admit", "pilot": "pilot", "remaining": "continue"}


def _preplan_self_check(root, plan):
    preflight = root / "preflight.json"
    require(identity(preflight) == plan["preflight"], "Preflight record differs")
    contract = read(preflight)["runtime"]
    require(contract == plan["runtime"], "Plan runtime differs from preflight")
    return contract


def check_plan(root, plan):
    require(
        plan["schema_version"] == matrix.SCHEMA
        and plan["protocol"]["lf_sha256"] == matrix.PROTOCOL_SHA256
        and plan["budget"] == matrix.check_frozen_budget()
        and plan["matrix"]["order"] == matrix.dgx_execution_order(),
        "Plan protocol, budget or matrix differs",
    )
    check_report(plan["registry"])
    return _preplan_self_check(root, plan)


def _self_checks(root, scan, contract):
    for item in scan["self_checks"]:
        if item["status"] == "completed":
            directory = ledger.attempt_dir(root, item["charge"])
            pointer = item["body"]["records"]["record.json"]
            require(identity(directory / "record.json") == pointer, "Self-check seal")
            require(
                check_self_check(read(directory / "record.json"), contract),
                "A sealed self-check completion did not pass",
            )


def _terminal(attempt):
    """An attempt after which the protocol permits no further charge."""
    if attempt["status"] in ("interrupted", "awaiting_receipt"):
        return "an unresolved attempt"
    if attempt["status"] == "failed":
        if attempt["category"] in ledger.BLOCKING:
            return f"a blocking {attempt['category']} failure"
        if attempt["charge"]["kind"] in ledger.UNIT_KINDS and (
            attempt["charge"]["attempt"] > 1
        ):
            return "an exhausted retry"
    return None


def check_journal(root, plan, plan_sha, scan):
    """Invocations, self-checks, phases, matrix order and retries are consistent.

    * invocations are numbered 1, 2, ... and each self-check directly follows the
      charge of its invocation;
    * a unit is charged only in an invocation whose self-check passed, by the
      command of its phase, in the frozen matrix order, after every earlier unit
      completed, and only after the plan was published;
    * nothing is charged after a blocking failure, an exhausted retry or an
      unresolved attempt (a later invocation would have recovered it first);
    * the plan was published by a ``plan`` invocation right after its passed
      self-check, and no ``plan`` invocation follows the publication.
    """
    units = matrix.dgx_units()
    order = matrix.dgx_execution_order()
    position = {u: i for i, u in enumerate(order)}
    phases = {p: set(matrix.phase_units(p)) for p in PHASE_COMMANDS}
    checks = {s["charge"]["invocation"]: s for s in scan["self_checks"]}
    attempts = {
        a["charge"]["sequence"]: a for rows in scan["units"].values() for a in rows
    }
    attempts.update({s["charge"]["sequence"]: s for s in scan["self_checks"]})
    completing = {
        uid: rows[-1]["charge"]["sequence"]
        for uid, rows in scan["units"].items()
        if rows[-1]["status"] == "completed"
    }
    published = plan["published_after_sequence"]
    current, terminal = None, None
    for c in scan["charges"]:
        sequence = c["sequence"]
        require(
            terminal is None,
            f"Charge {sequence} follows {terminal[1]} at charge {terminal[0]}"
            if terminal
            else "",
        )
        if c["kind"] == "invocation":
            require(
                c["invocation"] == (current["invocation"] + 1 if current else 1)
                and c["command"] in ledger.EXECUTION_COMMANDS,
                f"Invocation charge {sequence} is misnumbered or not execution-capable",
            )
            require(
                c["command"] != "plan" or sequence <= published,
                "A plan invocation follows the plan publication",
            )
            current = c
            continue
        require(
            current is not None and c["invocation"] == current["invocation"],
            f"Charge {sequence} is not bound to the open invocation",
        )
        if c["kind"] == "self-check":
            require(
                sequence == current["sequence"] + 1,
                f"Self-check {sequence} does not directly follow its invocation",
            )
        else:
            check = checks.get(c["invocation"])
            uid = c["unit"]
            require(
                check is not None and check["status"] == "completed",
                f"Unit {uid} was charged without a passed self-check in its invocation",
            )
            require(
                sequence > published
                and c.get("phase") in PHASE_COMMANDS
                and PHASE_COMMANDS[c["phase"]] == current["command"]
                and uid in phases[c["phase"]]
                and units[uid]["kind"] == c["kind"],
                f"Charge {sequence} differs from its phase, command or matrix unit",
            )
            earlier = order[: position[uid]]
            require(
                all(completing.get(u, sequence) < sequence for u in earlier),
                f"Unit {uid} was charged before every earlier unit completed",
            )
        reason = _terminal(attempts[sequence])
        if reason:
            terminal = (sequence, reason)
    planner = next(
        (
            s
            for s in scan["self_checks"]
            if s["charge"]["sequence"] == plan["pre_plan_self_check"]["charge"]
        ),
        None,
    )
    invocations = {c["invocation"]: c for c in scan["invocations"]}
    require(
        planner is not None
        and planner["status"] == "completed"
        and planner["completion"] == plan["pre_plan_self_check"]["completion"]
        and invocations[planner["charge"]["invocation"]]["command"] == "plan"
        and planner["charge"]["sequence"] == published,
        "Plan is not bound to the passed self-check of its plan invocation",
    )
    check_manifests(root, plan, scan, checks)


def manifest_path(root, invocation):
    return root / "invocations" / f"{invocation:03d}" / "invocation.json"


def references(root, scan, sequence):
    """Completed units, as of an invocation charge, by attempt path and receipt."""
    result = {}
    for uid, rows in scan["units"].items():
        prior = [a for a in rows if a["charge"]["sequence"] < sequence]
        if prior and prior[-1]["status"] == "completed":
            charge = prior[-1]["charge"]
            result[uid] = {
                "attempt": ledger.attempt_dir(root, charge)
                .relative_to(root)
                .as_posix(),
                "receipt": identity(ledger.receipt_path(root, charge["sequence"])),
            }
    return dict(sorted(result.items()))


def manifest(root, charge, plan_sha, contract, power, self_check, scan, source, utc):
    """Resume manifest of one invocation, published after its self-check passes.

    It binds the invocation to the plan digest, source fingerprint, runtime
    contract, power observation and core affinity, and references every completed
    unit it resumes from by root-relative attempt path, receipt and absolute path.
    """
    refs = references(root, scan, charge["sequence"])
    for row in refs.values():
        row["absolute_attempt"] = str(root.joinpath(*row["attempt"].split("/")))
    return {
        "schema_version": matrix.SCHEMA,
        "invocation": charge["invocation"],
        "command": charge["command"],
        "charge_sha256": record_sha256(charge),
        "plan_sha256": plan_sha,
        "measurement_source_sha256": source,
        "runtime_expected_sha256": record_sha256(contract["expected"]),
        "cpu_affinity": contract["core_selection"]["selected"],
        "power": power,
        "self_check": self_check,
        "references": refs,
        "utc": utc,
    }


def check_manifests(root, plan, scan, checks):
    preflight = read(root / "preflight.json")
    unit_invocations = {
        c["invocation"] for c in scan["charges"] if c["kind"] in ledger.UNIT_KINDS
    }
    for charge in scan["invocations"]:
        n = charge["invocation"]
        path = manifest_path(root, n)
        if not path.exists():
            require(
                n not in unit_invocations,
                f"Invocation {n} charged units without its resume manifest",
            )
            continue
        body = read(path)
        reference = plan if charge["plan"] is not None else preflight
        check = checks.get(n)
        require(
            check is not None
            and check["status"] == "completed"
            and body["self_check"] == check["completion"]
            and body["invocation"] == n
            and body["command"] == charge["command"]
            and body["charge_sha256"] == record_sha256(charge)
            and body["plan_sha256"] == charge["plan"]
            and body["measurement_source_sha256"]
            == reference["measurement_source_sha256"]
            and body["runtime_expected_sha256"]
            == record_sha256(reference["runtime"]["expected"])
            and body["cpu_affinity"]
            == reference["runtime"]["core_selection"]["selected"]
            and power_matches({"power": reference["power"]}, body["power"]),
            f"Invocation {n} manifest differs from its plan, runtime or self-check",
        )
        expected = references(root, scan, charge["sequence"])
        stored = {
            u: {k: r[k] for k in ("attempt", "receipt")}
            for u, r in body["references"].items()
        }
        require(
            stored == expected,
            f"Invocation {n} references differ from the units completed before it",
        )


def check_admission_seal(root, plan, scan, admission, completed):
    """The sealed admission binds the receipts of the completed admission units."""
    ids = matrix.phase_units("admission")
    if not all(u in completed for u in ids):
        require(admission is None, "Admission sealed before all replays completed")
        return
    require(
        admission is not None,
        "Admission complete but not sealed: rerun admit to recover the seal "
        "from the completed replays (uncharged)",
    )
    recomputed = outcomes(plan, admission_workers(completed))
    require(
        set(admission) == {*recomputed, "receipts", "sealed_after_sequence"}
        and same_record({k: admission[k] for k in recomputed}, recomputed),
        "Sealed admission outcome differs from its replays",
    )
    receipts = {
        uid: identity(
            ledger.receipt_path(root, scan["units"][uid][-1]["charge"]["sequence"])
        )
        for uid in ids
    }
    last = max(c["sequence"] for c in scan["charges"] if c["kind"] == "admission")
    require(
        admission["receipts"] == receipts
        and last <= admission["sealed_after_sequence"] <= len(scan["charges"]),
        "Admission receipts differ from the completed admission units",
    )


def admission_seal_body(root, plan, scan, completed):
    """The admission seal: outcomes, the replays' receipts and the ledger sequence.

    Used both when ``admit`` seals at the end of its replays and when it recovers
    a seal whose publication was interrupted, so the two are identical.
    """
    ids = matrix.phase_units("admission")
    require(all(u in completed for u in ids), "Admission is not complete")
    body = outcomes(plan, admission_workers(completed))
    body["sealed_after_sequence"] = len(scan["charges"])
    body["receipts"] = {
        uid: identity(
            ledger.receipt_path(root, scan["units"][uid][-1]["charge"]["sequence"])
        )
        for uid in ids
    }
    return body


def admission_unsealed(admission, completed):
    """Every admission replay completed but the seal was never published."""
    return admission is None and all(
        u in completed for u in matrix.phase_units("admission")
    )


def recover_admission(root):
    """Rebuild a missing admission seal from validated evidence; charges nothing.

    Validates every completed record, the plan, every self-check and its
    pre-launch evidence, the plan binding of every charge, the journal and the
    resume manifests, exactly as before a charged invocation. Then refuses unless
    the missing seal is the only inconsistency: no charge after the last
    admission replay, no timing or memory charge, no authorization, pilot backup
    receipt or aggregate at or after that point. Returns the seal body.
    """
    require(not (root / "admission.json").exists(), "Admission already sealed")
    plan, _, scan, admission, completed = _validated(root)
    require(
        admission_unsealed(admission, completed),
        "Admission is not complete; rerun admit to continue its replays",
    )
    admitted = [c["sequence"] for c in scan["charges"] if c["kind"] == "admission"]
    later = [c for c in scan["charges"] if c["sequence"] > max(admitted)]
    require(
        not later
        and not any(c["kind"] in ("timing", "memory") for c in scan["charges"]),
        "Charges after the last admission replay are inconsistent with a missing "
        "admission seal",
    )
    for name in ("authorization.json", "backups/pilot.json"):
        require(
            not (root / name).exists(),
            f"{name} is inconsistent with a missing admission seal",
        )
    sequence = len(scan["charges"])
    for path in sorted((root / "aggregates").glob("*/results.json")):
        require(
            read(path)["ledger_sequence"] < sequence,
            "A stored aggregate is inconsistent with a missing admission seal",
        )
    body = admission_seal_body(root, plan, scan, completed)
    require(body["sealed_after_sequence"] == max(admitted), "Admission seal sequence")
    return body


def check_authorization(root, plan_sha, scan):
    """Rebuild the sealed authorization at its own ledger sequence."""
    path = root / "authorization.json"
    if not path.exists():
        return None
    body = read(path)
    sequence = body.get("ledger_sequence")
    require(
        type(sequence) is int and 0 < sequence <= len(scan["charges"]),
        "Authorization ledger sequence is invalid",
    )
    _, _, view, admission, completed = collect(root, upto=sequence)
    return authorization.check(
        root,
        body,
        plan_sha,
        view,
        admission,
        completed,
        [c["operator"] for c in scan["invocations"]],
    )


def check_pilot_receipt(root, plan_sha, scan, auth):
    """The pilot backup receipt covers the authorized evidence, which is unchanged."""
    path = root / "backups" / "pilot.json"
    remaining = [c for c in scan["charges"] if c.get("phase") == "remaining"]
    if not path.exists():
        require(not remaining, "Remaining phase ran without a verified pilot backup")
        return None
    require(auth is not None, "Pilot backup receipt without an authorization")
    receipt = read(path)
    sequence = receipt.get("ledger_sequence")
    require(
        receipt.get("schema_version") == matrix.SCHEMA
        and receipt.get("kind") == "pilot"
        and receipt.get("parent") == auth["backup_parent"]
        and type(sequence) is int
        and auth["ledger_sequence"] <= sequence <= len(scan["charges"])
        and all(c["sequence"] > sequence for c in remaining),
        "Pilot backup receipt is not bound to the authorization and ledger",
    )
    evidence = receipt["evidence"]
    prefix = receipt["root_name"] + "/"
    require(
        record_sha256(evidence) == receipt["evidence_inventory_sha256"]
        and len(evidence) == receipt["members"]
        and all(name.startswith(prefix) for name in evidence),
        "Pilot backup member inventory is inconsistent",
    )
    files = {name[len(prefix) :]: digest for name, digest in evidence.items()}
    charges = [
        ledger.charge_path(root, c["sequence"]).relative_to(root).as_posix()
        for c in scan["charges"]
        if c["sequence"] <= sequence
    ]
    require(
        all(files.get(r) == e["sha256"] for r, e in auth["root_inventory"].items())
        and files.get("authorization.json") == fingerprint(root / "authorization.json")
        and all(name in files for name in charges),
        "Pilot backup does not cover the authorized evidence and ledger",
    )
    for relative, digest in files.items():
        live = root.joinpath(*relative.split("/"))
        require(
            live.is_file() and fingerprint(live) == digest,
            f"Pilot evidence changed after its backup: {relative}",
        )
    verification = receipt["verification"]
    require(
        verification["pilot"] is True and verification["plan_sha256"] == plan_sha,
        "Pilot backup verification differs from the plan",
    )
    return receipt


def _validated(root):
    """Records, plan, self-checks, pre-launch evidence, plan binding and journal."""
    plan, plan_sha, scan, admission, completed = collect(root)
    contract = check_plan(root, plan)
    _self_checks(root, scan, contract)
    authorization.check_all_prelaunch(plan, scan)
    for charge in scan["charges"]:
        before = charge["sequence"] <= plan["published_after_sequence"]
        require(
            charge["plan"] == (None if before else plan_sha),
            "Charge bound to a different plan",
        )
    check_journal(root, plan, plan_sha, scan)
    return plan, plan_sha, scan, admission, completed


def check_evidence(root):
    """Every check that precedes a charged invocation and offline verification.

    Re-validates every completed unit's sealed records (``collect``), the plan,
    every self-check, the plan binding of every charge, the journal, the resume
    manifests, the reconstructed pre-launch observations of every completed
    unit and self-check, the sealed admission and its receipts, the continuation
    authorization and the pilot backup receipt. Raises on any inconsistency.
    """
    plan, plan_sha, scan, admission, completed = _validated(root)
    check_admission_seal(root, plan, scan, admission, completed)
    later = [c for c in scan["charges"] if c["kind"] in ("timing", "memory")]
    if later:
        require(
            admission is not None
            and admission["status"] == "complete"
            and all(c["sequence"] > admission["sealed_after_sequence"] for c in later),
            "Timing or memory charged before a complete admission",
        )
    auth = check_authorization(root, plan_sha, scan)
    remaining = [c for c in later if c["phase"] == "remaining"]
    require(
        not remaining
        or (
            auth is not None
            and all(c["sequence"] > auth["ledger_sequence"] for c in remaining)
        ),
        "Remaining phase ran without the independent authorization",
    )
    receipt = check_pilot_receipt(root, plan_sha, scan, auth)
    return {
        "plan": plan,
        "plan_sha256": plan_sha,
        "scan": scan,
        "admission": admission,
        "completed": completed,
        "authorization": auth,
        "pilot_backup": receipt,
    }


def verify(root, *, pilot=False):
    """Re-read and re-validate everything, then reproduce every stored aggregate."""
    evidence = check_evidence(root)
    plan, plan_sha = evidence["plan"], evidence["plan_sha256"]
    scan, admission, completed = (
        evidence["scan"],
        evidence["admission"],
        evidence["completed"],
    )
    if pilot:
        require(
            all(u in completed for u in matrix.phase_units("pilot")),
            "Pilot is not complete",
        )
    stored = (
        sorted((root / "aggregates").glob("*/results.json"))
        if (root / "aggregates").exists()
        else []
    )
    for path in stored:
        body = read(path)
        _, _, again, adm, done = collect(root, upto=body["ledger_sequence"])
        recomputed = compute(plan, plan_sha, again, adm, done, body["ledger_sequence"])
        require(
            same_record(body, recomputed) and path.parent.name == record_sha256(body),
            f"Stored aggregate does not reproduce from the raw records: {path}",
        )
    current = compute(plan, plan_sha, scan, admission, completed, len(scan["charges"]))
    return {
        "plan_sha256": plan_sha,
        "campaign": current["campaign"],
        "verified_units": len(completed),
        "verified_aggregates": [p.parent.name for p in stored],
        "current_aggregate_sha256": record_sha256(current),
        "current_aggregate_stored": any(
            p.parent.name == record_sha256(current) for p in stored
        ),
        "selections": {
            arch: [(p["profile"], p["decision"], p["selected"]) for p in rows]
            for arch, rows in current["selections"].items()
        },
    }
