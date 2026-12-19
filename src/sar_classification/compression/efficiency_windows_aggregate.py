"""Windows schema-4 validation, exact aggregation, L0 branch decision and verification.

Validators are shared by the orchestrator, which seals a probe or unit only after
its records validate, and by ``verify``, which re-reads every record. Aggregation
reconstructs every per-worker summary as an exact rational from the raw integer
nanoseconds, forms matched block ratios within the shared triplet blocks (C2-P25-W
and C2-DYN-LIN over C2-FP32 and the fixed-orientation C2-P25-W over C2-DYN-LIN
direct ratios), seed-level medians of three and five-seed descriptions, and applies
the pure selection rule to the four Windows runtime profiles (single-image and
batch throughput at 1 and 4 threads) and the storage profile of each architecture.

Windows memory decisions use the observation-phase peak working set of the fresh
isolated W-MO memory workers. Under the import branch the L0 timing comes from the
imported historical schema-3 pairs and the L0 memory from fresh workers; they are
labelled as two campaigns and no ratio is formed between them.

``check_evidence`` precedes every charged invocation and offline verification.
"""

from fractions import Fraction
from pathlib import Path

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import require, same_record
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_memory as memory
from . import efficiency_selection as selection
from . import efficiency_statistics as stats
from . import efficiency_windows_admission as wadmission
from . import efficiency_windows_authorization as authorization
from . import efficiency_windows_import as history
from . import efficiency_windows_matrix as windows
from . import efficiency_windows_runtime as contract
from .combined_ledger import identity, publish, read
from .efficiency_admission import check_replay
from .efficiency_aggregate import (
    BLOCKING_EVIDENCE,
    METRICS,
    PROFILES,
    SOURCE_FIELDS,
    UNITS,
    ContractEvidenceError,
    EvidenceError,
    SourceEvidenceError,
    _check,
    _seed_level,
    _text,
    original_qualification,
    references,
    unit_records,
)
from .efficiency_windows_sources import check_report

ORACLE = "dynamic_numerics.require_dynamic_numerics"
ORACLE_PASSED = {"check": ORACLE, "passed": True}
DECISION = "l0-branch-decision.json"
CONTRACT_FIELDS = ("threads", "interop_threads", "affinity")
COMPARISONS = {"C2": ("C2-P25-W", "C2-DYN-LIN"), "L0": ("L0-DYN-LIN",)}
DIRECT = "direct"
MODE_BOUNDARY = {mode: boundary for boundary, mode in windows.BOUNDARIES.items()}
INDEPENDENT = {m: m not in windows.DYNAMIC for m in windows.MODELS}
PHASE_COMMANDS = windows.PHASE_COMMANDS

__all__ = [
    "BLOCKING_EVIDENCE",
    "aggregate",
    "check_evidence",
    "check_unit",
    "collect",
    "compute",
    "verify",
]


class OracleEvidenceError(EvidenceError):
    """A record shows a production-oracle failure: blocking, never retried."""

    category = "oracle"


BLOCKING = (*BLOCKING_EVIDENCE, OracleEvidenceError)


# ------------------------------------------------------------------ validation


def _entry(plan, model, seed):
    return plan["registry"]["sources"][f"{model}/{matrix.seed_key(seed)}"]


def check_runtime(runtime, plan, threads, where):
    differences = contract.compare(
        runtime, plan["runtime"]["configurations"][str(threads)]
    )
    _check(
        not differences,
        f"Runtime contract differs in {where}: {differences}",
        ContractEvidenceError,
    )


def _identity_differences(record, expected, where):
    differences = {k: v for k, v in expected.items() if record.get(k) != v}
    message = f"Worker identity differs from its plan entry in {where}"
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


def check_common(record, plan, plan_sha, charge, unit, model, member):
    expected = {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "plan_sha256": plan_sha,
        "charge_sequence": charge["sequence"],
        "charge_sha256": record_sha256(charge),
        "unit": unit["id"],
        "probe": None,
        "attempt": charge["attempt"],
        "member_index": member,
        "model": model,
        "seed": unit.get("seed"),
        "boundary": unit.get("boundary"),
        "workload": unit.get("workload"),
        "repetition": unit.get("repetition"),
        "batch_size": unit.get("batch_size"),
        "threads": unit["threads"],
        "interop_threads": windows.INTEROP_THREADS,
        "affinity": list(windows.AFFINITY),
        "reviewed_revision": plan["reviewed_revision"],
        "measurement_source_sha256": plan["measurement_source_sha256"],
    }
    _identity_differences(record, expected, unit["id"])
    check_runtime(record["runtime"], plan, unit["threads"], unit["id"])
    if unit["kind"] == "memory":
        audit = record["pre_m0_audit"]
        _check(
            "oracle" not in record
            and audit["oracle_in_process"] is False
            and audit["dispatched_operators"] == [],
            f"Memory worker ran a kernel or the oracle before M0 in {unit['id']}",
        )
    else:
        _check(
            record["oracle"] == ORACLE_PASSED,
            f"Production oracle did not pass in {unit['id']}",
            OracleEvidenceError,
        )
    entry = _entry(plan, model, unit["seed"])
    checkpoint = record["checkpoint"]
    _check(
        (
            checkpoint["loader"],
            checkpoint["checkpoint_sha256"],
            checkpoint["archive_sha256"],
            checkpoint["bytes"],
            checkpoint["state_sha256"],
        )
        == (
            entry["loader"],
            entry["checkpoint"]["sha256"],
            (entry["archive"] or {}).get("sha256"),
            entry["bytes"],
            entry["tensor_state_sha256"],
        ),
        f"Worker model identity differs in {unit['id']}",
        SourceEvidenceError,
    )
    _check(
        all(type(v) is int and v >= 0 for v in checkpoint["load_ns"].values()),
        f"Worker load durations are invalid in {unit['id']}",
    )


def check_timing(record, plan, unit):
    """Validate one timing worker; returns the exact summaries per batch size."""
    require(record["kind"] == "timing_worker", "Not a timing worker record")
    require(record["family"] == unit["family"], "Timing family differs")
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
            == {
                "shape": [scheduled["timed_batch_image_counts"][-1], 3],
                "finite": True,
                "capture": windows.FINAL_LOGIT_CAPTURE,
            }
            and contract.power_matches(plan["runtime"], cell["power_before"])
            and contract.power_matches(plan["runtime"], cell["power_after"]),
            f"Timing cell B={size} differs from its schedule in {unit['id']}",
        )
        exact = stats.exact_summary(cell["raw_duration_ns"], processed)
        stats.check_stored_summary(cell, exact, f"{unit['id']} B={size}")
        summaries[size] = exact
    return summaries


def check_power_rows(rows, plan, names, what):
    """Power rows recorded around a worker's workloads match the plan contract."""
    require(
        isinstance(rows, dict)
        and set(rows) == set(names)
        and all(
            set(rows[n]) == {"before", "after"}
            and contract.power_matches(plan["runtime"], rows[n]["before"])
            and contract.power_matches(plan["runtime"], rows[n]["after"])
            for n in names
        ),
        f"{what}: power around the workload differs from the plan contract",
    )


def check_memory(record, plan, plan_sha, charge, unit, root, probes):
    """Validate one memory worker and its group-probe binding; returns its bytes.

    The bound probe must be a passed group probe of the same invocation, charged
    before the memory worker, for the same plan, group, threads and runtime.
    """
    require(record["kind"] == "memory_worker", "Not a memory worker record")
    require(record["group"] == unit["group"], "Memory group differs")
    power = record.get("power")
    require(
        isinstance(power, dict)
        and set(power) == {"before_workload", "after_workload"}
        and all(contract.power_matches(plan["runtime"], v) for v in power.values()),
        f"Memory power around the workload differs in {unit['id']}",
    )
    scheduled = plan["registry"]["workloads"][unit["workload"]]["schedules"][
        str(unit["batch_size"])
    ]
    raw = record["raw"]
    memory.check_order(raw["events"], matrix.MEMORY_WARMUP, matrix.MEMORY_OBSERVED)
    sampling = memory.summarize_pair_samples(raw["sampler_log"])
    derived = memory.derive_windows(raw)
    primary = derived["primary_metric"]["bytes"]
    secondary = derived["secondary_metric"]["bytes"]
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
        and raw["sampler_interval_s"] == plan["memory"]["sampler_interval_s"]
        and raw["vmhwm_reset_succeeded"] is False,
        f"Stored memory sample summaries differ from the samples in {unit['id']}",
    )
    require(
        same_record(record["derived"], derived)
        and type(primary) is int
        and primary > 0
        and type(secondary) is int
        and secondary > 0
        and all("allocator" not in raw["points"][p] for p in memory.PHASES),
        f"Memory record differs in {unit['id']}",
    )
    binding = record["probe_binding"]
    probe = probes.get(binding["probe_sequence"])
    bound = None if probe is None else probe["charge"]
    _check(
        probe is not None
        and probe["status"] == "completed"
        and bound["sequence"] == binding["probe_sequence"]
        and bound["invocation"] == charge["invocation"]
        and bound["sequence"] < charge["sequence"]
        and bound["plan"] == plan_sha == charge["plan"]
        and bound.get("platform") == windows.PLATFORM
        and bound["group"] == unit["group"]
        and bound["threads"] == unit["threads"]
        and bound["probe"] == binding["probe"],
        f"Memory worker is not bound to a passed earlier group probe of its "
        f"invocation, plan and group in {unit['id']}",
        ContractEvidenceError,
    )
    path = ledger.attempt_dir(root, bound) / "record.json"
    probe_record = read(path)
    _check(
        identity(path)["canonical_sha256"] == binding["record_sha256"]
        and probe_record["plan_sha256"] == plan_sha
        and probe_record["group"] == unit["group"]
        and probe_record["charge_sequence"] == bound["sequence"]
        and probe_record["oracle"]["passed"] is True
        and probe_record["runtime"] == record["runtime"]
        and binding["runtime_sha256"] == record_sha256(record["runtime"]),
        f"Memory runtime record differs from its group probe in {unit['id']}",
        ContractEvidenceError,
    )
    return {"working_set": primary, "private_commit": secondary}


def check_admission(record, plan, unit):
    require(record["kind"] == "admission_worker", "Not an admission worker record")
    phase = plan["registry"]["validation_phase"]
    binding = record["binding"]
    checkpoint = record["checkpoint"]
    require(
        binding["unit"] == unit["id"]
        and binding["model"] == unit["model"]
        and binding["seed"] == unit["seed"]
        and binding["threads"] == unit["threads"]
        and binding["state_sha256"] == checkpoint["state_sha256"]
        and binding["archive_sha256"] == checkpoint["archive_sha256"]
        and binding["checkpoint_sha256"] == checkpoint["checkpoint_sha256"],
        "Admission binding differs",
    )
    for name, schedule in matrix.ADMISSION_SCHEDULES.items():
        check_replay(record[name], phase, schedule, binding)
    check_power_rows(
        record.get("power"),
        plan,
        tuple(matrix.ADMISSION_SCHEDULES),
        f"Admission {unit['id']}",
    )


def check_probe(record, runtime_contract, charge, plan_sha):
    """One oracle probe record: identity, contract of its configuration, oracle."""
    require(record["kind"] == "oracle_probe", "Not an oracle probe record")
    expected = {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "plan_sha256": plan_sha,
        "charge_sequence": charge["sequence"],
        "charge_sha256": record_sha256(charge),
        "probe": charge["probe"],
        "group": charge["group"],
        "threads": charge["threads"],
        "interop_threads": windows.INTEROP_THREADS,
        "affinity": list(windows.AFFINITY),
    }
    _identity_differences(record, expected, charge["probe"])
    differences = contract.compare(
        record["runtime"], runtime_contract["configurations"][str(charge["threads"])]
    )
    _check(
        not differences,
        f"Probe runtime contract differs: {differences}",
        ContractEvidenceError,
    )
    require(
        record["runtime_sha256"] == record_sha256(record["runtime"]),
        "Probe runtime digest differs",
    )
    _check(
        record["oracle"] == ORACLE_PASSED,
        "The production oracle failed in a probe",
        OracleEvidenceError,
    )


def check_unit(records, plan, plan_sha, charge, unit, root, probes):
    """Validate every record of one unit attempt; returns its summary evidence."""
    if unit["kind"] == "timing":
        result = {}
        for i, model in enumerate(unit["members"]):
            record = records[f"member-{i}.json"]
            check_common(record, plan, plan_sha, charge, unit, model, i)
            result[model] = check_timing(record, plan, unit)
        return result
    record = records["record.json"]
    check_common(record, plan, plan_sha, charge, unit, unit["model"], None)
    if unit["kind"] == "memory":
        return check_memory(record, plan, plan_sha, charge, unit, root, probes)
    check_admission(record, plan, unit)
    return None


# ------------------------------------------------------------------ collection


def load_plan(root):
    path = root / "plan.json"
    return read(path), identity(path)["canonical_sha256"]


def probe_index(scan):
    return {p["charge"]["sequence"]: p for p in scan["probes"]}


def view(scan, upto):
    """The ledger scan as it stood at charge ``upto``."""
    charges = [c for c in scan["charges"] if c["sequence"] <= upto]
    units = {
        u: [a for a in attempts if a["charge"]["sequence"] <= upto]
        for u, attempts in scan["units"].items()
    }
    return {
        **scan,
        "charges": charges,
        "totals": ledger.totals(charges),
        "invocations": [c for c in scan["invocations"] if c["sequence"] <= upto],
        "units": {u: a for u, a in units.items() if a},
        "probes": [p for p in scan["probes"] if p["charge"]["sequence"] <= upto],
    }


def collect(root, upto=None):
    """Plan, scan, admission, decision and validated records up to ``upto``."""
    root = Path(root)
    plan, plan_sha = load_plan(root)
    scan = ledger.scan(root)
    if upto is not None:
        scan = view(scan, upto)
    units = windows.units()
    admission = decision = None
    if (root / "admission.json").exists():
        admission = read(root / "admission.json")
        if upto is not None and admission["sealed_after_sequence"] > upto:
            admission = None
    if (root / DECISION).exists():
        decision = read(root / DECISION)
        if upto is not None and decision["sealed_after_sequence"] > upto:
            decision = None
    probes = probe_index(scan)
    completed = {}
    position = {u: i for i, u in enumerate(windows.execution_order())}
    for uid in sorted(scan["units"], key=position.__getitem__):
        last = scan["units"][uid][-1]
        if last["status"] != "completed":
            continue
        records = unit_records(root, last)
        evidence = check_unit(
            records, plan, plan_sha, last["charge"], units[uid], root, probes
        )
        completed[uid] = {"records": records, "evidence": evidence}
    return plan, plan_sha, scan, admission, decision, completed


def admission_workers(completed):
    return {
        (u["model"], u["seed"], u["threads"]): completed[u["id"]]["records"][
            "record.json"
        ]
        for u in windows.admission_units()
        if u["id"] in completed
    }


def admission_launches(scan):
    counts = {}
    units = windows.units()
    for c in scan["charges"]:
        if c["kind"] == "admission":
            unit = units[c["unit"]]
            key = (unit["model"], unit["seed"])
            counts[key] = counts.get(key, 0) + 1
    return counts


def admission_exhausted(scan):
    """Admission units without evidence whose technical retry is used up.

    A unit is exhausted after two failed technical attempts, or after one when its
    model-seed has used all three launches shared across its thread workers.
    """
    launches = admission_launches(scan)
    cap = windows.EXPECTED_WINDOWS_BUDGET["ceilings"][
        "admission_launches_per_model_seed"
    ]
    exhausted = []
    for unit in windows.admission_units():
        attempts = scan["units"].get(unit["id"], [])
        state = ledger.unit_state(attempts)
        if state == "exhausted" or (
            state == "retry" and launches.get((unit["model"], unit["seed"]), 0) >= cap
        ):
            exhausted.append(unit["id"])
    return exhausted


def admission_settled(scan, completed):
    exhausted = set(admission_exhausted(scan))
    return all(
        u in completed or u in exhausted for u in windows.phase_units("admission")
    )


# ------------------------------------------------------------------ aggregation


def branch_of(decision):
    return None if decision is None else decision["branch"]


def required_units(decision):
    """Non-admission units the campaign must complete under its sealed branch."""
    units = windows.units()
    return [
        u
        for u in windows.planned_units(branch_of(decision))
        if units[u]["kind"] != "admission"
    ]


def campaign_state(scan, admission, decision, completed):
    blocked = [
        u for u, a in scan["units"].items() if ledger.unit_state(a) == "blocked"
    ] + [
        p["charge"]["probe"] + f" (charge {p['charge']['sequence']})"
        for p in scan["probes"]
        if p["status"] == "failed" and p["category"] in ledger.BLOCKING
    ]
    exhausted = [
        u
        for u, a in scan["units"].items()
        if ledger.unit_state(a) == "exhausted" or u in admission_exhausted(scan)
    ]
    required = required_units(decision)
    if blocked or (admission and admission["status"] == "hard_failure"):
        state = "failed"
    elif (
        admission is not None
        and admission["status"] == "complete"
        and decision is not None
        and decision["branch"] is not None
        and all(u in completed for u in required)
    ):
        state = "complete"
    else:
        state = "incomplete"
    return {
        "state": state,
        "branch": branch_of(decision),
        "blocking_failures": blocked,
        "hard_admission_failures": admission["hard_failures"] if admission else [],
        "exhausted_units": sorted(set(exhausted)),
        "completed_units": len(completed),
        "required_measurement_units": len(required),
        "completed_measurement_units": sum(u in completed for u in required),
    }


def _timing_tables(completed, blocks):
    summaries, ratios = {}, {}
    for block in blocks:
        item = completed.get(block["id"])
        if item is None:
            continue
        key = (block["seed"], block["boundary"], block["threads"])
        rep = block["repetition"]
        evidence = item["evidence"]
        for model, cells in evidence.items():
            for size, exact in cells.items():
                summaries.setdefault((*key, size, model), {})[rep] = exact
        reference = windows.REFERENCES[block["family"]]
        for size in map(str, matrix.BATCH_SIZES):
            for candidate in COMPARISONS[block["family"]]:
                ratios.setdefault((*key, size, candidate), {})[rep] = (
                    stats.block_ratios(
                        evidence[candidate][size], evidence[reference][size]
                    )
                )
            if block["family"] == "C2":
                a, b = selection.FIXED_ORDER
                ratios.setdefault((*key, size, DIRECT), {})[rep] = stats.direct_ratios(
                    evidence[a][size], evidence[b][size]
                )
    return summaries, ratios


def _levels(rows):
    levels = {k: _seed_level(v) for k, v in rows.items()}
    return {k: v for k, v in levels.items() if v is not None}


def imported_l0(plan):
    """Imported historical L0 seed levels in the fresh key layout, and their binding.

    Only from the original records: if they are unavailable, no imported timing
    result is produced and the error says so.
    """
    try:
        absolute, ratios, used, digest = history.imported_l0(plan["import"]["root"])
    except history.HistoricalUnavailable as exc:
        raise history.HistoricalUnavailable(
            "Imported L0 timing cannot be reproduced: the original historical "
            f"records are unavailable ({exc}); no imported timing result is produced"
        ) from exc
    seed_absolute = {
        (s, MODE_BOUNDARY[mode], threads, size, model): value
        for (s, mode, model, threads, size), value in absolute.items()
    }
    seed_ratios = {
        (s, MODE_BOUNDARY[mode], threads, size, "L0-DYN-LIN"): value
        for (s, mode, threads, size), value in ratios.items()
    }
    return seed_absolute, seed_ratios, {"records": used, "records_sha256": digest}


def _memory_table(completed):
    table = {}
    for unit in windows.memory_units():
        item = completed.get(unit["id"])
        if item is not None:
            key = (
                unit["seed"],
                unit["boundary"],
                unit["threads"],
                str(unit["batch_size"]),
            )
            table.setdefault(key, {})[unit["model"]] = item["evidence"]
    return table


def _memory_ratio(table, seed, threads, size, numerator, denominator):
    row = table.get((seed, windows.PURE, threads, size), {})
    if numerator not in row or denominator not in row:
        return None
    return Fraction(row[numerator]["working_set"], row[denominator]["working_set"])


def reference_complete(model, threads, size, seed_absolute, table):
    """Required five-seed reference evidence: W-MO, W-E2E timing and W-MO memory."""
    timing = all(
        seed_absolute.get((s, b, threads, size, model)) is not None
        for s in matrix.SEEDS
        for b in (windows.PURE, windows.E2E)
    )
    present = all(
        model in table.get((s, windows.PURE, threads, size), {}) for s in matrix.SEEDS
    )
    return timing and present


def _failed(name, reference):
    return {
        "profile": name,
        "reference": reference,
        "decision": "no_decision",
        "selected": None,
        "reasons": ["platform campaign failed (blocking or hard admission failure)"],
        "candidates": {},
    }


def _profiles(plan, admission, seed_ratios, seed_absolute, table, state, l0_source):
    sources = plan["registry"]["sources"]
    bytes_ = {
        m: sources[f"{m}/{matrix.seed_key(matrix.PILOT_SEED)}"]["bytes"]
        for m in windows.MODELS
    }
    results = {}
    for arch, candidates in windows.CANDIDATES.items():
        reference = windows.REFERENCES[arch]
        runtime = []
        for threads in windows.THREADS:
            for name, spec in PROFILES.items():
                label = wadmission.profile_name(name, threads)
                if state == "failed":
                    runtime.append({**_failed(label, reference), "threads": threads})
                    continue
                size = spec["size"]

                def ratio(seed, boundary, comparison, quantity, size=size, t=threads):
                    row = seed_ratios.get((seed, boundary, t, size, comparison))
                    return None if row is None else row[quantity]

                ratios = {
                    c: {
                        "speed": [
                            ratio(s, windows.PURE, c, spec["speed"])
                            for s in matrix.SEEDS
                        ],
                        "tail": [
                            ratio(s, windows.PURE, c, "tail_speedup")
                            for s in matrix.SEEDS
                        ],
                        "e2e": [
                            ratio(s, windows.E2E, c, spec["e2e"]) for s in matrix.SEEDS
                        ],
                        "memory": [
                            _memory_ratio(table, s, threads, size, c, reference)
                            for s in matrix.SEEDS
                        ],
                    }
                    for c in candidates
                }
                profile = {
                    "name": label,
                    "reference": reference,
                    "candidates": list(candidates),
                    "admission": admission["profiles"][arch][label]
                    if admission
                    else {"complete": False},
                    "original_qualification": {
                        c: original_qualification(plan, c) for c in candidates
                    },
                    "reference_measurements_complete": reference_complete(
                        reference, threads, size, seed_absolute, table
                    ),
                    "ratios": ratios,
                    "bytes": bytes_,
                    "batch_independent": INDEPENDENT,
                    "speed_metric": spec["speed_metric"],
                }
                if arch == "C2":
                    a, b = selection.FIXED_ORDER
                    direct_key = (
                        "speed_single_image"
                        if name == "single_image"
                        else "speed_throughput"
                    )
                    profile["direct"] = {
                        "speed": [
                            ratio(s, windows.PURE, DIRECT, direct_key)
                            for s in matrix.SEEDS
                        ],
                        "memory": [
                            _memory_ratio(table, s, threads, size, a, b)
                            for s in matrix.SEEDS
                        ],
                    }
                decided = selection.decide_runtime_profile(profile)
                decided["threads"] = threads
                decided["evidence"] = {
                    c: {
                        q: [stats.as_text(v) for v in values]
                        for q, values in rows.items()
                    }
                    for c, rows in ratios.items()
                }
                if arch == "L0":
                    decided["timing_campaign"] = l0_source
                runtime.append(decided)
        if state == "failed":
            storage = {
                **_failed("storage", reference),
                "reasons": ["platform campaign failed"],
            }
        else:
            storage = selection.decide_storage(
                "storage", reference, list(candidates), runtime, bytes_, INDEPENDENT
            )
        results[arch] = [*runtime, storage]
    return results, selection.summarize(windows.PLATFORM, results)


def _absolute(seed_absolute, models, boundaries, label=None):
    table = {}
    for model in models:
        for boundary in boundaries:
            for threads in windows.THREADS:
                for size in map(str, matrix.BATCH_SIZES):
                    values = [
                        seed_absolute.get((s, boundary, threads, size, model))
                        for s in matrix.SEEDS
                    ]
                    present = [v for v in values if v is not None]
                    row = {
                        "seeds": len(present),
                        **{
                            m: stats.describe_exact([v[m] for v in present], UNITS[m])
                            for m in METRICS
                        },
                        "seed_level": [_text(v) for v in values],
                        "descriptive": size == "8",
                    }
                    if label:
                        row["campaign"] = label
                    table[f"{model}/{boundary}/threads-{threads}/B={size}"] = row
    return table


def _ratio_table(seed_ratios, comparisons, ratio_blocks=None, label=None):
    table = {}
    for name, comparison in comparisons.items():
        for boundary in windows.BOUNDARIES:
            for threads in windows.THREADS:
                for size in map(str, matrix.BATCH_SIZES):
                    values = [
                        seed_ratios.get((s, boundary, threads, size, comparison))
                        for s in matrix.SEEDS
                    ]
                    present = [v for v in values if v is not None]
                    keys = sorted(present[0]) if present else []
                    row = {
                        "seeds": len(present),
                        **{
                            q: stats.describe_exact([v[q] for v in present], "ratio")
                            for q in keys
                        },
                        "seed_level": [_text(v) for v in values],
                        "descriptive": size == "8",
                    }
                    if ratio_blocks is not None:
                        row["blocks"] = {
                            str(s): {
                                str(r): _text(v)
                                for r, v in sorted(
                                    ratio_blocks.get(
                                        (s, boundary, threads, size, comparison), {}
                                    ).items()
                                )
                            }
                            for s in matrix.SEEDS
                        }
                    if label:
                        row["campaign"] = label
                    table[f"{name}/{boundary}/threads-{threads}/B={size}"] = row
    return table


def compute(plan, plan_sha, scan, admission, decision, completed, ledger_sequence):
    state = campaign_state(scan, admission, decision, completed)
    c2_summaries, c2_blocks = _timing_tables(completed, windows.timing_blocks())
    seed_absolute = _levels(c2_summaries)
    seed_ratios = _levels(c2_blocks)
    branch = branch_of(decision)
    l0 = {"branch": branch, "campaign": None}
    l0_summaries, l0_blocks = {}, {}
    if branch == "import":
        absolute, ratios, binding = imported_l0(plan)
        seed_absolute.update(absolute)
        seed_ratios.update(ratios)
        l0 = {
            "branch": "import",
            "campaign": "imported historical schema-3 Windows L0 pairs "
            f"({history.REVISION[:7]}, benchmark.json {history.FILES['benchmark.json'][:8]}…)",
            "binding": binding,
        }
    elif branch == "rerun":
        l0_summaries, l0_blocks = _timing_tables(completed, windows.l0_blocks())
        seed_absolute.update(_levels(l0_summaries))
        seed_ratios.update(_levels(l0_blocks))
        l0 = {"branch": "rerun", "campaign": "fresh Windows L0 rerun pairs"}
    table = _memory_table(completed)
    selections, summary = _profiles(
        plan,
        admission,
        seed_ratios,
        seed_absolute,
        table,
        state["state"],
        l0["campaign"],
    )
    c2_ratio_names = {
        "C2-P25-W_vs_C2-FP32": "C2-P25-W",
        "C2-DYN-LIN_vs_C2-FP32": "C2-DYN-LIN",
    }
    timing = {
        "C2": {
            "absolute": _absolute(
                seed_absolute, windows.FAMILIES["C2"], windows.BOUNDARIES
            ),
            "matched_ratios": _ratio_table(seed_ratios, c2_ratio_names, c2_blocks),
            "direct_C2-P25-W_over_C2-DYN-LIN": _ratio_table(
                seed_ratios, {"C2-P25-W_over_C2-DYN-LIN": DIRECT}, c2_blocks
            ),
            "repetitions": {
                f"{model}/{matrix.seed_key(s)}/{b}/threads-{t}/B={size}": {
                    str(r): {m: float(v[m]) for m in METRICS}
                    for r, v in sorted(rows.items())
                }
                for (s, b, t, size, model), rows in sorted(c2_summaries.items())
            },
        },
        "L0": {
            **l0,
            "absolute": _absolute(
                seed_absolute,
                windows.FAMILIES["L0"],
                windows.BOUNDARIES,
                l0["campaign"],
            )
            if branch
            else {},
            "matched_ratios": _ratio_table(
                seed_ratios,
                {"L0-DYN-LIN_vs_L0-FP32": "L0-DYN-LIN"},
                l0_blocks if branch == "rerun" else None,
                l0["campaign"],
            )
            if branch
            else {},
        },
    }
    per_model, ratios = {}, {}
    for (seed, boundary, threads, size), row in sorted(table.items()):
        for model, value in row.items():
            key = f"{model}/{boundary}/threads-{threads}/B={size}"
            entry = per_model.setdefault(
                key,
                {
                    "observation_peak_working_set_bytes": {},
                    "observation_peak_private_commit_bytes": {},
                },
            )
            entry["observation_peak_working_set_bytes"][str(seed)] = value[
                "working_set"
            ]
            entry["observation_peak_private_commit_bytes"][str(seed)] = value[
                "private_commit"
            ]
    for row in per_model.values():
        for name in ("working_set", "private_commit"):
            values = list(row[f"observation_peak_{name}_bytes"].values())
            row[f"observation_peak_{name}_mib"] = stats.describe_exact(
                [Fraction(v, stats.MIB) for v in values], "MiB"
            )
    for arch, candidates in windows.CANDIDATES.items():
        reference = windows.REFERENCES[arch]
        pairs = [(c, reference) for c in candidates]
        if arch == "C2":
            pairs.append(selection.FIXED_ORDER)
        for numerator, denominator in pairs:
            for threads in windows.THREADS:
                for size in map(str, matrix.BATCH_SIZES):
                    values = [
                        _memory_ratio(table, s, threads, size, numerator, denominator)
                        for s in matrix.SEEDS
                    ]
                    present = [v for v in values if v is not None]
                    ratios[
                        f"{numerator}_over_{denominator}/{windows.PURE}/threads-{threads}/B={size}"
                    ] = {
                        "seed_level": [stats.as_text(v) for v in values],
                        **stats.describe_exact(present, "ratio"),
                    }
    return {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "plan_sha256": plan_sha,
        "ledger_sequence": ledger_sequence,
        "campaign": state,
        "totals": scan["totals"],
        "ceilings": windows.EXPECTED_WINDOWS_BUDGET["ceilings"],
        "admission": None
        if admission is None
        else {
            k: admission[k]
            for k in (
                "status",
                "hard_failures",
                "configuration_specific_failures",
                "missing",
                "candidates",
                "profiles",
            )
        },
        "l0_branch_decision": None
        if decision is None
        else {
            "branch": decision["branch"],
            "classification": decision["classification"],
            "reasons": decision["reasons"],
            "sentinel_passed": decision["sentinel"]["passed"],
            "record_sha256": record_sha256(decision),
        },
        "timing": timing,
        "memory": {
            "primary_metric": "observation-phase peak working set (fresh isolated W-MO "
            "and W-E2E workers; decisions use W-MO)",
            "secondary_metric": "observation-phase peak private commit",
            "per_model": per_model,
            "ratios": ratios,
            "campaign": "fresh isolated Windows memory workers (every model, both "
            "branches)",
        },
        "selections": selections,
        "summary": summary,
        "thresholds": {k: stats.as_text(v) for k, v in selection.THRESHOLDS.items()},
        "labels": {
            "descriptive": "B=8 enters no decision; configuration- or profile-specific "
            "ineligible candidates stay descriptive",
            "campaigns": "Imported L0 timing and fresh L0 memory are distinct campaigns; "
            "no ratio is formed between an imported and a fresh record",
            "cross_platform": "No ratio is formed across platforms, campaigns or "
            "architectures",
        },
    }


def aggregate(root):
    root = Path(root)
    plan, plan_sha, scan, admission, decision, completed = collect(root)
    require(
        not admission_unsealed(scan, admission, completed),
        "Admission settled but not sealed: rerun admit to recover the seal "
        "before aggregating",
    )
    results = compute(
        plan, plan_sha, scan, admission, decision, completed, len(scan["charges"])
    )
    digest = record_sha256(results)
    folder = root / "aggregates" / digest
    if not folder.exists():
        folder.mkdir(parents=True)
        publish(folder / "results.json", results)
    pointer = identity(folder / "results.json")
    require(pointer["canonical_sha256"] == digest, "Aggregate identity differs")
    return results, pointer


# ------------------------------------------------------------------ L0 branch decision


def c2_receipts(root, scan):
    return {
        b["id"]: identity(
            ledger.receipt_path(root, scan["units"][b["id"]][-1]["charge"]["sequence"])
        )
        for b in windows.timing_blocks()
    }


def sentinel_rows(plan, completed):
    """The 36 sentinel comparisons from the fresh C2 blocks and the historical root."""
    summaries, blocks = _timing_tables(completed, windows.timing_blocks())
    fresh = history.fresh_sentinel_inputs(_levels(summaries), _levels(blocks))
    cells, failures = history.verified_records(
        plan["import"]["root"], plan["import"]["inventory"], plan["import"]["plan_copy"]
    )
    return history.sentinel(fresh, history.verified_sentinel_inputs(cells, failures))


def condition_three(scan, invocation):
    """Condition 3 at decision time: this invocation's probes passed the contract."""
    passed = {
        p["charge"]["threads"]: p["completion"]
        for p in scan["probes"]
        if p["charge"]["invocation"] == invocation
        and p["charge"]["group"] is None
        and p["status"] == "completed"
    }
    ok = sorted(passed) == list(windows.THREADS)
    return {
        "status": "passed" if ok else "failed",
        "basis": "full runtime identity contract (benchmark-plan runtime "
        "projection, hostname, CPU and stepping, topology of CPUs 0, 2, 4, 6, ISA, "
        "build 26300) in the oracle probes of the deciding invocation at 1 and 4 "
        "threads",
        "invocation": invocation,
        "probes": {str(t): v for t, v in sorted(passed.items())},
    }


def decision_conditions(plan, repo, verify_evidence, scan, invocation):
    """Conditions 1-7 at decision time (condition 3 from this invocation's probes)."""
    conditions, _ = history.evaluate_conditions(
        plan["import"]["root"],
        plan["import"]["inventory"],
        plan["registry"],
        repo,
        plan["reviewed_revision"],
        verify_evidence,
    )
    conditions["3"] = condition_three(scan, invocation)
    return dict(sorted(conditions.items()))


def build_decision(root, plan, plan_sha, scan, completed, conditions):
    require(
        all(b["id"] in completed for b in windows.timing_blocks()),
        "The sentinel needs all 60 confirmed C2 triplet blocks",
    )
    comparisons = sentinel_rows(plan, completed)
    return history.decision_body(
        plan_sha,
        c2_receipts(root, scan),
        history.historical_identity(
            plan["import"]["root"], plan["import"]["inventory"]
        ),
        conditions,
        comparisons,
        len(scan["charges"]),
    )


SCHEMA3_KEYS = ("status", "revision", "returncode")


def evidence_status(identity):
    """The state of the historical evidence now, naming whatever is unavailable."""
    integrity = identity["integrity"]
    if integrity["status"] == "passed":
        return "verifies against its inventory"
    status = {"status": "unavailable"}
    status.update(
        {
            k: integrity[k]
            for k in ("reason", "missing", "extra", "differs")
            if k in integrity
        }
    )
    if identity.get("inventory_error"):
        status["inventory_error"] = identity["inventory_error"]
    return status


def check_decision(
    root, plan, plan_sha, scan, completed, decision, *, repo=None, schema3=None
):
    """The sealed decision reproduces: C2 receipts, identity, conditions, sentinel.

    Returns ``(decision, verification)``. The historical evidence identity is
    rebuilt independently from the evidence. When it matches the sealed one, the
    sentinel is recomputed from the verified historical records and conditions 1
    (integrity), 2, 4 and 5 are recomputed when ``repo`` (a checkout holding both
    revisions) is given; ``schema3`` (a callable) reruns the original schema-3
    ``verify`` and must reproduce its recorded status, revision and return code.
    A differing identity is rejected, except when the recorded evidence verified
    at decision time and no longer verifies: the recorded identity, conditions and
    sentinel then cannot be rebuilt and the verification records that limitation. ``verification["complete"]`` is
    True only when nothing was taken as recorded; a charged invocation requires it.
    """
    primary = [
        u for u in windows.primary_order() if windows.units()[u]["kind"] != "admission"
    ]
    if decision is None:
        l0 = [c for c in scan["charges"] if c.get("phase") == "l0-rerun"]
        require(not l0, "L0 rerun charged without a sealed branch decision")
        return None, None
    require(
        decision["kind"] == "l0-branch-decision"
        and decision["platform"] == windows.PLATFORM
        and decision["plan_sha256"] == plan_sha
        and all(u in completed for u in primary)
        and decision["c2_blocks"] == c2_receipts(root, scan),
        "Branch decision is not bound to the plan and the confirmed C2 blocks",
    )
    sequence = decision["sealed_after_sequence"]
    last_primary = max(scan["units"][u][-1]["charge"]["sequence"] for u in primary)
    require(
        last_primary <= sequence <= len(scan["charges"])
        and all(
            c["sequence"] > sequence
            for c in scan["charges"]
            if c.get("phase") == "l0-rerun"
        ),
        "Branch decision is out of order with the primary path or the L0 rerun",
    )
    conditions = decision["conditions"]
    three = conditions["3"]
    require(
        same_record(three, condition_three(view(scan, sequence), three["invocation"]))
        and any(
            c["invocation"] == three["invocation"] and c["command"] == "continue"
            for c in scan["invocations"]
        ),
        "Condition 3 is not bound to the deciding invocation's probes",
    )
    verification = {}
    limitations = []
    recorded = decision["historical"]
    now = history.historical_identity(
        plan["import"]["root"], plan["import"]["inventory"]
    )
    verification["historical_evidence"] = evidence_status(now)
    if same_record(now, recorded):
        verification["historical_identity"] = "rebuilt from the evidence; matches"
        comparisons = sentinel_rows(plan, completed)
        verification["sentinel"] = "recomputed from the verified historical records"
        if repo is not None:
            again = decision_conditions(
                plan,
                repo,
                conditions["1"]["schema3_verify"],
                view(scan, sequence),
                three["invocation"],
            )
            require(
                same_record(again, conditions),
                "Import conditions do not reproduce from the historical evidence",
            )
            verification["conditions"] = (
                "conditions 1 (integrity), 2, 4 and 5 recomputed; 3 rebound"
            )
        else:
            verification["conditions"] = "recorded only: no repository given"
            limitations.append("conditions 1 (integrity), 2, 4 and 5 not recomputed")
    else:
        # Only evidence that verified when the decision was sealed and no longer
        # verifies is a limitation; any other difference is a mismatch.
        require(
            recorded.get("integrity", {}).get("status") == "passed"
            and now["integrity"]["status"] != "passed",
            "Historical evidence identity differs from the sealed decision",
        )
        verification["historical_identity"] = (
            "not rebuilt: the historical evidence no longer matches its state at "
            f"decision time ({now['integrity'].get('reason')})"
        )
        verification["conditions"] = "recorded only: historical evidence changed"
        verification["sentinel"] = (
            "recorded only: historical evidence changed; branch rule rechecked "
            "from the recorded comparisons"
        )
        comparisons = decision["sentinel"]["comparisons"]
        limitations.append(
            "historical evidence unavailable since the decision: historical "
            "identity, conditions 1, 2, 4 and 5 and the sentinel are verified only "
            "as recorded"
        )
        if decision["branch"] == "import":
            limitations.append(
                "imported L0 timing cannot be reproduced without the original records"
            )
    stored = conditions["1"]["schema3_verify"]
    if schema3 is not None:
        fresh = schema3()
        require(
            {k: fresh.get(k) for k in SCHEMA3_KEYS}
            == {k: stored.get(k) for k in SCHEMA3_KEYS},
            "The original schema-3 verify does not reproduce its recorded outcome",
        )
        verification["schema3_verify"] = "rerun; status, revision and return code match"
    else:
        verification["schema3_verify"] = "recorded only: not rerun"
        limitations.append("schema-3 verify taken as recorded")
    rebuilt = history.decision_body(
        plan_sha,
        decision["c2_blocks"],
        recorded,
        conditions,
        comparisons,
        sequence,
    )
    require(
        same_record(rebuilt, decision),
        "Branch decision does not reproduce from the records",
    )
    verification["limitations"] = limitations
    verification["complete"] = not limitations
    require(decision["branch"] is not None, "The branch decision is a fatal block")
    if decision["branch"] == "import":
        require(
            not any(c.get("phase") == "l0-rerun" for c in scan["charges"]),
            "L0 rerun charged under the import branch",
        )
    return decision, verification


# ------------------------------------------------------------------ verification


def check_plan(root, plan):
    require(
        plan["schema_version"] == matrix.SCHEMA
        and plan["platform"] == windows.PLATFORM
        and plan["protocol"]["lf_sha256"] == matrix.PROTOCOL_SHA256
        and plan["budget"] == windows.check_frozen_budget()
        and plan["matrix"]["order"] == windows.execution_order()
        and plan["matrix"]["l0-rerun"] == windows.l0_order()
        and plan["idle"] == windows.IDLE
        and plan["memory"]["sampler_interval_s"] == memory.SAMPLER_INTERVAL_S,
        "Plan protocol, budget, matrix or rules differ",
    )
    check_report(plan["registry"])
    require(
        plan["runtime"] == plan["registry"]["contract"],
        "Plan runtime contract differs from the registry contract",
    )
    preflight = root / "preflight.json"
    require(identity(preflight) == plan["preflight"], "Preflight record differs")
    body = read(preflight)
    require(body["runtime"] == plan["runtime"], "Plan runtime differs from preflight")
    branches = plan["import"]
    require(
        branches["branches"] == list(windows.BRANCHES)
        and branches["rerun"] == windows.EXPECTED_WINDOWS_BUDGET["l0_rerun"]
        and branches["revision"] == history.REVISION
        and branches["files"] == history.FILES,
        "Plan does not bind the registered conditional L0 branch",
    )
    return plan["runtime"]


def check_probes(root, scan, plan, plan_sha, published):
    """Every completed probe record validates against its configuration."""
    preflight = read(root / "preflight.json")
    for item in scan["probes"]:
        if item["status"] != "completed":
            continue
        charge = item["charge"]
        directory = ledger.attempt_dir(root, charge)
        pointer = item["body"]["records"]["record.json"]
        require(identity(directory / "record.json") == pointer, "Probe record seal")
        bound = plan_sha if charge["sequence"] > published else None
        runtime = plan["runtime"] if bound else preflight["runtime"]
        check_probe(read(directory / "record.json"), runtime, charge, bound)


def _terminal(attempt):
    """An attempt after which the protocol permits no further charge.

    An exhausted admission unit is missing evidence, not terminal: the remaining
    admission units still run and the seal records the missing evidence.
    """
    if attempt["status"] in ("interrupted", "awaiting_receipt"):
        return "an unresolved attempt"
    if attempt["status"] == "failed":
        if attempt["category"] in ledger.BLOCKING:
            return f"a blocking {attempt['category']} failure"
        charge = attempt["charge"]
        if charge["kind"] in ("timing", "memory") and charge["attempt"] > 1:
            return "an exhausted retry"
    return None


def check_journal(root, plan, plan_sha, scan, admission, decision):
    """Invocations, probes, phases, matrix order and retries are consistent.

    * invocations are numbered 1, 2, ...; the 1-thread and then the 4-thread
      oracle probe directly follow each invocation charge;
    * a unit or group probe is charged only in an invocation whose two oracle
      probes passed, after the plan, by the command of its phase;
    * admission units run in matrix order once every earlier admission unit is
      settled (completed or exhausted); timing and memory units run in matrix
      order once every earlier measurement unit completed;
    * a memory unit runs only after a passed group probe of its group in the same
      invocation; a group probe is directly followed (if at all) by a memory unit
      of its group;
    * L0 rerun units run only after a sealed rerun branch decision;
    * nothing is charged after a blocking failure, an exhausted measurement retry
      or an unresolved attempt;
    * the plan was published by a ``plan`` invocation right after its two passed
      probes, and no ``plan`` invocation follows the publication.
    """
    units = windows.units()
    order = windows.execution_order()
    position = {u: i for i, u in enumerate(order)}
    phases = {p: set(windows.phase_units(p)) for p in PHASE_COMMANDS}
    attempts = {
        a["charge"]["sequence"]: a for rows in scan["units"].values() for a in rows
    }
    attempts.update({p["charge"]["sequence"]: p for p in scan["probes"]})
    completing = {
        uid: rows[-1]["charge"]["sequence"]
        for uid, rows in scan["units"].items()
        if rows[-1]["status"] == "completed"
    }
    settled = dict(completing)
    for uid in admission_exhausted(scan):
        settled[uid] = scan["units"][uid][-1]["charge"]["sequence"]
    published = plan["published_after_sequence"]
    charges = scan["charges"]
    by_sequence = {c["sequence"]: c for c in charges}
    current, terminal, expected = None, None, []
    invocation_probes, group_probes = {}, {}
    for c in charges:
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
                and c["command"] in ledger.EXECUTION_COMMANDS
                and c.get("platform") == windows.PLATFORM,
                f"Invocation charge {sequence} is misnumbered or not execution-capable",
            )
            require(
                c["command"] != "plan" or sequence <= published,
                "A plan invocation follows the plan publication",
            )
            current, expected = c, list(windows.THREADS)
            continue
        require(
            current is not None and c["invocation"] == current["invocation"],
            f"Charge {sequence} is not bound to the open invocation",
        )
        n = current["invocation"]
        passed = invocation_probes.get(n, {})
        if c["kind"] == "probe" and c["group"] is None:
            require(
                expected
                and c["threads"] == expected[0]
                and c["probe"] == windows.invocation_probe_id(c["threads"])
                and sequence
                == current["sequence"] + 1 + len(windows.THREADS) - len(expected),
                f"Oracle probe {sequence} does not directly follow its invocation",
            )
            expected.pop(0)
            if attempts[sequence]["status"] == "completed":
                invocation_probes.setdefault(n, {})[c["threads"]] = sequence
        else:
            require(
                not expected and sorted(passed) == list(windows.THREADS),
                f"Charge {sequence} precedes the passed oracle probes of its invocation",
            )
            require(sequence > published, f"Charge {sequence} precedes the plan")
            if c["kind"] == "probe":
                group = next(
                    (g for g in windows.memory_groups() if g["id"] == c["group"]), None
                )
                phase = (
                    "pilot"
                    if group and group["seed"] == matrix.PILOT_SEED
                    else "remaining"
                )
                follower = by_sequence.get(sequence + 1)
                require(
                    group is not None
                    and c["probe"] == group["id"]
                    and c["threads"] == group["threads"]
                    and PHASE_COMMANDS[phase] == current["command"]
                    and (
                        follower is None
                        or follower["kind"] == "invocation"
                        or (
                            follower["kind"] == "memory"
                            and units[follower["unit"]]["group"] == group["id"]
                        )
                    ),
                    f"Group probe {sequence} differs from its group, phase or follower",
                )
                if attempts[sequence]["status"] == "completed":
                    group_probes[(n, group["id"])] = sequence
            else:
                uid = c["unit"]
                unit = units[uid]
                require(
                    c.get("phase") in PHASE_COMMANDS
                    and PHASE_COMMANDS[c["phase"]] == current["command"]
                    and uid in phases[c["phase"]]
                    and unit["kind"] == c["kind"]
                    and c.get("platform") == windows.PLATFORM,
                    f"Charge {sequence} differs from its phase, command or matrix unit",
                )
                earlier = order[: position[uid]]
                if unit["kind"] == "admission":
                    require(
                        all(settled.get(u, sequence) < sequence for u in earlier),
                        f"Unit {uid} was charged before every earlier admission unit settled",
                    )
                else:
                    measured = [u for u in earlier if units[u]["kind"] != "admission"]
                    require(
                        all(completing.get(u, sequence) < sequence for u in measured),
                        f"Unit {uid} was charged before every earlier unit completed",
                    )
                if unit["kind"] == "memory":
                    require(
                        (n, unit["group"]) in group_probes
                        and group_probes[(n, unit["group"])] < sequence,
                        f"Memory unit {uid} has no passed group probe in its invocation",
                    )
                if c["phase"] == "l0-rerun":
                    require(
                        decision is not None
                        and decision["branch"] == "rerun"
                        and decision["sealed_after_sequence"] < sequence,
                        f"L0 rerun unit {uid} precedes a sealed rerun decision",
                    )
        reason = _terminal(attempts[sequence])
        if reason:
            terminal = (sequence, reason)
    pre = plan["pre_plan_probes"]
    invocations = {c["invocation"]: c for c in scan["invocations"]}
    rows = {p["charge"]["sequence"]: p for p in scan["probes"]}
    planner = [rows.get(pre[str(t)]["charge"]) for t in windows.THREADS]
    require(
        all(p is not None and p["status"] == "completed" for p in planner)
        and all(
            planner[i]["completion"] == pre[str(t)]["completion"]
            and planner[i]["charge"]["threads"] == t
            for i, t in enumerate(windows.THREADS)
        )
        and len({p["charge"]["invocation"] for p in planner}) == 1
        and invocations[planner[0]["charge"]["invocation"]]["command"] == "plan"
        and planner[-1]["charge"]["sequence"] == published,
        "Plan is not bound to the passed probes of its plan invocation",
    )
    check_manifests(root, plan, scan)


def manifest_path(root, invocation):
    return root / "invocations" / f"{invocation:03d}" / "invocation.json"


def manifest(root, charge, plan_sha, runtime, power, probes, scan, source, utc):
    """Resume manifest of one invocation, published after its two probes pass."""
    refs = references(root, scan, charge["sequence"])
    for row in refs.values():
        row["absolute_attempt"] = str(root.joinpath(*row["attempt"].split("/")))
    return {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "invocation": charge["invocation"],
        "command": charge["command"],
        "charge_sha256": record_sha256(charge),
        "plan_sha256": plan_sha,
        "measurement_source_sha256": source,
        "runtime_expected_sha256": record_sha256(runtime["configurations"]),
        "cpu_affinity": list(windows.AFFINITY),
        "power": power,
        "probes": probes,
        "references": refs,
        "utc": utc,
    }


def check_manifests(root, plan, scan):
    preflight = read(root / "preflight.json")
    unit_invocations = {
        c["invocation"]
        for c in scan["charges"]
        if c["kind"] in ledger.UNIT_KINDS or (c["kind"] == "probe" and c["group"])
    }
    passed = {}
    for p in scan["probes"]:
        if p["charge"]["group"] is None and p["status"] == "completed":
            passed.setdefault(p["charge"]["invocation"], {})[
                str(p["charge"]["threads"])
            ] = p["completion"]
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
        require(
            body["probes"] == passed.get(n)
            and sorted(body["probes"]) == sorted(map(str, windows.THREADS))
            and body["invocation"] == n
            and body["platform"] == windows.PLATFORM
            and body["command"] == charge["command"]
            and body["charge_sha256"] == record_sha256(charge)
            and body["plan_sha256"] == charge["plan"]
            and body["measurement_source_sha256"]
            == reference["measurement_source_sha256"]
            and body["runtime_expected_sha256"]
            == record_sha256(reference["runtime"]["configurations"])
            and body["cpu_affinity"] == list(windows.AFFINITY)
            and contract.power_matches(reference["runtime"], body["power"]),
            f"Invocation {n} manifest differs from its plan, runtime or probes",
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


def admission_seal_body(root, plan, scan, completed):
    """The admission seal: outcomes, the replays' receipts and the ledger sequence.

    Used both when ``admit`` seals at the end of its replays and when it recovers
    a seal whose publication was interrupted, so the two are identical.
    """
    require(admission_settled(scan, completed), "Admission is not settled")
    exhausted = admission_exhausted(scan)
    body = wadmission.outcomes(plan, admission_workers(completed), exhausted)
    body["sealed_after_sequence"] = len(scan["charges"])
    body["receipts"] = {
        uid: identity(
            ledger.receipt_path(root, scan["units"][uid][-1]["charge"]["sequence"])
        )
        for uid in windows.phase_units("admission")
        if uid in completed
    }
    body["exhausted"] = exhausted
    return body


def admission_unsealed(scan, admission, completed):
    """Every admission unit settled but the seal was never published."""
    return admission is None and admission_settled(scan, completed)


def check_admission_seal(root, plan, scan, admission, completed):
    if not admission_settled(scan, completed):
        require(admission is None, "Admission sealed before all replays settled")
        return
    require(
        admission is not None,
        "Admission settled but not sealed: rerun admit to recover the seal "
        "from the completed replays (uncharged)",
    )
    sequence = admission["sealed_after_sequence"]
    at = view(scan, sequence)
    recomputed = admission_seal_body(root, plan, at, completed)
    require(
        same_record(admission, recomputed),
        "Sealed admission outcome differs from its replays",
    )
    last = max(c["sequence"] for c in scan["charges"] if c["kind"] == "admission")
    require(
        last <= sequence <= len(scan["charges"]),
        "Admission seal is out of order with the admission units",
    )


def recover_admission(root):
    """Rebuild a missing admission seal from validated evidence; charges nothing."""
    root = Path(root)
    require(not (root / "admission.json").exists(), "Admission already sealed")
    plan, _, scan, admission, _, completed = _validated(root)
    require(
        admission_unsealed(scan, admission, completed),
        "Admission is not settled; rerun admit to continue its replays",
    )
    admitted = [c["sequence"] for c in scan["charges"] if c["kind"] == "admission"]
    later = [c for c in scan["charges"] if c["sequence"] > max(admitted)]
    require(
        not later
        and not any(c["kind"] in ("timing", "memory") for c in scan["charges"]),
        "Charges after the last admission replay are inconsistent with a missing "
        "admission seal",
    )
    for name in ("authorization.json", "backups/pilot.json", DECISION):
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
    path = root / "authorization.json"
    if not path.exists():
        return None
    body = read(path)
    sequence = body.get("ledger_sequence")
    require(
        type(sequence) is int and 0 < sequence <= len(scan["charges"]),
        "Authorization ledger sequence is invalid",
    )
    _, _, at, admission, _, completed = collect(root, upto=sequence)
    return authorization.check(
        root,
        body,
        plan_sha,
        at,
        admission,
        completed,
        [c["operator"] for c in scan["invocations"]],
    )


def check_pilot_receipt(root, plan_sha, scan, auth):
    """The pilot copy receipt covers the authorized evidence, which is unchanged."""
    path = root / "backups" / "pilot.json"
    later = [c for c in scan["charges"] if c.get("phase") in ("remaining", "l0-rerun")]
    if not path.exists():
        require(not later, "Remaining phase ran without a verified pilot backup")
        return None
    require(auth is not None, "Pilot backup receipt without an authorization")
    receipt = read(path)
    sequence = receipt.get("ledger_sequence")
    require(
        receipt.get("schema_version") == matrix.SCHEMA
        and receipt.get("platform") == windows.PLATFORM
        and receipt.get("kind") == "pilot"
        and receipt.get("parent") == auth["backup_parent"]
        and type(sequence) is int
        and auth["ledger_sequence"] <= sequence <= len(scan["charges"])
        and all(c["sequence"] > sequence for c in later),
        "Pilot backup receipt is not bound to the authorization and ledger",
    )
    files = receipt["evidence"]
    require(
        record_sha256(files) == receipt["evidence_inventory_sha256"]
        and len(files) == receipt["members"],
        "Pilot backup member inventory is inconsistent",
    )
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
    """Records, plan, probes, pre-launch evidence, plan binding and journal."""
    root = Path(root)
    plan, plan_sha, scan, admission, decision, completed = collect(root)
    check_plan(root, plan)
    published = plan["published_after_sequence"]
    check_probes(root, scan, plan, plan_sha, published)
    authorization.check_all_prelaunch(plan, scan)
    for charge in scan["charges"]:
        before = charge["sequence"] <= published
        require(
            charge["plan"] == (None if before else plan_sha),
            "Charge bound to a different plan",
        )
    check_journal(root, plan, plan_sha, scan, admission, decision)
    return plan, plan_sha, scan, admission, decision, completed


def check_evidence(root, *, repo=None, schema3=None):
    """Every check that precedes a charged invocation and offline verification."""
    root = Path(root)
    plan, plan_sha, scan, admission, decision, completed = _validated(root)
    check_admission_seal(root, plan, scan, admission, completed)
    later = [c for c in scan["charges"] if c["kind"] in ("timing", "memory")]
    later += [c for c in scan["charges"] if c["kind"] == "probe" and c["group"]]
    if later:
        require(
            admission is not None
            and admission["status"] == "complete"
            and all(c["sequence"] > admission["sealed_after_sequence"] for c in later),
            "Timing, memory or group probes charged before a complete admission",
        )
    _, decision_verification = check_decision(
        root, plan, plan_sha, scan, completed, decision, repo=repo, schema3=schema3
    )
    auth = check_authorization(root, plan_sha, scan)
    remaining = [
        c for c in scan["charges"] if c.get("phase") in ("remaining", "l0-rerun")
    ]
    pilot_groups = {g["id"] for g in windows.memory_groups((matrix.PILOT_SEED,))}
    remaining += [
        c
        for c in scan["charges"]
        if c["kind"] == "probe" and c["group"] and c["group"] not in pilot_groups
    ]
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
        "decision": decision,
        "completed": completed,
        "authorization": auth,
        "pilot_backup": receipt,
        "decision_verification": decision_verification,
    }


def verify(root, *, pilot=False, repo=None, schema3=None):
    """Re-read and re-validate everything, then reproduce every stored aggregate.

    The result names every verification limitation of the branch decision
    (``decision_verification``); reduced verification never authorizes a charge.
    """
    root = Path(root)
    evidence = check_evidence(root, repo=repo, schema3=schema3)
    plan, plan_sha = evidence["plan"], evidence["plan_sha256"]
    scan, admission, decision, completed = (
        evidence["scan"],
        evidence["admission"],
        evidence["decision"],
        evidence["completed"],
    )
    if pilot:
        require(
            all(u in completed for u in windows.phase_units("pilot")),
            "Pilot is not complete",
        )
    stored = (
        sorted((root / "aggregates").glob("*/results.json"))
        if (root / "aggregates").exists()
        else []
    )
    for path in stored:
        body = read(path)
        _, _, again, adm, dec, done = collect(root, upto=body["ledger_sequence"])
        recomputed = compute(
            plan, plan_sha, again, adm, dec, done, body["ledger_sequence"]
        )
        require(
            same_record(body, recomputed) and path.parent.name == record_sha256(body),
            f"Stored aggregate does not reproduce from the raw records: {path}",
        )
    current = compute(
        plan, plan_sha, scan, admission, decision, completed, len(scan["charges"])
    )
    return {
        "platform": windows.PLATFORM,
        "plan_sha256": plan_sha,
        "campaign": current["campaign"],
        "verified_units": len(completed),
        "verified_probes": sum(p["status"] == "completed" for p in scan["probes"]),
        "branch_decision": None
        if decision is None
        else {"branch": decision["branch"], "record_sha256": record_sha256(decision)},
        "decision_verification": evidence["decision_verification"],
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
