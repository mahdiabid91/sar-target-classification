"""Schema-4 pure logic: matrix and budget, exact statistics, selection thresholds,
runtime contract and D12 selection, GPU state, memory phases, synchronized timing,
self-check evaluation, admission predicates, ledger caps and backups.

CUDA is replaced by injected fakes; nothing here qualifies the real CUDA path.
"""

import types
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from sar_classification.compression import dynamic_benchmark as benchmark
from sar_classification.compression import efficiency_admission as admission
from sar_classification.compression import efficiency_execution as execution
from sar_classification.compression import efficiency_ledger as ledger
from sar_classification.compression import efficiency_matrix as matrix
from sar_classification.compression import efficiency_memory as memory
from sar_classification.compression import efficiency_runtime as runtime
from sar_classification.compression import efficiency_selection as selection
from sar_classification.compression import efficiency_statistics as stats
from sar_classification.compression.combined_ledger import publish, read

# ------------------------------------------------------------------ matrix


def test_derived_budget_equals_the_frozen_protocol_numbers():
    derived = matrix.check_frozen_budget()
    planned, ceilings = derived["planned"], derived["ceilings"]
    assert planned["timed_images"] == 551_880
    assert planned["admission_scored_images"] == 4_050
    assert planned["model_forward_batches"] == 54_300
    assert ceilings["timed_batches"] == (45 + 5) * 9 * 100 == 45_000
    assert ceilings["timing_warmup_batches"] == 9_000
    assert ceilings["memory_warmup_batches"] == ceilings["memory_observed_batches"]
    assert ceilings["memory_observed_batches"] == (90 + 9) * 20 == 1_980
    assert ceilings["admission_forward_batches"] == 30 * 140 == 4_200
    assert ceilings["model_forward_batches"] == 62_160
    assert ceilings["cuda_self_check_executions"] == 12 * 40 == 480
    assert derived["pilot"] == {
        "seed": 57,
        "timing_blocks": 9,
        "timing_workers": 27,
        "memory_workers": 18,
    }


def test_block_order_and_execution_order():
    assert matrix.dgx_block_members(1) == ("C2-FP32", "C2-P25-W", "L0-FP32")
    assert matrix.dgx_block_members(2) == ("C2-P25-W", "C2-FP32", "L0-FP32")
    assert matrix.dgx_block_members(3) == ("C2-FP32", "C2-P25-W", "L0-FP32")
    order = matrix.dgx_execution_order()
    units = matrix.dgx_units()
    assert len(order) == len(set(order)) == 150
    assert all(units[u]["kind"] == "admission" for u in order[:15])
    for seed in matrix.SEEDS:
        ids = [u for u in order[15:] if units[u]["seed"] == seed]
        kinds = [units[u]["kind"] for u in ids]
        assert kinds == ["timing"] * 9 + ["memory"] * 18
        assert [units[u]["boundary"] for u in ids[:9]] == (
            ["G-DEV"] * 3 + ["G-HOST"] * 3 + ["G-E2E"] * 3
        )
    first = [
        units[u]["model"]
        for u in order
        if units[u]["kind"] == "memory" and units[u]["batch_size"] == 1
    ]
    # Models rotate by seed so that no model is always measured first.
    assert {first[i] for i in range(0, len(first), 6)} == set(matrix.DGX_MODELS)
    assert matrix.phase_units("pilot") == order[15:42]
    assert len(matrix.phase_units("remaining")) == 108


def test_unit_forward_batches():
    units = matrix.dgx_units()
    assert matrix.unit_forward_batches(units[matrix.admission_id("L0-FP32", 57)]) == {
        "admission_forward_batches": 140
    }
    block = units[matrix.block_id(57, "G-E2E", 2)]
    assert matrix.unit_forward_batches(block) == {
        "timed_batches": 900,
        "timing_warmup_batches": 180,
    }


# ------------------------------------------------------------------ statistics


def test_exact_summary_definitions():
    raw = list(range(1, 101))
    exact = stats.exact_summary(raw, 800)
    assert exact["median_ms"] == Fraction(101, 2) / 10**6
    assert exact["p95_ms"] == Fraction(95, 10**6)
    assert exact["images_per_second"] == Fraction(800 * 10**9, 5050)


def test_stored_summary_must_be_the_correctly_rounded_rational():
    raw = [1_000_001 + 3 * i for i in range(100)]
    exact = stats.exact_summary(raw, 3170)
    cell = stats.presentation(exact)
    stats.check_stored_summary(cell, exact, "cell")
    cell["images_per_second"] = float(cell["images_per_second"]) * (1 + 2**-52)
    with pytest.raises(ValueError, match="correctly rounded"):
        stats.check_stored_summary(cell, exact, "cell")
    with pytest.raises(ValueError, match="positive integer"):
        stats.check_raw([*raw[:99], 0], 100)
    with pytest.raises(ValueError, match="registered count"):
        stats.check_raw(raw[:99], 100)


def test_typed_tolerance_with_absolute_term_at_zero():
    assert stats.close(0.0, 1e-12)
    assert not stats.close(0.0, 2e-12)
    assert stats.close(1e6, 1e6 * (1 + 5e-13))
    assert not stats.close(1e6, 1e6 * (1 + 5e-12))
    assert stats.close(None, None) and not stats.close(None, 0.0)


def test_seed_level_ratio_is_the_median_of_three_blocks():
    rows = [
        {"latency_speedup": Fraction(3, 2)},
        {"latency_speedup": Fraction(1)},
        {"latency_speedup": Fraction(6, 5)},
    ]
    assert stats.seed_levels(rows) == {"latency_speedup": Fraction(6, 5)}
    a = {"median_ms": Fraction(2), "p95_ms": Fraction(3), "images_per_second": 10}
    b = {"median_ms": Fraction(4), "p95_ms": Fraction(4), "images_per_second": 5}
    assert stats.block_ratios(a, b) == {
        "latency_speedup": 2,
        "tail_speedup": Fraction(4, 3),
        "throughput_ratio": 2,
    }


# ------------------------------------------------------------------ selection


def _profile(speed, tail=None, e2e=None, mem=None, **extra):
    five = lambda v: [Fraction(v)] * 5 if not isinstance(v, list) else v
    profile = {
        "name": "single_image",
        "reference": "C2-FP32",
        "candidates": ["C2-P25-W"],
        "admission": {
            "complete": True,
            "reference_admitted": True,
            "eligible": {"C2-P25-W": True},
            "ineligible_reasons": {},
        },
        "original_qualification": {"C2-P25-W": True},
        "reference_measurements_complete": True,
        "ratios": {
            "C2-P25-W": {
                "speed": five(speed),
                "tail": five(tail if tail is not None else 1),
                "e2e": five(e2e if e2e is not None else 1),
                "memory": five(mem if mem is not None else 1),
            }
        },
        "bytes": {"C2-FP32": 100, "C2-P25-W": 57},
        "batch_independent": {"C2-P25-W": True, "C2-FP32": True},
        "speed_metric": "single_image",
    }
    profile.update(extra)
    return profile


def test_inclusive_speed_benefit_and_guards():
    exact = selection.decide_runtime_profile(_profile(Fraction(11, 10)))
    assert exact["selected"] == "C2-P25-W"
    below = selection.decide_runtime_profile(
        _profile(Fraction(11, 10) - Fraction(1, 10**9))
    )
    assert below["selected"] == "C2-FP32"
    guard = selection.decide_runtime_profile(
        _profile(Fraction(3, 2), tail=Fraction(19, 20))
    )
    assert guard["selected"] == "C2-P25-W"
    failed = selection.decide_runtime_profile(
        _profile(Fraction(3, 2), e2e=Fraction(19, 20) - Fraction(1, 10**9))
    )
    assert failed["selected"] == "C2-FP32"
    assert "failed guards ['e2e']" in failed["candidates"]["C2-P25-W"]["not_selected"]


def test_speed_benefit_requires_every_seed_at_least_one():
    ratios = [Fraction(2)] * 4 + [Fraction(99, 100)]
    result = selection.decide_runtime_profile(_profile(ratios))
    assert result["candidates"]["C2-P25-W"]["benefits"]["speed"] is False
    assert result["selected"] == "C2-FP32"


def test_memory_guard_and_benefit_are_inclusive():
    guard = selection.decide_runtime_profile(_profile(1, mem=Fraction(11, 10)))
    assert guard["candidates"]["C2-P25-W"]["guards"]["memory"] is True
    benefit = selection.decide_runtime_profile(_profile(1, mem=Fraction(9, 10)))
    assert benefit["selected"] == "C2-P25-W"
    one_seed_up = [Fraction(1, 2)] * 4 + [Fraction(101, 100)]
    result = selection.decide_runtime_profile(_profile(1, mem=one_seed_up))
    assert result["candidates"]["C2-P25-W"]["benefits"]["memory"] is False


def test_missing_evidence_is_no_decision_never_fp32():
    missing = _profile(Fraction(2))
    missing["ratios"]["C2-P25-W"]["memory"] = [Fraction(1)] * 4 + [None]
    result = selection.decide_runtime_profile(missing)
    assert result["decision"] == "no_decision" and result["selected"] is None
    absent = selection.decide_runtime_profile(
        _profile(Fraction(2), admission={"complete": False})
    )
    assert absent["reasons"][0] == "admission evidence missing"
    reference = _profile(Fraction(2))
    reference["admission"]["reference_admitted"] = False
    assert selection.decide_runtime_profile(reference)["decision"] == "no_decision"


def test_predictive_ineligibility_is_a_determined_outcome():
    profile = _profile(Fraction(2))
    profile["admission"]["eligible"] = {"C2-P25-W": False}
    profile["admission"]["ineligible_reasons"] = {
        "C2-P25-W": "singleton predictive eligibility not met"
    }
    result = selection.decide_runtime_profile(profile)
    assert result["decision"] == "selected" and result["selected"] == "C2-FP32"
    storage = selection.decide_storage(
        "storage",
        "C2-FP32",
        ["C2-P25-W"],
        [result],
        {"C2-FP32": 100, "C2-P25-W": 90},
        {"C2-P25-W": True},
    )
    assert storage["selected"] == "C2-FP32"


def test_storage_requires_every_runtime_profile_and_inclusive_size():
    runtime_results = [
        selection.decide_runtime_profile(_profile(Fraction(2))),
        selection.decide_runtime_profile(_profile(Fraction(2))),
    ]
    sized = selection.decide_storage(
        "storage",
        "C2-FP32",
        ["C2-P25-W"],
        runtime_results,
        {"C2-FP32": 100, "C2-P25-W": 90},
        {"C2-P25-W": True},
    )
    assert sized["selected"] == "C2-P25-W"
    undecided = dict(runtime_results[0], decision="no_decision")
    assert (
        selection.decide_storage(
            "storage",
            "C2-FP32",
            ["C2-P25-W"],
            [undecided, runtime_results[1]],
            {"C2-FP32": 100, "C2-P25-W": 90},
            {"C2-P25-W": True},
        )["decision"]
        == "no_decision"
    )


# ------------------------------------------------------------------ runtime


def _expected():
    registered = dict.fromkeys(runtime.REGISTERED_FIELDS, "x")
    bound = dict.fromkeys(runtime.BOUND_FIELDS, "y")
    return runtime.expected_record(registered, bound, [13, 10, 12, 11])


def test_contract_compares_every_field_exactly_with_its_class():
    expected = _expected()
    assert expected["cpu_affinity"] == [10, 11, 12, 13]
    assert runtime.compare(dict(expected), expected) == {}
    observed = {**expected, "interop_threads": True, "extra": 1}
    del observed["docker_image_id"]
    differences = runtime.compare(observed, expected)
    assert differences["docker_image_id"]["missing"] is True
    assert differences["interop_threads"]["class"] == "authorized DGX configuration"
    assert differences["unexpected"] == ["extra"]
    with pytest.raises(runtime.RuntimeContractError):
        runtime.require_contract(observed, expected)


def test_bound_fields_must_match_the_validated_environment():
    bound = {
        "gpu_uuid": "GPU-1",
        "driver_version": "580.126.09",
        "dgx_os_version": "7.3.1",
        "cpu_model": "part 0xd85 variant 0x0",
        "pytorch_cuda_alloc_conf": None,
        "torch_allow_tf32_cublas_override": None,
        "float32_matmul_precision": "highest",
    }
    runtime.check_bound(bound)
    for field, value in (
        ("pytorch_cuda_alloc_conf", "expandable_segments:True"),
        ("torch_allow_tf32_cublas_override", "1"),
        ("dgx_os_version", "7.4.0"),
        ("float32_matmul_precision", "high"),
    ):
        with pytest.raises(runtime.RuntimeContractError):
            runtime.check_bound({**bound, field: value})


def test_dgx_release_parsing():
    text = (
        'DGX_NAME="DGX Spark"\nDGX_SWBUILD_VERSION="7.2.0"\nDGX_OTA_VERSION="7.3.1"\n'
    )
    assert runtime.parse_release(text)[0] == "7.3.1"
    assert runtime.parse_release('DGX_SWBUILD_VERSION="7.3.1"')[0] == "7.3.1"


def _cpu(capacity, core, part="0xd85", freq="3900000", caches=None):
    return {
        "cpu_capacity": capacity,
        "core": core,
        "part_variant": [part, "0x0"],
        "max_frequency_khz": freq,
        "caches": caches if caches is not None else [["1", "Data", "64K"]],
    }


def test_core_selection_prefers_capacity_on_distinct_cores():
    cpus = {i: _cpu(1024 if i >= 10 else 488, str(i)) for i in range(20)}
    chosen = runtime.select_cores(cpus)
    assert chosen["selected"] == [10, 11, 12, 13]
    assert chosen["rule"].startswith("cpu_capacity")
    smt = {i: _cpu(1024, str(i // 2)) for i in range(8)}
    assert runtime.select_cores(smt)["selected"] == [0, 2, 4, 6]


def test_core_selection_fallback_is_homogeneity_gated():
    homogeneous = {i: _cpu(None, str(i)) for i in range(6)}
    assert runtime.select_cores(homogeneous)["selected"] == [0, 1, 2, 3]
    mixed = {
        i: _cpu(None, str(i), part="0xd85" if i < 3 else "0xd87") for i in range(6)
    }
    with pytest.raises(runtime.SelectionBlocked, match="homogeneity"):
        runtime.select_cores(mixed)
    unknown_caches = {i: _cpu(None, str(i), caches=[]) for i in range(6)}
    with pytest.raises(runtime.SelectionBlocked):
        runtime.select_cores(unknown_caches)


def test_core_selection_change_is_a_contract_failure():
    cpus = {i: _cpu(1024 if i >= 10 else 488, str(i)) for i in range(20)}
    plan = runtime.select_cores(cpus)
    assert set(plan["evidence"]) == {str(i) for i in range(20)}
    runtime.verify_selection(plan, cpus)
    cpus[3]["cpu_capacity"] = 2048
    with pytest.raises(runtime.RuntimeContractError):
        runtime.verify_selection(plan, cpus)


def _smi(responses):
    def run(args, **_):
        query = next(a for a in args if a.startswith("--query"))
        text = responses.get(query)
        return types.SimpleNamespace(
            stdout=text or "", returncode=0 if text is not None else 6
        )

    return run


def test_gpu_state_blocks_only_on_reported_conditions():
    flags = ",".join(runtime.GPU_BLOCKING)
    idle = _smi(
        {
            f"--query-gpu={flags}": "Not Active, Not Active, Not Active\n",
            "--query-compute-apps=pid,gpu_uuid": "\n",
        }
    )
    assert runtime.gpu_state(idle)["wait"] is False
    busy = _smi(
        {
            f"--query-gpu={flags}": "Not Active, Active, Not Active\n",
            "--query-compute-apps=pid,gpu_uuid": "4242, GPU-1\n",
        }
    )
    state = runtime.gpu_state(busy)
    assert state["wait"] is True
    assert state["wait_reasons"] == [
        "clocks_event_reasons.hw_thermal_slowdown",
        "compute_processes",
    ]
    unreported = _smi({f"--query-gpu={flags}": "[N/A], [N/A], [N/A]\n"})
    state = runtime.gpu_state(unreported)
    assert state["wait"] is False
    assert "compute_processes" in state["unavailable"]


def test_prelaunch_gpu_reconstruction_agrees_with_the_live_rule():
    flags = ",".join(runtime.GPU_BLOCKING)
    apps = "--query-compute-apps=pid,gpu_uuid"
    query = f"--query-gpu={flags}"
    scenarios = {
        "quiet": {query: "Not Active, Not Active, Not Active\n", apps: "\n"},
        "slowdown": {query: "Active, Not Active, Not Active\n", apps: "\n"},
        "process": {
            query: "Not Active, Not Active, Not Active\n",
            apps: "4242, GPU-1\n",
        },
        "unreported": {query: "[N/A], [N/A], [N/A]\n"},
        "partly unreported": {
            query: "[N/A], Not Active, Active\n",
            apps: "[Not Supported]\n",
        },
    }
    from sar_classification.compression import efficiency_authorization as auth

    waits = {}
    for name, responses in scenarios.items():
        state = runtime.gpu_state(_smi(responses))
        waits[name] = auth.gpu_wait(state)
        assert waits[name] is state["wait"]
    assert waits == {
        "quiet": False,
        "slowdown": True,
        "process": True,
        "unreported": False,
        "partly unreported": True,
    }
    state = runtime.gpu_state(_smi(scenarios["slowdown"]))
    state.update(wait=False, wait_reasons=[])
    with pytest.raises(ValueError, match="GPU wait conditions differ"):
        auth.gpu_wait(state)


def test_gpu_query_falls_back_per_field():
    fields = ("clocks.sm", "power.draw")
    run = _smi({"--query-gpu=clocks.sm": "2400\n"})
    assert runtime.query_gpu(fields, run) == {"clocks.sm": "2400", "power.draw": None}


# ------------------------------------------------------------------ timing


class FakeCuda:
    """Records every event; ``forward`` queues work that only ``synchronize`` drains."""

    def __init__(self):
        self.events = []
        self.pending = 0

    def forward(self, batch):
        self.events.append(("forward", len(batch)))
        self.pending += 1
        return torch.zeros(len(batch), 3)

    def synchronize(self):
        self.events.append(("sync", self.pending))
        self.pending = 0


def test_synchronized_timer_brackets_each_forward_with_synchronization():
    fake = FakeCuda()
    clock = iter(range(0, 10**6, 10))
    original = benchmark.time.perf_counter_ns
    benchmark.time.perf_counter_ns = lambda: next(clock)
    try:
        durations = benchmark.synchronized_durations(
            fake.forward, [[0]] * 3, fake.synchronize
        )
    finally:
        benchmark.time.perf_counter_ns = original
    assert durations == [10, 10, 10]
    assert fake.events == [("sync", 0), ("forward", 1), ("sync", 1)] * 3


def test_cuda_path_synchronizes_warmup_and_timed_batches():
    fake = FakeCuda()
    workload = [[0, 1]] * 120
    cell = benchmark._measure_batches(
        torch,
        fake.forward,
        workload,
        [2] * 120,
        record_counts=True,
        synchronize=fake.synchronize,
    )
    assert len(cell["raw_duration_ns"]) == 100
    forwards = [i for i, e in enumerate(fake.events) if e[0] == "forward"]
    assert len(forwards) == 120
    # Every forward is followed by a synchronize that drains it.
    assert all(fake.events[i + 1] == ("sync", 1) for i in forwards)
    timed_syncs = [e for e in fake.events[40:] if e[0] == "sync"]
    assert len(timed_syncs) == 200


def test_cpu_timer_is_unchanged_and_never_synchronizes():
    fake = FakeCuda()
    calls = []
    original = benchmark._rss_bytes
    benchmark._rss_bytes = lambda: calls.append(1) or 1
    try:
        cell = benchmark._measure_batches(torch, fake.forward, [[0]] * 120, [1] * 120)
    finally:
        benchmark._rss_bytes = original
    assert [e[0] for e in fake.events] == ["forward"] * 120
    assert set(cell) == {
        "median_ms",
        "p95_ms",
        "images_per_second",
        "raw_duration_ns",
        "warmup_batches",
        "timed_batches",
        "rss_baseline_bytes",
        "rss_sampled_peak_bytes",
        "rss_sampling_interval",
    }
    assert len(calls) == 121


def test_time_cell_checks_power_logits_and_stores_exact_summaries():
    fake = FakeCuda()
    power = {"ac_online": True, "power_policy": {"policy0": "performance"}}
    host = execution.Host(
        power=lambda: dict(power), telemetry=lambda run: {"values": {}}, run=None
    )
    counts = [8] * 20 + [8] * 99 + [2]
    scheduled = {
        "warmup_batch_image_counts": counts[:20],
        "timed_batch_image_counts": counts[20:],
        "schedule_sha256": "s",
    }
    batches = [list(range(n)) for n in counts]
    cell = execution.time_cell(
        fake.forward,
        batches,
        scheduled,
        fake.synchronize,
        host=host,
        plan_power={"observed": power},
    )
    exact = stats.exact_summary(cell["raw_duration_ns"], 794)
    stats.check_stored_summary(cell, exact, "cell")
    assert cell["final_logits"] == {"shape": [2, 3], "finite": True}
    changed = execution.Host(
        power=lambda: {**power, "ac_online": False},
        telemetry=lambda run: {},
        run=None,
    )
    with pytest.raises(execution.WorkerFailure, match="Power state changed"):
        execution.time_cell(
            fake.forward,
            batches,
            scheduled,
            fake.synchronize,
            host=changed,
            plan_power={"observed": power},
        )


def test_non_finite_final_logits_fail_the_worker():
    with pytest.raises(execution.WorkerFailure, match="finite"):
        execution.check_logits(torch.tensor([[float("nan"), 0.0, 0.0]]), 1)
    with pytest.raises(execution.WorkerFailure, match="shape"):
        execution.check_logits(torch.zeros(2, 3), 1)


def test_boundary_forwards_place_copies_inside_the_right_timer():
    seen = []

    def model(batch):
        seen.append(batch.device.type)
        return batch[:, :3, 0, 0]

    host_batch = torch.ones(2, 3, 4, 4)
    assert execution.boundary_forward("G-DEV", model, "cpu") is model
    out = execution.boundary_forward("G-HOST", model, torch.device("cpu"))(host_batch)
    assert out.device.type == "cpu" and seen == ["cpu"]
    rows = list(range(8))
    schedule = {"row_indices": [[0, 1], [2, 3]]}
    views = execution.boundary_batches("G-DEV", schedule, cyclic=torch.arange(8.0))
    assert [v.tolist() for v in views] == [[0.0, 1.0], [2.0, 3.0]]
    paths = execution.boundary_batches("G-E2E", schedule, paths=rows)
    assert paths == [(0, 1), (2, 3)]


def _self_check_record(**changes):
    record = {
        "executions": 40,
        "synchronized": {"wall_ns": [2_100_000] * 10, "event_ms": [2.0] * 10},
        "unsynchronized_control": {"wall_ns": [80_000] * 10, "event_ms": [2.0] * 10},
        "finite_result": True,
        "configuration": {
            "dtype": "torch.float32",
            "result_dtype": "torch.float32",
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "float32_matmul_precision": "highest",
            "deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cublas_workspace_config": ":4096:8",
        },
    }
    for key, value in changes.items():
        if key in record["configuration"]:
            record["configuration"][key] = value
        else:
            record[key] = value
    return record


def test_self_check_detects_missing_synchronization_and_bad_configuration():
    assert benchmark.evaluate_self_check(_self_check_record())["passed"]
    missing_sync = _self_check_record(
        synchronized={"wall_ns": [80_000] * 10, "event_ms": [2.0] * 10}
    )
    result = benchmark.evaluate_self_check(missing_sync)
    assert not result["checks"]["synchronized_wall_covers_event"]
    blind_control = _self_check_record(
        unsynchronized_control={"wall_ns": [1_900_000] * 10, "event_ms": [2.0] * 10}
    )
    result = benchmark.evaluate_self_check(blind_control)
    assert not result["checks"]["control_detects_missing_synchronization"]
    short = _self_check_record(
        synchronized={"wall_ns": [900_000] * 10, "event_ms": [0.9] * 10},
        unsynchronized_control={"wall_ns": [10_000] * 10, "event_ms": [0.9] * 10},
    )
    assert not benchmark.evaluate_self_check(short)["checks"][
        "median_event_at_least_1ms"
    ]
    tf32 = _self_check_record(matmul_allow_tf32=True)
    assert not benchmark.evaluate_self_check(tf32)["checks"]["fp32_without_tf32"]
    margin = _self_check_record(
        synchronized={"wall_ns": [1_950_000] * 10, "event_ms": [2.0] * 10}
    )
    assert benchmark.evaluate_self_check(margin)["checks"][
        "synchronized_wall_covers_event"
    ]


def test_self_check_uses_worker_timer_with_events_only_in_the_check(monkeypatch):
    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            del other
            return 2.0

    fake_cuda = types.SimpleNamespace(Event=Event)
    monkeypatch.setattr(torch, "cuda", fake_cuda, raising=False)
    calls = []
    plan = {**matrix.SELF_CHECK, "matrix_size": 8}
    record = benchmark.cuda_self_check(torch, "cpu", lambda: calls.append(1), plan)
    assert record["executions"] == 40
    assert len(record["synchronized"]["wall_ns"]) == 10
    # 20 warm-up syncs, 2 per synchronized execution, 2 trailing.
    assert len(calls) == 20 + 2 * 10 + 2


def test_tf32_flags_resolve_mixed_new_api_state():
    """Newer PyTorch refuses the legacy cuDNN read once conv and RNN differ."""
    backends = torch.backends
    if not hasattr(backends, "fp32_precision"):
        assert benchmark.tf32_flags(torch) == (
            backends.cuda.matmul.allow_tf32,
            backends.cudnn.allow_tf32,
        )
        return
    levels = (
        backends,
        backends.cuda.matmul,
        backends.cudnn,
        backends.cudnn.conv,
        backends.cudnn.rnn,
    )
    saved = [level.fp32_precision for level in levels]
    try:
        backends.fp32_precision = "ieee"
        backends.cuda.matmul.fp32_precision = "ieee"
        backends.cudnn.conv.fp32_precision = "ieee"
        backends.cudnn.rnn.fp32_precision = "tf32"
        assert benchmark.tf32_flags(torch) == (False, True)
        backends.cudnn.rnn.fp32_precision = "ieee"
        assert benchmark.tf32_flags(torch) == (False, False)
    finally:
        for level, value in zip(levels, saved, strict=True):
            level.fp32_precision = value


# ------------------------------------------------------------------ memory


def _memory_ops(events=None):
    state = {"alloc": 0, "peak": 0, "rss": 100, "hwm": 100, "syncs": 0}

    def bump(n):
        state["alloc"] += n
        state["peak"] = max(state["peak"], state["alloc"])
        state["rss"] += n
        state["hwm"] = max(state["hwm"], state["rss"])

    def sync():
        state["syncs"] += 1
        if events is not None:
            events.append(("sync", None))

    return state, memory.MemoryOperations(
        inputs=lambda: bump(10),
        load=lambda: bump(1000),
        warmup_batch=lambda i: (bump(5), bump(-5)),
        observed_batch=lambda i: (bump(7), bump(-7)),
        synchronize=sync,
        host=lambda: {"rss_bytes": state["rss"], "hwm_bytes": state["hwm"]},
        rss=lambda: state["rss"],
        reset_hwm=lambda: True,
        system=lambda: {"free_bytes": 10**9, "total_bytes": 2 * 10**9},
        allocator=lambda: {
            "allocated_bytes": state["alloc"],
            "max_allocated_bytes": state["peak"],
            "reserved_bytes": state["alloc"],
            "max_reserved_bytes": state["peak"],
        },
        reset_peaks=lambda: state.update(peak=state["alloc"]),
        sampler_interval=0.0005,
    )


def test_memory_phases_reset_and_read_at_their_boundaries():
    state, ops = _memory_ops()
    raw = memory.run_phases(ops)
    memory.check_order(raw["events"])
    # Five boundary reads, plus one synchronization closing each sampled phase.
    assert state["syncs"] == 8
    derived = memory.derive(raw)
    alloc = derived["cuda_allocator"]
    assert alloc["phase_peak_allocated"] == {
        "loading": 1010,
        "warmup": 1015,
        "observation": 1017,
    }
    assert derived["primary_metric"]["bytes"] == 1017
    assert alloc["derived_mib"]["model_residency"] == 1000 / stats.MIB
    # Host RSS and allocator figures stay under separate labels, never summed.
    assert set(derived) == {
        "host_rss",
        "cuda_allocator",
        "primary_metric",
        "system_level",
    }
    assert "never summed" in alloc["scope"]
    shuffled = list(raw["events"])
    shuffled[2], shuffled[3] = shuffled[3], shuffled[2]
    with pytest.raises(ValueError, match="registered order"):
        memory.check_order(shuffled)


def test_sampler_transition_waits_for_an_in_flight_sample():
    """A reading in progress at a transition is logged before the transition."""
    import threading

    started, release = threading.Event(), threading.Event()
    calls = []

    def reader():
        calls.append(len(calls))
        if len(calls) == 1:
            started.set()
            release.wait(5)
        return 1000 + len(calls)

    # A long interval: after the in-flight sample, close() acquires the lock first.
    sampler = memory.PhaseSampler(reader, interval=0.2)
    sampler.start()
    sampler.open("loading")
    assert started.wait(5)
    closer = threading.Thread(target=sampler.close)
    closer.start()
    closer.join(0.05)
    # close() cannot complete while the reading taken in "loading" is in flight.
    assert closer.is_alive()
    release.set()
    closer.join(5)
    sampler.open("warmup")
    sampler.close()
    sampler.open("observation")
    sampler.close()
    sampler.stop()
    log = sampler.log
    assert log[:3] == [
        ["open", "loading"],
        ["sample", "loading", 1001],
        ["close", "loading"],
    ]
    # Nothing is sampled while no phase is open, and every sample carries the
    # phase that was open when it was read.
    current = None
    for entry in log:
        if entry[0] == "open":
            current = entry[1]
        elif entry[0] == "close":
            current = None
        else:
            assert entry[1] == current is not None
    summary = memory.summarize_samples(log)
    assert summary["sample_counts"]["loading"] == 1
    assert summary["sampled_maximum"]["loading"] == 1001


def test_sampler_log_rejects_misattributed_samples():
    good = [
        ["open", "loading"],
        ["sample", "loading", 5],
        ["close", "loading"],
        ["open", "warmup"],
        ["error", "warmup"],
        ["close", "warmup"],
        ["open", "observation"],
        ["sample", "observation", 9],
        ["sample", "observation", 7],
        ["close", "observation"],
    ]
    assert memory.summarize_samples(good) == {
        "sampled_maximum": {"loading": 5, "warmup": None, "observation": 9},
        "sample_counts": {"loading": 1, "warmup": 0, "observation": 2},
        "sampler_errors": {"loading": 0, "warmup": 1, "observation": 0},
    }
    after_close = [*good[:3], ["sample", "loading", 6], *good[3:]]
    with pytest.raises(ValueError, match="not open"):
        memory.summarize_samples(after_close)
    preceding = [*good[:4], ["sample", "loading", 6], *good[4:]]
    with pytest.raises(ValueError, match="not open"):
        memory.summarize_samples(preceding)
    with pytest.raises(ValueError, match="registered order"):
        memory.summarize_samples([good[3], *good[4:6], *good[:3], *good[6:]])
    with pytest.raises(ValueError, match="integer bytes"):
        memory.summarize_samples([*good[:1], ["sample", "loading", 1.5], *good[2:]])


def test_m4_is_read_before_the_final_output_is_released():
    _, ops = _memory_ops()
    created, released = [], []

    class Output:
        """Stands for the batch logits; only run_phases holds a reference."""

        def __init__(self):
            created.append(1)

        def __del__(self):
            released.append(1)

    ops.observed_batch = lambda i: Output()
    host = ops.host
    seen = []

    def recording_host():
        seen.append((len(created), len(released)))
        return host()

    ops.host = recording_host
    raw = memory.run_phases(ops)
    # The last host reading is M4: all 20 outputs exist and only the 20th is alive.
    assert seen[-1] == (20, 19), "M4 was not read before the final output's release"
    assert len(released) == 20
    assert raw["events"][-3:] == [
        ["end", "observation"],
        ["read", "M4"],
        ["release_output", None],
    ]
    memory.check_order(raw["events"])


def test_memory_order_requires_the_exact_batch_counts():
    _, ops = _memory_ops()
    raw = memory.run_phases(ops)
    events = raw["events"]
    with pytest.raises(ValueError):
        memory.check_order(events, warmup=19)
    with pytest.raises(ValueError):
        memory.check_order(events, observed=21)
    dropped = [e for e in events if e != ["observed", 19]]
    with pytest.raises(ValueError):
        memory.check_order(dropped)
    late = [e for e in events if e != ["release_output", None]]
    with pytest.raises(ValueError):
        memory.check_order(late)


def test_phase_peak_rule_and_bounding_points():
    assert memory.sampled_maximum(None, 5, 9) == 9
    assert memory.phase_peak(10, 50, 60) == {
        "peak": 60,
        "lifetime_contributed": True,
        "status": "sampled and lifetime",
    }
    kept = memory.phase_peak(10, 60, 60)
    assert kept["peak"] == 10 and kept["lifetime_contributed"] is False


# ------------------------------------------------------------------ admission


def _record(predictions, ce=0.25):
    from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
    from sar_classification.training.metrics import classification_metrics

    targets = [0] * 25 + [1] * 84 + [2] * 26
    metrics = classification_metrics(targets, predictions, OPENSARSHIP_CLASSES)
    metrics["unweighted_cross_entropy"] = ce
    metrics["accuracy_pct"] = 0.0
    metrics["macro_f1"] = metrics["balanced_accuracy"] = 0.0
    return {
        "identifiers": [str(i) for i in range(135)],
        "targets": targets,
        "predictions": predictions,
        "metrics": metrics,
    }


def test_primary_compatibility_is_exact_with_ce_tolerance():
    base = list([0] * 25 + [1] * 84 + [2] * 26)
    capture = _record(base, 0.3)
    reference = {
        "identifiers": capture["identifiers"],
        "targets": capture["targets"],
        "predictions": base,
        "confusion_matrix": capture["metrics"]["confusion_matrix"],
        "unweighted_cross_entropy": 0.3 + 9e-7,
    }
    assert admission.compatibility(capture, reference)["compatible"]
    reference["unweighted_cross_entropy"] = 0.3 + 2e-6
    assert not admission.compatibility(capture, reference)["checks"]["cross_entropy"]
    changed = list(base)
    changed[0] = 1
    capture = _record(changed, 0.3)
    result = admission.compatibility(capture, reference)
    assert not result["checks"]["predictions"] and not result["compatible"]


def test_singleton_predicates_use_the_frozen_class_aware_functions():
    base = list([0] * 25 + [1] * 84 + [2] * 26)
    singles = {}
    for seed in matrix.SEEDS:
        singles[("C2-FP32", seed)] = _record(base)
        singles[("C2-P25-W", seed)] = _record(base)
    equal = admission.singleton_eligibility("C2-P25-W", singles, True)
    assert equal["eligible"] is True
    one_tp = list(base)
    one_tp[0] = 1
    singles[("C2-P25-W", 59)] = _record(one_tp)
    assert admission.singleton_eligibility("C2-P25-W", singles, True)["eligible"]
    two_tp = list(base)
    two_tp[0] = two_tp[1] = 1
    singles[("C2-P25-W", 59)] = _record(two_tp)
    result = admission.singleton_eligibility("C2-P25-W", singles, True)
    assert result["checks"]["each_seed_Cargo_tp"] is False
    assert result["eligible"] is False
    del singles[("C2-FP32", 61)]
    assert admission.singleton_eligibility("C2-P25-W", singles, True)["status"] == (
        "missing"
    )


# ------------------------------------------------------------------ ledger


def _unit(kind="admission"):
    return next(u for u in matrix.dgx_units().values() if u["kind"] == kind)


def test_charges_are_sealed_before_execution_and_numbered(tmp_path):
    (tmp_path / "ledger").mkdir()
    invocation = ledger.charge_invocation(tmp_path, "admit", "op", "p" * 64)
    charge = ledger.charge_unit(tmp_path, invocation, "p" * 64, _unit(), "admission")
    assert [c["sequence"] for c in ledger.read_charges(tmp_path)] == [1, 2]
    assert ledger.attempt_status(tmp_path, charge)["status"] == "interrupted"
    with pytest.raises(ValueError, match="retried once"):
        ledger.charge_unit(tmp_path, invocation, "p" * 64, _unit(), "admission")
    with pytest.raises(ValueError, match="not execution-capable"):
        ledger.charge_invocation(tmp_path, "status", "op", None)
    path = ledger.charge_path(tmp_path, 2)
    body = read(path)
    body["attempt"] = 7
    path.unlink()
    path.write_text(json_wire_tampered(body), encoding="utf-8")
    with pytest.raises(ValueError):
        ledger.read_charges(tmp_path)


def json_wire_tampered(body):
    import json

    return json.dumps({"body": body, "sha256": "0" * 64}, sort_keys=True) + "\n"


def test_recovery_seals_interrupted_and_permits_one_retry(tmp_path):
    (tmp_path / "ledger").mkdir()
    invocation = ledger.charge_invocation(tmp_path, "admit", "op", None)
    unit = _unit()
    ledger.charge_unit(tmp_path, invocation, None, unit, "admission")
    scan = ledger.scan(tmp_path, recover=True)
    attempt = scan["units"][unit["id"]][0]
    assert attempt["category"] == "interrupted"
    assert ledger.unit_state(scan["units"][unit["id"]]) == "retry"
    retry = ledger.charge_unit(
        tmp_path, invocation, None, unit, "admission", retry_of=attempt["failure"]
    )
    assert retry["attempt"] == 2
    ledger.seal_failure(tmp_path, retry, "technical", "crash")
    assert ledger.unit_state(ledger.scan(tmp_path)["units"][unit["id"]]) == "exhausted"
    with pytest.raises(ledger.CapExceeded):
        ledger.check_caps(
            [
                *ledger.read_charges(tmp_path),
                {**retry, "sequence": 9, "attempt": 3},
            ]
        )


def test_blocking_failures_are_not_retryable(tmp_path):
    (tmp_path / "ledger").mkdir()
    invocation = ledger.charge_invocation(tmp_path, "admit", "op", None)
    unit = _unit()
    charge = ledger.charge_unit(tmp_path, invocation, None, unit, "admission")
    ledger.seal_failure(tmp_path, charge, "runtime_contract", "differs")
    assert ledger.unit_state(ledger.scan(tmp_path)["units"][unit["id"]]) == "blocked"


def test_receipt_without_completion_is_rejected(tmp_path):
    (tmp_path / "ledger").mkdir()
    invocation = ledger.charge_invocation(tmp_path, "admit", "op", None)
    charge = ledger.charge_unit(tmp_path, invocation, None, _unit(), "admission")
    publish(ledger.receipt_path(tmp_path, charge["sequence"]), {"x": 1})
    with pytest.raises(ValueError, match="Receipt without sealed completion"):
        ledger.scan(tmp_path)


def test_invocation_and_self_check_caps(tmp_path):
    (tmp_path / "ledger").mkdir()
    for _ in range(12):
        invocation = ledger.charge_invocation(tmp_path, "pilot", "op", None)
        ledger.charge_self_check(tmp_path, invocation, None)
    with pytest.raises(ledger.CapExceeded):
        ledger.charge_invocation(tmp_path, "pilot", "op", None)
    with pytest.raises(ledger.CapExceeded):
        ledger.charge_self_check(tmp_path, invocation, None)
    totals = ledger.scan(tmp_path, recover=True)["totals"]
    assert totals["cuda_self_check_executions"] == 480


def test_timing_retry_ceiling_counts_block_retries(tmp_path):
    (tmp_path / "ledger").mkdir()
    invocation = ledger.charge_invocation(tmp_path, "pilot", "op", None)
    blocks = matrix.dgx_timing_blocks()[:6]
    for block in blocks:
        charge = ledger.charge_unit(tmp_path, invocation, None, block, "pilot")
        pointer = ledger.seal_failure(tmp_path, charge, "technical", "crash")
        if block is blocks[-1]:
            with pytest.raises(ledger.CapExceeded):
                ledger.charge_unit(
                    tmp_path, invocation, None, block, "pilot", retry_of=pointer
                )
        else:
            ledger.charge_unit(
                tmp_path, invocation, None, block, "pilot", retry_of=pointer
            )
    assert ledger.scan(tmp_path, recover=True)["totals"]["timing_block_retries"] == 5


def test_backup_round_trip_and_tamper_rejection(tmp_path):
    root = tmp_path / "dgx-001"
    (root / "ledger").mkdir(parents=True)
    publish(root / "plan.json", {"a": 1})
    (root / "campaign.lock").write_text("", encoding="ascii")
    made = ledger.make_backup(root, tmp_path / "backups" / "stamp")
    assert made["members"] == 1
    extracted = ledger.extract_backup(
        made["destination"], tmp_path / "scratch", made["transfer_sha256"], root.name
    )
    assert read(extracted / "plan.json") == {"a": 1}
    archive = Path(made["destination"]) / "evidence.tar.gz"
    archive.write_bytes(archive.read_bytes()[:-8] + b"tampered")
    with pytest.raises(ValueError):
        ledger.extract_backup(
            made["destination"],
            tmp_path / "scratch2",
            made["transfer_sha256"],
            root.name,
        )
    with pytest.raises(ValueError, match="fresh destination"):
        ledger.make_backup(root, root / "inside")


def test_worker_entry_pins_affinity_before_importing_torch():
    import subprocess
    import sys

    code = (
        "import sys; import sar_classification.compression.efficiency_worker; "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**__import__("os").environ, "PYTHONPATH": "src"},
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.stdout.strip() == "False"


# ------------------------------------------------------------------ worker classes


def test_helper_exceptions_become_blocking_worker_failures():
    source, contract = execution.SourceFailure, execution.ContractFailure
    cases = [
        (source, ValueError("Checkpoint SHA-256 differs"), source, "ValueError"),
        (
            contract,
            runtime.RuntimeContractError("no UUID"),
            contract,
            "RuntimeContract",
        ),
        (contract, OSError("/proc/cpuinfo unreadable"), contract, "OSError"),
        # Already-typed failures and resource exhaustion keep their own class.
        (
            source,
            execution.SelfCheckFailure("kept"),
            execution.SelfCheckFailure,
            "kept",
        ),
        (source, MemoryError("exhausted"), MemoryError, "exhausted"),
    ]
    oom = getattr(torch, "OutOfMemoryError", None)
    if oom is not None:
        cases.append((source, oom("CUDA out of memory"), oom, "out of memory"))
    for target, error, expected, message in cases:
        with (
            pytest.raises(expected, match=message),
            execution.classified(target, "helper"),
        ):
            raise error


def _restore_context(tmp_path):
    entry = {
        "location": {"root": "fitting", "run": "run"},
        "fitting_artifact_sha256": {},
        "checkpoint_sha256": "c" * 64,
        "epoch": 3,
        "bytes": 10,
        "config_canonical_sha256": "d" * 64,
        "tensor_state_sha256": "e" * 64,
    }
    plan = {"registry": {"sources": {f"C2-FP32/{matrix.seed_key(57)}": entry}}}
    return types.SimpleNamespace(
        plan=plan,
        roots={"fitting": tmp_path},
        unit={"kind": "timing"},
        root=tmp_path,
    )


def test_checkpoint_validation_failures_are_source_identity(tmp_path, monkeypatch):
    ctx = _restore_context(tmp_path)

    def refuse(*args, **kwargs):
        raise ValueError("Recorded checkpoint hash differs")

    monkeypatch.setattr(execution, "resolve_checkpoint", refuse)
    with pytest.raises(execution.SourceFailure, match="Recorded checkpoint hash"):
        execution.restore(ctx, "C2-FP32", 57, "cpu", lambda: None)
    resolved = types.SimpleNamespace(
        sha256="0" * 64,
        epoch=3,
        serialized_size_bytes=10,
        dtype=torch.float32,
        config=None,
        model=torch.nn.Linear(2, 3),
    )
    monkeypatch.setattr(execution, "resolve_checkpoint", lambda *a, **k: resolved)
    monkeypatch.setattr(execution, "effective_template", lambda config: {})
    with pytest.raises(execution.SourceFailure, match="registered identity"):
        execution.restore(ctx, "C2-FP32", 57, "cpu", lambda: None)
    # A state-digest helper failure is also source identity, never technical.
    monkeypatch.setattr(
        execution, "state_digest", lambda state: (_ for _ in ()).throw(KeyError("w"))
    )
    with pytest.raises(execution.SourceFailure, match="KeyError"):
        execution.restore(ctx, "C2-FP32", 57, "cpu", lambda: None)


def test_runtime_helper_failures_are_runtime_contract(monkeypatch):
    ctx = types.SimpleNamespace(contract={"expected": {}})

    def unavailable(device, run):
        raise runtime.RuntimeContractError("nvidia-smi did not report the GPU")

    monkeypatch.setattr(execution, "runtime_record", unavailable)
    with pytest.raises(execution.ContractFailure, match="nvidia-smi"):
        execution.admit_runtime(ctx, "cuda:0")
    monkeypatch.setattr(
        execution.benchmark,
        "tf32_flags",
        lambda module: (_ for _ in ()).throw(AttributeError("allow_tf32")),
    )
    with pytest.raises(execution.ContractFailure, match="numerical configuration"):
        execution.numerics()
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr(execution.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(execution.torch, "set_num_interop_threads", lambda n: None)
    monkeypatch.setattr(
        execution,
        "configure_execution",
        lambda settings: (_ for _ in ()).throw(RuntimeError("no CUDA device")),
    )
    with pytest.raises(execution.ContractFailure, match="runtime configuration"):
        execution.configure(57)


def _worker_args(tmp_path):
    return [
        "--root",
        str(tmp_path),
        "--charge",
        "1",
        "--cores",
        "10,11,12,13",
        "--fitting",
        "f",
        "--class-aware",
        "c",
        "--bundle",
        "b",
    ]


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (execution.ContractFailure("contract"), 3),
        (execution.SelfCheckFailure("timer"), 4),
        (execution.SourceFailure("identity"), 5),
        (runtime.RuntimeContractError("escaped"), 3),
        (runtime.SelectionBlocked("cores"), 3),
        (ValueError("crash"), 1),
    ],
)
def test_worker_exit_status_reports_the_failure_class(tmp_path, error, code):
    from sar_classification.compression import efficiency_worker as worker

    def run(*args):
        raise error

    with pytest.raises(SystemExit) as exit_:
        worker.main(
            _worker_args(tmp_path),
            run=run,
            setter=lambda pid, cores: None,
            getter=lambda pid: {10, 11, 12, 13},
        )
    assert exit_.value.code == code
    assert worker.EXIT_CODES == execution.EXIT_CODES


def test_worker_affinity_failure_is_a_runtime_contract_failure(tmp_path):
    from sar_classification.compression import efficiency_worker as worker

    ran = []

    def refuse(pid, cores):
        raise OSError("Invalid argument")

    for setter, getter in (
        (refuse, lambda pid: set()),
        (lambda pid, cores: None, lambda pid: {0, 1, 2, 3}),
    ):
        with pytest.raises(SystemExit) as exit_:
            worker.main(
                _worker_args(tmp_path),
                run=lambda *a: ran.append(a),
                setter=setter,
                getter=getter,
            )
        assert exit_.value.code == 3
    assert ran == [], "the worker body ran without its contracted affinity"


# ------------------------------------------------------------------ backup audit


def _sha(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sealed_backup(tmp_path):
    from sar_classification.compression.class_aware_history import inventory

    root = tmp_path / "dgx-001"
    (root / "ledger").mkdir(parents=True)
    publish(root / "plan.json", {"a": 1})
    publish(root / "ledger" / "000001.json", {"b": 2})
    made = ledger.make_backup(root, tmp_path / "bk" / "stamp")
    backup = Path(made["destination"])
    receipt = {**made, "evidence": inventory(backup / "FILES.sha256")}
    return backup, receipt


def _forge_archive(backup, receipt, members):
    """Replace the archive and re-seal TRANSFER and the receipt consistently."""
    import io
    import tarfile

    archive = backup / "evidence.tar.gz"
    archive.unlink()
    with tarfile.open(archive, "x:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    transfer = backup / "TRANSFER.sha256"
    transfer.write_text(
        f"{_sha(archive)}  evidence.tar.gz\n{_sha(backup / 'FILES.sha256')}  FILES.sha256\n",
        encoding="ascii",
        newline="\n",
    )
    return {
        **receipt,
        "archive_sha256": _sha(archive),
        "transfer_sha256": _sha(transfer),
    }


def test_backup_audit_checks_inventories_and_streams_members(tmp_path):
    backup, receipt = _sealed_backup(tmp_path)
    transfer = receipt["transfer_sha256"]
    assert ledger.audit_backup(backup, receipt, transfer)["members"] == 2
    with pytest.raises(ValueError, match="location is missing"):
        ledger.audit_backup(tmp_path / "absent", receipt, transfer)
    with pytest.raises(ValueError, match="differs from the sealed receipt"):
        ledger.audit_backup(backup, receipt, "0" * 64)
    extra = {**receipt["evidence"], "dgx-001/extra.json": "0" * 64}
    with pytest.raises(ValueError, match="member inventory differs"):
        ledger.audit_backup(backup, {**receipt, "evidence": extra}, transfer)
    plan = (tmp_path / "dgx-001" / "plan.json").read_bytes()
    entry = (tmp_path / "dgx-001" / "ledger" / "000001.json").read_bytes()
    # Consistent digests, but a member's bytes differ from FILES.sha256.
    forged = _forge_archive(
        backup,
        receipt,
        {"dgx-001/plan.json": plan + b" ", "dgx-001/ledger/000001.json": entry},
    )
    with pytest.raises(ValueError, match="member differs from its inventory"):
        ledger.audit_backup(backup, forged, forged["transfer_sha256"])
    forged = _forge_archive(backup, receipt, {"dgx-001/plan.json": plan})
    with pytest.raises(ValueError, match="lacks an inventory member"):
        ledger.audit_backup(backup, forged, forged["transfer_sha256"])
    forged = _forge_archive(
        backup,
        receipt,
        {
            "dgx-001/plan.json": plan,
            "dgx-001/ledger/000001.json": entry,
            "dgx-001/extra.json": b"{}",
        },
    )
    with pytest.raises(ValueError, match="Unexpected archive member"):
        ledger.audit_backup(backup, forged, forged["transfer_sha256"])
    archive = backup / "evidence.tar.gz"
    forged = _forge_archive(
        backup,
        receipt,
        {"dgx-001/plan.json": plan, "dgx-001/ledger/000001.json": entry},
    )
    archive.write_bytes(archive.read_bytes()[:40])
    transfer_file = backup / "TRANSFER.sha256"
    transfer_file.write_text(
        f"{_sha(archive)}  evidence.tar.gz\n{_sha(backup / 'FILES.sha256')}  FILES.sha256\n",
        encoding="ascii",
        newline="\n",
    )
    truncated = {
        **forged,
        "archive_sha256": _sha(archive),
        "transfer_sha256": _sha(transfer_file),
    }
    with pytest.raises(ValueError, match="unreadable"):
        ledger.audit_backup(backup, truncated, truncated["transfer_sha256"])


# ------------------------------------------------------------------ capacity


def test_capacity_arithmetic_is_exact_inclusive_and_per_filesystem():
    from datetime import datetime, timedelta, timezone

    from sar_classification.compression import efficiency_authorization as auth

    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    measurement = {
        "wall_seconds": "100/1",
        "pilot_bytes": 1000,
        "pilot_files": 10,
        "root_bytes": 5000,
        "root_files": 50,
    }
    # 4 x 100 s x 5/4 = 500 s projected; reserve 1 h; expiry exactly at the sum.
    expiry = (now + timedelta(seconds=500 + 3600)).strftime("%Y-%m-%dT%H:%M:%SZ")
    inputs = auth.operator_inputs(Fraction(500, 3600), expiry, 1)
    output_required = 4 * (1000 + 10 * 4096)
    final_bytes, final_files = 5000 + 4 * 1000, 50 + 4 * 10
    backup_required = (
        (5000 + 5 + 50 * 1536 + 2**20)
        + (final_bytes + final_bytes // 1000 + final_files * 1536 + 2**20)
        + (final_bytes + final_files * 4096)
    )

    def fs(output_free, backup_free, shared=False):
        return {
            "output": {"path": "o", "device": 1, "free_bytes": output_free},
            "backup": {
                "path": "b",
                "device": 1 if shared else 2,
                "free_bytes": backup_free,
            },
        }

    exact = auth.capacity(
        measurement, inputs, fs(output_required, backup_required), now
    )
    assert exact["projected_remaining_seconds"] == "500/1"
    assert exact["fits_available_hours"] and exact["fits_before_access_expiry"]
    assert exact["fits_free_disk"] is True
    disk = exact["disk"]
    assert disk["checks"]["output"]["required_bytes"] == output_required
    assert disk["checks"]["backup"]["required_bytes"] == backup_required
    assert disk["temporary_extraction_bytes"] == final_bytes + final_files * 4096
    short_output = auth.capacity(
        measurement, inputs, fs(output_required - 1, 10**12), now
    )
    assert short_output["fits_free_disk"] is False
    short_backup = auth.capacity(
        measurement, inputs, fs(10**12, backup_required - 1), now
    )
    assert short_backup["fits_free_disk"] is False
    total = output_required + backup_required
    shared = auth.capacity(measurement, inputs, fs(total, total, shared=True), now)
    assert set(shared["disk"]["checks"]) == {"shared"}
    assert shared["fits_free_disk"] is True
    tight = auth.capacity(measurement, inputs, fs(total - 1, 10**12, shared=True), now)
    assert tight["fits_free_disk"] is False
    less_time = auth.operator_inputs(Fraction(499, 3600), expiry, 1)
    assert not auth.capacity(measurement, less_time, fs(10**12, 10**12), now)[
        "fits_available_hours"
    ]
    later = (now + timedelta(seconds=500 + 3600 - 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    early = auth.operator_inputs(1, later, 1)
    assert not auth.capacity(measurement, early, fs(10**12, 10**12), now)[
        "fits_before_access_expiry"
    ]
    for hours, reserve, when, message in (
        (0, 1, expiry, "hours must be positive"),
        (1, 0, expiry, "transfer hours must be positive"),
        (1, -1, expiry, "transfer hours must be positive"),
        (1, 1, "2026-12-19T00:00:00Z", "after the authorization time"),
    ):
        with pytest.raises(ValueError, match=message):
            auth.capacity(
                measurement,
                auth.operator_inputs(hours, when, reserve),
                fs(1, 1),
                now,
            )
    with pytest.raises(ValueError, match="UTC offset"):
        auth.operator_inputs(1, "2027-01-15T00:00:00", 1)
