"""Benchmark the seed-57 pilot models in sequential, fresh CPU processes."""

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from functools import cache
from hashlib import sha256
from pathlib import Path
from statistics import median

_BATCH_SIZES = (1, 8, 32)
_INTRA_OP = (1, 4)
_REPETITIONS = 3
_WARMUP = 20
_TIMED = 100
_SCHEMA_VERSION = 2
_THREAD_ENVIRONMENT = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
_LINUX_POWER_SUPPLY = Path("/sys/class/power_supply")
_LINUX_CPUFREQ = Path("/sys/devices/system/cpu/cpufreq")
_EMPTY_POWER_SUPPLY = "empty_linux_power_supply_directory"
_PLAN = "benchmark-plan.json"
_PROGRESS = "completed-groups.json"
_REPO = Path(__file__).resolve().parents[3]
_SOURCE_CACHES = {"__pycache__", ".pytest_cache", ".ruff_cache"}
_MEASUREMENT_CONFIGS = (
    "configs/opensarship_final_fitting_study.json",
    "configs/opensarship_final_fitting_a_c2.json",
    "configs/opensarship_final_fitting_a_c2_campaign.json",
    "configs/opensarship_final_fitting_a_l0.json",
    "configs/opensarship_final_fitting_a_l0_campaign.json",
)


def _unique_json_object(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate JSON field: {key}")
        record[key] = value
    return record


def _read(path):
    try:
        record = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read benchmark record {path}: {error}") from error
    if not isinstance(record, dict):
        raise TypeError(f"Expected a JSON object in benchmark record {path}")
    return record


def _write(path, record):
    staged = path.with_suffix(".json.tmp")
    with staged.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    staged.replace(path)


def _record_bytes(record):
    return json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _record_digest(record):
    return sha256(_record_bytes(record)).hexdigest()


def _file_digest(path):
    with path.open("rb") as file:
        digest = sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lf_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _python_sources(directory):
    if directory.resolve() != directory:
        raise ValueError(f"Linked measurement source directory: {directory}")
    for path in directory.iterdir():
        if path.name in _SOURCE_CACHES:
            continue
        if path.is_dir():
            yield from _python_sources(path)
        elif path.suffix == ".py":
            yield path


def _measurement_source_digest(repo):
    paths = [
        *_python_sources(repo / "src/sar_classification"),
        *(repo / path for path in _MEASUREMENT_CONFIGS),
    ]
    return _record_digest(
        {path.relative_to(repo).as_posix(): _lf_digest(path) for path in paths}
    )


def _require_measurement_source(plan, expected):
    actual = plan.get("measurement_source_sha256_lf")
    if actual is None:
        raise ValueError("Missing measurement dependency fingerprint in benchmark plan")
    if actual != expected:
        raise ValueError(
            "Incompatible measurement dependency fingerprint in benchmark plan"
        )


def _windows_mask():
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not ctypes.windll.kernel32.GetProcessAffinityMask(
        ctypes.c_void_p(handle), ctypes.byref(process), ctypes.byref(system)
    ):
        raise OSError("Unable to read the process affinity mask")
    return process.value


def affinity():
    if sys.platform == "win32":
        mask = _windows_mask()
        return [i for i in range(mask.bit_length()) if mask & (1 << i)]
    return sorted(os.sched_getaffinity(0))


def _pin(cores):
    if sys.platform == "win32":
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        mask = ctypes.c_size_t(sum(1 << core for core in cores))
        if not ctypes.windll.kernel32.SetProcessAffinityMask(
            ctypes.c_void_p(handle), mask
        ):
            raise OSError("Unable to pin the benchmark process")
    else:
        os.sched_setaffinity(0, cores)
    if affinity() != sorted(cores):
        raise OSError("Benchmark process affinity differs from the requested core set")


def _power():
    if sys.platform == "win32":
        status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            raise OSError("Unable to read Windows AC power status")
        plan = subprocess.check_output(
            ["powercfg", "/getactivescheme"], text=True
        ).strip()
        return {"ac_online": status[0] == 1, "power_policy": plan}
    # Explicit enumeration distinguishes an empty directory from an unavailable one.
    supplies = sorted(_LINUX_POWER_SUPPLY.iterdir())
    online = []
    for source in supplies:
        if (source / "type").read_text(encoding="ascii").strip() == "Battery":
            continue
        try:
            online.append((source / "online").read_text(encoding="ascii").strip())
        except FileNotFoundError:
            # Some devices do not expose an online attribute.
            continue
    governors = {
        str(path): path.read_text(encoding="ascii").strip()
        for path in sorted(
            policy / "scaling_governor"
            for policy in _LINUX_CPUFREQ.iterdir()
            if policy.name.startswith("policy")
        )
    }
    power = {
        "ac_online": "1" in online if online else None,
        "power_policy": governors if governors and all(governors.values()) else None,
    }
    if not supplies:
        power["ac_unavailable_reason"] = _EMPTY_POWER_SUPPLY
    return power


def _power_for_plan(observed, confirm_mains_powered):
    if observed["power_policy"]:
        if observed["ac_online"] is True:
            return observed
        if (
            sys.platform == "linux"
            and confirm_mains_powered
            and observed["ac_online"] is None
            and observed.get("ac_unavailable_reason") == _EMPTY_POWER_SUPPLY
        ):
            return {**observed, "operator_confirmed_mains_powered": True}
    raise RuntimeError(f"Cannot verify AC power and a fixed power plan: {observed}")


def _cpu_times():
    if sys.platform == "win32":
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            raise OSError("Unable to read Windows system CPU times")
        return idle.value, kernel.value + user.value
    with Path("/proc/stat").open() as stream:
        _, *fields = stream.readline().split()
    times = list(map(int, fields[:8]))
    return times[3] + times[4], sum(times)


def _idle_fraction():
    idle, total = _cpu_times()
    time.sleep(2)
    end_idle, end_total = _cpu_times()
    return (end_idle - idle) / (end_total - total)


def _require_idle(observations=None):
    for _ in range(10):
        sample = _idle_fraction()
        if observations is not None:
            observations.append(sample)
        if 0.90 <= sample <= 1:
            return sample
    raise RuntimeError(
        f"Host did not settle to 90% aggregate idle (last sample {sample:.1%})"
    )


@cache
def _windows_memory_counters():
    from ctypes.wintypes import DWORD

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", DWORD),
            ("PageFaultCount", DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    return counters


def _rss_bytes():
    if sys.platform == "win32":
        counters = _windows_memory_counters()
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb
        ):
            return counters.WorkingSetSize
        return None
    for row in Path("/proc/self/status").read_text().splitlines():
        if row.startswith("VmRSS:"):
            return int(row.split()[1]) * 1024
    return None


_LINUX_STATUS = Path("/proc/self/status")
_LINUX_CLEAR_REFS = Path("/proc/self/clear_refs")


def linux_status_memory(status=_LINUX_STATUS):
    """Point VmRSS and lifetime VmHWM of this process, in bytes."""
    values = {}
    for row in status.read_text(encoding="ascii").splitlines():
        key, _, rest = row.partition(":")
        if key in ("VmRSS", "VmHWM"):
            amount, unit = rest.split()
            if unit != "kB":
                raise ValueError(f"Unexpected {key} unit {unit}")
            values[key] = int(amount) * 1024
    return {"rss_bytes": values.get("VmRSS"), "hwm_bytes": values.get("VmHWM")}


def reset_linux_hwm(clear_refs=_LINUX_CLEAR_REFS, status=_LINUX_STATUS):
    """Reset VmHWM by writing 5 to clear_refs; report whether the reset took effect."""
    before = linux_status_memory(status)["hwm_bytes"]
    try:
        clear_refs.write_text("5", encoding="ascii")
    except OSError:
        return False
    after = linux_status_memory(status)
    return (
        before is not None
        and after["hwm_bytes"] is not None
        and after["hwm_bytes"] <= before
    )


@cache
def _windows_memory_counters_ex():
    from ctypes.wintypes import DWORD

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", DWORD),
            ("PageFaultCount", DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    return counters


def windows_memory_counters():
    """PROCESS_MEMORY_COUNTERS_EX point values and lifetime high-water marks."""
    counters = _windows_memory_counters_ex()
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb
    ):
        raise OSError("Unable to read PROCESS_MEMORY_COUNTERS_EX")
    return {
        "working_set_bytes": counters.WorkingSetSize,
        "private_bytes": counters.PrivateUsage,
        "peak_working_set_bytes": counters.PeakWorkingSetSize,
        "peak_pagefile_bytes": counters.PeakPagefileUsage,
    }


def evaluate_self_check(record, *, margin_ns=50_000, minimum_event_ns=1_000_000):
    """Apply the frozen CUDA timer self-check requirements to stored samples."""
    sync_wall = record["synchronized"]["wall_ns"]
    sync_event = record["synchronized"]["event_ms"]
    control_wall = record["unsynchronized_control"]["wall_ns"]
    control_event = record["unsynchronized_control"]["event_ms"]
    config = record["configuration"]
    checks = {
        "synchronized_wall_covers_event": all(
            wall >= event * 1e6 - margin_ns
            for wall, event in zip(sync_wall, sync_event, strict=True)
        ),
        "control_detects_missing_synchronization": median(control_wall)
        < median(control_event) * 1e6 / 2,
        "median_event_at_least_1ms": median(sync_event) * 1e6 >= minimum_event_ns
        and median(control_event) * 1e6 >= minimum_event_ns,
        "fp32_without_tf32": config["dtype"] == "torch.float32"
        and config["matmul_allow_tf32"] is False
        and config["cudnn_allow_tf32"] is False
        and config["float32_matmul_precision"] == "highest"
        and config["result_dtype"] == "torch.float32",
        "registered_determinism": config["deterministic_algorithms"] is True
        and config["cudnn_deterministic"] is True
        and config["cudnn_benchmark"] is False
        and config["cublas_workspace_config"] == ":4096:8",
        "finite_result": record["finite_result"] is True,
    }
    return {"passed": all(checks.values()), "checks": checks}


def tf32_flags(torch):
    """Effective (matmul, cuDNN) TF32 permission under either PyTorch flag API.

    The registered DGX image (PyTorch 2.6) has only the legacy booleans. Newer
    releases refuse the legacy cuDNN read once conv and RNN precisions differ, so
    the effective per-operator precision is resolved instead; cuDNN counts as
    TF32-enabled if either operator family resolves to ``tf32``.
    """
    backends = torch.backends
    try:
        return bool(backends.cuda.matmul.allow_tf32), bool(backends.cudnn.allow_tf32)
    except RuntimeError:
        pass

    def effective(*levels):
        for level in levels:
            value = getattr(level, "fp32_precision", "none")
            if value != "none":
                return value
        return "none"

    matmul = effective(backends.cuda.matmul, backends) == "tf32"
    cudnn = any(
        effective(family, backends.cudnn, backends) == "tf32"
        for family in (backends.cudnn.conv, backends.cudnn.rnn)
    )
    return matmul, cudnn


def cuda_self_check(torch, device, synchronize, plan):
    """Synthetic chained FP32 products timed by the worker timer, events in check only."""
    size, products = plan["matrix_size"], plan["chained_products"]
    warmup, measured = plan["warmup_executions"], plan["measured_executions_per_mode"]
    generator = torch.Generator().manual_seed(9_254)
    left = torch.randn(size, size, generator=generator).to(device)
    right = (torch.randn(size, size, generator=generator) / math.sqrt(size)).to(device)
    state = {}

    def chain():
        value = left
        for _ in range(products):
            value = value @ right
        state["result"] = value

    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(2 * measured)
    ]

    def bracketed(index):
        start, end = events[index]
        start.record()
        chain()
        end.record()

    with torch.inference_mode():
        for _ in range(warmup):
            chain()
            synchronize()
        synchronized = synchronized_durations(bracketed, range(measured), synchronize)
        synchronize()
        control = synchronized_durations(
            bracketed, range(measured, 2 * measured), lambda: None
        )
        synchronize()
        finite = bool(torch.isfinite(state["result"]).all().item())
    timings = [start.elapsed_time(end) for start, end in events]
    record = {
        "executions": warmup + 2 * measured,
        "synchronized": {"wall_ns": synchronized, "event_ms": timings[:measured]},
        "unsynchronized_control": {"wall_ns": control, "event_ms": timings[measured:]},
        "finite_result": finite,
        "configuration": {
            "dtype": str(torch.get_default_dtype()),
            "result_dtype": str(state["result"].dtype),
            **dict(zip(("matmul_allow_tf32", "cudnn_allow_tf32"), tf32_flags(torch))),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
    }
    return {**record, **evaluate_self_check(record)}


def latency_summary(durations_ns, batch_size=None, *, processed_images=None):
    elapsed = sum(durations_ns)
    if processed_images is None:
        processed_images = len(durations_ns) * batch_size
    return {
        "median_ms": median(durations_ns) / 1e6,
        "p95_ms": sorted(durations_ns)[math.ceil(0.95 * len(durations_ns)) - 1] / 1e6,
        "images_per_second": processed_images * 1e9 / elapsed,
    }


def batch_schedule(samples, size):
    """Make fixed-size batches by cycling through validation rows in order."""
    return [
        [(step * size + offset) % samples for offset in range(size)]
        for step in range(_WARMUP + _TIMED)
    ]


def _runtime_identity(environment):
    # These diagnostics repeat the thread settings checked per worker.
    thread_lines = (
        "at::get_num_threads() :",
        "omp_get_max_threads() :",
        "mkl_get_max_threads() :",
        "OMP_NUM_THREADS :",
        "MKL_NUM_THREADS :",
    )
    runtime = dict(environment)
    del runtime["cpu_threads"]
    runtime["parallel_info"] = [
        line
        for line in runtime["parallel_info"].splitlines()
        if not line.lstrip().startswith(thread_lines)
    ]
    return runtime


def _verify_pilot_sources(pilot):
    for name in ("dynamic_pilot.py", "quantize_dynamic.py", "dynamic_numerics.py"):
        if _lf_digest(Path(__file__).with_name(name)) != pilot["source_sha256_lf"].get(
            name
        ):
            raise ValueError(f"Source differs from the validation pilot: {name}")


def _verify_file(path, root, digest):
    path = path.resolve()
    if not path.is_relative_to(root) or _file_digest(path) != digest:
        raise ValueError(f"Benchmark input differs from the validation pilot: {path}")


def _measurement_plan(args, pilot, power):
    _verify_pilot_sources(pilot)
    inputs = pilot["input"]
    manifest = Path(inputs["manifest_path"])
    _verify_file(manifest, args.bundle, inputs["manifest_sha256"])
    _verify_file(
        args.bundle / "inventory.json", args.bundle, inputs["bundle_inventory_sha256"]
    )
    candidates = {}
    for group in pilot["groups"].values():
        checkpoint = group[0]["source"]
        _verify_file(Path(checkpoint["path"]), args.snapshot, checkpoint["sha256"])
        for row in group:
            candidate = row["candidate"]
            if candidate in candidates or row["source"] != checkpoint:
                raise ValueError(f"Inconsistent pilot candidate: {candidate}")
            artifact = row["artifact"]["sha256"]
            if candidate.endswith("-FP32"):
                if artifact != checkpoint["sha256"]:
                    raise ValueError(
                        f"FP32 artifact differs from its checkpoint: {candidate}"
                    )
            else:
                _verify_file(
                    args.pilot.parent / f"{candidate}.pt", args.pilot.parent, artifact
                )
            candidates[candidate] = {
                "checkpoint_sha256": checkpoint["sha256"],
                "artifact_sha256": artifact,
            }
    return {
        "schema_version": _SCHEMA_VERSION,
        "benchmark_source_sha256": _file_digest(Path(__file__)),
        "measurement_source_sha256_lf": _measurement_source_digest(_REPO),
        "pilot_sha256": _file_digest(args.pilot),
        "validation_input_sha256": _record_digest(inputs),
        "ordered_identifiers_sha256": inputs["ordered_identifiers_sha256"],
        "fit_manifest_sha256": pilot["fitting_completion_manifest_sha256"],
        "candidates": candidates,
        "power": power,
        "affinity": sorted(args.cores),
        "runtime": _runtime_identity(pilot["environment"]),
        "intra_op_threads": list(_INTRA_OP),
        "inter_op_threads": 1,
        "batch_sizes": list(_BATCH_SIZES),
        "warmup_batches": _WARMUP,
        "timed_batches": _TIMED,
        "repetitions": _REPETITIONS,
        "schedule_sha256": {
            str(size): _record_digest(batch_schedule(inputs["samples"], size))
            for size in _BATCH_SIZES
        },
    }


def _measure(torch, forward, images, size):
    schedule = batch_schedule(len(images), size)
    cyclic = torch.cat((images, images[: size - 1]))
    workload = [cyclic[indices[0] : indices[0] + size] for indices in schedule]
    return _measure_batches(torch, forward, workload, [size] * len(workload))


def synchronized_durations(forward, batches, synchronize, after=None):
    """Host wall-clock timer with explicit synchronization at both timer edges.

    The timer starts after ``synchronize`` returns and stops after the
    ``synchronize`` that follows the forward. No CUDA event is recorded here. The
    synthetic self-check passes a no-op callback as its unsynchronized control.
    """
    clock = time.perf_counter_ns
    durations = []
    for batch in batches:
        synchronize()
        start = clock()
        forward(batch)
        synchronize()
        durations.append(clock() - start)
        if after is not None:
            after()
    return durations


def _measure_batches(
    torch,
    forward,
    workload,
    image_counts,
    *,
    record_counts=False,
    synchronize=None,
    final_output=None,
):
    """Run the same timer on prepared tensors or a callable starting from paths.

    Without ``synchronize`` (every CPU worker) the timed loop is unchanged. With it
    (CUDA workers) warm-up batches synchronize after each forward and the timed
    batches use ``synchronized_durations``.

    ``final_output`` (CPU only, opt-in; default None leaves the loop unchanged) is
    a list that receives the output of the last timed forward, appended after its
    duration is read. Earlier outputs are discarded as in the default loop, so no
    output is retained across forwards and no forward is added.
    """
    durations = []
    rss_baseline = _rss_bytes()
    rss = [rss_baseline]
    clock = time.perf_counter_ns
    with torch.inference_mode():
        if synchronize is None:
            for batch in workload[:_WARMUP]:
                forward(batch)
                rss.append(_rss_bytes())
            if final_output is None:
                for batch in workload[_WARMUP:]:
                    start = clock()
                    forward(batch)
                    durations.append(clock() - start)
                    rss.append(_rss_bytes())
            else:
                timed = workload[_WARMUP:]
                for batch in timed[:-1]:
                    start = clock()
                    forward(batch)
                    durations.append(clock() - start)
                    rss.append(_rss_bytes())
                start = clock()
                output = forward(timed[-1])
                durations.append(clock() - start)
                final_output.append(output)
                del output
                rss.append(_rss_bytes())
        else:
            for batch in workload[:_WARMUP]:
                forward(batch)
                synchronize()
                rss.append(_rss_bytes())
            durations = synchronized_durations(
                forward,
                workload[_WARMUP:],
                synchronize,
                after=lambda: rss.append(_rss_bytes()),
            )
    processed = sum(image_counts[_WARMUP:])
    record = {
        **latency_summary(durations, processed_images=processed),
        "raw_duration_ns": durations,
        "warmup_batches": _WARMUP,
        "timed_batches": _TIMED,
        "rss_baseline_bytes": rss_baseline,
        "rss_sampled_peak_bytes": max(
            (row for row in rss if row is not None), default=None
        ),
        "rss_sampling_interval": "after each warm-up and timed batch, outside the timer",
    }
    if record_counts:
        record.update(
            timed_batch_image_counts=image_counts[_WARMUP:],
            processed_images=processed,
            rss_sampling_method=(
                "Windows GetProcessMemoryInfo WorkingSetSize; sampled peak"
            ),
            rss_status=(
                "sampled" if all(value is not None for value in rss) else "unavailable"
            ),
        )
        if record["rss_status"] == "unavailable":
            record.update(rss_baseline_bytes=None, rss_sampled_peak_bytes=None)
    return record


def _run_worker(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    _pin(args.cores)
    import torch

    from ..training.runtime import materialize
    from .dynamic_pilot import (
        configure_cpu,
        cpu_record,
        logits_forward,
        registered_inputs,
        resolve_source,
        validation_data,
    )
    from .quantize_dynamic import load_dynamic_artifact

    configure_cpu(args.threads)
    pilot = _read(args.pilot)
    _verify_pilot_sources(pilot)
    plan = _read(args.output.parent / _PLAN)
    _require_measurement_source(plan, _measurement_source_digest(_REPO))
    pilot_digest = _file_digest(args.pilot)
    benchmark_digest = _file_digest(Path(__file__))
    if (
        plan["pilot_sha256"] != pilot_digest
        or plan["benchmark_source_sha256"] != benchmark_digest
    ):
        raise ValueError("Worker source or pilot differs from the benchmark plan")
    architecture = args.candidate.split("-")[0]
    row = next(
        row
        for row in pilot["groups"][architecture]
        if row["candidate"] == args.candidate
    )
    seal, fitting, study_inputs = registered_inputs()
    if pilot["fitting_completion_manifest_sha256"] != seal:
        raise ValueError("Pilot uses a different fitting registry")
    start = time.perf_counter_ns()
    source, provenance = resolve_source(args.snapshot, fitting, architecture)
    if row["source"] != provenance:
        raise ValueError("Pilot uses a different FP32 source")
    if args.candidate.endswith("-FP32"):
        model = source.model
        artifact_digest = source.sha256
    else:
        path = args.pilot.parent / f"{args.candidate}.pt"
        artifact_digest = _file_digest(path)
        if artifact_digest != row["artifact"]["sha256"]:
            raise ValueError(f"Compressed artifact differs from the pilot: {path}")
        model = load_dynamic_artifact(path, candidate=args.candidate)
    load_elapsed = time.perf_counter_ns() - start
    forward = logits_forward(model)
    dataset, _, inputs = validation_data(
        args.bundle, fitting, study_inputs, source.config
    )
    if pilot["input"] != inputs:
        raise ValueError("Benchmark validation inputs differ from the pilot")
    checkpoint_digest = source.sha256
    del source
    images = materialize(dataset).tensors[0]
    measurements = {}
    runtime = cpu_record()
    if (runtime["cpu_threads"], runtime["interop_threads"]) != (args.threads, 1):
        raise RuntimeError("Observed PyTorch thread counts differ from the benchmark")
    if _runtime_identity(runtime) != plan["runtime"]:
        raise RuntimeError("Worker runtime differs from the benchmark plan")
    record = {
        "schema_version": _SCHEMA_VERSION,
        "candidate": args.candidate,
        "repetition": args.repetition,
        "threads": args.threads,
        "pid": os.getpid(),
        "affinity": affinity(),
        "environment": runtime,
        "thread_environment": {key: os.environ[key] for key in _THREAD_ENVIRONMENT},
        "measurement_sha256": _record_digest(plan),
        "benchmark_source_sha256": benchmark_digest,
        "pilot_sha256": pilot_digest,
        "checkpoint_sha256": checkpoint_digest,
        "artifact_sha256": artifact_digest,
        "validation_input_sha256": _record_digest(inputs),
        "ordered_identifiers_sha256": inputs["ordered_identifiers_sha256"],
        "source_resolution_and_optional_compressed_load_ms": load_elapsed / 1e6,
        "model_only": measurements,
    }
    for size in _BATCH_SIZES:
        measurements[str(size)] = {
            **_measure(torch, forward, images, size),
            "schedule_sha256": _record_digest(batch_schedule(len(images), size)),
        }
        status = "completed" if len(measurements) == len(_BATCH_SIZES) else "running"
        _write(args.output, {**record, "status": status})
        print(
            f"Recorded B={size} for {args.candidate}, {args.threads} intra-op, repetition {args.repetition}",
            flush=True,
        )


def _process_record(out, candidate, threads, repetition):
    return out / f"{candidate}-threads-{threads}-rep-{repetition}.json"


def _worker_environment(threads):
    return dict(os.environ, **dict.fromkeys(_THREAD_ENVIRONMENT, str(threads)))


def _probe_worker():
    threads, *cores = map(int, sys.argv[1:])
    _pin(cores)
    from .dynamic_numerics import require_dynamic_numerics
    from .dynamic_pilot import configure_cpu

    configure_cpu(threads)
    try:
        require_dynamic_numerics()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None


def _run_preflight(cores):
    # Keep oneDNN initialization and probe memory outside the measurement workers.
    for threads in _INTRA_OP:
        command = [
            sys.executable,
            "-c",
            (
                "from sar_classification.compression.dynamic_benchmark import _probe_worker\n"
                "_probe_worker()"
            ),
            str(threads),
            *map(str, cores),
        ]
        result = subprocess.run(
            command,
            env=_worker_environment(threads),
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"Benchmark dynamic INT8 preflight rejected the {threads} intra-op "
                f"thread configuration (exit {result.returncode}).\n"
                f"{result.stderr.strip()}"
            )


def _run_one(args, out, candidate, threads, repetition):
    path = _process_record(out, candidate, threads, repetition)
    idle = _require_idle()
    print(
        f"Timing {candidate}, {threads} intra-op, repetition {repetition}", flush=True
    )
    command = [
        sys.executable,
        "-m",
        __spec__.name,
        "--snapshot",
        str(args.snapshot),
        "--bundle",
        str(args.bundle),
        "--pilot",
        str(args.pilot),
        "--output",
        str(path),
        "--cores",
        *map(str, args.cores),
        "--worker",
        candidate,
        str(threads),
        str(repetition),
    ]
    subprocess.run(command, env=_worker_environment(threads), check=True)
    return {"record": path.name, "aggregate_idle_fraction_before_process": idle}


def _paired_groups(pilot):
    for threads in _INTRA_OP:
        for repetition in range(1, _REPETITIONS + 1):
            for group in pilot["groups"].values():
                order = group if repetition % 2 else reversed(group)
                yield [(row["candidate"], threads, repetition) for row in order]


def _validate_process(path, identity, plan, plan_digest):
    row = _read(path)
    candidate, threads, repetition = identity
    expected = {
        "schema_version": _SCHEMA_VERSION,
        "candidate": candidate,
        "threads": threads,
        "repetition": repetition,
        "status": "completed",
        "affinity": plan["affinity"],
        "measurement_sha256": plan_digest,
        "benchmark_source_sha256": plan["benchmark_source_sha256"],
        "pilot_sha256": plan["pilot_sha256"],
        "validation_input_sha256": plan["validation_input_sha256"],
        "ordered_identifiers_sha256": plan["ordered_identifiers_sha256"],
        "thread_environment": dict.fromkeys(_THREAD_ENVIRONMENT, str(threads)),
        **plan["candidates"][candidate],
    }
    for key, value in expected.items():
        if _record_bytes(row.get(key)) != _record_bytes(value):
            raise ValueError(f"Incompatible {key} in benchmark record {path}")

    try:
        runtime = row["environment"]
        actual_runtime = _runtime_identity(runtime)
        actual_threads = [runtime["cpu_threads"], runtime["interop_threads"]]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Malformed runtime in benchmark record {path}") from error
    if _record_bytes(actual_runtime) != _record_bytes(plan["runtime"]) or _record_bytes(
        actual_threads
    ) != _record_bytes([threads, plan["inter_op_threads"]]):
        raise ValueError(f"Incompatible runtime in benchmark record {path}")

    cells = row.get("model_only")
    if not isinstance(cells, dict) or cells.keys() != plan["schedule_sha256"].keys():
        raise ValueError(
            f"Missing or unexpected batch sizes in benchmark record {path}"
        )
    for size, cell in cells.items():
        if not isinstance(cell, dict):
            raise TypeError(f"Malformed batch {size} in benchmark record {path}")
        for key, value in (
            ("schedule_sha256", plan["schedule_sha256"][size]),
            ("warmup_batches", plan["warmup_batches"]),
            ("timed_batches", plan["timed_batches"]),
        ):
            if _record_bytes(cell.get(key)) != _record_bytes(value):
                raise ValueError(f"Incompatible {key} at batch {size} in {path}")
        raw = cell.get("raw_duration_ns")
        if (
            not isinstance(raw, list)
            or len(raw) != plan["timed_batches"]
            or any(type(sample) is not int or sample <= 0 for sample in raw)
        ):
            raise ValueError(f"Invalid raw durations at batch {size} in {path}")
        try:
            calculated = latency_summary(raw, int(size))
            for key, value in calculated.items():
                stored = cell.get(key)
                if type(stored) not in (int, float) or not math.isclose(
                    stored, value, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(f"Inconsistent {key} at batch {size} in {path}")
        except OverflowError as error:
            raise ValueError(
                f"Out-of-range timing at batch {size} in {path}"
            ) from error
        cell.update(calculated)
    return row


def _validate_group(
    directory,
    group,
    entries,
    plan,
    plan_digest,
    seen,
    *,
    process_record=_process_record,
    validate_process=_validate_process,
    validate_entry=None,
):
    if not isinstance(entries, list) or len(entries) != len(group):
        raise ValueError(f"Incomplete matched benchmark group in {directory}")
    records = []
    for identity, entry in zip(group, entries, strict=True):
        if not isinstance(entry, dict) or not isinstance(entry.get("record"), str):
            raise TypeError(f"Malformed benchmark process reference in {directory}")
        reference = Path(entry["record"])
        expected = process_record(directory, *identity)
        if reference.name != expected.name or (
            not reference.is_absolute() and reference != Path(expected.name)
        ):
            raise ValueError(f"Unexpected or duplicate benchmark record: {reference}")
        path = (directory / reference).resolve()
        if path in seen:
            raise ValueError(f"Duplicate benchmark record: {path}")
        seen.add(path)
        idle = entry.get("aggregate_idle_fraction_before_process")
        if type(idle) not in (int, float) or not 0.9 <= idle <= 1:
            raise ValueError(f"Missing or invalid idle check for {path}")
        if validate_entry is not None:
            validate_entry(directory, reference, path, entry, plan)
        records.append(validate_process(path, identity, plan, plan_digest))
    return records


def _reusable_groups(previous, plan, groups, plan_digest, seen, **validation):
    if not previous.is_dir() or (previous / "benchmark.json").exists():
        raise ValueError(f"Expected an interrupted benchmark directory: {previous}")
    if not (previous / _PLAN).is_file():
        raise ValueError(f"Missing benchmark measurement plan for {previous}")
    prior_plan = _read(previous / _PLAN)
    _require_measurement_source(prior_plan, plan["measurement_source_sha256_lf"])
    if prior_plan.get("benchmark_source_sha256") != plan["benchmark_source_sha256"]:
        raise ValueError(f"Incompatible benchmark source fingerprint in {previous}")
    if _record_digest(prior_plan) != plan_digest:
        raise ValueError(
            f"Incompatible benchmark measurement configuration in {previous}"
        )
    progress = previous / _PROGRESS
    completed = (
        _read(progress).get("groups")
        if progress.exists() or plan["schema_version"] == _SCHEMA_VERSION
        else []
    )
    if not isinstance(completed, list) or len(completed) > len(groups):
        raise ValueError(f"Malformed matched-group progress in {previous}")
    reused, records = [], []
    for group, entries in zip(groups[: len(completed)], completed, strict=True):
        records.extend(
            _validate_group(
                previous, group, entries, plan, plan_digest, seen, **validation
            )
        )
        reused.append(
            [
                {
                    **entry,
                    "record": str((previous / entry["record"]).resolve()),
                    "reused": True,
                }
                for entry in entries
            ]
        )
    return reused, records


def benchmark_summary(records, baseline, *, mode="model_only"):
    summaries = {}
    for threads in _INTRA_OP:
        samples_by_rep = {
            row["repetition"]: row for row in records if row["threads"] == threads
        }
        baseline_by_rep = {
            row["repetition"]: row for row in baseline if row["threads"] == threads
        }
        repetitions = range(1, _REPETITIONS + 1)
        summaries[str(threads)] = {}
        for size in map(str, _BATCH_SIZES):
            samples = [samples_by_rep[rep][mode][size] for rep in repetitions]
            ratios = [
                baseline_by_rep[rep][mode][size]["median_ms"] / result["median_ms"]
                for rep, result in zip(repetitions, samples, strict=True)
            ]
            summaries[str(threads)][size] = {
                name: median(row[name] for row in samples)
                for name in ("median_ms", "p95_ms", "images_per_second")
            } | {
                "repetition_median_ms": [row["median_ms"] for row in samples],
                "repetition_speedup": ratios,
                "median_paired_speedup": median(ratios),
            }
    return summaries


def _orchestrate(args):
    _run_preflight(args.cores)
    pilot = _read(args.pilot)
    observed_power = _power()
    power = _power_for_plan(observed_power, args.confirm_mains_powered)
    groups = list(_paired_groups(pilot))
    plan = _measurement_plan(args, pilot, power)
    plan_digest = _record_digest(plan)
    output = args.output.resolve()
    inputs = [args.bundle, args.snapshot]
    previous = args.resume_from.resolve() if args.resume_from is not None else None
    if previous is not None:
        inputs.append(previous)
    if any(output.is_relative_to(path) for path in inputs):
        raise ValueError("Benchmark output is inside a read-only input root")
    completed, records = [], []
    seen = set()
    if previous is not None:
        completed, records = _reusable_groups(previous, plan, groups, plan_digest, seen)
    output.mkdir(parents=True, exist_ok=False)
    _write(output / _PLAN, plan)
    _write(output / _PROGRESS, {"groups": completed})
    for group in groups[len(completed) :]:
        entries = []
        for identity in group:
            if _power() != observed_power:
                raise RuntimeError("Host power settings changed during benchmarking")
            entries.append(_run_one(args, output, *identity))
        if _power() != observed_power:
            raise RuntimeError("Host power settings changed during benchmarking")
        records.extend(_validate_group(output, group, entries, plan, plan_digest, seen))
        completed.append(entries)
        _write(output / _PROGRESS, {"groups": completed})
    if _power() != observed_power:
        raise RuntimeError("Host power settings changed during benchmarking")
    summary = {}
    for group in pilot["groups"].values():
        baseline = [row for row in records if row["candidate"] == group[0]["candidate"]]
        for candidate in (row["candidate"] for row in group):
            subset = [row for row in records if row["candidate"] == candidate]
            summary[candidate] = benchmark_summary(subset, baseline)
    result = {
        "schema_version": _SCHEMA_VERSION,
        "pilot_sha256": plan["pilot_sha256"],
        "measurement_sha256": plan_digest,
        "power": power,
        "affinity": args.cores,
        "timing": {
            "scope": "CPU forwards on contiguous preprocessed FP32 validation batches",
            "clock": "perf_counter_ns",
            "excluded": [
                "TIFF reads",
                "preprocessing",
                "collation",
                "metrics",
                "conversion",
                "serialization",
                "loading",
                "RSS sampling",
            ],
            "warmup_batches_per_size": _WARMUP,
            "timed_batches_per_size": _TIMED,
            "repetitions": _REPETITIONS,
            "idle_check": "At least 90% aggregate CPU idle in the two seconds before each model process",
            "summary": "median of per-process summaries; speedup paired by thread count and repetition",
        },
        "resumed_from": str(previous) if previous is not None else None,
        "execution_order": [entry for group in completed for entry in group],
        "model_only": summary,
        "preprocessing_inclusive": {
            "status": "outside_pilot_scope",
            "reason": "The protocol requires fitting data and the pilot is validation-only.",
        },
    }
    _write(output / "benchmark.json", result)
    print(output / "benchmark.json", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("snapshot", "bundle", "pilot", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs=4)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument(
        "--confirm-mains-powered",
        action="store_true",
        help="Attest to mains power on Linux when /sys/class/power_supply is empty",
    )
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.bundle = args.bundle.resolve()
    args.snapshot = args.snapshot.resolve()
    args.pilot = args.pilot.resolve()
    available = affinity()
    if args.cores is None:
        args.cores = available[:8:2] if len(available) >= 8 else available[:4]
    if len(set(args.cores)) != 4 or not set(args.cores).issubset(available):
        parser.error(
            "Provide four distinct logical CPUs in the available affinity mask"
        )
    if args.worker:
        args.candidate, threads, repetition = args.worker
        args.threads, args.repetition = int(threads), int(repetition)
        _run_worker(args)
    else:
        _orchestrate(args)


if __name__ == "__main__":
    main()
