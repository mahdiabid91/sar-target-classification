"""Plan, run, resume or verify the selected five-seed Windows CPU benchmark."""

import argparse
import ctypes
import json
import os
import platform
import struct
import sys
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from . import dynamic_benchmark as benchmark

_SCHEMA = 3
_CORES = [0, 2, 4, 6]
_MODES = {"model_only": "validation", "preprocessing_inclusive": "fitting"}
_METRICS = {
    "median_ms": "milliseconds",
    "p95_ms": "milliseconds",
    "images_per_second": "images_per_second",
    "median_paired_speedup": "ratio",
}
_RSS_METHOD = "Windows GetProcessMemoryInfo WorkingSetSize; sampled peak"
_RSS_INTERVAL = "after each warm-up and timed batch, outside the timer"
_DEFAULT_OUTPUT = Path("artifacts/opensarship-int8-benchmark/windows-five-seed-001")
_RESULT = "benchmark.json"
_MODULE = "sar_classification.compression.benchmark_campaign"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _windows_host():
    _check(sys.platform == "win32", "This campaign requires Windows")
    _check(
        all(
            os.environ.get(key) is None
            for key in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
        ),
        "Unset oneDNN ISA caps for this campaign",
    )
    available = benchmark.affinity()
    _check(
        set(_CORES) <= set(available),
        f"Required logical CPUs {_CORES} unavailable in {available}",
    )
    return available


def _topology():
    # RelationProcessorCore supplies one record per physical core, with the
    # logical siblings and efficiency class reported by Windows.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetLogicalProcessorInformationEx
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    length = ctypes.c_ulong()
    query(0, None, ctypes.byref(length))
    data = ctypes.create_string_buffer(length.value)
    if not query(0, data, ctypes.byref(length)):
        raise ctypes.WinError(ctypes.get_last_error())
    offset, cores = 0, []
    mask_format = "<QH6x" if ctypes.sizeof(ctypes.c_size_t) == 8 else "<IH6x"
    stride = struct.calcsize(mask_format)
    while offset < length.value:
        relation, size, _, efficiency = struct.unpack_from("<IIBB", data, offset)
        (groups,) = struct.unpack_from("<H", data, offset + 30)
        _check(
            relation == 0 and groups and size >= 32 + stride * groups,
            "Invalid Windows core topology",
        )
        for index in range(groups):
            mask, group = struct.unpack_from(
                mask_format, data, offset + 32 + stride * index
            )
            cores.append(
                {
                    "processor_group": group,
                    "logical_cpus": [
                        i for i in range(mask.bit_length()) if mask & (1 << i)
                    ],
                    "efficiency_class": efficiency,
                }
            )
        offset += size
    _check(
        offset == length.value and all(r["processor_group"] == 0 for r in cores),
        "Campaign requires a single Windows processor group",
    )
    selected = [r for r in cores if set(r["logical_cpus"]) & set(_CORES)]
    _check(
        len(selected) == len(_CORES)
        and all(len(set(r["logical_cpus"]) & set(_CORES)) == 1 for r in selected),
        "Windows topology does not place the four requested logical CPUs on distinct cores",
    )
    return cores


def _system_memory():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *(
                (name, ctypes.c_uint64)
                for name in (
                    "total_physical",
                    "available_physical",
                    "total_page",
                    "available_page",
                    "total_virtual",
                    "available_virtual",
                    "available_extended_virtual",
                )
            ),
        ]

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Unable to read Windows system RAM utilization")
    return {
        "total_physical_bytes": memory.total_physical,
        "available_physical_bytes": memory.available_physical,
        "memory_load_percent": memory.load,
    }


def _runtime(environment):
    return benchmark._runtime_identity(
        {
            k: v
            for k, v in environment.items()
            if k not in ("git", "cpu_affinity", "thread_environment")
        }
    )


def _schedule(sample_count, size, mode):
    if mode == "model_only":
        return benchmark.batch_schedule(sample_count, size)
    # Each phase starts at the head. Cycle whole manifest passes, with a real
    # tail at every wrap, and stop after the registered number of batches.
    one_pass = [
        list(range(offset, min(offset + size, sample_count)))
        for offset in range(0, sample_count, size)
    ]
    return [
        one_pass[i % len(one_pass)]
        for phase in (benchmark._WARMUP, benchmark._TIMED)
        for i in range(phase)
    ]


def _workload(partition, mode):
    record = partition.record
    rows = [
        {
            "identifier": sample.identifier,
            "tiff": sample.tiff.as_posix(),
            "tiff_identity": record["input_files"][sample.tiff.as_posix()],
        }
        for sample in partition.samples
    ]
    schedules = {}
    for size in benchmark._BATCH_SIZES:
        batches = _schedule(len(rows), size, mode)
        sizes = [len(batch) for batch in batches]
        schedules[str(size)] = {
            "row_indices": batches,
            "schedule_sha256": benchmark._record_digest(batches),
            "warmup_batch_image_counts": sizes[: benchmark._WARMUP],
            "timed_batch_image_counts": sizes[benchmark._WARMUP :],
            "processed_images": sum(sizes[benchmark._WARMUP :]),
        }
    return {
        "partition": record,
        "ordered_rows": rows,
        "ordered_rows_sha256": benchmark._record_digest(rows),
        "schedules": schedules,
    }


def _groups(seeds, selected):
    for seed in seeds:
        for mode in _MODES:
            for pair in benchmark._paired_groups(
                {
                    "groups": {
                        arch: [{"candidate": f"{arch}-FP32"}, {"candidate": name}]
                        for arch, name in selected.items()
                    }
                }
            ):
                yield [(seed, mode, *identity) for identity in pair]


def _plan(args, power, available):
    import torch

    from . import benchmark_evidence as evidence
    from .campaign_results import SEEDS

    # Cross-entropy replay uses small CPU tensors and the historical thread count.
    torch.set_num_threads(4)
    predictive, report, _, archives, (fit, val) = evidence.verify_evidence(
        args.snapshot,
        args.bundle,
        args.predictive_original,
        args.predictive_backup,
        args.backup_inventory,
        args.dynamic,
    )
    selected = report["predictive_preference"]
    groups = list(_groups(SEEDS, selected))
    workloads = {
        "model_only": _workload(val, "model_only")
        | {
            "ordered_preprocessed_fp32_sha256": predictive["historical_evidence"][
                "ordered_rows_sha256"
            ]["validation"]
        },
        "preprocessing_inclusive": _workload(fit, "preprocessing_inclusive"),
    }
    processes = 2 * len(groups)
    cells = processes * len(benchmark._BATCH_SIZES)
    return {
        "schema_version": _SCHEMA,
        "benchmark_source_sha256": benchmark._file_digest(Path(__file__)),
        "measurement_source_sha256_lf": benchmark._measurement_source_digest(
            benchmark._REPO
        ),
        "power": power,
        "affinity": _CORES,
        "available_affinity": available,
        "cpu_topology": _topology(),
        "hostname": platform.node(),
        "cpu_isa": dict(torch.cpu.get_capabilities()),
        "runtime": _runtime(predictive["runtime"]),
        "snapshot": str(args.snapshot),
        "bundle": str(args.bundle),
        "preprocessing": predictive["inputs"]["preprocessing"],
        "bundle_inventory_sha256": predictive["inputs"]["bundle_inventory_sha256"],
        "fit_manifest_sha256": predictive["fitting_completion_manifest_sha256"],
        "predictive": {
            "original": str(args.predictive_original),
            "backup": str(args.predictive_backup),
            "backup_inventory": str(args.backup_inventory),
            "seed_57_dynamic": str(args.dynamic),
            "backup_inventory_sha256": evidence.BACKUP_SHA256,
            "reports_sha256": evidence.REPORT_SHA256,
            "plan_sha256": evidence.PLAN_SHA256,
            "source_revision": evidence.PREDICTIVE_REVISION,
            "completion_seals": report["completion_seals"],
            "qualification": {
                n: report["candidates"][n]["qualification"] for n in selected.values()
            },
            "selected": selected,
        },
        "checkpoints": predictive["checkpoints"],
        "archives": {
            str(seed): {n: archives[seed, n] for n in selected.values()}
            for seed in SEEDS
        },
        "workloads": workloads,
        "groups": [[list(identity) for identity in group] for group in groups],
        "seeds": list(SEEDS),
        "batch_sizes": list(benchmark._BATCH_SIZES),
        "intra_op_threads": list(benchmark._INTRA_OP),
        "inter_op_threads": 1,
        "repetitions": benchmark._REPETITIONS,
        "warmup_batches": benchmark._WARMUP,
        "timed_batches": benchmark._TIMED,
        "totals": {
            "processes": processes,
            "process_batch_size_measurements": cells,
            "timed_batches": cells * benchmark._TIMED,
            "warmup_batches": cells * benchmark._WARMUP,
        },
        "warm_os_file_cache": (
            "Read and hash all ordered fitting TIFFs during per-worker input verification, "
            "then run 20 untimed decoding batches per size. No cache flush or tensor cache. "
            "OS residency can vary with available RAM."
        ),
    }


def _process_record(directory, seed, mode, candidate, threads, repetition):
    return benchmark._process_record(
        directory, f"seed-{seed:04d}-{mode}-{candidate}", threads, repetition
    )


def _model_identity(plan, seed, candidate):
    checkpoint = plan["checkpoints"][str(seed)][candidate[:2]]
    archive = (
        {
            "path": checkpoint["path"],
            "read_path": checkpoint["path"],
            "bytes": checkpoint["serialized_size_bytes"],
            "sha256": checkpoint["sha256"],
        }
        if candidate.endswith("-FP32")
        else plan["archives"][str(seed)][candidate]
    )
    return checkpoint, archive


def _expected_worker(identity, plan, plan_digest):
    seed, mode, candidate, threads, repetition = identity
    checkpoint, archive = _model_identity(plan, seed, candidate)
    return {
        "schema_version": _SCHEMA,
        "seed": seed,
        "architecture": candidate[:2],
        "mode": mode,
        "candidate": candidate,
        "threads": threads,
        "repetition": repetition,
        "measurement_sha256": plan_digest,
        "measurement_source_sha256_lf": plan["measurement_source_sha256_lf"],
        "benchmark_source_sha256": plan["benchmark_source_sha256"],
        "checkpoint": checkpoint,
        "archive": archive,
        "ordered_workload_sha256": plan["workloads"][mode]["ordered_rows_sha256"],
        "affinity": plan["affinity"],
        "dynamic_arithmetic_gate": "passed",
        "thread_environment": dict.fromkeys(
            benchmark._THREAD_ENVIRONMENT, str(threads)
        ),
    }


def _require_power(expected):
    observed = benchmark._power()
    _check(
        observed == expected and observed["ac_online"] is True,
        "AC power or the fixed power plan changed",
    )
    return observed


def _runtime_check(runtime, plan, threads):
    _check(
        benchmark._record_bytes(_runtime(runtime))
        == benchmark._record_bytes(plan["runtime"])
        and type(runtime["cpu_threads"]) is int
        and type(runtime["interop_threads"]) is int
        and [runtime["cpu_threads"], runtime["interop_threads"]] == [threads, 1]
        and runtime["cpu_affinity"] == plan["affinity"]
        and runtime["thread_environment"]
        == dict.fromkeys(benchmark._THREAD_ENVIRONMENT, str(threads)),
        "Worker runtime, actual threads or affinity differ from the benchmark plan",
    )


def _prepare_batches(torch, partition, verify, bundle, mode, workload):
    from ..data.preprocessing import preprocess_image

    if mode == "preprocessing_inclusive":
        paths = [bundle / sample.tiff for sample in partition.samples]
        batches = {
            size: [
                tuple(paths[i] for i in indices) for indices in schedule["row_indices"]
            ]
            for size, schedule in workload["schedules"].items()
        }

        def collate(paths):
            return torch.stack([preprocess_image(path, channels=1) for path in paths])

        return batches, collate

    materialized = partition.materialize(verify)
    _check(
        materialized.record["ordered_rows_sha256"]
        == workload["ordered_preprocessed_fp32_sha256"],
        "Materialized FP32 rows differ from historical validation tensors",
    )
    images = materialized.images
    _check(
        images.is_contiguous() and images.dtype == torch.float32,
        "Expected contiguous FP32 inputs",
    )
    cyclic = torch.cat((images, images[: max(benchmark._BATCH_SIZES) - 1]))
    batches = {
        size: [
            cyclic[indices[0] : indices[0] + len(indices)]
            for indices in schedule["row_indices"]
        ]
        for size, schedule in workload["schedules"].items()
    }
    return batches, None


def _load_model(checkpoint, archive, candidate):
    from ..training.checkpoint_resolution import resolve_checkpoint
    from ..training.corrected_artifacts import required_file
    from .quantize_dynamic import load_dynamic_artifact

    if candidate.endswith("-FP32"):
        restored = resolve_checkpoint(
            Path(checkpoint["path"]).parent,
            expected_mode="corrected",
            tensors=True,
            recorded_hashes=checkpoint["fitting_artifact_sha256"],
            verify_predictions=False,
        )
        _check(
            restored.sha256 == archive["sha256"]
            and restored.epoch == checkpoint["epoch"],
            "Restored FP32 checkpoint differs",
        )
        return restored.model
    source = Path(checkpoint["path"])
    _check(
        benchmark._file_digest(required_file(source.parent, source.name))
        == checkpoint["sha256"],
        "Compressed worker's registered FP32 source changed",
    )
    path = Path(archive["read_path"])
    data = required_file(path.parent, path.name).read_bytes()
    _check(
        len(data) == archive["bytes"] and sha256(data).hexdigest() == archive["sha256"],
        f"Selected compressed bytes differ: {path}",
    )
    return load_dynamic_artifact(BytesIO(data), candidate=candidate)


def _worker(directory, group_index, member, plan_digest):
    _windows_host()
    benchmark._pin(_CORES)
    # Thread environment is inherited before importing PyTorch or any code that imports it.
    import torch

    from .dynamic_numerics import require_dynamic_numerics
    from .dynamic_pilot import configure_cpu, logits_forward, registered_inputs
    from .mixed_admission import _environment
    from .static_pilot_inputs import _resolve_partitions

    plan = benchmark._read(directory / benchmark._PLAN)
    _check(
        benchmark._record_digest(plan) == plan_digest
        and plan["schema_version"] == _SCHEMA,
        "Worker plan differs",
    )
    benchmark._require_measurement_source(
        plan, benchmark._measurement_source_digest(benchmark._REPO)
    )
    identity = plan["groups"][group_index][member]
    seed, mode, candidate, threads, repetition = identity
    output = _process_record(directory, *identity)
    _check(
        not output.exists() and not output.is_symlink(),
        f"Worker evidence already exists: {output}",
    )
    configure_cpu(threads)
    runtime = _environment()
    _runtime_check(runtime, plan, threads)
    _check(
        dict(torch.cpu.get_capabilities()) == plan["cpu_isa"]
        and platform.node() == plan["hostname"],
        "Unexpected worker host or ISA",
    )
    require_dynamic_numerics()
    power_before = _require_power(plan["power"])
    memory_before = _system_memory()
    seal, fitting, study = registered_inputs()
    _check(seal == plan["fit_manifest_sha256"], "Worker fitting registry differs")
    bundle = Path(plan["bundle"])
    phase = _MODES[mode]
    parts, inventory, _, verify = _resolve_partitions(bundle, fitting, study, (phase,))
    partition = parts[phase]
    workload = plan["workloads"][mode]
    _check(
        inventory == plan["bundle_inventory_sha256"]
        and all(workload[k] == v for k, v in _workload(partition, mode).items()),
        "Worker input file identities, order or schedules differ",
    )
    batches, collate = _prepare_batches(
        torch, partition, verify, bundle, mode, workload
    )
    checkpoint, archive = _model_identity(plan, seed, candidate)
    started = time.perf_counter_ns()
    model = _load_model(checkpoint, archive, candidate)
    load_ns = time.perf_counter_ns() - started
    forward = logits_forward(model)
    if collate is not None:
        model_forward = forward

        def forward(paths):
            return model_forward(collate(paths))

    cells = {}
    record = {
        **_expected_worker(identity, plan, plan_digest),
        "environment": runtime,
        "status": "running",
        "pid": os.getpid(),
        "cpu_isa": dict(torch.cpu.get_capabilities()),
        "power_before": power_before,
        "memory_before": memory_before,
        "model_load_ns": load_ns,
        mode: cells,
    }
    with torch.device("cpu"), torch.autocast(device_type="cpu", enabled=False):
        for size, scheduled in workload["schedules"].items():
            _require_power(plan["power"])
            cells[size] = {
                **benchmark._measure_batches(
                    torch,
                    forward,
                    batches[size],
                    scheduled["warmup_batch_image_counts"]
                    + scheduled["timed_batch_image_counts"],
                    record_counts=True,
                ),
                "schedule_sha256": scheduled["schedule_sha256"],
            }
            record["power_after"] = _require_power(plan["power"])
            record["memory_after"] = _system_memory()
            if len(cells) == len(benchmark._BATCH_SIZES):
                record["status"] = "completed"
            benchmark._write(output, record)
            print(
                f"Recorded seed {seed} {candidate} {mode} threads={threads} rep={repetition} B={size}",
                flush=True,
            )


def _valid_memory(row):
    return (
        isinstance(row, dict)
        and set(row)
        == {"total_physical_bytes", "available_physical_bytes", "memory_load_percent"}
        and all(type(value) is int for value in row.values())
        and 0 <= row["available_physical_bytes"] <= row["total_physical_bytes"]
        and row["total_physical_bytes"] > 0
        and 0 <= row["memory_load_percent"] <= 100
    )


def _validate_process(path, identity, plan, plan_digest):
    row = benchmark._read(path)
    expected = _expected_worker(identity, plan, plan_digest) | {
        "status": "completed",
        "power_before": plan["power"],
        "power_after": plan["power"],
        "cpu_isa": plan["cpu_isa"],
    }
    for key, value in expected.items():
        _check(
            benchmark._record_bytes(row.get(key)) == benchmark._record_bytes(value),
            f"Incompatible {key} in {path}",
        )
    _runtime_check(row["environment"], plan, row["threads"])
    _check(
        type(row["pid"]) is int
        and row["pid"] > 0
        and type(row["model_load_ns"]) is int
        and row["model_load_ns"] > 0
        and all(_valid_memory(row[k]) for k in ("memory_before", "memory_after")),
        f"Invalid worker or memory provenance in {path}",
    )
    mode = row["mode"]
    scheduled = plan["workloads"][mode]["schedules"]
    cells = row[mode]
    _check(cells.keys() == scheduled.keys(), f"Missing or unexpected sizes in {path}")
    for size, cell in cells.items():
        spec = scheduled[size]
        for key in ("schedule_sha256", "timed_batch_image_counts", "processed_images"):
            _check(
                benchmark._record_bytes(cell.get(key))
                == benchmark._record_bytes(spec[key]),
                f"Invalid {key} at B={size} in {path}",
            )
        raw = cell["raw_duration_ns"]
        _check(
            type(raw) is list
            and len(raw) == plan["timed_batches"]
            and all(type(value) is int and value > 0 for value in raw)
            and cell["timed_batches"] == plan["timed_batches"]
            and cell["warmup_batches"] == plan["warmup_batches"],
            f"Invalid sample counts or raw durations at B={size} in {path}",
        )
        summary = benchmark.latency_summary(
            raw, processed_images=spec["processed_images"]
        )
        _check(
            all(
                benchmark._record_bytes(cell.get(key)) == benchmark._record_bytes(value)
                for key, value in summary.items()
            ),
            f"Derived timing summary differs at B={size} in {path}",
        )
        base, peak = cell["rss_baseline_bytes"], cell["rss_sampled_peak_bytes"]
        _check(
            cell["rss_sampling_method"] == _RSS_METHOD
            and cell["rss_sampling_interval"] == _RSS_INTERVAL
            and (
                (
                    cell["rss_status"] == "sampled"
                    and type(base) is int
                    and type(peak) is int
                    and 0 < base <= peak
                )
                or (
                    cell["rss_status"] == "unavailable"
                    and base is None
                    and peak is None
                )
            ),
            f"Invalid RSS evidence at B={size} in {path}",
        )
    return row


def _validate_entry(directory, reference, path, entry, plan):
    observations = entry["aggregate_idle_observations"]
    _check(
        path == directory / reference
        and path.parent.parent == directory.parent
        and (not reference.is_absolute() or entry.get("reused") is True)
        and benchmark._file_digest(path) == entry["record_sha256"]
        and entry["power_before_process"]
        == entry["power_after_process"]
        == plan["power"]
        and type(observations) is list
        and 1 <= len(observations) <= 10
        and all(
            type(value) in (int, float) and 0 <= value < 0.9
            for value in observations[:-1]
        )
        and observations[-1] == entry["aggregate_idle_fraction_before_process"]
        and 1 - entry["aggregate_idle_fraction_before_process"]
        == entry["aggregate_utilization_fraction_before_process"]
        and _valid_memory(entry["system_memory_before_process"]),
        f"Changed process journal or host observations: {path}",
    )


_VALIDATION = {
    "process_record": _process_record,
    "validate_process": _validate_process,
    "validate_entry": _validate_entry,
}


def _run_one(directory, index, member, identity, plan, digest, lock):
    from .._campaign_lock import start_trainer

    seed, mode, candidate, threads, repetition = identity
    observations = []
    idle = benchmark._require_idle(observations)
    power = _require_power(plan["power"])
    memory = _system_memory()
    print(
        f"Pair {index + 1}/{len(plan['groups'])} worker {member + 1}/2 | seed {seed} {candidate} {mode} threads={threads} rep={repetition} | host CPU {1 - idle:.1%} busy",
        flush=True,
    )
    command = [
        sys.executable,
        "-m",
        _MODULE,
        "_worker",
        "--output",
        str(directory),
        "--job",
        str(index),
        str(member),
        digest,
    ]
    process = start_trainer(
        command, None, None, lock, env=benchmark._worker_environment(threads)
    )
    if status := process.wait():
        raise RuntimeError(f"Timing worker exited with status {status}")
    path = _process_record(directory, *identity)
    return {
        "record": path.name,
        "record_sha256": benchmark._file_digest(path),
        "aggregate_idle_observations": observations,
        "aggregate_idle_fraction_before_process": idle,
        "aggregate_utilization_fraction_before_process": 1 - idle,
        "power_before_process": power,
        "power_after_process": _require_power(plan["power"]),
        "system_memory_before_process": memory,
    }


def _seed_summary(samples, baselines, candidate, mode):
    from ..analysis.statistics import describe

    by_seed = {}
    for seed, baseline in baselines.items():
        compressed = [
            r for r in samples if r["seed"] == seed and r["candidate"] == candidate
        ]
        by_seed[str(seed)] = {}
        for role, records in (("fp32", baseline), ("int8", compressed)):
            cells = benchmark.benchmark_summary(records, baseline, mode=mode)
            for threads, sizes in cells.items():
                for size, cell in sizes.items():
                    repeats = sorted(
                        (r for r in records if r["threads"] == int(threads)),
                        key=lambda r: r["repetition"],
                    )
                    cell["repetitions"] = [
                        {
                            "repetition": r["repetition"],
                            **{
                                k: r[mode][size][k]
                                for k in _METRICS
                                if k != "median_paired_speedup"
                            },
                        }
                        for r in repeats
                    ]
                    cell["repetition_variability"] = {
                        k: describe((r[mode][size][k] for r in repeats), unit)
                        for k, unit in _METRICS.items()
                        if k != "median_paired_speedup"
                    } | {
                        "paired_speedup": describe(cell["repetition_speedup"], "ratio")
                    }
            by_seed[str(seed)][role] = cells
    return by_seed


def _aggregate(records, plan):
    from ..analysis.statistics import describe

    results = {}
    for mode in _MODES:
        results[mode] = {}
        for arch, candidate in plan["predictive"]["selected"].items():
            subset = [
                r for r in records if r["mode"] == mode and r["architecture"] == arch
            ]
            baselines = {
                s: [
                    r
                    for r in subset
                    if r["seed"] == s and r["candidate"] == f"{arch}-FP32"
                ]
                for s in plan["seeds"]
            }
            by_seed = _seed_summary(subset, baselines, candidate, mode)
            results[mode][arch] = {
                "per_seed": by_seed,
                "across_seed_descriptive_statistics": {
                    role: {
                        str(t): {
                            str(b): {
                                k: describe(
                                    (
                                        cells[role][str(t)][str(b)][k]
                                        for cells in by_seed.values()
                                    ),
                                    unit,
                                )
                                for k, unit in _METRICS.items()
                            }
                            for b in plan["batch_sizes"]
                        }
                        for t in plan["intra_op_threads"]
                    }
                    for role in ("fp32", "int8")
                },
            }
    return results


def _result(plan, digest, completed, records):
    return {
        "schema_version": _SCHEMA,
        "measurement_sha256": digest,
        "execution_order": [entry for group in completed for entry in group],
        "totals": plan["totals"],
        "clock": "perf_counter_ns",
        "summary_rule": (
            "Within each seed take medians of the three process summaries and median "
            "of paired FP32/INT8 process median-latency ratios. Summarize the five seed-level "
            "observations descriptively with mean, median, sample SD and range."
        ),
        **_aggregate(records, plan),
    }


def _run(args, plan):
    from .._campaign_lock import campaign_lock

    directory = args.output
    previous = args.resume_from
    protected = [
        args.bundle,
        args.snapshot,
        args.predictive_original,
        args.predictive_backup,
        args.dynamic,
    ]
    _check(
        not any(
            directory.is_relative_to(p) or p.is_relative_to(directory)
            for p in protected
        ),
        "Benchmark output overlaps protected evidence",
    )
    _check(
        previous is None
        or (previous.parent == directory.parent and previous != directory),
        "Resume requires a fresh sibling output directory",
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    groups = plan["groups"]
    digest = benchmark._record_digest(plan)
    seen = set()
    with campaign_lock(directory.parent / "five-seed-benchmark.lock") as lock:
        completed, records = (
            benchmark._reusable_groups(
                previous, plan, groups, digest, seen, **_VALIDATION
            )
            if previous is not None
            else ([], [])
        )
        directory.mkdir(exist_ok=False)
        benchmark._write(directory / benchmark._PLAN, plan)
        benchmark._write(directory / benchmark._PROGRESS, {"groups": completed})
        print(
            f"Published {directory / benchmark._PLAN} | resumed {len(completed)}/{len(groups)} matched pairs",
            flush=True,
        )
        for index in range(len(completed), len(groups)):
            group = groups[index]
            entries = [
                _run_one(directory, index, member, identity, plan, digest, lock)
                for member, identity in enumerate(group)
            ]
            records.extend(
                benchmark._validate_group(
                    directory, group, entries, plan, digest, seen, **_VALIDATION
                )
            )
            completed.append(entries)
            benchmark._write(directory / benchmark._PROGRESS, {"groups": completed})
        result = _result(plan, digest, completed, records)
        benchmark._write(directory / _RESULT, result)
    print(directory / _RESULT, flush=True)


def _verify(directory, expected_plan):
    plan = benchmark._read(directory / benchmark._PLAN)
    digest = benchmark._record_digest(plan)
    _check(
        digest == benchmark._record_digest(expected_plan),
        "Final benchmark plan differs",
    )
    groups = plan["groups"]
    completed = benchmark._read(directory / benchmark._PROGRESS)["groups"]
    _check(len(completed) == len(groups), "Incomplete matched groups")
    seen, records = set(), []
    for group, entries in zip(groups, completed, strict=True):
        records.extend(
            benchmark._validate_group(
                directory, group, entries, plan, digest, seen, **_VALIDATION
            )
        )
    _check(
        benchmark._record_digest(benchmark._read(directory / _RESULT))
        == benchmark._record_digest(_result(plan, digest, completed, records)),
        "Final benchmark summary differs from raw matched evidence",
    )
    print(
        f"Verified {len(groups)} matched pairs and all aggregate statistics", flush=True
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("preflight", "run", "resume", "verify", "_worker")
    )
    for name in (
        "snapshot",
        "bundle",
        "predictive-original",
        "predictive-backup",
        "backup-inventory",
        "dynamic",
        "resume-from",
        "output",
    ):
        parser.add_argument(
            f"--{name}",
            type=Path,
            default=_DEFAULT_OUTPUT if name == "output" else None,
        )
    parser.add_argument("--job", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.mode == "_worker":
        if args.job is None:
            parser.error("Worker requires --job")
        index, member, digest = args.job
        _worker(args.output, int(index), int(member), digest)
        return
    if (args.resume_from is not None) != (args.mode == "resume"):
        parser.error("--resume-from is required only in resume mode")
    for name in (
        "snapshot",
        "bundle",
        "predictive_original",
        "predictive_backup",
        "backup_inventory",
        "dynamic",
    ):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    available = _windows_host()
    power = benchmark._power()
    if args.mode in ("run", "resume"):
        benchmark._power_for_plan(power, False)
    if args.mode == "verify":
        power = benchmark._read(args.output / benchmark._PLAN)["power"]
        _check(
            power["ac_online"] is True and bool(power["power_policy"]),
            "Recorded benchmark power plan is invalid",
        )
    plan = _plan(args, power, available)
    if args.mode == "preflight":
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "plan_sha256": benchmark._record_digest(plan),
                    "current_system_memory": _system_memory(),
                    "plan": plan,
                },
                indent=2,
            )
        )
    elif args.mode == "verify":
        _verify(args.output, plan)
    else:
        _run(args, plan)


if __name__ == "__main__":
    main()
