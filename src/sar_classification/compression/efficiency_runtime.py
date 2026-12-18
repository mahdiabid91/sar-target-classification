"""DGX runtime identity contract, D12 core selection and GPU-state observations.

Every host reader is injectable so that the contract, selection and admission rules
are testable on a CPU-only host. Nothing here launches a CUDA kernel.
"""

import os
import re
import subprocess
from pathlib import Path

# Fields pinned by the registered fitting and class-aware runtime records.
REGISTERED_FIELDS = (
    "python",
    "os",
    "torch",
    "torchvision",
    "numpy",
    "device",
    "device_name",
    "cuda_available",
    "cuda_version",
    "cudnn_version",
    "dtype",
    "amp",
    "tf32",
    "compiled",
    "deterministic_algorithms",
    "cudnn_benchmark",
    "cudnn_deterministic",
    "cublas_workspace_config",
    "cpu_threads",
    "docker_image_id",
    "imageio",
    "tifffile",
)
# Fields with no historical value, captured and bound by the approved preflight.
BOUND_FIELDS = (
    "gpu_uuid",
    "driver_version",
    "dgx_os_version",
    "cpu_model",
    "pytorch_cuda_alloc_conf",
    "torch_allow_tf32_cublas_override",
    "float32_matmul_precision",
)
# Authorized per configuration (DGX registers exactly one configuration).
CONFIGURATION_FIELDS = ("omp_num_threads", "interop_threads", "cpu_affinity")
CONTRACT_FIELDS = REGISTERED_FIELDS + BOUND_FIELDS + CONFIGURATION_FIELDS
PROVENANCE = {
    **dict.fromkeys(REGISTERED_FIELDS, "registered fitting and class-aware records"),
    **dict.fromkeys(BOUND_FIELDS, "approved preflight capture"),
    **dict.fromkeys(CONFIGURATION_FIELDS, "authorized DGX configuration"),
}
# Values that the bound record must hold to be consistent with the registered
# evidence (validated environment document and registered numerical settings).
VALIDATED_ENVIRONMENT = {
    "driver_version": "580.126.09",
    "dgx_os_version": "7.3.1",
    "pytorch_cuda_alloc_conf": None,
    "torch_allow_tf32_cublas_override": None,
    "float32_matmul_precision": "highest",
}
REGISTERED_IMAGE = (
    "sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77"
)
HOST_RELEASE = Path("/host-release/dgx-release")
DGX_THREADS = 2


class RuntimeContractError(RuntimeError):
    """Blocking runtime identity failure; never retried."""


class SelectionBlocked(RuntimeError):
    """D12 cannot confirm a valid four-core selection; blocks pending review."""


def _require(condition, message, error=ValueError):
    if not condition:
        raise error(message)


def registered_projection(record):
    _require(
        set(REGISTERED_FIELDS) <= record.keys(),
        "Registered runtime record lacks a contract field",
    )
    return {k: record[k] for k in REGISTERED_FIELDS}


def common_registered(records):
    """All registered runtime records must agree on every pinned DGX field."""
    projections = [registered_projection(r) for r in records]
    _require(projections, "No registered runtime record")
    first = projections[0]
    _require(
        all(p == first for p in projections),
        "Registered fitting and class-aware runtime records disagree",
    )
    _require(
        first["docker_image_id"] == REGISTERED_IMAGE
        and first["cpu_threads"] == DGX_THREADS
        and first["tf32"] is False
        and first["amp"] is False
        and first["compiled"] is False
        and first["deterministic_algorithms"] is True
        and first["cudnn_benchmark"] is False
        and first["cudnn_deterministic"] is True,
        "Registered runtime records differ from the registered DGX configuration",
    )
    return first


def expected_record(registered, bound, cores):
    expected = {
        **registered,
        **bound,
        "omp_num_threads": str(DGX_THREADS),
        "interop_threads": 1,
        "cpu_affinity": sorted(cores),
    }
    _require(set(expected) == set(CONTRACT_FIELDS), "Incomplete runtime contract")
    return expected


def check_bound(bound):
    """Preflight: newly captured values must be consistent with registered evidence."""
    _require(set(bound) == set(BOUND_FIELDS), "Incomplete newly bound runtime fields")
    differences = {
        k: {"required": v, "observed": bound[k]}
        for k, v in VALIDATED_ENVIRONMENT.items()
        if bound[k] != v
    }
    _require(
        isinstance(bound["gpu_uuid"], str)
        and bound["gpu_uuid"].startswith("GPU-")
        and isinstance(bound["cpu_model"], str)
        and bound["cpu_model"].strip(),
        "Missing GPU UUID or CPU model",
        RuntimeContractError,
    )
    if differences:
        raise RuntimeContractError(
            f"Bound runtime differs from the validated environment: {differences}"
        )


def compare(record, expected):
    """Field-by-field exact comparison with typed classes; returns the differences."""
    differences = {}
    for field in CONTRACT_FIELDS:
        if field not in record:
            differences[field] = {"class": PROVENANCE[field], "missing": True}
        elif record[field] != expected[field] or type(record[field]) is not type(
            expected[field]
        ):
            differences[field] = {
                "class": PROVENANCE[field],
                "expected": expected[field],
                "observed": record[field],
            }
    extra = set(record) - set(CONTRACT_FIELDS)
    if extra:
        differences["unexpected"] = sorted(extra)
    return differences


def require_contract(record, expected):
    differences = compare(record, expected)
    if differences:
        raise RuntimeContractError(f"Runtime identity contract failed: {differences}")


def parse_release(text):
    """Read DGX OS identity from /etc/dgx-release key=value lines."""
    values = {}
    for line in text.splitlines():
        match = re.fullmatch(r"\s*([A-Z0-9_]+)\s*=\s*\"?([^\"]*)\"?\s*", line)
        if match:
            values[match.group(1)] = match.group(2)
    version = values.get("DGX_OTA_VERSION") or values.get("DGX_SWBUILD_VERSION")
    return version, values


def dgx_os_version(path=HOST_RELEASE):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return parse_release(text)[0]


def cpu_model(cpuinfo=None):
    """Distinct CPU part and variant identifiers, as reported by /proc/cpuinfo."""
    if cpuinfo is None:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="ascii", errors="replace")
    parts = cpu_parts(cpuinfo)
    return "; ".join(sorted({f"part {p} variant {v}" for p, v in parts.values()}))


def cpu_parts(cpuinfo):
    parts, current = {}, None
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "processor":
            current = int(value)
            parts[current] = [None, None]
        elif current is not None and key == "CPU part":
            parts[current][0] = value
        elif current is not None and key == "CPU variant":
            parts[current][1] = value
    return {cpu: tuple(v) for cpu, v in parts.items()}


def _read(path):
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None


def read_topology(root=Path("/sys/devices/system/cpu"), cpuinfo=None, available=None):
    """Collect per-CPU capacity, physical-core identity and homogeneity evidence."""
    if available is None:
        available = sorted(os.sched_getaffinity(0))
    if cpuinfo is None:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="ascii", errors="replace")
    parts = cpu_parts(cpuinfo)
    cpus = {}
    for cpu in available:
        base = root / f"cpu{cpu}"
        capacity = _read(base / "cpu_capacity")
        siblings = _read(base / "topology/core_cpus_list") or _read(
            base / "topology/thread_siblings_list"
        )
        caches = []
        for index in sorted((base / "cache").glob("index*")):
            caches.append([_read(index / name) for name in ("level", "type", "size")])
        cpus[cpu] = {
            "cpu_capacity": int(capacity) if capacity and capacity.isdigit() else None,
            "core": siblings,
            "part_variant": list(parts.get(cpu, (None, None))),
            "max_frequency_khz": _read(base / "cpufreq/cpuinfo_max_freq"),
            "caches": caches,
        }
    return cpus


def select_cores(cpus, count=4):
    """D12: highest capacity on distinct cores, else homogeneity-gated lowest indices."""
    _require(len(cpus) >= count, "Too few logical CPUs", SelectionBlocked)
    _require(
        all(row["core"] for row in cpus.values()),
        "Physical core topology is unavailable",
        SelectionBlocked,
    )
    capacities = [row["cpu_capacity"] for row in cpus.values()]
    if all(c is not None for c in capacities):
        rule = "cpu_capacity: highest capacity, distinct physical cores, lowest index on ties"
        ranked = sorted(cpus, key=lambda cpu: (-cpus[cpu]["cpu_capacity"], cpu))
    else:
        rule = "fallback: lowest indices on distinct physical cores of one confirmed core type"
        signatures = {
            "part_variant": {tuple(r["part_variant"]) for r in cpus.values()},
            "max_frequency_khz": {r["max_frequency_khz"] for r in cpus.values()},
            "caches": {str(r["caches"]) for r in cpus.values()},
        }
        confirmed = (
            all(len(v) == 1 for v in signatures.values())
            and None not in next(iter(signatures["part_variant"]))
            and None not in signatures["max_frequency_khz"]
            and next(iter(signatures["caches"])) != "[]"
        )
        if not confirmed:
            raise SelectionBlocked(
                "cpu_capacity is unavailable and core homogeneity cannot be confirmed: "
                f"{ {k: sorted(map(str, v)) for k, v in signatures.items()} }"
            )
        ranked = sorted(cpus)
    selected, cores = [], set()
    for cpu in ranked:
        if cpus[cpu]["core"] in cores:
            continue
        selected.append(cpu)
        cores.add(cpus[cpu]["core"])
        if len(selected) == count:
            break
    _require(
        len(selected) == count,
        "Fewer than four distinct physical cores",
        SelectionBlocked,
    )
    # JSON object keys are strings; the evidence is stored with string CPU indices.
    evidence = {str(cpu): cpus[cpu] for cpu in sorted(cpus)}
    return {"selected": sorted(selected), "rule": rule, "evidence": evidence}


def verify_selection(selection, cpus):
    """Each invocation recomputes the rule; the selected set must not change."""
    again = select_cores(cpus)
    _require(
        again["selected"] == selection["selected"]
        and again["rule"] == selection["rule"],
        "D12 core selection differs from the plan",
        RuntimeContractError,
    )


# ---------------------------------------------------------------- GPU telemetry

GPU_IDENTITY = ("name", "uuid", "driver_version")
GPU_BLOCKING = (
    "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
)
GPU_DESCRIPTIVE = (
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.sw_thermal_slowdown",
)
UNAVAILABLE = {
    "[N/A]",
    "N/A",
    "[Not Supported]",
    "Not Supported",
    "[Unknown Error]",
    "",
}


def _nvidia_smi(args, run):
    try:
        result = run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def query_gpu(fields, run=subprocess.run):
    """Query fields together, isolating fields the driver rejects or cannot report."""

    def parse(text, names):
        values = [v.strip() for v in text.strip().splitlines()[0].split(",")]
        if len(values) != len(names):
            return None
        return {n: (None if v in UNAVAILABLE else v) for n, v in zip(names, values)}

    joined = _nvidia_smi(
        [f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-i", "0"],
        run,
    )
    if joined and (row := parse(joined, fields)) is not None:
        return row
    row = {}
    for field in fields:
        text = _nvidia_smi(
            [f"--query-gpu={field}", "--format=csv,noheader,nounits", "-i", "0"], run
        )
        row[field] = (parse(text, (field,)) or {field: None})[field] if text else None
    return row


def compute_processes(run=subprocess.run):
    """PIDs with a compute context, or None when the driver does not report them."""
    text = _nvidia_smi(
        ["--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], run
    )
    if text is None:
        return None
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if any(r in UNAVAILABLE or "Not Supported" in r for r in rows):
        return None
    return [r.split(",")[0].strip() for r in rows]


def gpu_state(run=subprocess.run):
    """Prospective GPU wait conditions (blocking only where reported) and telemetry."""
    flags = query_gpu(GPU_BLOCKING, run)
    processes = compute_processes(run)
    active = [k for k, v in flags.items() if v is not None and v.lower() == "active"]
    unavailable = [k for k, v in flags.items() if v is None]
    if processes is None:
        unavailable.append("compute_processes")
    return {
        "throttle_flags": flags,
        "compute_processes": processes,
        "wait": bool(active) or bool(processes),
        "wait_reasons": active + (["compute_processes"] if processes else []),
        "unavailable": sorted(unavailable),
    }


def gpu_telemetry(run=subprocess.run):
    row = query_gpu(GPU_DESCRIPTIVE, run)
    return {
        "values": row,
        "unavailable": sorted(k for k, v in row.items() if v is None),
    }


def gpu_identity(run=subprocess.run):
    row = query_gpu(GPU_IDENTITY, run)
    _require(
        all(row.get(k) for k in GPU_IDENTITY),
        "nvidia-smi did not report the GPU name, UUID and driver",
        RuntimeContractError,
    )
    return row
