"""DGX CUDA worker bodies: admission replay, timing, isolated memory and self-check.

Each worker runs in a fresh process launched by ``efficiency_worker`` after its CPU
affinity is set and before PyTorch is imported. Workers re-establish the runtime
identity contract, restore exactly one registered model-seed and publish one sealed
record into their charged attempt directory. They never decide an outcome: the
orchestrator and offline verification evaluate the records.

Every CUDA interaction goes through ``CudaOps`` and every host observation through
small callables, so the measurement logic is exercised on CPU-only hosts with
injected fakes. Mock-based tests do not qualify the real CUDA path.
"""

import os
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import torch

from .._campaign_artifacts import record_sha256
from ..analysis.model_selection_spec import effective_template
from ..training.checkpoint_resolution import resolve_checkpoint
from ..training.runtime import configure_execution, environment
from . import dynamic_benchmark as benchmark
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_memory as memory
from . import efficiency_runtime as runtime
from . import efficiency_statistics as stats
from .combined_ledger import identity, publish, read
from .dynamic_pilot import logits_forward
from .structured_pruning import state_digest

RECORD = "record.json"
DIAGNOSTIC = "diagnostic.json"
EXIT_CODES = {"runtime_contract": 3, "self_check": 4, "source_identity": 5}


class WorkerFailure(Exception):
    category = "technical"


class ContractFailure(WorkerFailure):
    category = "runtime_contract"


class SelfCheckFailure(WorkerFailure):
    category = "self_check"


class SourceFailure(WorkerFailure):
    category = "source_identity"


def _require(condition, message, error=WorkerFailure):
    if not condition:
        raise error(message)


# Resource exhaustion stays a technical failure wherever it occurs.
_TECHNICAL = (MemoryError, getattr(torch, "OutOfMemoryError", MemoryError))


@contextmanager
def classified(error, what):
    """Re-raise any exception of a runtime or identity helper as a blocking failure.

    Runtime-contract and source-identity helpers (environment, nvidia-smi, the
    DGX release reader, checkpoint resolution and validation, input verification)
    raise their own exception types. Without this mapping the worker entry would
    report them as technical failures, which the orchestrator retries. An
    already-classified failure and resource exhaustion keep their own class.
    """
    try:
        yield
    except WorkerFailure:
        raise
    except _TECHNICAL:
        raise
    except Exception as exc:  # mapped to a typed blocking failure
        raise error(f"{what}: {type(exc).__name__}: {exc}") from exc


@dataclass(frozen=True)
class Settings:
    """The registered deterministic CUDA settings consumed by configure_execution."""

    seed: int
    device: str = "cuda:0"
    deterministic: bool = True


@dataclass
class CudaOps:
    """Synchronization, allocator and system-memory readers for one device."""

    device: torch.device

    def synchronize(self):
        torch.cuda.synchronize(self.device)

    def allocator(self):
        d = self.device
        return {
            "allocated_bytes": torch.cuda.memory_allocated(d),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(d),
            "reserved_bytes": torch.cuda.memory_reserved(d),
            "max_reserved_bytes": torch.cuda.max_memory_reserved(d),
        }

    def reset_peaks(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def system(self):
        free, total = torch.cuda.mem_get_info(self.device)
        return {"free_bytes": int(free), "total_bytes": int(total)}

    def initialize(self):
        torch.cuda.init()
        self.synchronize()


@dataclass
class Host:
    """Host readers used inside a worker (all injectable)."""

    power: object = benchmark._power
    telemetry: object = runtime.gpu_telemetry
    status_memory: object = benchmark.linux_status_memory
    reset_hwm: object = benchmark.reset_linux_hwm
    run: object = subprocess.run
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------ context


@dataclass
class Context:
    root: Path
    charge: dict
    contract: dict
    plan: dict | None
    plan_sha256: str | None
    unit: dict | None
    directory: Path
    roots: dict
    bundle: Path


def load_context(root, sequence, roots, bundle):
    """Bind the worker to its sealed charge, plan (or pre-plan preflight) and unit."""
    root = Path(root)
    charge = read(ledger.charge_path(root, sequence))
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan = read(plan_path)
        plan_sha = identity(plan_path)["canonical_sha256"]
        contract = plan["runtime"]
        source = plan["measurement_source_sha256"]
    else:
        plan, plan_sha = None, None
        preflight = read(root / "preflight.json")
        contract = preflight["runtime"]
        source = preflight["measurement_source_sha256"]
    _require(charge["plan"] == plan_sha, "Charge is bound to a different plan")
    with classified(SourceFailure, "measurement source fingerprint"):
        observed = benchmark._measurement_source_digest(benchmark._REPO)
    _require(
        observed == source, "Measurement source differs from the plan", SourceFailure
    )
    unit = None
    if charge["kind"] in ledger.UNIT_KINDS:
        unit = matrix.dgx_units()[charge["unit"]]
        _require(unit["kind"] == charge["kind"], "Charge kind differs from its unit")
    directory = ledger.attempt_dir(root, charge)
    _require(directory.is_dir(), "Attempt directory is missing")
    return Context(
        root,
        charge,
        contract,
        plan,
        plan_sha,
        unit,
        directory,
        {k: Path(v) for k, v in roots.items()},
        Path(bundle),
    )


# ------------------------------------------------------------------ runtime


def configure(seed):
    """Threads, interop, deterministic FP32 and TF32 off, before any CUDA work."""
    _require(
        os.environ.get("OMP_NUM_THREADS") == str(matrix.DGX_THREADS),
        "OMP_NUM_THREADS must be 2 before import",
        ContractFailure,
    )
    with classified(ContractFailure, "runtime configuration"):
        torch.set_num_threads(matrix.DGX_THREADS)
        torch.set_num_interop_threads(matrix.DGX_INTEROP_THREADS)
        return configure_execution(Settings(seed))


def numerics():
    with classified(ContractFailure, "numerical configuration"):
        matmul_tf32, cudnn_tf32 = benchmark.tf32_flags(torch)
        flags = {
            "matmul_allow_tf32": matmul_tf32,
            "cudnn_allow_tf32": cudnn_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "default_dtype": str(torch.get_default_dtype()),
            "autocast_gpu": torch.is_autocast_enabled(),
        }
    _require(
        flags
        == {
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "float32_matmul_precision": "highest",
            "default_dtype": "torch.float32",
            "autocast_gpu": False,
        },
        f"Registered numerical configuration differs: {flags}",
        ContractFailure,
    )
    return flags


def runtime_record(device, run=subprocess.run):
    """The worker's full contract record, read from this process."""
    env = environment(device)
    gpu = runtime.gpu_identity(run)
    _require(
        gpu["name"] == env["device_name"],
        "nvidia-smi and PyTorch report different GPUs",
        ContractFailure,
    )
    record = {k: env[k] for k in runtime.REGISTERED_FIELDS if k in env}
    record.update(
        docker_image_id=os.environ.get("SAR_DGX_IMAGE_ID"),
        imageio=version("imageio"),
        tifffile=version("tifffile"),
        gpu_uuid=gpu["uuid"],
        driver_version=gpu["driver_version"],
        dgx_os_version=runtime.dgx_os_version(),
        cpu_model=runtime.cpu_model(),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        torch_allow_tf32_cublas_override=os.environ.get(
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
        ),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
        interop_threads=torch.get_num_interop_threads(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
    )
    return record


def admit_runtime(ctx, device, run=subprocess.run):
    with classified(ContractFailure, "runtime identity record"):
        record = runtime_record(device, run)
        differences = runtime.compare(record, ctx.contract["expected"])
    _require(
        not differences,
        f"Runtime identity contract failed: {differences}",
        ContractFailure,
    )
    return record, numerics()


def worker_identity(ctx, model=None, member=None):
    unit = ctx.unit or {}
    return {
        "schema_version": matrix.SCHEMA,
        "plan_sha256": ctx.plan_sha256,
        "charge_sequence": ctx.charge["sequence"],
        "charge_sha256": record_sha256(ctx.charge),
        "unit": ctx.charge.get("unit"),
        "attempt": ctx.charge.get("attempt"),
        "member_index": member,
        "model": model,
        "seed": unit.get("seed"),
        "boundary": unit.get("boundary"),
        "workload": unit.get("workload"),
        "repetition": unit.get("repetition"),
        "batch_size": unit.get("batch_size"),
        "threads": matrix.DGX_THREADS,
        "interop_threads": matrix.DGX_INTEROP_THREADS,
        "reviewed_revision": ctx.plan["reviewed_revision"] if ctx.plan else None,
        "measurement_source_sha256": benchmark._measurement_source_digest(
            benchmark._REPO
        ),
    }


# ------------------------------------------------------------------ models


def expected_state(ctx, model, seed):
    entry = ctx.plan["registry"]["sources"][f"{model}/{matrix.seed_key(seed)}"]
    if entry["tensor_state_sha256"] is not None:
        return entry["tensor_state_sha256"]
    if ctx.unit["kind"] == "admission":
        return None
    admission = read(ctx.root / "admission.json")
    return admission["workers"][matrix.admission_id(model, seed)]["state_sha256"]


def restore(ctx, model, seed, device, synchronize):
    """Restore one registered model-seed; returns the eval model and load record."""
    entry = ctx.plan["registry"]["sources"][f"{model}/{matrix.seed_key(seed)}"]
    clock = time.perf_counter_ns
    # File read, restricted deserialization and every identity check are source
    # identity; only the device copy below can fail technically.
    with classified(SourceFailure, f"checkpoint validation of {model} seed {seed}"):
        run = ctx.roots[entry["location"]["root"]] / entry["location"]["run"]
        start = clock()
        resolved = resolve_checkpoint(
            run,
            expected_mode="corrected",
            tensors=True,
            recorded_hashes=entry["fitting_artifact_sha256"],
            verify_predictions=False,
        )
        restored = clock()
        state = state_digest(resolved.model.state_dict())
        digested = clock()
        wanted = expected_state(ctx, model, seed)
        identical = (
            resolved.sha256 == entry["checkpoint_sha256"]
            and resolved.epoch == entry["epoch"]
            and resolved.serialized_size_bytes == entry["bytes"]
            and resolved.dtype == torch.float32
            and record_sha256(effective_template(resolved.config))
            == entry["config_canonical_sha256"]
            and (wanted is None or state == wanted)
        )
    _require(
        identical,
        f"Restored {model} seed {seed} differs from its registered identity",
        SourceFailure,
    )
    module = resolved.model.to(device).eval()
    synchronize()
    copied = clock()
    load = {
        "checkpoint_sha256": resolved.sha256,
        "epoch": resolved.epoch,
        "bytes": resolved.serialized_size_bytes,
        "state_sha256": state,
        "load_ns": {
            "read_deserialize_validate": restored - start,
            "state_fingerprint": digested - restored,
            "device_copy": copied - digested,
            "total": copied - start,
        },
        "load_scope": (
            "Descriptive cold-start component: file read, restricted "
            "deserialization, validation, state fingerprint and device copy; "
            "not inference latency"
        ),
    }
    return module, resolved, load


# ------------------------------------------------------------------ inputs


def _partition(ctx, phase):
    from .dynamic_pilot import registered_inputs
    from .static_pilot_inputs import _resolve_partitions

    with classified(SourceFailure, f"{phase} input resolution"):
        _, fitting, study = registered_inputs()
        parts, inventory, _, verify = _resolve_partitions(
            ctx.bundle, fitting, study, (phase,)
        )
    _require(
        inventory == ctx.plan["registry"]["inputs"]["bundle_inventory_sha256"],
        "Bundle inventory differs from the plan",
        SourceFailure,
    )
    return parts[phase], verify


def _check_workload(ctx, partition, mode):
    from .benchmark_campaign import _workload

    planned = ctx.plan["registry"]["workloads"][mode]
    with classified(SourceFailure, f"{mode} workload identity"):
        same = all(planned[k] == v for k, v in _workload(partition, mode).items())
    _require(same, "Worker input identities, order or schedules differ", SourceFailure)
    return planned


def model_only_rows(ctx):
    """135 verified FP32 validation rows and the 166-row cyclic host tensor."""
    partition, verify = _partition(ctx, "validation")
    planned = _check_workload(ctx, partition, "model_only")
    with classified(SourceFailure, "validation input verification"):
        materialized = partition.materialize(verify)
    _require(
        materialized.record["ordered_rows_sha256"]
        == planned["ordered_preprocessed_fp32_sha256"],
        "Materialized FP32 rows differ from the archived validation tensors",
        SourceFailure,
    )
    images = materialized.images
    _require(
        images.is_contiguous() and images.dtype == torch.float32,
        "Expected contiguous FP32 inputs",
    )
    cyclic = torch.cat((images, images[: max(matrix.BATCH_SIZES) - 1])).contiguous()
    return cyclic, planned


def end_to_end_paths(ctx):
    """Verified fitting TIFF paths; every file is read and hashed to warm the cache."""
    partition, verify = _partition(ctx, "fitting")
    planned = _check_workload(ctx, partition, "preprocessing_inclusive")
    with classified(SourceFailure, "fitting input verification"):
        for sample in partition.samples:
            verify(sample.tiff, "tiff", read_bytes=True)
    paths = [ctx.bundle / sample.tiff for sample in partition.samples]
    return paths, planned


def collate(paths):
    from ..data.preprocessing import preprocess_image

    return torch.stack([preprocess_image(path, channels=1) for path in paths])


def boundary_batches(boundary, schedule, cyclic=None, paths=None, device=None):
    """Batches of one size: device views, pageable host views or path tuples."""
    rows = schedule["row_indices"]
    if matrix.DGX_BOUNDARIES[boundary] == "preprocessing_inclusive":
        return [tuple(paths[i] for i in indices) for indices in rows]
    return [cyclic[r[0] : r[0] + len(r)] for r in rows]


def boundary_forward(boundary, model_fn, device):
    """G-DEV: device batch -> device logits. G-HOST: host -> host. G-E2E: paths."""
    if boundary == "G-DEV":
        return model_fn
    if boundary == "G-HOST":
        return lambda batch: model_fn(batch.to(device, non_blocking=False)).cpu()
    return lambda paths: model_fn(collate(paths).to(device, non_blocking=False)).cpu()


# ------------------------------------------------------------------ timing


def check_logits(output, size):
    _require(
        isinstance(output, torch.Tensor)
        and tuple(output.shape) == (size, 3)
        and bool(torch.isfinite(output).all()),
        "Final logits are not finite with shape (B, 3)",
    )


def power_unchanged(plan_power, observed):
    keys = ("ac_online", "power_policy", "ac_unavailable_reason")
    return all(observed.get(k) == plan_power["observed"].get(k) for k in keys)


def time_cell(forward, batches, scheduled, synchronize, *, host, plan_power):
    """One B cell: power and telemetry around the synchronized timed loop."""
    power_before = host.power()
    _require(
        power_unchanged(plan_power, power_before), "Power state changed in the worker"
    )
    telemetry_before = host.telemetry(host.run)
    last = {}

    def timed(batch):
        last["logits"] = forward(batch)

    counts = (
        scheduled["warmup_batch_image_counts"] + scheduled["timed_batch_image_counts"]
    )
    cell = benchmark._measure_batches(
        torch, timed, batches, counts, record_counts=True, synchronize=synchronize
    )
    synchronize()
    check_logits(last["logits"], scheduled["timed_batch_image_counts"][-1])
    exact = stats.exact_summary(cell["raw_duration_ns"], cell["processed_images"])
    cell.update(stats.presentation(exact))
    cell.update(
        schedule_sha256=scheduled["schedule_sha256"],
        rss_sampling_method="Linux /proc/self/status VmRSS; sampled peak",
        final_logits={"shape": list(last["logits"].shape), "finite": True},
        telemetry_before=telemetry_before,
        telemetry_after=host.telemetry(host.run),
        power_before=power_before,
    )
    power_after = host.power()
    _require(
        power_unchanged(plan_power, power_after), "Power state changed in the worker"
    )
    cell["power_after"] = power_after
    return cell


def timing_worker(ctx, member, host=None):
    host = host or Host()
    unit = ctx.unit
    model_name = unit["members"][member]
    seed, boundary = unit["seed"], unit["boundary"]
    device = configure(seed)
    ops = CudaOps(device)
    runtime_row, flags = admit_runtime(ctx, device, host.run)
    if matrix.DGX_BOUNDARIES[boundary] == "model_only":
        cyclic, planned = model_only_rows(ctx)
        paths = None
        if boundary == "G-DEV":
            cyclic = cyclic.to(device)
            ops.synchronize()
    else:
        paths, planned = end_to_end_paths(ctx)
        cyclic = None
    model, _, load = restore(ctx, model_name, seed, device, ops.synchronize)
    forward = boundary_forward(boundary, logits_forward(model), device)
    cells = {}
    with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        # Sealed records sort keys; the frozen order 1, 8, 32 comes from the matrix.
        for position, size in enumerate(map(str, matrix.BATCH_SIZES)):
            scheduled = planned["schedules"][size]
            batches = boundary_batches(boundary, scheduled, cyclic, paths, device)
            cells[size] = time_cell(
                forward,
                batches,
                scheduled,
                ops.synchronize,
                host=host,
                plan_power=ctx.plan["power"],
            )
            cells[size]["position"] = position
    record = {
        **worker_identity(ctx, model_name, member),
        "kind": "timing_worker",
        "timer": "perf_counter_ns host wall clock with torch.cuda.synchronize at both edges; no CUDA events",
        "runtime": runtime_row,
        "numerics": flags,
        "checkpoint": load,
        "cells": cells,
    }
    publish(ctx.directory / f"member-{member}.json", record)
    return record


# ------------------------------------------------------------------ memory


def memory_worker(ctx, host=None):
    host = host or Host()
    unit = ctx.unit
    model_name, seed, boundary = unit["model"], unit["seed"], unit["boundary"]
    size = str(unit["batch_size"])
    device = configure(seed)
    ops = CudaOps(device)
    runtime_row, flags = admit_runtime(ctx, device, host.run)
    ops.initialize()
    state = {}

    def inputs():
        if boundary == "G-DEV":
            cyclic, planned = model_only_rows(ctx)
            state["cyclic"] = cyclic.to(device)
        else:
            state["paths"], planned = end_to_end_paths(ctx)
        state["schedule"] = planned["schedules"][size]

    def load():
        model, _, record = restore(ctx, model_name, seed, device, ops.synchronize)
        state["load"] = record
        forward = boundary_forward(boundary, logits_forward(model), device)
        state["batches"] = boundary_batches(
            boundary, state["schedule"], state.get("cyclic"), state.get("paths")
        )
        state["forward"] = forward

    def batch(index):
        # The output is returned so that the final observed output stays
        # referenced until M4 has been read (protocol: before any deallocation).
        with torch.inference_mode():
            return state["forward"](state["batches"][index])

    ops_record = memory.MemoryOperations(
        inputs=inputs,
        load=load,
        warmup_batch=batch,
        observed_batch=lambda i: batch(matrix.MEMORY_WARMUP + i),
        synchronize=ops.synchronize,
        host=host.status_memory,
        rss=lambda: host.status_memory()["rss_bytes"],
        reset_hwm=host.reset_hwm,
        system=ops.system,
        allocator=ops.allocator,
        reset_peaks=ops.reset_peaks,
        warmup=matrix.MEMORY_WARMUP,
        observed=matrix.MEMORY_OBSERVED,
    )
    with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        raw = memory.run_phases(ops_record)
    memory.check_order(raw["events"], matrix.MEMORY_WARMUP, matrix.MEMORY_OBSERVED)
    record = {
        **worker_identity(ctx, model_name),
        "kind": "memory_worker",
        "runtime": runtime_row,
        "numerics": flags,
        "checkpoint": state["load"],
        "schedule_sha256": state["schedule"]["schedule_sha256"],
        "batches": {
            "warmup": matrix.MEMORY_WARMUP,
            "observed": matrix.MEMORY_OBSERVED,
            "image_counts": (
                state["schedule"]["warmup_batch_image_counts"]
                + state["schedule"]["timed_batch_image_counts"]
            )[: matrix.MEMORY_WARMUP + matrix.MEMORY_OBSERVED],
        },
        "raw": raw,
        "derived": memory.derive(raw),
    }
    publish(ctx.directory / RECORD, record)
    return record


# ------------------------------------------------------------------ admission


def admission_worker(ctx, host=None):
    from ..training.corrected_experiment import _score
    from ..training.runtime import make_dataset, make_loader
    from .efficiency_admission import check_replay
    from .pruning_fit import capture

    host = host or Host()
    unit = ctx.unit
    model_name, seed = unit["model"], unit["seed"]
    device = configure(seed)
    ops = CudaOps(device)
    runtime_row, flags = admit_runtime(ctx, device, host.run)
    partition, verify = _partition(ctx, "validation")
    with classified(SourceFailure, "validation input verification"):
        for sample in partition.samples:
            verify(sample.tiff, "tiff", read_bytes=True)
    model, resolved, load = restore(ctx, model_name, seed, device, ops.synchronize)
    config = resolved.config
    phase = ctx.plan["registry"]["validation_phase"]
    with classified(SourceFailure, "validation scoring rows"):
        dataset = make_dataset(
            config,
            ctx.bundle / "OpenSARShip",
            ctx.bundle / "historical_archive",
            "validation",
        )
    _require(
        tuple(dataset.identifiers) == partition.identifiers,
        "Scoring rows differ from the verified validation partition",
        SourceFailure,
    )
    labels = tuple(dataset.label_at(i) for i in range(len(dataset)))
    binding = {
        "plan_sha256": ctx.plan_sha256,
        "unit": unit["id"],
        "model": model_name,
        "seed": seed,
        "checkpoint_sha256": load["checkpoint_sha256"],
        "state_sha256": load["state_sha256"],
    }
    replays = {}
    for name, schedule in matrix.ADMISSION_SCHEDULES.items():
        loader = make_loader(
            dataset,
            config,
            shuffle=False,
            seed=(config.execution.seed + 1) % 2**32,
            batch_size=schedule[0],
        )
        policy = config.execution_policy("validation")

        def score(receiver, loader=loader, policy=policy):
            return _score(receiver, loader, device, policy, labels)

        with (
            torch.autocast("cuda", enabled=False),
            torch.autocast("cpu", enabled=False),
        ):
            _, record = capture(model, score, dataset.identifiers, binding)
        check_replay(record, phase, schedule, binding)
        replays[name] = record
    record = {
        **worker_identity(ctx, model_name),
        "kind": "admission_worker",
        "runtime": runtime_row,
        "numerics": flags,
        "checkpoint": load,
        "binding": binding,
        **replays,
    }
    publish(ctx.directory / RECORD, record)
    return record


# ------------------------------------------------------------------ self-check


def self_check_worker(ctx, host=None):
    host = host or Host()
    device = configure(matrix.PILOT_SEED)
    ops = CudaOps(device)
    runtime_row, flags = admit_runtime(ctx, device, host.run)
    result = benchmark.cuda_self_check(
        torch, device, ops.synchronize, matrix.SELF_CHECK
    )
    record = {
        **worker_identity(ctx),
        "kind": "cuda_self_check",
        "runtime": runtime_row,
        "numerics": flags,
        "self_check": matrix.SELF_CHECK,
        "result": result,
    }
    publish(ctx.directory / RECORD, record)
    _require(
        result["passed"], f"CUDA timer self-check failed: {result}", SelfCheckFailure
    )
    return record


WORKERS = {
    "admission": admission_worker,
    "memory": memory_worker,
    "self-check": self_check_worker,
}


def run(root, sequence, roots, bundle, member=None):
    ctx = load_context(root, sequence, roots, bundle)
    kind = ctx.charge["kind"]
    if kind == "timing":
        return timing_worker(ctx, member)
    return WORKERS[kind](ctx)
