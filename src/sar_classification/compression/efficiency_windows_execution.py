"""Windows CPU worker bodies: oracle probes, admission replay, timing and memory.

Each worker runs in a fresh process launched by ``efficiency_worker --platform
windows`` after its CPU affinity is pinned to CPUs 0, 2, 4, 6 and after the thread
environment is set, before PyTorch is imported. Workers re-establish the Windows
runtime identity contract of their own configuration (1 or 4 intra-op threads),
restore exactly one registered model-seed and publish one sealed record into their
charged attempt directory. They never decide an outcome: the orchestrator and the
offline verification evaluate the records.

Startup paths (protocol: Windows campaign; oracle isolation):

* **oracle probe**: configuration, runtime record, contract, then the production
  oracle ``require_dynamic_numerics``. Its record holds the runtime record that a
  memory worker of the probed group must equal.
* **admission and timing**: configuration, runtime record, contract, the production
  oracle (FP32 too, as in the historical benchmark), then inputs and the model.
* **memory**: configuration, runtime record, contract and the probe binding, then
  M0. The oracle never runs in a memory worker. ``pre_m0_audit`` records every
  PyTorch operator dispatched before M0 and the worker requires that none ran.

The timed loop is the historical ``dynamic_benchmark._measure_batches`` without a
synchronize callback; the only addition is the ``timed(batch)`` wrapper that keeps a
reference to the final logits for the post-timing finite-logit check (the DGX
pattern). Model loading uses the historical ``benchmark_campaign._load_model`` for
FP32 and dynamic INT8 models and the restricted checkpoint resolver for the compact
C2-P25-W checkpoint; load time is recorded separately.

Every host observation is an injectable callable, so the logic is exercised on any
host with fakes. Mock-based tests do not qualify the real Windows path.
"""

import os
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from .._campaign_artifacts import record_sha256
from ..analysis.model_selection_spec import effective_template
from ..training.checkpoint_resolution import resolve_checkpoint
from . import dynamic_benchmark as benchmark
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_memory as memory
from . import efficiency_statistics as stats
from . import efficiency_windows_matrix as windows
from . import efficiency_windows_runtime as contract
from .combined_ledger import identity, publish, read
from .efficiency_execution import (
    RECORD,
    ContractFailure,
    SourceFailure,
    WorkerFailure,
    _partition,
    _require,
    classified,
)

EXIT_CODES = {"runtime_contract": 3, "self_check": 4, "source_identity": 5, "oracle": 6}
ORACLE = "dynamic_numerics.require_dynamic_numerics"
CLASSES = 3


class OracleFailure(WorkerFailure):
    category = "oracle"


# ------------------------------------------------------------------ host readers


def _environment():
    from .mixed_admission import _environment as read_environment

    return read_environment()


def _isa():
    return dict(torch.cpu.get_capabilities())


def _topology():
    from .benchmark_campaign import _topology as read_topology

    return read_topology()


def _system():
    from .benchmark_campaign import _system_memory

    return _system_memory()


def _oracle():
    from .dynamic_numerics import require_dynamic_numerics

    require_dynamic_numerics()


def _configure(threads):
    from .dynamic_pilot import configure_cpu

    configure_cpu(threads)


@dataclass
class WindowsHost:
    """Readers used inside a Windows worker (all injectable)."""

    configure: object = _configure
    environment: object = _environment
    hostname: object = platform.node
    isa: object = _isa
    topology: object = _topology
    power: object = benchmark._power
    counters: object = benchmark.windows_memory_counters
    system: object = _system
    oracle: object = _oracle
    clock: object = time.perf_counter_ns


# ------------------------------------------------------------------ context


@dataclass
class Context:
    root: Path
    charge: dict
    contract: dict
    plan: dict | None
    plan_sha256: str | None
    unit: dict | None
    threads: int
    directory: Path
    roots: dict
    bundle: Path


def load_context(root, sequence, roots, bundle):
    """Bind the worker to its sealed Windows charge, plan (or preflight) and unit."""
    root = Path(root)
    charge = read(ledger.charge_path(root, sequence))
    _require(
        charge.get("platform") == windows.PLATFORM,
        "Charge does not belong to the Windows campaign",
    )
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan = read(plan_path)
        plan_sha = identity(plan_path)["canonical_sha256"]
        expected = plan["runtime"]
        source = plan["measurement_source_sha256"]
    else:
        plan, plan_sha = None, None
        preflight = read(root / "preflight.json")
        expected = preflight["runtime"]
        source = preflight["measurement_source_sha256"]
    _require(charge["plan"] == plan_sha, "Charge is bound to a different plan")
    with classified(SourceFailure, "measurement source fingerprint"):
        observed = benchmark._measurement_source_digest(benchmark._REPO)
    _require(
        observed == source, "Measurement source differs from the plan", SourceFailure
    )
    unit = None
    if charge["kind"] in ledger.UNIT_KINDS:
        _require(plan is not None, "Unit workers require a published plan")
        unit = windows.units()[charge["unit"]]
        _require(unit["kind"] == charge["kind"], "Charge kind differs from its unit")
        threads = unit["threads"]
    else:
        _require(charge["kind"] == "probe", "Unknown Windows worker kind")
        threads = charge["threads"]
    _require(threads in windows.THREADS, "Unregistered thread configuration")
    directory = ledger.attempt_dir(root, charge)
    _require(directory.is_dir(), "Attempt directory is missing")
    return Context(
        root,
        charge,
        expected,
        plan,
        plan_sha,
        unit,
        threads,
        directory,
        {k: Path(v) for k, v in roots.items()},
        Path(bundle),
    )


# ------------------------------------------------------------------ runtime


def configure(threads, host):
    """Threads, interop 1, oneDNN engine, deterministic FP32 (before any kernel)."""
    with classified(ContractFailure, "runtime configuration"):
        _require(
            all(
                os.environ.get(k) == str(threads)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            f"Thread environment must be {threads} before import",
            ContractFailure,
        )
        host.configure(threads)


def require_power(ctx, host):
    """Power and scheme recheck; a change is technical (the parent waits for mains)."""
    observed = host.power()
    _require(
        contract.power_matches(ctx.contract, observed),
        "AC power or the fixed power plan changed",
    )
    return observed


def runtime_record(ctx, host):
    """The worker's full contract record for its configuration, read in-process."""
    require_power(ctx, host)
    with classified(ContractFailure, "runtime identity record"):
        record = contract.observation(
            host.environment(),
            host.hostname(),
            host.isa(),
            host.topology(),
            host.power(),
        )
        differences = contract.compare(
            record, ctx.contract["configurations"][str(ctx.threads)]
        )
    _require(
        not differences,
        f"Windows runtime identity contract failed: {differences}",
        ContractFailure,
    )
    return record


def run_oracle(host):
    """The production dynamic numerical oracle; any failure is blocking."""
    try:
        host.oracle()
    except WorkerFailure:
        raise
    except Exception as exc:
        raise OracleFailure(
            f"Production oracle failed: {type(exc).__name__}: {exc}"
        ) from exc
    return {"check": ORACLE, "passed": True}


def start(ctx, host, oracle):
    """Configuration, runtime record and contract, then (if required) the oracle."""
    configure(ctx.threads, host)
    record = runtime_record(ctx, host)
    return record, run_oracle(host) if oracle else None


@contextmanager
def operator_recorder():
    """Record every PyTorch operator dispatched inside the block."""
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    with Recorder():
        yield seen


def pre_m0_audit(ctx, host):
    """Run every pre-M0 step of a memory worker under the operator recorder.

    Steps: thread and determinism configuration with the quantized-engine
    selection, the runtime record (library versions, build and parallel
    information, git state, ISA, topology, power) and the contract comparison. No
    model, input or oracle kernel may run before M0.
    """
    with operator_recorder() as seen:
        record, _ = start(ctx, host, oracle=False)
    audit = {
        "steps": [
            "affinity pinned and thread environment set by the launcher before import",
            "configure_cpu: threads, interop 1, onednn engine, seed, FP32, determinism",
            "runtime record: environment, hostname, ISA, topology, power",
            "runtime identity contract comparison",
            "probe binding comparison",
        ],
        "dispatched_operators": list(seen),
        "oracle_in_process": False,
    }
    _require(not seen, f"Operators were dispatched before M0: {sorted(set(seen))}")
    return record, audit


def worker_identity(ctx, model=None, member=None):
    unit = ctx.unit or {}
    return {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "plan_sha256": ctx.plan_sha256,
        "charge_sequence": ctx.charge["sequence"],
        "charge_sha256": record_sha256(ctx.charge),
        "unit": ctx.charge.get("unit"),
        "probe": ctx.charge.get("probe"),
        "attempt": ctx.charge.get("attempt"),
        "member_index": member,
        "model": model,
        "seed": unit.get("seed"),
        "boundary": unit.get("boundary"),
        "workload": unit.get("workload"),
        "repetition": unit.get("repetition"),
        "batch_size": unit.get("batch_size"),
        "threads": ctx.threads,
        "interop_threads": windows.INTEROP_THREADS,
        "affinity": list(windows.AFFINITY),
        "reviewed_revision": ctx.plan["reviewed_revision"] if ctx.plan else None,
        "measurement_source_sha256": benchmark._measurement_source_digest(
            benchmark._REPO
        ),
        "pid": os.getpid(),
    }


# ------------------------------------------------------------------ models


def source_entry(ctx, model, seed):
    return ctx.plan["registry"]["sources"][f"{model}/{matrix.seed_key(seed)}"]


def load_model(ctx, model, seed, host):
    """Restore one registered model-seed; returns the eval model and its load record.

    File read, restricted deserialization, INT8 repacking and every identity check
    are source identity. The load time is a descriptive cold-start component.
    """
    from .benchmark_campaign import _load_model

    entry = source_entry(ctx, model, seed)
    start_ns = host.clock()
    with classified(SourceFailure, f"model restoration of {model} seed {seed}"):
        checkpoint = entry["checkpoint"]
        if entry["loader"] == "compact_checkpoint":
            run = ctx.roots[entry["location"]["root"]] / entry["location"]["run"]
            resolved = resolve_checkpoint(
                run,
                expected_mode="corrected",
                tensors=True,
                recorded_hashes=checkpoint["fitting_artifact_sha256"],
                verify_predictions=False,
            )
            _require(
                resolved.sha256 == checkpoint["sha256"]
                and resolved.epoch == checkpoint["epoch"]
                and resolved.serialized_size_bytes
                == checkpoint["serialized_size_bytes"]
                and resolved.dtype == torch.float32
                and record_sha256(effective_template(resolved.config))
                == checkpoint["config_canonical_sha256"],
                f"Restored {model} seed {seed} differs from its registered identity",
                SourceFailure,
            )
            module = resolved.model
        else:
            _require(
                Path(checkpoint["path"])
                .resolve()
                .is_relative_to(ctx.roots["fitting"].resolve()),
                f"Registered {model} seed {seed} checkpoint is outside the fitting root",
                SourceFailure,
            )
            if entry["loader"] == "fp32_checkpoint":
                archive = {
                    "path": checkpoint["path"],
                    "read_path": checkpoint["path"],
                    "bytes": checkpoint["serialized_size_bytes"],
                    "sha256": checkpoint["sha256"],
                }
            else:
                _require(
                    entry["loader"] == "dynamic_archive", "Unknown registered loader"
                )
                archive = entry["archive"]
            module = _load_model(checkpoint, archive, model)
        loaded = host.clock()
        wanted = entry["tensor_state_sha256"]
        state = None
        if wanted is not None:
            from .structured_pruning import state_digest

            state = state_digest(module.state_dict())
            _require(
                state == wanted,
                f"Restored {model} seed {seed} tensors differ from the registry",
                SourceFailure,
            )
        digested = host.clock()
    module = module.eval()
    return module, {
        "loader": entry["loader"],
        "checkpoint_sha256": checkpoint["sha256"],
        "archive_sha256": (entry["archive"] or {}).get("sha256"),
        "bytes": entry["bytes"],
        "state_sha256": state,
        "load_ns": {
            "read_deserialize_validate_repack": loaded - start_ns,
            "state_fingerprint": digested - loaded,
            "total": digested - start_ns,
        },
        "load_scope": (
            "Descriptive cold-start component: file read, restricted "
            "deserialization, validation, INT8 repacking and state fingerprint; "
            "not inference latency"
        ),
    }


# ------------------------------------------------------------------ inputs


def prepared_batches(ctx, boundary):
    """Historical batch preparation for one workload (``_prepare_batches``).

    W-MO materializes the verified validation rows; W-E2E verifies and reads every
    fitting TIFF (warming the OS file cache) and returns path tuples and the
    historical channel-1 collate function.
    """
    from .benchmark_campaign import _prepare_batches
    from .efficiency_execution import _check_workload

    mode = windows.BOUNDARIES[boundary]
    phase = "validation" if mode == "model_only" else "fitting"
    partition, verify = _partition(ctx, phase)
    planned = _check_workload(ctx, partition, mode)
    with classified(SourceFailure, f"{phase} input verification"):
        if mode == "preprocessing_inclusive":
            for sample in partition.samples:
                verify(sample.tiff, "tiff", read_bytes=True)
        batches, collate = _prepare_batches(
            torch, partition, verify, ctx.bundle, mode, planned
        )
    return batches, collate, planned


def boundary_forward(model, collate):
    """The timed callable, built by the statements of the historical worker.

    The two statements after the import are those of ``benchmark_campaign._worker``
    at ``04ad82e``; condition 5 compares them as ASTs (``timed_callable``).
    """
    from .dynamic_pilot import logits_forward

    forward = logits_forward(model)
    if collate is not None:
        model_forward = forward

        def forward(paths):
            return model_forward(collate(paths))

    return forward


# ------------------------------------------------------------------ probe


def probe_worker(ctx, host=None):
    host = host or WindowsHost()
    configure(ctx.threads, host)
    record = runtime_record(ctx, host)
    body = {
        **worker_identity(ctx),
        "kind": "oracle_probe",
        "group": ctx.charge["group"],
        "runtime": record,
        "runtime_sha256": record_sha256(record),
    }
    try:
        body["oracle"] = run_oracle(host)
    except OracleFailure as exc:
        body["oracle"] = {"check": ORACLE, "passed": False, "error": str(exc)}
        publish(ctx.directory / RECORD, body)
        raise
    publish(ctx.directory / RECORD, body)
    return body


def probe_binding(ctx, probe_sequence, runtime_row):
    """The memory worker's group probe: same invocation and group, passed, same runtime."""
    _require(probe_sequence is not None, "Memory workers require a group probe")
    charge = read(ledger.charge_path(ctx.root, probe_sequence))
    unit = ctx.unit
    ok = (
        charge["kind"] == "probe"
        and charge.get("platform") == windows.PLATFORM
        and charge["invocation"] == ctx.charge["invocation"]
        and charge["group"] == unit["group"]
        and charge["threads"] == unit["threads"]
        and charge["plan"] == ctx.plan_sha256
    )
    _require(ok, "Group probe charge differs from this memory worker", ContractFailure)
    path = ledger.attempt_dir(ctx.root, charge) / RECORD
    _require(path.exists(), "Group probe record is missing", ContractFailure)
    probe = read(path)
    _require(
        probe["oracle"]["passed"] is True
        and probe["charge_sequence"] == probe_sequence,
        "Group probe did not pass the production oracle",
        ContractFailure,
    )
    _require(
        probe["runtime"] == runtime_row,
        "Memory worker runtime record differs from its group probe",
        ContractFailure,
    )
    return {
        "probe_sequence": probe_sequence,
        "probe": charge["probe"],
        "record_sha256": identity(path)["canonical_sha256"],
        "runtime_sha256": probe["runtime_sha256"],
    }


# ------------------------------------------------------------------ admission


def admission_worker(ctx, host=None):
    from .efficiency_admission import check_replay
    from .static_pilot import _score_with_logits

    host = host or WindowsHost()
    unit = ctx.unit
    model_name, seed = unit["model"], unit["seed"]
    runtime_row, oracle = start(ctx, host, oracle=True)
    partition, verify = _partition(ctx, "validation")
    with classified(SourceFailure, "validation input verification"):
        materialized = partition.materialize(verify)
    _require(
        materialized.record["ordered_rows_sha256"]
        == ctx.plan["registry"]["workloads"]["model_only"][
            "ordered_preprocessed_fp32_sha256"
        ],
        "Materialized FP32 rows differ from the archived validation tensors",
        SourceFailure,
    )
    model, load = load_model(ctx, model_name, seed, host)
    labels = tuple(materialized.labels)
    dataset = TensorDataset(
        materialized.images, torch.tensor(labels, dtype=torch.long, device="cpu")
    )
    binding = {
        "plan_sha256": ctx.plan_sha256,
        "unit": unit["id"],
        "model": model_name,
        "seed": seed,
        "threads": unit["threads"],
        "checkpoint_sha256": load["checkpoint_sha256"],
        "archive_sha256": load["archive_sha256"],
        "state_sha256": load["state_sha256"],
    }
    phase = ctx.plan["registry"]["validation_phase"]
    replays, power = {}, {}
    for name, schedule in matrix.ADMISSION_SCHEDULES.items():
        # AC power and the fixed scheme immediately before and after each
        # schedule; a change is a technical failure under the retry cap.
        before = require_power(ctx, host)
        with (
            torch.device("cpu"),
            torch.autocast("cpu", enabled=False),
            torch.inference_mode(),
        ):
            metrics, scored = _score_with_logits(model, dataset, labels, schedule[0])
        power[name] = {"before": before, "after": require_power(ctx, host)}
        record = {
            "binding": binding,
            "identifiers": list(partition.identifiers),
            "targets": list(labels),
            "predictions": scored["predictions"],
            "metrics": metrics,
            "batch_sizes": scored["batch_schedule"],
            "logits": scored["logits"],
            "fp32_logits_sha256": scored["fp32_logits_sha256"],
        }
        check_replay(record, phase, schedule, binding)
        replays[name] = record
    body = {
        **worker_identity(ctx, model_name),
        "kind": "admission_worker",
        "runtime": runtime_row,
        "oracle": oracle,
        "checkpoint": load,
        "binding": binding,
        "power": power,
        **replays,
    }
    publish(ctx.directory / RECORD, body)
    return body


# ------------------------------------------------------------------ timing


def check_logits(output, size):
    _require(
        isinstance(output, torch.Tensor)
        and tuple(output.shape) == (size, CLASSES)
        and bool(torch.isfinite(output).all()),
        "Final logits are not finite with shape (B, 3)",
    )


def time_cell(ctx, host, forward, batches, scheduled):
    """One B cell: power around the historical timed loop, exact summaries.

    ``forward`` (the historical callable) goes to the timer directly, with no
    wrapper. The frozen protocol requires the final logits to be finite with shape
    (B, 3): the timer's opt-in ``final_output`` keeps only the last timed output,
    stored after its duration is read, and it is checked here, outside the timer.
    No forward pass is added and no earlier output is retained.
    """
    power_before = require_power(ctx, host)
    memory_before = host.system()
    counts = (
        scheduled["warmup_batch_image_counts"] + scheduled["timed_batch_image_counts"]
    )
    final = []
    cell = benchmark._measure_batches(
        torch, forward, batches, counts, record_counts=True, final_output=final
    )
    _require(len(final) == 1, "The timer did not capture the final timed output")
    logits = final.pop()
    check_logits(logits, scheduled["timed_batch_image_counts"][-1])
    exact = stats.exact_summary(cell["raw_duration_ns"], cell["processed_images"])
    cell.update(stats.presentation(exact))
    cell.update(
        schedule_sha256=scheduled["schedule_sha256"],
        final_logits={
            "shape": list(logits.shape),
            "finite": True,
            "capture": windows.FINAL_LOGIT_CAPTURE,
        },
        power_before=power_before,
        memory_before=memory_before,
    )
    cell["power_after"] = require_power(ctx, host)
    cell["memory_after"] = host.system()
    return cell


def timing_worker(ctx, member, host=None):
    host = host or WindowsHost()
    unit = ctx.unit
    _require(member is not None and 0 <= member < len(unit["members"]), "Bad member")
    model_name, seed = unit["members"][member], unit["seed"]
    runtime_row, oracle = start(ctx, host, oracle=True)
    batches, collate, planned = prepared_batches(ctx, unit["boundary"])
    model, load = load_model(ctx, model_name, seed, host)
    forward = boundary_forward(model, collate)
    cells = {}
    with torch.device("cpu"), torch.autocast(device_type="cpu", enabled=False):
        # Sealed records sort keys; the frozen order 1, 8, 32 comes from the matrix.
        for position, size in enumerate(map(str, matrix.BATCH_SIZES)):
            cells[size] = time_cell(
                ctx, host, forward, batches[size], planned["schedules"][size]
            )
            cells[size]["position"] = position
    body = {
        **worker_identity(ctx, model_name, member),
        "kind": "timing_worker",
        "family": unit["family"],
        "timer": "perf_counter_ns host wall clock around each forward; "
        "dynamic_benchmark._measure_batches without a synchronize callback",
        "runtime": runtime_row,
        "oracle": oracle,
        "checkpoint": load,
        "cells": cells,
    }
    publish(ctx.directory / f"member-{member}.json", body)
    return body


# ------------------------------------------------------------------ memory


def memory_worker(ctx, probe=None, host=None):
    host = host or WindowsHost()
    unit = ctx.unit
    model_name, seed, boundary = unit["model"], unit["seed"], unit["boundary"]
    size = str(unit["batch_size"])
    runtime_row, audit = pre_m0_audit(ctx, host)
    binding = probe_binding(ctx, probe, runtime_row)
    state = {}

    def inputs():
        batches, collate, planned = prepared_batches(ctx, boundary)
        state["batches"] = batches[size]
        state["collate"] = collate
        state["schedule"] = planned["schedules"][size]

    def load():
        model, record = load_model(ctx, model_name, seed, host)
        state["load"] = record
        state["forward"] = boundary_forward(model, state["collate"])

    def batch(index):
        # The output is returned so that the final observed output stays
        # referenced until M4 has been read (protocol: before any deallocation).
        with torch.inference_mode():
            return state["forward"](state["batches"][index])

    def pair():
        counters = host.counters()
        return counters["working_set_bytes"], counters["private_bytes"]

    ops = memory.MemoryOperations(
        inputs=inputs,
        load=load,
        warmup_batch=batch,
        observed_batch=lambda i: batch(matrix.MEMORY_WARMUP + i),
        synchronize=lambda: None,
        host=host.counters,
        rss=pair,
        reset_hwm=lambda: False,
        system=host.system,
        warmup=matrix.MEMORY_WARMUP,
        observed=matrix.MEMORY_OBSERVED,
    )
    # AC power and the fixed scheme immediately before M0 and after the workload
    # (after M4 is read and the sampler stops): outside every phase boundary.
    # A change is a technical failure under the retry cap.
    power_before = require_power(ctx, host)
    with torch.device("cpu"), torch.autocast(device_type="cpu", enabled=False):
        raw = memory.run_phases(
            ops,
            sampler_type=memory.PairPhaseSampler,
            summarize=memory.summarize_pair_samples,
        )
    power_after = require_power(ctx, host)
    memory.check_order(raw["events"], matrix.MEMORY_WARMUP, matrix.MEMORY_OBSERVED)
    body = {
        **worker_identity(ctx, model_name),
        "kind": "memory_worker",
        "group": unit["group"],
        "runtime": runtime_row,
        "pre_m0_audit": audit,
        "probe_binding": binding,
        "power": {"before_workload": power_before, "after_workload": power_after},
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
        "derived": memory.derive_windows(raw),
    }
    publish(ctx.directory / RECORD, body)
    return body


def run(root, sequence, roots, bundle, member=None, probe=None, host=None):
    ctx = load_context(root, sequence, roots, bundle)
    kind = ctx.charge["kind"]
    if kind == "probe":
        return probe_worker(ctx, host)
    if kind == "admission":
        return admission_worker(ctx, host)
    if kind == "timing":
        return timing_worker(ctx, member, host)
    return memory_worker(ctx, probe, host)
