"""Windows worker bodies run in-process on synthetic tensors and untrained models.

The real ``efficiency_windows_execution`` code runs for oracle probes, timing
triplets and memory workers: runtime configuration and contract, the oracle, the
pre-M0 operator audit, the historical timed loop with exact summaries, the
finite-logit check, and memory phases M0-M4 with the 1 ms working-set sampler.
Only host readers, model restoration and input preparation are replaced: tiny
untrained ``nn.Linear`` models and random tensors that follow the plan's
schedules. No registered checkpoint, image or TIFF is read. The records are judged
by the unchanged aggregate validators and by offline ``verify --pilot``. Admission
uses the synthetic records of the campaign test, because an untrained model cannot
reproduce the registered predictions.

Process memory counters: on Windows the memory workers read the real
``PROCESS_MEMORY_COUNTERS_EX`` of the test process through the production
``windows_memory_counters``. Elsewhere that reader does not exist (it calls
``ctypes.windll``), so ``worker_host`` injects ``SimulatedWindowsCounters``:
deterministic values with the same four fields. The memory worker body, sampler,
phase order, power checks, retries and offline validators still run unchanged;
only the counter values are simulated, and ``counter_source()`` names the source.
"""

import itertools
import struct
import subprocess
import sys
import traceback
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import pytest
import torch
from test_efficiency_windows_campaign import (
    HOSTNAME,
    ISA,
    OPERATOR,
    POWER,
    FakeWorkers,
    cli,
    environment,
    history_patch,
    make_host,
    plan_campaign,
    topology,
)
from torch import nn

from sar_classification.compression import benchmark_campaign
from sar_classification.compression import efficiency_ledger as ledger
from sar_classification.compression import efficiency_matrix as matrix
from sar_classification.compression import efficiency_memory as memory
from sar_classification.compression import efficiency_windows_aggregate as aggregate
from sar_classification.compression import efficiency_windows_execution as execution
from sar_classification.compression import efficiency_windows_import as history
from sar_classification.compression import efficiency_windows_matrix as windows
from sar_classification.compression.combined_ledger import read
from sar_classification.compression.efficiency_execution import WorkerFailure
from sar_classification.compression.efficiency_worker import (
    WINDOWS_EXIT_CODES,
    category,
)

SYSTEM = {
    "total_physical_bytes": 16 * 2**30,
    "available_physical_bytes": 8 * 2**30,
    "memory_load_percent": 50,
}


#: True: the real Windows process counters; False: ``SimulatedWindowsCounters``.
NATIVE_COUNTERS = sys.platform == "win32"


class SimulatedWindowsCounters:
    """Deterministic stand-in for ``windows_memory_counters`` off Windows.

    Not process memory. Every call returns the next point of a fixed ramp with the
    production schema (``working_set_bytes``, ``private_bytes``,
    ``peak_working_set_bytes``, ``peak_pagefile_bytes``): point values grow by
    ``STEP`` per reading and the lifetime high-water marks equal them, so the
    peaks never fall below a sampled value, as on Windows. The values are odd, so
    they can never equal the page-granular real counters. The call index is drawn
    atomically, because the 1 ms sampler thread reads concurrently.
    """

    WORKING_SET = 64 * 2**20 + 1
    PRIVATE = 48 * 2**20 + 1
    STEP = 4096

    def __init__(self):
        self.calls = itertools.count()

    def __call__(self):
        n = next(self.calls)
        working_set = self.WORKING_SET + self.STEP * n
        private = self.PRIVATE + self.STEP * n
        return {
            "working_set_bytes": working_set,
            "private_bytes": private,
            "peak_working_set_bytes": working_set,
            "peak_pagefile_bytes": private,
        }

    @classmethod
    def produced(cls, working_set, private):
        """Whether a (working set, private) pair lies on the simulated ramp."""
        n, rest = divmod(working_set - cls.WORKING_SET, cls.STEP)
        return n >= 0 and rest == 0 and private == cls.PRIVATE + cls.STEP * n


def counter_source():
    return (
        "real Windows PROCESS_MEMORY_COUNTERS_EX (windows_memory_counters)"
        if NATIVE_COUNTERS
        else "simulated deterministic counters (SimulatedWindowsCounters)"
    )


def worker_host(threads, **overrides):
    readers = {
        "configure": lambda t: None,
        "environment": lambda: environment(threads),
        "hostname": lambda: HOSTNAME,
        "isa": lambda: ISA,
        "topology": topology,
        "power": lambda: dict(POWER),
        "system": lambda: dict(SYSTEM),
        "oracle": lambda: None,
    }
    if not NATIVE_COUNTERS:
        # The production default (the native reader) stays in place on Windows.
        readers["counters"] = SimulatedWindowsCounters()
    readers.update(overrides)
    return execution.WindowsHost(**readers)


def worker_failures(workers):
    """In-process worker exceptions, for assertion messages."""
    lines = [f"counters: {counter_source()}"]
    for kind, name, member, text in workers.failures:
        lines.append(f"--- {kind} {name} member={member}\n{text}")
    return "\n".join(lines)


def tiny_model(model, seed):
    torch.manual_seed(seed * 7 + len(model))
    return nn.Sequential(nn.Flatten(), nn.Linear(4, 3)).eval()


def fake_load_model(ctx, model, seed, host):
    entry = execution.source_entry(ctx, model, seed)
    start = host.clock()
    module = tiny_model(model, seed)
    end = host.clock()
    return module, {
        "loader": entry["loader"],
        "checkpoint_sha256": entry["checkpoint"]["sha256"],
        "archive_sha256": (entry["archive"] or {}).get("sha256"),
        "bytes": entry["bytes"],
        "state_sha256": entry["tensor_state_sha256"],
        "load_ns": {"total": end - start},
        "load_scope": "synthetic untrained model",
    }


def fake_prepared_batches(ctx, boundary):
    mode = windows.BOUNDARIES[boundary]
    planned = ctx.plan["registry"]["workloads"][mode]
    batches = {}
    for size, scheduled in planned["schedules"].items():
        counts = (
            scheduled["warmup_batch_image_counts"]
            + scheduled["timed_batch_image_counts"]
        )
        if mode == "model_only":
            batches[size] = [torch.randn(c, 1, 2, 2) for c in counts]
        else:
            batches[size] = [tuple(f"tiff-{i}" for i in range(c)) for c in counts]
    collate = (
        None
        if mode == "model_only"
        else (lambda paths: torch.rand(len(paths), 1, 2, 2))
    )
    return batches, collate, planned


class InProcessWorkers(FakeWorkers):
    """Runs the real Windows worker bodies in-process for probes, timing and memory."""

    def __init__(self, kinds=("probe", "timing", "memory"), **overrides):
        super().__init__()
        self.kinds = kinds
        self.overrides = overrides
        self.real = []
        self.failures = []

    def __call__(self, command, log, lock, env):
        args = dict(zip(command[3::2], command[4::2], strict=False))
        root = Path(args["--root"])
        charge = read(ledger.charge_path(root, int(args["--charge"])))
        if charge["kind"] not in self.kinds:
            return super().__call__(command, log, lock, env)
        member = int(args["--member"]) if "--member" in args else None
        probe = int(args["--probe"]) if "--probe" in args else None
        threads = (
            charge["threads"]
            if charge["kind"] == "probe"
            else windows.units()[charge["unit"]]["threads"]
        )
        self.launches.append(
            (charge["kind"], charge.get("unit") or charge["probe"], member)
        )
        log.write_text("in-process worker\n", encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                mp.setenv(name, env[name])
            try:
                execution.run(
                    root,
                    charge["sequence"],
                    {},
                    root,
                    member,
                    probe,
                    host=worker_host(threads, **self.overrides),
                )
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    raise
                # A real worker's traceback reaches its log through stderr; keep
                # it here so that an unexpected failure is visible in assertions.
                self.failures.append(
                    (
                        charge["kind"],
                        charge.get("unit") or charge["probe"],
                        member,
                        "".join(traceback.format_exception(exc)),
                    )
                )
                return WINDOWS_EXIT_CODES.get(category(exc), 1)
        self.real.append(charge["kind"])
        return 0


@contextmanager
def synthetic_models():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(execution, "load_model", fake_load_model)
        mp.setattr(execution, "prepared_batches", fake_prepared_batches)
        yield


@pytest.fixture(scope="module")
def piloted(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("inprocess")
    workers = InProcessWorkers()
    host = make_host(tmp_path, workers)
    try:
        with history_patch(False), synthetic_models():
            root = plan_campaign(tmp_path, host)
            admitted = cli(tmp_path, host, "admit", "--operator", OPERATOR)
            piloted = cli(tmp_path, host, "pilot", "--operator", OPERATOR)
            verified = cli(
                tmp_path, host, "verify", "--pilot", "--no-condition-recompute"
            )
    except Exception as exc:
        raise AssertionError(
            f"Pilot through real worker bodies failed: {type(exc).__name__}: {exc}\n"
            + worker_failures(workers)
        ) from exc
    return {
        "root": root,
        "workers": workers,
        "admitted": admitted,
        "piloted": piloted,
        "verified": verified,
    }


# ------------------------------------------------------------------ pilot through real worker bodies


def test_real_worker_bodies_complete_and_verify_the_pilot(piloted):
    workers = piloted["workers"]
    for stage in ("admitted", "piloted", "verified"):
        assert "stopped" not in piloted[stage], (
            f"{stage}: {piloted[stage]}\n{worker_failures(workers)}"
        )
    assert not workers.failures, worker_failures(workers)
    kinds = workers.real
    assert kinds.count("timing") == 36
    assert kinds.count("memory") == 60
    # 2 probes for each of the plan, admit and pilot invocations, 4 group probes,
    # plus the 2 of the standalone self-check.
    assert kinds.count("probe") == 2 * 4 + 4
    scan = ledger.scan(piloted["root"])
    assert scan["totals"]["timed_batches"] == 12 * 9 * 100
    assert scan["totals"]["memory_group_probes"] == 4


def test_timing_records_hold_the_historical_loop_and_exact_summaries(piloted):
    _, _, _, _, _, completed = aggregate.collect(piloted["root"])
    block = windows.timing_blocks((57,))[0]
    records = completed[block["id"]]["records"]
    assert sorted(records) == ["member-0.json", "member-1.json", "member-2.json"]
    for index, model in enumerate(block["members"]):
        record = records[f"member-{index}.json"]
        assert record["model"] == model and record["oracle"]["passed"] is True
        assert "without a synchronize" in record["timer"]
        for size, cell in record["cells"].items():
            assert len(cell["raw_duration_ns"]) == 100
            assert all(isinstance(v, int) and v > 0 for v in cell["raw_duration_ns"])
            assert cell["final_logits"]["finite"] is True
            assert cell["final_logits"]["shape"][1] == 3
            assert cell["memory_before"] == SYSTEM and cell["power_after"] == POWER
            assert cell["position"] == [1, 8, 32].index(int(size))


def test_memory_records_hold_working_set_samples(piloted):
    _, _, scan, _, _, completed = aggregate.collect(piloted["root"])
    unit = windows.memory_units((57,))[0]
    record = completed[unit["id"]]["records"]["record.json"]
    assert record["pre_m0_audit"]["dispatched_operators"] == []
    assert record["pre_m0_audit"]["oracle_in_process"] is False
    assert "oracle" not in record
    raw = record["raw"]
    assert raw["sampler_interval_s"] == 0.001
    opened = [row[1] for row in raw["sampler_log"] if row[0] == "open"]
    assert opened == ["loading", "warmup", "observation"]
    # Tiny synthetic phases can end before the first reading; the samples that do
    # exist carry (working set, private) counters: the real process counters on
    # Windows, the simulated ramp elsewhere (never a mixture of the two).
    samples = [row for row in raw["sampler_log"] if row[0] == "sample"]
    assert all(row[1] in opened and row[2] > 0 and row[3] > 0 for row in samples)
    points = [record["raw"]["points"][k]["host"] for k in memory.PHASES]
    pairs = [(p["working_set_bytes"], p["private_bytes"]) for p in points]
    pairs += [(row[2], row[3]) for row in samples]
    simulated = [SimulatedWindowsCounters.produced(*pair) for pair in pairs]
    assert all(simulated) if not NATIVE_COUNTERS else not any(simulated), (
        counter_source()
    )
    derived = record["derived"]
    assert derived["primary_metric"]["name"] == "observation-phase peak working set"
    assert derived["primary_metric"]["bytes"] > 0
    probes = aggregate.probe_index(scan)
    probe = probes[record["probe_binding"]["probe_sequence"]]
    assert probe["charge"]["group"] == unit["group"]


# ------------------------------------------------------------------ refusal inside real worker bodies


def pilot_with(tmp_path, workers):
    host = make_host(tmp_path, workers)
    try:
        with history_patch(False), synthetic_models():
            root = plan_campaign(tmp_path, host)
            cli(tmp_path, host, "admit", "--operator", OPERATOR)
            return root, cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    except Exception as exc:
        raise AssertionError(
            f"Pilot failed: {type(exc).__name__}: {exc}\n" + worker_failures(workers)
        ) from exc


def test_oracle_failure_in_real_probe_blocks_with_exit_six(tmp_path):
    def broken():
        raise AssertionError("synthetic numerical mismatch")

    workers = InProcessWorkers(kinds=("probe",), oracle=broken)
    host = make_host(tmp_path, workers)
    with history_patch(False):
        result = cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            "b" * 40,
        )
    assert result["stopped"] == "Blocked"
    root = tmp_path / "out" / "windows-001"
    scan = ledger.scan(root)
    assert scan["probes"][0]["category"] == "oracle"
    record = read(ledger.attempt_dir(root, scan["probes"][0]["charge"]) / "record.json")
    assert record["oracle"]["passed"] is False


def test_real_runtime_contract_difference_blocks(tmp_path):
    def other_torch():
        env = environment(4)
        env["torch"] = "2.99.0+cpu"
        return env

    workers = InProcessWorkers(kinds=("probe",), environment=other_torch)
    host = make_host(tmp_path, workers)
    with history_patch(False):
        result = cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            "b" * 40,
        )
    assert result["stopped"] == "Blocked"
    scan = ledger.scan(tmp_path / "out" / "windows-001")
    assert {p["category"] for p in scan["probes"] if p["status"] == "failed"} == {
        "runtime_contract"
    }


# ------------------------------------------------------------------ direct unit checks


class Ctx:
    def __init__(self, threads=4):
        from test_efficiency_windows_campaign import expected_contract

        self.contract = expected_contract()
        self.threads = threads


def test_configure_requires_the_thread_environment(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    with pytest.raises(WorkerFailure) as caught:
        execution.configure(4, worker_host(4))
    assert caught.value.category == "runtime_contract"


def test_runtime_record_passes_and_power_change_is_technical():
    ctx = Ctx(4)
    record = execution.runtime_record(ctx, worker_host(4))
    assert record["hostname"] == HOSTNAME
    battery = worker_host(4, power=lambda: {**POWER, "ac_online": False})
    with pytest.raises(WorkerFailure) as caught:
        execution.runtime_record(ctx, battery)
    assert caught.value.category == "technical"
    wrong = worker_host(1)
    with pytest.raises(WorkerFailure) as caught:
        execution.runtime_record(ctx, wrong)
    assert caught.value.category == "runtime_contract"


def test_oracle_exceptions_are_blocking():
    assert execution.run_oracle(worker_host(4))["passed"] is True

    def fails():
        raise RuntimeError("bad")

    with pytest.raises(execution.OracleFailure) as caught:
        execution.run_oracle(worker_host(4, oracle=fails))
    assert caught.value.category == "oracle"
    assert WINDOWS_EXIT_CODES[caught.value.category] == 6


def test_operator_recorder_sees_dispatch_and_pre_m0_audit_rejects_it(monkeypatch):
    with execution.operator_recorder() as seen:
        torch.ones(2) + 1
    assert seen
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    ctx = Ctx(4)
    _record, audit = execution.pre_m0_audit(ctx, worker_host(4))
    assert audit["dispatched_operators"] == []
    noisy = worker_host(4, configure=lambda t: torch.zeros(1).add_(1))
    with pytest.raises(WorkerFailure, match="dispatched before M0"):
        execution.pre_m0_audit(ctx, noisy)


AUDIT = """
import json, sys, traceback
from sar_classification.compression import efficiency_windows_execution as execution
import torch
readers = {
    "_configure": lambda: execution._configure(int(sys.argv[1])),
    "_environment": execution._environment,
    "_isa": execution._isa,
    "_topology": execution._topology,
}
results = {}
for name in sys.argv[2].split(","):
    with execution.operator_recorder() as seen:
        try:
            readers[name]()
            error = None
        except Exception:
            error = traceback.format_exc()
    results[name] = {"dispatched": list(seen), "error": error}
probe = []
with execution.operator_recorder() as probe:
    torch.ones(2) + 1
print(json.dumps({"readers": results, "probe": len(probe),
                  "threads": torch.get_num_threads(),
                  "interop": torch.get_num_interop_threads()}))
"""

#: Pre-M0 steps that run on any CPU host: the real ``configure_cpu`` (threads,
#: interop, oneDNN engine, determinism) and the environment and ISA readers.
PORTABLE_READERS = ("_configure", "_environment", "_isa")
#: Windows only: the topology reader calls GetLogicalProcessorInformationEx
#: through ``ctypes.WinDLL``, which does not exist on other platforms.
WINDOWS_READERS = ("_topology",)


@cache
def pre_m0_audit_run(threads):
    """One fresh process per thread count; each reader under its own recorder."""
    import json
    import os

    readers = PORTABLE_READERS + (WINDOWS_READERS if sys.platform == "win32" else ())
    src = Path(execution.__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": str(src),
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
    }
    result = subprocess.run(
        [sys.executable, "-c", AUDIT, str(threads), ",".join(readers)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"audit process exited {result.returncode}\nstderr:\n{result.stderr}"
    )
    return json.loads(result.stdout.strip().splitlines()[-1]), result.stderr


def require_silent_readers(threads, names):
    body, stderr = pre_m0_audit_run(threads)
    for name in names:
        row = body["readers"][name]
        assert row["error"] is None, f"{name} failed:\n{row['error']}\n{stderr}"
        assert row["dispatched"] == [], f"{name} dispatched {row['dispatched']}"
    return body


@pytest.mark.parametrize("threads", [1, 4])
def test_pre_m0_cpu_configuration_dispatches_no_operator(threads):
    """In a fresh process, the real ``configure_cpu`` and the portable runtime
    readers run no PyTorch operator, while the recorder does see an ordinary
    tensor operation."""
    body = require_silent_readers(threads, PORTABLE_READERS)
    assert body["probe"] > 0
    assert body["threads"] == threads and body["interop"] == 1


#: The exact refusals of the production topology reader (``benchmark_campaign``).
#: The first is the registered-affinity contract: logical CPUs 0, 2, 4 and 6 must
#: sit on four distinct physical cores. Hardware that cannot satisfy it, such as a
#: small hosted CI runner, is refused by design, so the test must expect that.
TOPOLOGY_REFUSAL = (
    "Windows topology does not place the four requested logical CPUs on distinct cores"
)
SINGLE_GROUP_REFUSAL = "Campaign requires a single Windows processor group"
REGISTERED_CPUS = frozenset(benchmark_campaign._CORES)


def parse_core_records(data, mask_format="<QH6x"):
    """Per-core records from a GetLogicalProcessorInformationEx(RelationProcessorCore)
    buffer. This is deliberately not the production reader: it supplies the
    independent evidence from which the expected outcome is derived."""
    stride = struct.calcsize(mask_format)
    offset, cores = 0, []
    while offset < len(data):
        assert offset + 32 <= len(data), "truncated core record"
        relation, size, _flags, efficiency = struct.unpack_from("<IIBB", data, offset)
        (groups,) = struct.unpack_from("<H", data, offset + 30)
        assert relation == 0 and groups and size >= 32 + stride * groups
        assert offset + size <= len(data), "truncated core record"
        for index in range(groups):
            mask, group = struct.unpack_from(
                mask_format, data, offset + 32 + stride * index
            )
            cpus = frozenset(i for i in range(mask.bit_length()) if mask >> i & 1)
            cores.append(
                {"group": group, "logical_cpus": cpus, "efficiency_class": efficiency}
            )
        offset += size
    assert offset == len(data)
    return cores


def read_native_core_records():
    """The topology of this Windows host, read independently of the production code."""
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetLogicalProcessorInformationEx
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    length = ctypes.c_ulong()
    query(0, None, ctypes.byref(length))  # sizing call: fails by design
    data = ctypes.create_string_buffer(length.value)
    assert query(0, data, ctypes.byref(length)), ctypes.WinError(
        ctypes.get_last_error()
    )
    mask_format = "<QH6x" if ctypes.sizeof(ctypes.c_size_t) == 8 else "<IH6x"
    return parse_core_records(data.raw[: length.value], mask_format)


def expected_topology_refusal(cores, required=REGISTERED_CPUS):
    """None when the topology satisfies the contract, else the exact refusal."""
    if any(core["group"] != 0 for core in cores):
        return SINGLE_GROUP_REFUSAL
    selected = [core for core in cores if core["logical_cpus"] & required]
    if len(selected) == len(required) and all(
        len(core["logical_cpus"] & required) == 1 for core in selected
    ):
        return None
    return TOPOLOGY_REFUSAL


def check_topology_row(row, expected):
    """Judge the audit's row for the production topology reader.

    No PyTorch operator may be dispatched on either path. A topology that meets the
    contract must be read without error. One that does not must be refused with
    exactly the expected ValueError, so any other failure still fails the test."""
    assert row["dispatched"] == [], f"_topology dispatched {row['dispatched']}"
    error = row["error"]
    if expected is None:
        assert error is None, f"a compatible topology was refused:\n{error}"
        return
    assert error is not None, (
        "the reader accepted a topology that violates the contract"
    )
    last_line = error.strip().splitlines()[-1]
    assert last_line == f"ValueError: {expected}", f"unexpected failure:\n{error}"


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="the topology reader uses GetLogicalProcessorInformationEx (Windows)",
)
@pytest.mark.parametrize("threads", [1, 4])
def test_pre_m0_windows_topology_reader_dispatches_no_operator(threads):
    """The native Windows topology reader, after the real configuration in the
    same fresh process, runs no PyTorch operator either, whether it reads the
    topology (hardware meeting the registered contract, such as the benchmark
    laptop) or refuses it with the exact expected error (any other Windows host)."""
    expected = expected_topology_refusal(read_native_core_records())
    body, _stderr = pre_m0_audit_run(threads)
    check_topology_row(body["readers"]["_topology"], expected)
    assert body["probe"] > 0
    assert body["threads"] == threads and body["interop"] == 1


# ------------------------------------------------ synthetic topology outcomes (any OS)


def core_record(logical_cpus, group=0, efficiency=0):
    mask = sum(1 << cpu for cpu in logical_cpus)
    header = struct.pack("<IIBB", 0, 48, 0, efficiency) + bytes(20)
    return header + struct.pack("<H", 1) + struct.pack("<QH6x", mask, group)


def cores_of(*groups_of_cpus, group=0):
    return parse_core_records(b"".join(core_record(c, group) for c in groups_of_cpus))


def test_core_record_parser_reads_hyper_threaded_cores_and_groups():
    data = core_record((0, 1), efficiency=1) + core_record((12,), group=1)
    assert parse_core_records(data) == [
        {"group": 0, "logical_cpus": frozenset({0, 1}), "efficiency_class": 1},
        {"group": 1, "logical_cpus": frozenset({12}), "efficiency_class": 0},
    ]
    with pytest.raises(AssertionError, match="truncated"):
        parse_core_records(data + b"\0")
    with pytest.raises(AssertionError):
        parse_core_records(data[:-1])


TOPOLOGIES = {
    # The registered laptop's shape: hyper-threaded performance cores, then single
    # efficiency cores. Logical CPUs 0, 2, 4 and 6 sit on four distinct cores.
    "hybrid-registered-laptop": (
        cores_of(
            *((2 * i, 2 * i + 1) for i in range(6)), *((c,) for c in range(12, 20))
        ),
        None,
    ),
    "eight-single-thread-cores": (cores_of(*((c,) for c in range(8))), None),
    # Illustrative small hosted runner: four logical CPUs on two cores, so CPUs
    # 4 and 6 do not exist and 0 and 2 are the only registered CPUs present.
    "four-logical-cpus": (cores_of((0, 1), (2, 3)), TOPOLOGY_REFUSAL),
    "six-logical-cpus": (cores_of((0, 1), (2, 3), (4, 5)), TOPOLOGY_REFUSAL),
    "registered-cpus-share-a-core": (
        cores_of((0, 2), (1, 3), (4, 5), (6, 7)),
        TOPOLOGY_REFUSAL,
    ),
    "three-of-four-registered-cores-only": (
        cores_of((0, 1), (2, 3), (4, 5), (7,)),
        TOPOLOGY_REFUSAL,
    ),
    "second-processor-group": (
        cores_of((0,), (2,), (4,), (6,)) + cores_of((0,), group=1),
        SINGLE_GROUP_REFUSAL,
    ),
}


@pytest.mark.parametrize("name", TOPOLOGIES)
def test_topology_contract_is_derived_from_the_core_evidence(name):
    cores, expected = TOPOLOGIES[name]
    assert expected_topology_refusal(cores) == expected


def row(error=None, dispatched=()):
    return {"error": error, "dispatched": list(dispatched)}


def refusal_traceback(last_line):
    # The shape of the traceback that the hosted Windows runner produced.
    return (
        "Traceback (most recent call last):\n"
        '  File "<string>", line 15, in <module>\n'
        "    readers[name]()\n"
        '  File "benchmark_campaign.py", line 95, in _topology\n'
        '  File "benchmark_campaign.py", line 35, in _check\n'
        "    raise ValueError(message)\n"
        f"{last_line}\n"
    )


def test_compatible_topology_must_be_read_silently():
    check_topology_row(row(), None)
    with pytest.raises(AssertionError, match="was refused"):
        check_topology_row(
            row(refusal_traceback(f"ValueError: {TOPOLOGY_REFUSAL}")), None
        )
    with pytest.raises(AssertionError, match="dispatched"):
        check_topology_row(row(dispatched=["aten::add"]), None)


def test_incompatible_topology_must_be_refused_with_the_exact_error():
    refusal = refusal_traceback(f"ValueError: {TOPOLOGY_REFUSAL}")
    check_topology_row(row(refusal), TOPOLOGY_REFUSAL)
    check_topology_row(
        row(refusal_traceback(f"ValueError: {SINGLE_GROUP_REFUSAL}")),
        SINGLE_GROUP_REFUSAL,
    )
    with pytest.raises(AssertionError, match="accepted a topology"):
        check_topology_row(row(), TOPOLOGY_REFUSAL)
    with pytest.raises(AssertionError, match="dispatched"):
        check_topology_row(row(refusal, ["aten::ones"]), TOPOLOGY_REFUSAL)


@pytest.mark.parametrize(
    "last_line",
    [
        "OSError: [WinError 5] Access is denied",
        "ValueError: Invalid Windows core topology",
        f"ValueError: {SINGLE_GROUP_REFUSAL}",
        f"RuntimeError: {TOPOLOGY_REFUSAL}",
        f"ValueError: {TOPOLOGY_REFUSAL} on this host",
        "ValueError: Windows topology does not place the four requested logical CPUs",
        "AssertionError",
    ],
)
def test_unexpected_reader_failures_are_not_accepted(last_line):
    with pytest.raises(AssertionError, match="unexpected failure"):
        check_topology_row(row(refusal_traceback(last_line)), TOPOLOGY_REFUSAL)
    with pytest.raises(AssertionError, match="was refused"):
        check_topology_row(row(refusal_traceback(last_line)), None)


def schedule(counts_warm, counts_timed):
    return {
        "warmup_batch_image_counts": counts_warm,
        "timed_batch_image_counts": counts_timed,
        "schedule_sha256": "s" * 64,
    }


def test_time_cell_checks_finite_logits_and_power():
    ctx = Ctx(4)
    scheduled = schedule([2] * 20, [2] * 99 + [1])
    batches = [torch.randn(c, 1, 2, 2) for c in scheduled["warmup_batch_image_counts"]]
    batches += [torch.randn(c, 1, 2, 2) for c in scheduled["timed_batch_image_counts"]]
    model = tiny_model("C2-FP32", 1)
    cell = execution.time_cell(ctx, worker_host(4), model, batches, scheduled)
    assert cell["processed_images"] == 199 and len(cell["raw_duration_ns"]) == 100
    assert cell["final_logits"] == {
        "shape": [1, 3],
        "finite": True,
        "capture": windows.FINAL_LOGIT_CAPTURE,
    }

    def nan_forward(batch):
        return torch.full((len(batch), 3), float("nan"))

    with pytest.raises(WorkerFailure, match="finite"):
        execution.time_cell(ctx, worker_host(4), nan_forward, batches, scheduled)
    calls = iter([dict(POWER)] + [{**POWER, "ac_online": False}] * 3)
    flaky = worker_host(4, power=lambda: next(calls))
    with pytest.raises(WorkerFailure) as caught:
        execution.time_cell(ctx, flaky, model, batches, scheduled)
    assert caught.value.category == "technical"


class Output:
    """A forward output whose lifetime is observable through a weak reference."""


def counting_forward():
    calls, alive = [], []

    def forward(batch):
        import weakref

        output = Output()
        calls.append(batch)
        alive.append(weakref.ref(output))
        return output

    return forward, calls, alive


def test_timer_default_is_unchanged_and_capture_keeps_only_the_final_output():
    from sar_classification.compression import dynamic_benchmark as benchmark

    total = benchmark._WARMUP + benchmark._TIMED
    workload = list(range(total))
    counts = [1] * total
    forward, calls, alive = counting_forward()
    default = benchmark._measure_batches(torch, forward, workload, counts)
    assert calls == workload and all(ref() is None for ref in alive)
    forward, calls, alive = counting_forward()
    final = []
    captured = benchmark._measure_batches(
        torch, forward, workload, counts, final_output=final
    )
    # Same forwards in the same order; only the last timed output is retained.
    assert calls == workload and len(final) == 1
    assert final[0] is alive[-1]() and all(ref() is None for ref in alive[:-1])
    assert len(captured["raw_duration_ns"]) == len(default["raw_duration_ns"])
    assert {k for k in captured if k != "raw_duration_ns"} == {
        k for k in default if k != "raw_duration_ns"
    }


def test_time_cell_passes_the_timed_callable_without_a_wrapper(monkeypatch):
    from sar_classification.compression import dynamic_benchmark as benchmark

    ctx = Ctx(4)
    scheduled = schedule([2] * 20, [2] * 100)
    batches = [torch.randn(2, 1, 2, 2) for _ in range(120)]
    model = tiny_model("C2-FP32", 1)
    seen = {}
    real = benchmark._measure_batches

    def spy(torch_, forward, *args, **kwargs):
        seen["forward"], seen["kwargs"] = forward, kwargs
        return real(torch_, forward, *args, **kwargs)

    monkeypatch.setattr(benchmark, "_measure_batches", spy)
    execution.time_cell(ctx, worker_host(4), model, batches, scheduled)
    assert seen["forward"] is model
    assert seen["kwargs"]["record_counts"] is True
    assert isinstance(seen["kwargs"]["final_output"], list)
    assert not seen["kwargs"]["final_output"]  # popped and checked outside


def worktree_source(monkeypatch, replace=None):
    """Condition 5 against the working tree (the reviewed revision in CI)."""
    real = history._source
    repo = Path(execution.__file__).resolve().parents[3]

    def source(root, revision, path):
        if revision != "WORKTREE":
            return real(root, revision, path)
        text = (repo / path).read_text(encoding="utf-8")
        return replace(path, text) if replace else text

    monkeypatch.setattr(history, "_source", source)
    return repo


def test_condition_five_covers_the_timer_and_the_timed_callable(monkeypatch):
    repo = worktree_source(monkeypatch)
    outcome = history.timed_path_condition(repo, "WORKTREE")
    assert outcome["status"] == "passed", outcome
    rows = {f["name"]: f for f in outcome["functions"]}
    assert rows["_measure_batches"]["equal"] is True
    assert rows["boundary_forward"]["projection"] == "timed_callable"
    assert rows["boundary_forward"]["equal"] is True
    assert "final_output" in outcome["note"]


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (
            "efficiency_windows_execution.py",
            "return model_forward(collate(paths))",
            "return model_forward(collate(paths)).clone()",
        ),
        (
            "dynamic_benchmark.py",
            "                    forward(batch)\n                    durations.append",
            (
                "                    forward(batch)\n                    forward(batch)\n"
                "                    durations.append"
            ),
        ),
    ],
    ids=["timed-callable", "default-timer-loop"],
)
def test_condition_five_detects_a_changed_timed_path(monkeypatch, path, old, new):
    def replace(name, text):
        if name.endswith(path):
            assert old in text
            return text.replace(old, new, 1)
        return text

    repo = worktree_source(monkeypatch, replace)
    outcome = history.timed_path_condition(repo, "WORKTREE")
    assert outcome["status"] == "failed"


class AdmissionCtx(Ctx):
    def __init__(self, tmp_path):
        super().__init__(4)
        self.unit = {"id": "admission/x", "model": "C2-FP32", "seed": 57, "threads": 4}
        self.plan = {
            "registry": {
                "workloads": {"model_only": {"ordered_preprocessed_fp32_sha256": "r"}},
                "validation_phase": {"phase": "validation"},
            }
        }
        self.plan_sha256 = "p" * 64
        self.directory = tmp_path
        self.charge = {"sequence": 7, "unit": "admission/x", "attempt": 1}


def admission_stubs(monkeypatch):
    from types import SimpleNamespace

    from sar_classification.compression import efficiency_admission, static_pilot

    materialized = SimpleNamespace(
        record={"ordered_rows_sha256": "r"},
        labels=[0, 1],
        images=torch.zeros(2, 1, 2, 2),
    )
    partition = SimpleNamespace(
        materialize=lambda verify: materialized, identifiers=["a", "b"]
    )
    monkeypatch.setattr(execution, "start", lambda ctx, host, oracle: ({}, {}))
    monkeypatch.setattr(execution, "_partition", lambda ctx, phase: (partition, None))
    monkeypatch.setattr(execution, "worker_identity", lambda ctx, model=None: {})
    monkeypatch.setattr(
        execution,
        "load_model",
        lambda ctx, model, seed, host: (
            None,
            {"checkpoint_sha256": "c", "archive_sha256": None, "state_sha256": "s"},
        ),
    )
    scored = {
        "predictions": [0, 1],
        "batch_schedule": [2],
        "logits": [[0.0] * 3] * 2,
        "fp32_logits_sha256": "l",
    }
    monkeypatch.setattr(
        static_pilot, "_score_with_logits", lambda *a: ({"m": 1}, dict(scored))
    )
    monkeypatch.setattr(efficiency_admission, "check_replay", lambda *a: None)


def test_admission_worker_records_power_around_each_schedule(monkeypatch, tmp_path):
    admission_stubs(monkeypatch)
    body = execution.admission_worker(AdmissionCtx(tmp_path), worker_host(4))
    assert set(body["power"]) == set(matrix.ADMISSION_SCHEDULES)
    assert all(
        row == {"before": POWER, "after": POWER} for row in body["power"].values()
    )


@pytest.mark.parametrize("failing_call", [1, 2, 3, 4])
def test_admission_power_change_around_a_schedule_is_technical(
    monkeypatch, tmp_path, failing_call
):
    """Calls 1-4: before and after the primary, then the singleton schedule."""
    admission_stubs(monkeypatch)
    calls = {"n": 0}

    def power():
        calls["n"] += 1
        if calls["n"] == failing_call:
            return {**POWER, "ac_online": False}
        return dict(POWER)

    with pytest.raises(WorkerFailure) as caught:
        execution.admission_worker(AdmissionCtx(tmp_path), worker_host(4, power=power))
    assert caught.value.category == "technical"
    assert not (tmp_path / execution.RECORD).exists()


def test_memory_power_change_after_the_workload_is_retried(tmp_path, monkeypatch):
    """A power change right after M4 fails the memory attempt as technical; its
    single retry completes and the pilot verifies. Phase records are unaffected."""
    from sar_classification.compression import efficiency_memory as memory

    state = {"runs": 0, "battery": False}
    real = memory.run_phases

    def run_phases(*args, **kwargs):
        raw = real(*args, **kwargs)
        state["runs"] += 1
        if state["runs"] == 1:
            state["battery"] = True  # the next power reading: after the workload
        return raw

    def power():
        if state["battery"]:
            state["battery"] = False
            return {**POWER, "ac_online": False}
        return dict(POWER)

    monkeypatch.setattr(memory, "run_phases", run_phases)
    workers = InProcessWorkers(power=power)
    root, piloted = pilot_with(tmp_path, workers)
    assert "stopped" not in piloted, f"{piloted}\n{worker_failures(workers)}"
    # Exactly the one induced failure: the power change after the workload.
    assert len(workers.failures) == 1, worker_failures(workers)
    assert "AC power or the fixed power plan changed" in workers.failures[0][3]
    scan = ledger.scan(root)
    retried = {
        uid: attempts
        for uid, attempts in scan["units"].items()
        if windows.units()[uid]["kind"] == "memory" and len(attempts) > 1
    }
    assert len(retried) == 1
    (attempts,) = retried.values()
    assert attempts[0]["status"] == "failed"
    assert attempts[0]["category"] == "technical"
    assert ledger.unit_state(attempts) == "completed"
    with history_patch(False):
        verified = aggregate.verify(root, pilot=True)
    assert verified["plan_sha256"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process counters")
def test_pair_sampler_reaches_millisecond_readings_during_forward_passes():
    """``Event.wait`` would follow the 15.6 ms system tick; the sampler must not.

    The nominal 1 ms ``time.sleep`` interval is not guaranteed: about 1.6-1.7 ms
    between readings was measured during ordinary operation and forward passes,
    coarser during Python-heavy sections; the bound here is 5 ms.
    """
    import time

    from sar_classification.compression import dynamic_benchmark as benchmark
    from sar_classification.compression import efficiency_memory as memory

    def reader():
        counters = benchmark.windows_memory_counters()
        return counters["working_set_bytes"], counters["private_bytes"]

    model = nn.Conv2d(1, 16, 3, padding=1)
    images = torch.randn(8, 1, 64, 64)
    sampler = memory.PairPhaseSampler(reader)
    sampler.start()
    sampler.open("observation")
    begin = time.perf_counter()
    with torch.inference_mode():
        while time.perf_counter() - begin < 0.5:
            model(images)
    sampler.close()
    elapsed = time.perf_counter() - begin
    sampler.stop()
    readings = sum(row[0] == "sample" for row in sampler.log)
    assert elapsed / readings < 0.005, f"{1000 * elapsed / readings:.2f} ms per reading"


# ------------------------------------------------------------------ byte-exact historical worktree


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_detached_worktree_is_byte_exact_under_autocrlf(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "core.autocrlf", "true")
    (repo / "source.py").write_bytes(b"line one\nline two\n")
    git(repo, "add", "source.py")
    git(repo, "commit", "-q", "-m", "lf")
    revision = git(repo, "rev-parse", "HEAD")
    with history.detached_worktree(repo, revision=revision, parent=tmp_path) as tree:
        assert (tree / "source.py").read_bytes() == b"line one\nline two\n"
        assert git(tree, "rev-parse", "HEAD") == revision
    assert len(git(repo, "worktree", "list").splitlines()) == 1
