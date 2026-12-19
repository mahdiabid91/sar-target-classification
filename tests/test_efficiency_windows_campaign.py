"""Schema-4 Windows campaign orchestration with a fake host and synthetic records.

The orchestrator, ledger, validators, admission outcomes, branch decision,
aggregation, authorization, copy backups and offline verification run unchanged.
Only host readers and worker processes are replaced: the fake launcher writes the
record a Windows worker would publish (probe, admission, timing, memory). The
historical import evidence is synthetic and the import conditions are injected.
These tests qualify the bookkeeping and decision logic; they do not qualify the
real Windows measurement path and execute no registered model.
"""

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

import pytest
from test_efficiency_campaign import (
    IDS,
    PHASE,
    TARGETS,
    predictions_for,
    replay_record,
    workloads,
)

from sar_classification._campaign_artifacts import record_sha256
from sar_classification.compression import dynamic_benchmark as benchmark
from sar_classification.compression import efficiency_ledger as ledger
from sar_classification.compression import efficiency_matrix as matrix
from sar_classification.compression import efficiency_memory as memory
from sar_classification.compression import efficiency_sources as dgx
from sar_classification.compression import efficiency_statistics as stats
from sar_classification.compression import efficiency_windows_aggregate as aggregate
from sar_classification.compression import efficiency_windows_campaign as campaign
from sar_classification.compression import efficiency_windows_import as history
from sar_classification.compression import efficiency_windows_matrix as windows
from sar_classification.compression import efficiency_windows_runtime as contract
from sar_classification.compression import efficiency_windows_sources as wsources
from sar_classification.compression.benchmark_campaign import _runtime
from sar_classification.compression.combined_ledger import identity, publish, read

REVISION = "b" * 40
OPERATOR = "operator-w"
REVIEWER = "reviewer-w"
MIB = 2**20
HOSTNAME = "Inspiron14-7430"
BALANCED = "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)"
POWER = {"ac_online": True, "power_policy": BALANCED}
ISA = {"AVX2": True, "AVX512": False, "AVX512_VNNI": False}
LATENCY = {
    "C2-FP32": 4_000_000,
    "C2-DYN-LIN": 3_000_000,
    "C2-P25-W": 2_800_000,
    "L0-FP32": 6_000_000,
    "L0-DYN-LIN": 5_000_000,
}
LOADED = {
    "C2-FP32": 60 * MIB,
    "C2-DYN-LIN": 40 * MIB,
    "C2-P25-W": 45 * MIB,
    "L0-FP32": 80 * MIB,
    "L0-DYN-LIN": 50 * MIB,
}
ORACLE = aggregate.ORACLE_PASSED


# ------------------------------------------------------------------ synthetic host


def topology():
    """Hybrid laptop-like topology: P-cores with SMT siblings, then E-cores."""
    cores = [
        {
            "processor_group": 0,
            "logical_cpus": [2 * i, 2 * i + 1],
            "efficiency_class": 1,
        }
        for i in range(6)
    ]
    cores += [
        {"processor_group": 0, "logical_cpus": [i], "efficiency_class": 0}
        for i in range(12, 20)
    ]
    return cores


def parallel_info(threads):
    return (
        "ATen/Parallel:\n"
        f"\tat::get_num_threads() : {threads}\n"
        f"\tat::get_num_interop_threads() : 1\n"
        "OpenMP 2019\n"
        f"\tomp_get_max_threads() : {threads}\n"
        "Intel(R) oneAPI Math Kernel Library\n"
        f"\tmkl_get_max_threads() : {threads}\n"
        "Intel(R) MKL-DNN v3.13.3\n"
        "std::thread::hardware_concurrency() : 20\n"
        "Environment variables:\n"
        f"\tOMP_NUM_THREADS : {threads}\n"
        f"\tMKL_NUM_THREADS : {threads}\n"
        "ATen parallel backend: OpenMP\n"
    )


def environment(threads, affinity=windows.AFFINITY):
    return {
        "python": "3.13.5",
        "os": "Windows-11-10.0.26300-SP0",
        "torch": "2.15.0+cpu",
        "torchvision": "0.29.2+cpu",
        "numpy": "2.5.4",
        "device": "cpu",
        "device_name": "AMD64",
        "dtype": "torch.float32",
        "deterministic_algorithms": True,
        "quantization_backend": "onednn",
        "onednn_version": "3.13.3",
        "isa_environment": {"ONEDNN_MAX_CPU_ISA": None, "DNNL_MAX_CPU_ISA": None},
        "interop_threads": 1,
        "cpu_threads": threads,
        "parallel_info": parallel_info(threads),
        "cpu_affinity": list(affinity),
        "thread_environment": dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS"), str(threads)
        ),
        "git": {"commit": REVISION, "dirty": False},
    }


def expected_contract():
    predictive = environment(4, range(20))
    benchmark_plan = {
        "runtime": _runtime(predictive),
        "power": dict(POWER),
        "affinity": list(windows.AFFINITY),
        "inter_op_threads": 1,
        "intra_op_threads": [1, 4],
        "hostname": HOSTNAME,
        "cpu_isa": ISA,
        "cpu_topology": topology(),
    }
    return contract.expected_contract(benchmark_plan, predictive)


def runtime_record(threads):
    return contract.observation(environment(threads), HOSTNAME, ISA, topology(), POWER)


def reference(model, seed, schedule="primary"):
    rows = not (seed == 57 and model in windows.DYNAMIC)
    sizes = matrix.ADMISSION_SCHEDULES[schedule]
    record = replay_record({}, sizes, predictions_for(model, seed))
    return {
        "provenance": "synthetic",
        "row_predictions": rows,
        "identifiers": IDS,
        "targets": TARGETS,
        "predictions": record["predictions"] if rows else None,
        "confusion_matrix": record["metrics"]["confusion_matrix"],
        "unweighted_cross_entropy": record["metrics"]["unweighted_cross_entropy"],
        "metrics": record["metrics"],
    }


def state_of(model, seed):
    return hashlib.sha256(f"{model}{seed}".encode()).hexdigest()


def windows_report(fitting):
    entries = {}
    for model in windows.MODELS:
        arch = model[:2]
        for seed in matrix.SEEDS:
            if model == "C2-P25-W":
                epoch, digest, state, seal = dgx.COMPACT[seed]
                entry = {
                    "loader": "compact_checkpoint",
                    "location": {"root": "class_aware", "run": f"c2/seed-{seed}"},
                    "checkpoint": {
                        "sha256": digest,
                        "epoch": epoch,
                        "serialized_size_bytes": wsources.ARTIFACT_BYTES[model],
                        "fitting_artifact_sha256": {},
                        "config_canonical_sha256": "c" * 64,
                    },
                    "archive": None,
                    "tensor_state_sha256": state,
                    "seal": {"canonical_sha256": seal},
                    "qualification": {
                        "kind": "class_aware_gates",
                        "checks": {"structural_verification": True, "five_pairs": True},
                    },
                }
            else:
                epoch, digest = dgx.STRATEGY_A[f"{arch}-FP32"][seed]
                checkpoint = {
                    "path": str(Path(fitting) / arch / str(seed) / "best_model.pt"),
                    "sha256": digest,
                    "epoch": epoch,
                    "serialized_size_bytes": wsources.ARTIFACT_BYTES[f"{arch}-FP32"],
                    "fitting_artifact_sha256": {},
                }
                if model in windows.DYNAMIC:
                    entry = {
                        "loader": "dynamic_archive",
                        "checkpoint": checkpoint,
                        "archive": {
                            "sha256": wsources.DYNAMIC_ARCHIVES[model][seed],
                            "bytes": wsources.ARTIFACT_BYTES[model],
                            "read_path": f"{model}-{seed}.pt",
                        },
                        "tensor_state_sha256": None,
                        "seal": {"kind": "predictive completion seal"},
                        "qualification": {
                            "kind": "standalone_int8",
                            "checks": {
                                "smaller_archive": True,
                                "restricted_reload": True,
                            },
                        },
                    }
                else:
                    entry = {
                        "loader": "fp32_checkpoint",
                        "checkpoint": checkpoint,
                        "archive": None,
                        "tensor_state_sha256": state_of(model, seed),
                        "seal": {"kind": "fitting_completion_manifest"},
                        "qualification": {"kind": "reference", "checks": {}},
                    }
            entries[f"{model}/{matrix.seed_key(seed)}"] = {
                "model": model,
                "family": arch,
                "seed": seed,
                "bytes": wsources.ARTIFACT_BYTES[model],
                "parameters": wsources.COMPLEXITY[model][0],
                "macs_per_image": wsources.COMPLEXITY[model][1],
                **entry,
                "reference": reference(model, seed),
                "historical_singleton": reference(model, seed, "singleton"),
            }
    runtime = expected_contract()
    return {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "protocol": {"lf_sha256": matrix.PROTOCOL_SHA256},
        "fitting_completion_sha256": dgx.SEAL,
        "selection_registry_blob": dgx.registry_blob(),
        "combined": {
            "aggregate_canonical_sha256": wsources.COMBINED_AGGREGATE,
            "inventory_canonical_sha256": wsources.COMBINED_INVENTORY,
        },
        "combined_c2_fp32": {str(s): reference("C2-FP32", s) for s in matrix.SEEDS},
        "combined_c2_fp32_agreement": {
            str(s): {"primary": {"agree": True}, "singleton": {"agree": True}}
            for s in matrix.SEEDS
        },
        "historical_benchmark_plan_file_sha256": wsources.BENCHMARK_PLAN_FILE,
        "models": list(windows.MODELS),
        "seeds": list(matrix.SEEDS),
        "sources": entries,
        "contract": runtime,
        "validation_phase": PHASE,
        "inputs": {"bundle_inventory_sha256": dgx.BUNDLE_INVENTORY},
        "workloads": workloads(),
    }


def raw_durations(model, size, threads, boundary, repetition):
    base = LATENCY[model] * int(size) // 8 * (5 if threads == 1 else 2) // 2
    base += 2_000_000 * int(size) if boundary == windows.E2E else 0
    return [base + repetition * 1000 + (i * 7919) % 50_000 for i in range(matrix.TIMED)]


# ------------------------------------------------------------------ fake workers


class FakeWorkers:
    """Writes the record each Windows worker would publish; faults by unit."""

    def __init__(self):
        self.faults = {}
        self.launches = []
        self.incompatible = set()
        self.degrade = {}
        self.source = benchmark._measurement_source_digest(benchmark._REPO)

    def __call__(self, command, log, lock, env):
        del lock
        args = dict(zip(command[3::2], command[4::2], strict=False))
        assert args["--platform"] == "windows" and args["--cores"] == "0,2,4,6"
        root = Path(args["--root"])
        charge = read(ledger.charge_path(root, int(args["--charge"])))
        member = int(args["--member"]) if "--member" in args else None
        threads = (
            charge["threads"]
            if charge["kind"] == "probe"
            else windows.units()[charge["unit"]]["threads"]
        )
        assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == str(threads)
        name = charge.get("unit") or charge["probe"]
        self.launches.append((charge["kind"], name, member))
        log.write_text("synthetic worker\n", encoding="utf-8")
        fault = self.faults.get((name, charge.get("attempt"), member))
        if isinstance(fault, int):
            return fault
        directory = ledger.attempt_dir(root, charge)
        plan = read(root / "plan.json") if (root / "plan.json").exists() else None
        if charge["kind"] == "probe":
            record = self.probe(root, plan, charge)
            if fault == "oracle":
                record["oracle"] = {"check": aggregate.ORACLE, "passed": False}
                publish(directory / "record.json", record)
                return 6
            if fault == "runtime":
                record["runtime"]["hostname"] = "another-host"
            publish(directory / "record.json", record)
            return 0
        unit = windows.units()[charge["unit"]]
        if unit["kind"] == "timing":
            record, name = (
                self.timing(root, plan, charge, unit, member),
                f"member-{member}.json",
            )
        elif unit["kind"] == "memory":
            record, name = (
                self.memory(root, plan, charge, unit, int(args["--probe"])),
                "record.json",
            )
        else:
            record, name = self.admission(root, plan, charge, unit), "record.json"
        if fault == "corrupt":
            record["cells" if unit["kind"] == "timing" else "kind"] = "corrupt"
        elif fault == "runtime":
            record["runtime"]["environment"]["torch"] = "2.99.0+cpu"
        elif fault == "checkpoint":
            record["checkpoint"]["checkpoint_sha256"] = "0" * 64
        elif fault == "oracle":
            return 6
        publish(directory / name, record)
        return 0

    def identity(self, root, plan, charge, unit=None, model=None, member=None):
        unit = unit or {}
        return {
            "schema_version": matrix.SCHEMA,
            "platform": windows.PLATFORM,
            "plan_sha256": identity(root / "plan.json")["canonical_sha256"]
            if plan
            else None,
            "charge_sequence": charge["sequence"],
            "charge_sha256": record_sha256(charge),
            "unit": charge.get("unit"),
            "probe": charge.get("probe"),
            "attempt": charge.get("attempt"),
            "member_index": member,
            "model": model,
            "seed": unit.get("seed"),
            "boundary": unit.get("boundary"),
            "workload": unit.get("workload"),
            "repetition": unit.get("repetition"),
            "batch_size": unit.get("batch_size"),
            "threads": charge.get("threads", unit.get("threads")),
            "interop_threads": 1,
            "affinity": list(windows.AFFINITY),
            "reviewed_revision": plan["reviewed_revision"] if plan else None,
            "measurement_source_sha256": self.source,
            "pid": 1234,
        }

    def checkpoint(self, plan, model, seed):
        entry = plan["registry"]["sources"][f"{model}/{matrix.seed_key(seed)}"]
        return {
            "loader": entry["loader"],
            "checkpoint_sha256": entry["checkpoint"]["sha256"],
            "archive_sha256": (entry["archive"] or {}).get("sha256"),
            "bytes": entry["bytes"],
            "state_sha256": entry["tensor_state_sha256"],
            "load_ns": {"total": 1000},
        }

    def probe(self, root, plan, charge):
        runtime = runtime_record(charge["threads"])
        return {
            **self.identity(root, plan, charge),
            "kind": "oracle_probe",
            "group": charge["group"],
            "runtime": runtime,
            "runtime_sha256": record_sha256(runtime),
            "oracle": dict(ORACLE),
        }

    def admission(self, root, plan, charge, unit):
        model, seed = unit["model"], unit["seed"]
        checkpoint = self.checkpoint(plan, model, seed)
        record = {
            **self.identity(root, plan, charge, unit, model),
            "kind": "admission_worker",
            "runtime": runtime_record(unit["threads"]),
            "oracle": dict(ORACLE),
            "checkpoint": checkpoint,
        }
        binding = {
            "plan_sha256": record["plan_sha256"],
            "unit": unit["id"],
            "model": model,
            "seed": seed,
            "threads": unit["threads"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "archive_sha256": checkpoint["archive_sha256"],
            "state_sha256": checkpoint["state_sha256"],
        }
        primary = predictions_for(model, seed)
        if (model, seed, unit["threads"]) in self.incompatible:
            primary = list(primary)
            primary[100] = 0
        singleton = predictions_for(
            model, seed, degrade=self.degrade.get((model, seed, unit["threads"]), 0)
        )
        return {
            **record,
            "binding": binding,
            "power": {
                name: {"before": dict(POWER), "after": dict(POWER)}
                for name in matrix.ADMISSION_SCHEDULES
            },
            "primary": replay_record(binding, matrix.PRIMARY_SCHEDULE, primary),
            "singleton": replay_record(binding, matrix.SINGLETON_SCHEDULE, singleton),
        }

    def timing(self, root, plan, charge, unit, member):
        model = unit["members"][member]
        workload = plan["registry"]["workloads"][unit["workload"]]
        cells = {}
        for position, size in enumerate(map(str, matrix.BATCH_SIZES)):
            scheduled = workload["schedules"][size]
            raw = raw_durations(
                model, size, unit["threads"], unit["boundary"], unit["repetition"]
            )
            processed = sum(scheduled["timed_batch_image_counts"])
            cell = {
                "raw_duration_ns": raw,
                "warmup_batches": 20,
                "timed_batches": 100,
                "timed_batch_image_counts": scheduled["timed_batch_image_counts"],
                "processed_images": processed,
                "schedule_sha256": scheduled["schedule_sha256"],
                "final_logits": {
                    "shape": [scheduled["timed_batch_image_counts"][-1], 3],
                    "finite": True,
                    "capture": windows.FINAL_LOGIT_CAPTURE,
                },
                "power_before": dict(POWER),
                "power_after": dict(POWER),
                "position": position,
            }
            cell.update(stats.presentation(stats.exact_summary(raw, processed)))
            cells[size] = cell
        return {
            **self.identity(root, plan, charge, unit, model, member),
            "kind": "timing_worker",
            "family": unit["family"],
            "runtime": runtime_record(unit["threads"]),
            "oracle": dict(ORACLE),
            "checkpoint": self.checkpoint(plan, model, unit["seed"]),
            "cells": cells,
        }

    def memory(self, root, plan, charge, unit, probe):
        model, size = unit["model"], unit["batch_size"]
        state = {
            "ws": 300 * MIB,
            "priv": 280 * MIB,
            "pws": 300 * MIB,
            "ppriv": 280 * MIB,
        }

        def bump(amount):
            state["ws"] += amount
            state["priv"] += amount
            state["pws"] = max(state["pws"], state["ws"])
            state["ppriv"] = max(state["ppriv"], state["priv"])

        def batch(_):
            bump(size * 2**16)
            bump(-size * 2**16)
            return "output"

        def counters():
            return {
                "working_set_bytes": state["ws"],
                "private_bytes": state["priv"],
                "peak_working_set_bytes": state["pws"],
                "peak_pagefile_bytes": state["ppriv"],
            }

        ops = memory.MemoryOperations(
            inputs=lambda: bump(MIB),
            load=lambda: bump(LOADED[model]),
            warmup_batch=batch,
            observed_batch=batch,
            synchronize=lambda: None,
            host=counters,
            rss=lambda: (state["ws"], state["priv"]),
            reset_hwm=lambda: False,
            system=lambda: {
                "total_physical_bytes": 16 * 2**30,
                "available_physical_bytes": 8 * 2**30,
                "memory_load_percent": 50,
            },
        )
        raw = memory.run_phases(
            ops,
            sampler_type=memory.PairPhaseSampler,
            summarize=memory.summarize_pair_samples,
        )
        scheduled = plan["registry"]["workloads"][unit["workload"]]["schedules"][
            str(size)
        ]
        counts = (
            scheduled["warmup_batch_image_counts"]
            + scheduled["timed_batch_image_counts"]
        )[:40]
        probe_charge = read(ledger.charge_path(root, probe))
        probe_path = ledger.attempt_dir(root, probe_charge) / "record.json"
        runtime = runtime_record(unit["threads"])
        return {
            **self.identity(root, plan, charge, unit, model),
            "kind": "memory_worker",
            "group": unit["group"],
            "runtime": runtime,
            "pre_m0_audit": {
                "steps": ["synthetic"],
                "dispatched_operators": [],
                "oracle_in_process": False,
            },
            "probe_binding": {
                "probe_sequence": probe,
                "probe": probe_charge["probe"],
                "record_sha256": identity(probe_path)["canonical_sha256"],
                "runtime_sha256": record_sha256(runtime),
            },
            "power": {"before_workload": dict(POWER), "after_workload": dict(POWER)},
            "checkpoint": self.checkpoint(plan, model, unit["seed"]),
            "schedule_sha256": scheduled["schedule_sha256"],
            "batches": {"warmup": 20, "observed": 20, "image_counts": counts},
            "raw": raw,
            "derived": memory.derive_windows(raw),
        }


class Clock:
    def __init__(self):
        self.value = datetime(2026, 12, 21, tzinfo=timezone.utc)

    def __call__(self):
        self.value += timedelta(seconds=1)
        return self.value


def verify_stub(passed=True):
    def run(repo, roots, python, **_):
        del repo, roots, python
        return {"status": "passed" if passed else "failed", "synthetic": True}

    return run


def make_host(tmp_path, workers=None, idle=0.97, power=None):
    report = windows_report(tmp_path / "fitting")
    staged = tmp_path / "staged"
    staged.mkdir(exist_ok=True)

    @contextmanager
    def resolve_sources(paths):
        del paths
        yield report, staged, (None, None)

    def contract_source(historical, copy):
        del historical
        return Path(copy), {
            "file_sha256": wsources.BENCHMARK_PLAN_FILE,
            "resolved_from": "pinned_copy",
            "path": str(copy),
            "attempts": [{"role": "pinned_copy", "status": "verified"}],
        }

    return campaign.Host(
        idle=lambda: idle,
        power=power or (lambda: dict(POWER)),
        hostname=lambda: HOSTNAME,
        affinity=lambda: list(range(20)),
        topology=topology,
        git=lambda: {"commit": REVISION, "dirty": False},
        launch=workers or FakeWorkers(),
        free_disk=lambda root: 10**13,
        filesystem=lambda path: 1,
        now=Clock(),
        environ={},
        system="win32",
        python="python",
        repo=Path("."),
        resolve_sources=resolve_sources,
        contract_source=contract_source,
        schema3_verify=verify_stub(),
        worker_environment=lambda threads: dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS"), str(threads)
        ),
    )


def input_args(tmp_path):
    args = []
    for name in wsources.ROOT_NAMES:
        args += [f"--{name.replace('_', '-')}", str(tmp_path / "inputs" / name)]
    return args


def cli(tmp_path, host, *args):
    root = tmp_path / "out" / "windows-001"
    inputs = []
    if args[0] in ("self-check", "plan", "admit", "pilot", "continue", "preflight"):
        inputs = input_args(tmp_path)
    location = [] if args[0] == "verify-backup" else ["--root", str(root)]
    return campaign.main([args[0], *location, *inputs, *args[1:]], host=host)


def plan_campaign(tmp_path, host):
    for command in ("self-check", "plan"):
        result = cli(
            tmp_path,
            host,
            command,
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
        assert "stopped" not in result, result
    return tmp_path / "out" / "windows-001"


def backups(tmp_path):
    parent = tmp_path / "bk"
    parent.mkdir(exist_ok=True)
    return parent


def authorize(tmp_path, host, reviewer=REVIEWER, hours="40"):
    return cli(
        tmp_path,
        host,
        "authorize",
        "--reviewer",
        reviewer,
        "--available-hours",
        hours,
        "--backup-parent",
        str(backups(tmp_path)),
        "--attest-no-comparison",
    )


# ------------------------------------------------------------------ historical evidence


def condition_outcomes(passed):
    status = "passed" if passed else "failed"
    outcome = {
        "1": {
            "status": status,
            "integrity": {"status": status},
            "schema3_verify": {"status": status, "synthetic": True},
        },
        "2": {"status": status},
        "4": {"status": status},
        "5": {"status": status},
        "6": {"status": "rule_of_use"},
        "7": {"status": "rule_of_use"},
    }
    return outcome, None if passed else "synthetic historical evidence unavailable"


def historical_records(drift=0):
    """Synthetic schema-3 records whose C2 means equal the fresh ones (+ drift)."""
    records = {}
    for seed in matrix.SEEDS:
        for mode, boundary in aggregate.MODE_BOUNDARY.items():
            for model in windows.MODELS:
                if model == "C2-P25-W":
                    continue
                for threads in windows.THREADS:
                    for rep in range(1, 4):
                        cells = {}
                        for size in map(str, matrix.BATCH_SIZES):
                            raw = raw_durations(model, size, threads, boundary, rep)
                            if model == "C2-FP32":
                                raw = [v + drift for v in raw]
                            processed = matrix.IMAGES_PER_WORKER[mode][int(size)]
                            cells[size] = {
                                "raw_duration_ns": raw,
                                "processed_images": processed,
                            }
                        key = (seed, mode, model, threads, rep)
                        records[key] = {
                            "file": f"{seed}-{mode}-{model}-{threads}-{rep}.json",
                            "sha256": hashlib.sha256(repr(key).encode()).hexdigest(),
                            "record": {mode: cells},
                        }
    return records


@contextmanager
def history_patch(passed, drift=0):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            history, "evaluate_conditions", lambda *a, **k: condition_outcomes(passed)
        )
        verify = condition_outcomes(passed)[0]["1"]["schema3_verify"]
        mp.setattr(campaign, "schema3_evidence", lambda *a, **k: dict(verify))
        if passed:
            records = historical_records(drift)
            mp.setattr(history, "load", lambda root: ({}, {}, records))
            mp.setattr(
                history,
                "verified_records",
                lambda *a, **k: (
                    history.exact_cells(records),
                    {"global": None, "records": {}},
                ),
            )
        yield


def run_full(tmp_path, *, passed, drift=0, workers=None):
    host = make_host(tmp_path, workers)
    with history_patch(passed, drift):
        root = plan_campaign(tmp_path, host)
        out = {"root": root, "host": host, "tmp": tmp_path}
        out["admitted"] = cli(tmp_path, host, "admit", "--operator", OPERATOR)
        out["piloted"] = cli(tmp_path, host, "pilot", "--operator", OPERATOR)
        out["authorized"] = authorize(tmp_path, host)
        out["pilot_backup"] = cli(
            tmp_path,
            host,
            "backup",
            "--kind",
            "pilot",
            "--parent",
            str(backups(tmp_path)),
        )
        out["continued"] = cli(
            tmp_path,
            host,
            "continue",
            "--operator",
            OPERATOR,
            "--pilot-backup-transfer-sha256",
            out["pilot_backup"]["transfer_sha256"],
        )
        out["final"] = cli(tmp_path, host, "aggregate")
        out["verified"] = cli(tmp_path, host, "verify")
        out["definitive"] = cli(
            tmp_path,
            host,
            "backup",
            "--kind",
            "definitive",
            "--parent",
            str(backups(tmp_path)),
        )
    return out


# The full flows run the whole matrix (about 480 units each) through the real
# ledger, whose per-unit scan is linear in the charges; together they exceed the
# hosted CI budget. They run locally with SAR_WINDOWS_FULL_FLOWS=1 (logs in the
# 9.2.5d review package); every other test here runs everywhere.
FULL = pytest.mark.skipif(
    os.environ.get("SAR_WINDOWS_FULL_FLOWS") != "1",
    reason="Full Windows flows: set SAR_WINDOWS_FULL_FLOWS=1",
)


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    return run_full(tmp_path_factory.mktemp("import"), passed=True)


@pytest.fixture(scope="module")
def rerun(tmp_path_factory):
    return run_full(tmp_path_factory.mktemp("rerun"), passed=False)


def selections(result):
    return {
        arch: [(p["profile"], p["decision"], p["selected"]) for p in rows]
        for arch, rows in result["selections"].items()
    }


# ------------------------------------------------------------------ full flows


@FULL
def test_import_branch_reaches_the_frozen_primary_budget(imported):
    root = imported["root"]
    for key in ("admitted", "piloted", "continued", "final", "verified", "definitive"):
        assert "stopped" not in imported[key], (key, imported[key])
    totals = ledger.scan(root)["totals"]
    planned = windows.EXPECTED_WINDOWS_BUDGET["planned"]
    assert totals["admission_launches"] == planned["admission_workers"] == 50
    assert totals["timed_batches"] == planned["timed_batches"]
    assert totals["timing_warmup_batches"] == planned["timing_warmup_batches"]
    assert totals["memory_warmup_batches"] == planned["memory_warmup_batches"]
    assert totals["memory_observed_batches"] == planned["memory_observed_batches"]
    assert totals["admission_forward_batches"] == planned["admission_forward_batches"]
    assert totals["model_forward_batches"] == planned["model_forward_batches"]
    assert totals["l0_timed_batches"] == 0
    assert totals["memory_group_probes"] == 20
    assert totals["invocation_probes"] == 2 * totals["execution_invocations"]
    decision = read(root / aggregate.DECISION)
    assert decision["branch"] == "import" and decision["sentinel"]["passed"]
    assert len(decision["sentinel"]["comparisons"]) == 36
    assert len(decision["c2_blocks"]) == 60
    assert imported["verified"]["branch_decision"]["branch"] == "import"
    assert imported["verified"]["campaign"]["state"] == "complete"


@FULL
def test_import_branch_labels_two_l0_campaigns_and_selects(imported):
    path = (
        imported["root"]
        / "aggregates"
        / imported["final"]["aggregate"]["canonical_sha256"]
        / "results.json"
    )
    results = read(path)
    l0 = results["timing"]["L0"]
    assert l0["branch"] == "import" and "imported historical" in l0["campaign"]
    assert all("imported historical" in r["campaign"] for r in l0["absolute"].values())
    assert "fresh isolated" in results["memory"]["campaign"]
    chosen = selections(results)
    # C2: both candidates beneficial at every profile; P25 wins the direct speed.
    assert chosen["C2"][:4] == [
        (f"{p}/threads-{t}", "selected", "C2-P25-W")
        for t in (1, 4)
        for p in ("single_image", "batch_throughput")
    ]
    assert chosen["C2"][4] == ("storage", "selected", "C2-P25-W")
    single = results["selections"]["C2"][0]
    assert single["direct"]["speed"] == "A"
    assert all(p[1] == "selected" for p in chosen["L0"])
    assert results["l0_branch_decision"]["branch"] == "import"


@FULL
def test_rerun_branch_runs_the_full_l0_matrix(rerun):
    root = rerun["root"]
    for key in ("admitted", "piloted", "continued", "final", "verified", "definitive"):
        assert "stopped" not in rerun[key], (key, rerun[key])
    totals = ledger.scan(root)["totals"]
    l0 = windows.EXPECTED_WINDOWS_BUDGET["l0_rerun"]
    assert totals["l0_timed_batches"] == l0["timed_batches"] == 36_000
    assert totals["l0_timing_warmup_batches"] == l0["timing_warmup_batches"]
    assert totals["l0_model_forward_batches"] == l0["model_forward_batches"]
    assert (
        totals["timed_batches"]
        == windows.EXPECTED_WINDOWS_BUDGET["planned"]["timed_batches"]
    )
    decision = read(root / aggregate.DECISION)
    assert decision["branch"] == "rerun"
    assert decision["classification"] == "reuse_only_failure"
    assert decision["activated_budget"]["l0_rerun"] == l0
    assert all(
        c["status"] == "evaluated" or c["status"] == "not_evaluated"
        for c in decision["sentinel"]["comparisons"]
    )
    # L0 rerun units are charged only after the decision, in the frozen order.
    order = [
        c["unit"] for c in ledger.read_charges(root) if c.get("phase") == "l0-rerun"
    ]
    assert order == windows.l0_order()
    first = min(
        c["sequence"] for c in ledger.read_charges(root) if c.get("phase") == "l0-rerun"
    )
    assert decision["sealed_after_sequence"] < first
    assert rerun["verified"]["campaign"]["state"] == "complete"
    results = read(
        root
        / "aggregates"
        / rerun["final"]["aggregate"]["canonical_sha256"]
        / "results.json"
    )
    assert results["timing"]["L0"]["campaign"] == "fresh Windows L0 rerun pairs"


@FULL
def test_rerun_sentinel_not_evaluated_without_values(rerun):
    decision = read(rerun["root"] / aggregate.DECISION)
    rows = decision["sentinel"]["comparisons"]
    assert all(r["status"] == "not_evaluated" and r["historical"] is None for r in rows)
    assert all(r["passed"] is None and r["reason"] for r in rows)


@FULL
def test_sentinel_drift_selects_rerun_from_the_same_evidence(imported):
    """The sealed import decision, recomputed with drifted historical C2-FP32
    durations, turns mechanically into the rerun branch; a drift well inside
    the tolerance keeps the import branch."""
    root = imported["root"]
    plan, plan_sha, scan, _, decision, completed = aggregate.collect(root)
    sealed = aggregate.view(scan, decision["sealed_after_sequence"])
    invocation = decision["conditions"]["3"]["invocation"]
    outcomes = {}
    for drift in (1_000, 2_000_000):
        with history_patch(True, drift=drift):
            conditions = aggregate.decision_conditions(
                plan, Path("."), {"status": "passed"}, sealed, invocation
            )
            outcomes[drift] = aggregate.build_decision(
                root, plan, plan_sha, sealed, completed, conditions
            )
    assert outcomes[1_000]["branch"] == "import"
    assert outcomes[1_000]["c2_blocks"] == decision["c2_blocks"]
    drifted = outcomes[2_000_000]
    assert drifted["branch"] == "rerun" and not drifted["sentinel"]["passed"]
    failing = [c for c in drifted["sentinel"]["comparisons"] if c["passed"] is False]
    assert failing and all(c["status"] == "evaluated" for c in failing)
    assert {c["model"] for c in failing} <= {"C2-FP32", None}
    assert (
        drifted["activated_budget"]["l0_rerun"]
        == windows.EXPECTED_WINDOWS_BUDGET["l0_rerun"]
    )


# ------------------------------------------------------------------ sentinel and decision units


def sentinel_values(latency=Fraction(4), speedup=Fraction(1)):
    values = {}
    for boundary in windows.BOUNDARIES:
        for threads in windows.THREADS:
            for size in map(str, matrix.BATCH_SIZES):
                values[(boundary, threads, size, "C2-FP32")] = latency
                values[(boundary, threads, size, "C2-DYN-LIN")] = latency
                values[(boundary, threads, size, "speedup")] = speedup
    return values


def passing_conditions():
    return {k: {"status": "passed"} for k in "12345"} | {
        k: {"status": "rule_of_use"} for k in "67"
    }


def test_sentinel_tolerances_are_exact_and_inclusive():
    historical = sentinel_values()
    edge = sentinel_values(
        latency=Fraction(4) * Fraction(21, 20), speedup=Fraction(103, 100)
    )
    rows = history.sentinel(edge, historical)
    assert len(rows) == 36 and all(r["passed"] is True for r in rows)
    beyond = dict(edge)
    key = (next(iter(windows.BOUNDARIES)), 4, "8", "C2-FP32")
    beyond[key] = Fraction(4) * Fraction(21, 20) + Fraction(1, 10**9)
    rows = history.sentinel(beyond, historical)
    assert [r["passed"] for r in rows].count(False) == 1
    low = dict(edge)
    low[key[:3] + ("speedup",)] = Fraction(97, 100) - Fraction(1, 10**9)
    assert [r["passed"] for r in history.sentinel(low, historical)].count(False) == 1


def test_decision_is_mechanical():
    good = history.sentinel(sentinel_values(), sentinel_values())
    assert history.decide(passing_conditions(), good)["branch"] == "import"
    missing = history.sentinel(sentinel_values(), None, "historical archive missing")
    outcome = history.decide(passing_conditions(), missing)
    assert (
        outcome["branch"] == "rerun"
        and "36 sentinel comparisons not evaluated" in (outcome["reasons"][0])
    )
    for k in "1245":
        conditions = passing_conditions()
        conditions[k] = {"status": "failed"}
        outcome = history.decide(conditions, good)
        assert outcome["branch"] == "rerun"
        assert outcome["classification"] == "reuse_only_failure"
    conditions = passing_conditions()
    conditions["3"] = {"status": "failed"}
    conditions["1"] = {"status": "failed"}
    outcome = history.decide(conditions, good)
    assert outcome["branch"] is None
    assert outcome["classification"] == "fatal_platform_runtime_incompatibility"
    assert history.decide(passing_conditions(), good[:35])["branch"] == "rerun"


@FULL
def test_launch_order_follows_the_frozen_matrix(imported):
    launches = imported["host"].launch.launches
    units = [name for kind, name, member in launches if kind != "probe"]
    deduped = list(dict.fromkeys(units))
    assert deduped == windows.primary_order()
    probes = [name for kind, name, _ in launches if kind == "probe"]
    groups = [p for p in probes if p.startswith("memory-group/")]
    assert groups == [g["id"] for g in windows.memory_groups()]
    timing = [(n, m) for k, n, m in launches if k == "timing"]
    assert timing[:3] == [(windows.timing_blocks()[0]["id"], m) for m in range(3)]


@FULL
def test_memory_workers_bind_their_group_probe(imported):
    _, _, scan, _, _, completed = aggregate.collect(imported["root"])
    probes = aggregate.probe_index(scan)
    for unit in windows.memory_units():
        record = completed[unit["id"]]["records"]["record.json"]
        probe = probes[record["probe_binding"]["probe_sequence"]]
        assert probe["charge"]["group"] == unit["group"]
        assert (
            probe["charge"]["invocation"]
            == scan["units"][unit["id"]][-1]["charge"]["invocation"]
        )
        assert (
            record["derived"]["primary_metric"]["name"]
            == "observation-phase peak working set"
        )


@FULL
def test_pilot_backup_copy_and_inventory_verify(imported):
    receipt = read(imported["root"] / "backups" / "pilot.json")
    location = Path(receipt["parent"]) / receipt["destination"]
    assert (location / "windows-001-sha256.csv").is_file()
    result = cli(
        imported["tmp"],
        imported["host"],
        "verify-backup",
        "--backup",
        str(location),
        "--transfer-sha256",
        receipt["transfer_sha256"],
        "--pilot",
    )
    assert result["verify"]["plan_sha256"] == receipt["verification"]["plan_sha256"]


@FULL
def test_offline_verification_rejects_tampered_raw_durations(imported, tmp_path):
    import shutil

    copy = tmp_path / "windows-001"
    shutil.copytree(imported["root"], copy)
    block = windows.timing_blocks()[5]["id"]
    (path,) = (copy / "invocations").glob(f"*/{block}/attempt-1/member-0.json")
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["body"]["cells"]["8"]["raw_duration_ns"][0] += 1
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="Sealed bytes differ"):
        aggregate.verify(copy)
    # A consistently re-sealed tampered record still differs from its receipt.
    path.unlink()
    publish(path, stored["body"])
    with pytest.raises(ValueError, match="differs from its seal"):
        aggregate.verify(copy)


@FULL
def test_offline_verification_rejects_a_rewritten_decision(imported, tmp_path):
    import shutil

    copy = tmp_path / "windows-001"
    shutil.copytree(imported["root"], copy)
    body = read(copy / aggregate.DECISION)
    body["sentinel"]["comparisons"][0]["fresh"] = "1/1"
    (copy / aggregate.DECISION).unlink()
    publish(copy / aggregate.DECISION, body)
    with history_patch(True), pytest.raises(ValueError, match="does not reproduce"):
        aggregate.verify(copy)


# ------------------------------------------------------------------ decision verification


def _copy(imported, tmp_path):
    import shutil

    copy = tmp_path / "windows-001"
    shutil.copytree(imported["root"], copy)
    return copy


def _schema3(copy):
    """The rerun of the original schema-3 verify (synthetic, as recorded)."""
    recorded = read(copy / aggregate.DECISION)["conditions"]["1"]["schema3_verify"]
    return lambda: dict(recorded)


@FULL
def test_decision_is_fully_rebuilt_in_live_and_backup_verification(imported):
    full = imported["verified"]["decision_verification"]
    assert full["complete"] is True and full["limitations"] == []
    assert full["historical_identity"].startswith("rebuilt from the evidence")
    assert full["conditions"].startswith("conditions 1 (integrity), 2, 4 and 5")
    assert full["schema3_verify"].startswith("rerun")
    receipt = read(imported["root"] / "backups" / "definitive.json")
    assert receipt["verification"]["decision_verification"] == full
    decision = read(imported["root"] / aggregate.DECISION)
    assert decision["historical"] == history.historical_identity(
        decision["historical"]["root"], decision["historical"]["inventory"]
    )


@FULL
def test_reduced_verification_names_its_limitations(imported, tmp_path):
    copy = _copy(imported, tmp_path)
    with history_patch(True):
        reduced = aggregate.verify(copy)["decision_verification"]
    assert reduced["complete"] is False
    assert reduced["conditions"] == "recorded only: no repository given"
    assert reduced["schema3_verify"] == "recorded only: not rerun"
    assert len(reduced["limitations"]) == 2


@FULL
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("inventory_sha256", "0" * 64),
        ("root", "C:/elsewhere"),
        ("integrity", {"status": "failed", "reason": "edited"}),
        ("canonical_plan", "1" * 64),
    ],
    ids=["inventory", "root", "integrity", "canonical-plan"],
)
def test_offline_verification_rejects_a_tampered_historical_identity(
    imported, tmp_path, field, value
):
    copy = _copy(imported, tmp_path)
    reseal(copy / aggregate.DECISION, lambda b: b["historical"].update({field: value}))
    with history_patch(True):
        for repo in (None, Path(".")):
            with pytest.raises(ValueError, match="identity differs"):
                aggregate.verify(copy, repo=repo, schema3=_schema3(copy))


@FULL
def test_offline_verification_rejects_tampered_condition_evidence(imported, tmp_path):
    copy = _copy(imported, tmp_path)
    reseal(
        copy / aggregate.DECISION,
        lambda b: b["conditions"]["2"].update(records_checked=1),
    )
    with history_patch(True):
        with pytest.raises(ValueError, match="Import conditions do not reproduce"):
            aggregate.verify(copy, repo=Path("."), schema3=_schema3(copy))
        # The stored aggregate embeds the decision, so it exposes the edit too.
        with pytest.raises(ValueError, match="Stored aggregate does not reproduce"):
            aggregate.verify(copy)
        # The decision check alone, without the repository, cannot see the edit
        # and says that the conditions were not recomputed: never a silent pass.
        reduced = aggregate.check_evidence(copy)["decision_verification"]
    assert reduced["complete"] is False
    assert any("not recomputed" in item for item in reduced["limitations"])


@FULL
def test_offline_verification_rejects_a_schema3_outcome_that_does_not_rerun(
    imported, tmp_path
):
    copy = _copy(imported, tmp_path)
    rerun = _schema3(copy)
    reseal(
        copy / aggregate.DECISION,
        lambda b: b["conditions"]["1"]["schema3_verify"].update(revision="0" * 40),
    )
    with (
        history_patch(True),
        pytest.raises(ValueError, match="schema-3 verify does not reproduce"),
    ):
        aggregate.verify(copy, schema3=rerun)


@FULL
def test_lost_historical_evidence_is_a_limitation_that_blocks_continuation(
    imported, tmp_path
):
    """A decision sealed on verified evidence that no longer verifies cannot be
    rebuilt: offline verification names the limitation and checks the branch rule
    from the recorded rows, and no live invocation may continue from it."""
    from types import SimpleNamespace

    copy = _copy(imported, tmp_path)

    def verified_then_lost(body):
        body["historical"]["inventory_sha256"] = "a" * 64
        body["historical"]["integrity"] = {"status": "passed", "files": 243}

    reseal(copy / aggregate.DECISION, verified_then_lost)
    with history_patch(True):
        checked = aggregate.check_evidence(
            copy, repo=Path("."), schema3=_schema3(copy)
        )["decision_verification"]
        assert checked["complete"] is False
        assert checked["historical_identity"].startswith("not rebuilt")
        assert checked["sentinel"].startswith("recorded only")
        live = SimpleNamespace(
            root=copy,
            host=SimpleNamespace(repo=Path(".")),
            schema3_evidence=_schema3(copy),
        )
        with pytest.raises(campaign.Blocked, match="only with limitations"):
            campaign.live_evidence(live)


# ------------------------------------------------------------------ worker power and probe binding


def _memory_case(imported):
    plan, plan_sha, scan, _, _, completed = aggregate.collect(imported["root"])
    unit = windows.memory_units((58,))[0]
    attempt = scan["units"][unit["id"]][-1]
    record = json.loads(json.dumps(completed[unit["id"]]["records"]["record.json"]))
    return plan, plan_sha, dict(attempt["charge"]), unit, record, scan


# case: [plan, plan_sha, charge, unit, record, scan]
def _later_probe(case):
    record, scan = case[4], case[5]
    probe = aggregate.probe_index(scan)[record["probe_binding"]["probe_sequence"]]
    case[2]["sequence"] = probe["charge"]["sequence"] - 1


def _other_invocation(case):
    case[2]["invocation"] = case[2]["invocation"] + 1


def _other_plan(case):
    case[2]["plan"] = "0" * 64


def _other_group(case):
    other = windows.memory_units((58,))[-1]
    assert other["group"] != case[3]["group"]
    case[3]["group"] = case[4]["group"] = other["group"]


def _other_runtime(case):
    case[4]["runtime"] = {**case[4]["runtime"], "hostname": "elsewhere"}


def _battery_after(case):
    case[4]["power"]["after_workload"] = {**POWER, "ac_online": False}


def _power_missing(case):
    del case[4]["power"]


@FULL
@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_later_probe, "earlier group probe"),
        (_other_invocation, "earlier group probe"),
        (_other_plan, "earlier group probe"),
        (_other_group, "earlier group probe"),
        (_other_runtime, "runtime record differs"),
        (_battery_after, "power around the workload"),
        (_power_missing, "power around the workload"),
    ],
    ids=[
        "probe-after-worker",
        "other-invocation",
        "other-plan",
        "other-group",
        "other-runtime",
        "battery-after-workload",
        "power-missing",
    ],
)
def test_memory_record_requires_its_own_earlier_probe_and_power(
    imported, mutate, reason
):
    case = list(_memory_case(imported))
    plan, plan_sha, charge, unit, record, scan = case
    probes = aggregate.probe_index(scan)
    assert aggregate.check_memory(
        record, plan, plan_sha, charge, dict(unit), imported["root"], probes
    )
    case[3] = dict(unit)
    mutate(case)
    plan, plan_sha, charge, unit, record, scan = case
    with pytest.raises(ValueError, match=reason):
        aggregate.check_memory(
            record, plan, plan_sha, charge, unit, imported["root"], probes
        )


@FULL
@pytest.mark.parametrize("change", ["battery", "scheme", "missing", "one-side"])
def test_admission_record_requires_power_around_each_schedule(imported, change):
    plan, _, _, _, _, completed = aggregate.collect(imported["root"])
    unit = windows.units()[windows.phase_units("admission")[0]]
    record = json.loads(json.dumps(completed[unit["id"]]["records"]["record.json"]))
    aggregate.check_admission(record, plan, unit)
    if change == "battery":
        record["power"]["singleton"]["before"] = {**POWER, "ac_online": False}
    elif change == "scheme":
        record["power"]["primary"]["after"] = {**POWER, "power_policy": "High"}
    elif change == "missing":
        del record["power"]
    else:
        del record["power"]["primary"]["after"]
    with pytest.raises(ValueError, match="power around the workload"):
        aggregate.check_admission(record, plan, unit)


def reseal(path, change):
    body = read(path)
    change(body)
    path.unlink()
    publish(path, body)


def _authorization(root):
    reseal(root / "authorization.json", lambda b: b.update(reviewer="someone-else"))


def _aggregate(root):
    (directory,) = (root / "aggregates").iterdir()
    reseal(directory / "results.json", lambda b: b["summary"].update(tampered=True))


def _manifest(root):
    path = sorted((root / "invocations").glob("*/invocation.json"))[1]
    reseal(path, lambda b: b.update(operator="other"))


def _charge(root):
    path = next(
        p
        for p in sorted((root / "ledger").glob("*.json"))
        if read(p)["kind"] == "timing"
    )
    reseal(path, lambda b: b.update(utc="2026-12-19T00:00:00.000000Z"))


def _receipt(root):
    sorted((root / "ledger").glob("*.sealed"))[100].unlink()


@FULL
@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_authorization, "Pilot backup does not cover the authorized evidence"),
        (_aggregate, "Stored aggregate does not reproduce"),
        (_manifest, "Authorized evidence changed or is missing"),
        (_charge, "Completion is bound to a different charge"),
        (_receipt, "unresolved attempt"),
    ],
    ids=["authorization", "aggregate", "manifest", "charge", "receipt"],
)
def test_offline_verification_rejects_tampered_evidence(
    imported, tmp_path, mutate, reason
):
    import shutil

    copy = tmp_path / "windows-001"
    shutil.copytree(imported["root"], copy)
    with history_patch(True):
        aggregate.verify(copy)  # the clean copy verifies
        mutate(copy)
        with pytest.raises(ValueError, match=reason):
            aggregate.verify(copy)


# ------------------------------------------------------------------ refusal and recovery


def test_power_off_stops_before_any_charge(tmp_path):
    host = make_host(
        tmp_path, power=lambda: {"ac_online": False, "power_policy": BALANCED}
    )
    with history_patch(False):
        result = cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
    assert result["stopped"] == "Stop"
    assert not ledger.read_charges(tmp_path / "out" / "windows-001")


def test_oracle_probe_failure_blocks_the_campaign(tmp_path):
    workers = FakeWorkers()
    workers.faults[(windows.invocation_probe_id(4), None, None)] = "oracle"
    host = make_host(tmp_path, workers)
    with history_patch(False):
        result = cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
        assert result["stopped"] == "Blocked"
        root = tmp_path / "out" / "windows-001"
        scan = ledger.scan(root)
        assert [p["status"] for p in scan["probes"]] == ["completed", "failed"]
        assert scan["probes"][1]["category"] == "oracle"
        again = cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
        assert again["stopped"] == "Blocked"
        assert len(ledger.read_charges(root)) == 3


def test_probe_runtime_difference_blocks(tmp_path):
    workers = FakeWorkers()
    workers.faults[(windows.invocation_probe_id(1), None, None)] = "runtime"
    host = make_host(tmp_path, workers)
    with history_patch(False):
        result = cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
    assert result["stopped"] == "Blocked"
    scan = ledger.scan(tmp_path / "out" / "windows-001")
    assert scan["probes"][0]["category"] == "runtime_contract"


def admitted_campaign(tmp_path, workers):
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    return host, root, result


def test_timing_oracle_failure_blocks_without_retry(tmp_path):
    workers = FakeWorkers()
    block = windows.timing_blocks()[0]["id"]
    workers.faults[(block, 1, 1)] = "oracle"
    with history_patch(False):
        host, root, _ = admitted_campaign(tmp_path, workers)
        result = cli(tmp_path, host, "pilot", "--operator", OPERATOR)
        assert result["stopped"] == "Blocked"
        attempts = ledger.scan(root)["units"][block]
        assert len(attempts) == 1 and attempts[0]["category"] == "oracle"
        assert (
            cli(tmp_path, host, "pilot", "--operator", OPERATOR)["stopped"] == "Blocked"
        )


def test_technical_failure_retries_once_then_exhausts(tmp_path):
    workers = FakeWorkers()
    unit = windows.memory_units((57,))[0]["id"]
    workers.faults[(unit, 1, None)] = 1
    workers.faults[(unit, 2, None)] = 1
    with history_patch(False):
        host, root, _ = admitted_campaign(tmp_path, workers)
        result = cli(tmp_path, host, "pilot", "--operator", OPERATOR)
        assert result["stopped"] == "Incomplete"
        attempts = ledger.scan(root)["units"][unit]
        assert [
            a["attempt"] if "attempt" in a else a["charge"]["attempt"] for a in attempts
        ] == [1, 2]
        assert all(a["category"] == "technical" for a in attempts)
        assert (
            cli(tmp_path, host, "pilot", "--operator", OPERATOR)["stopped"]
            == "Incomplete"
        )


def test_corrupt_record_is_technical_and_retried(tmp_path):
    workers = FakeWorkers()
    block = windows.timing_blocks()[1]["id"]
    workers.faults[(block, 1, 2)] = "corrupt"
    with history_patch(False):
        host, root, _ = admitted_campaign(tmp_path, workers)
        cli(tmp_path, host, "pilot", "--operator", OPERATOR)
        attempts = ledger.scan(root)["units"][block]
        assert [a["status"] for a in attempts] == ["failed", "completed"]
        assert attempts[0]["category"] == "technical"


def test_record_contract_difference_blocks(tmp_path):
    workers = FakeWorkers()
    unit = windows.admission_units()[3]["id"]
    workers.faults[(unit, 1, None)] = "runtime"
    with history_patch(False):
        _host, root, result = admitted_campaign(tmp_path, workers)
    assert result["stopped"] == "Blocked"
    assert ledger.scan(root)["units"][unit][0]["category"] == "runtime_contract"


def test_hard_admission_failure_stops_before_timing(tmp_path):
    workers = FakeWorkers()
    workers.incompatible.add(("C2-P25-W", 59, 4))
    with history_patch(False):
        host, _root, result = admitted_campaign(tmp_path, workers)
        assert result["status"] == "hard_failure"
        assert result["hard_failures"] == [windows.admission_id("C2-P25-W", 59, 4)]
        assert (
            cli(tmp_path, host, "pilot", "--operator", OPERATOR)["stopped"] == "Blocked"
        )


def test_one_thread_incompatibility_is_configuration_specific(tmp_path):
    workers = FakeWorkers()
    workers.incompatible.add(("C2-DYN-LIN", 60, 1))
    with history_patch(False):
        _host, root, result = admitted_campaign(tmp_path, workers)
    assert result["status"] == "complete"
    assert result["configuration_specific_failures"] == [
        windows.admission_id("C2-DYN-LIN", 60, 1)
    ]
    body = read(root / "admission.json")
    one = body["profiles"]["C2"]["single_image/threads-1"]
    assert one["eligible"]["C2-DYN-LIN"] is False
    assert (
        body["profiles"]["C2"]["single_image/threads-4"]["eligible"]["C2-DYN-LIN"]
        is True
    )


def test_singleton_degradation_is_profile_specific(tmp_path):
    workers = FakeWorkers()
    for seed in matrix.SEEDS:
        workers.degrade[("C2-DYN-LIN", seed, 4)] = 6
    with history_patch(False):
        _, root, result = admitted_campaign(tmp_path, workers)
    assert result["status"] == "complete"
    profiles = read(root / "admission.json")["profiles"]["C2"]
    assert profiles["single_image/threads-4"]["eligible"]["C2-DYN-LIN"] is False
    assert profiles["batch_throughput/threads-4"]["eligible"]["C2-DYN-LIN"] is True
    assert profiles["single_image/threads-1"]["eligible"]["C2-DYN-LIN"] is True


def test_one_thread_missing_admission_evidence_is_recorded(tmp_path):
    workers = FakeWorkers()
    unit = windows.admission_id("L0-FP32", 58, 1)
    workers.faults[(unit, 1, None)] = 1
    workers.faults[(unit, 2, None)] = 1
    with history_patch(False):
        host, root, result = admitted_campaign(tmp_path, workers)
        assert result["status"] == "complete", result
        assert result["missing"]["1"] == [unit]
        body = read(root / "admission.json")
        assert body["exhausted"] == [unit]
        assert body["profiles"]["L0"]["single_image/threads-1"]["complete"] is False
        assert body["profiles"]["L0"]["single_image/threads-4"]["complete"] is True
        # The model-seed shares one retry: its 4-thread worker ran once (3 launches).
        launches = aggregate.admission_launches(ledger.scan(root))
        assert launches[("L0-FP32", 58)] == 3
        assert "stopped" not in cli(
            tmp_path, host, "verify", "--no-condition-recompute"
        )


def test_interrupted_admission_seal_is_recovered_without_charge(tmp_path):
    workers = FakeWorkers()
    with history_patch(False):
        host, root, _ = admitted_campaign(tmp_path, workers)
        sealed = read(root / "admission.json")
        (root / "admission.json").unlink()
        charges = len(ledger.read_charges(root))
        status = cli(tmp_path, host, "status")
        assert status["admission_seal_missing"] is True
        result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
        assert result["recovered"] is True
        assert len(ledger.read_charges(root)) == charges
        assert read(root / "admission.json") == sealed


def test_continuation_requires_authorization_and_a_verified_backup(tmp_path):
    workers = FakeWorkers()
    with history_patch(False):
        host, root, _ = admitted_campaign(tmp_path, workers)
        cli(tmp_path, host, "pilot", "--operator", OPERATOR)
        with pytest.raises(ValueError, match="independent authorization"):
            cli(
                tmp_path,
                host,
                "continue",
                "--operator",
                OPERATOR,
                "--pilot-backup-transfer-sha256",
                "0" * 64,
            )
        with pytest.raises(ValueError, match="independent"):
            authorize(tmp_path, host, reviewer=OPERATOR)
        authorize(tmp_path, host)
        with pytest.raises(ValueError, match="backup"):
            cli(
                tmp_path,
                host,
                "continue",
                "--operator",
                OPERATOR,
                "--pilot-backup-transfer-sha256",
                "0" * 64,
            )
        made = cli(
            tmp_path,
            host,
            "backup",
            "--kind",
            "pilot",
            "--parent",
            str(backups(tmp_path)),
        )
        receipt = read(root / "backups" / "pilot.json")
        copy = Path(receipt["parent"]) / receipt["destination"] / receipt["root_name"]
        victim = next(copy.joinpath("invocations").rglob("member-0.json"))
        victim.write_bytes(victim.read_bytes() + b" ")
        with pytest.raises(ValueError, match="differs"):
            cli(
                tmp_path,
                host,
                "continue",
                "--operator",
                OPERATOR,
                "--pilot-backup-transfer-sha256",
                made["transfer_sha256"],
            )
        assert not any(c.get("phase") == "remaining" for c in ledger.read_charges(root))


def test_reviewer_cannot_operate_after_authorizing(tmp_path):
    workers = FakeWorkers()
    with history_patch(False):
        host, _root, _ = admitted_campaign(tmp_path, workers)
        cli(tmp_path, host, "pilot", "--operator", OPERATOR)
        authorize(tmp_path, host)
        made = cli(
            tmp_path,
            host,
            "backup",
            "--kind",
            "pilot",
            "--parent",
            str(backups(tmp_path)),
        )
        with pytest.raises(ValueError, match="reviewer"):
            cli(
                tmp_path,
                host,
                "continue",
                "--operator",
                REVIEWER,
                "--pilot-backup-transfer-sha256",
                made["transfer_sha256"],
            )


def test_interrupted_attempt_is_recovered_and_retried(tmp_path):
    workers = FakeWorkers()
    unit = windows.admission_units()[0]["id"]
    with history_patch(False):
        host = make_host(tmp_path, workers)
        root = plan_campaign(tmp_path, host)

        def interrupt(command, log, lock, env):
            raise KeyboardInterrupt

        host.launch = interrupt
        with pytest.raises(KeyboardInterrupt):
            cli(tmp_path, host, "admit", "--operator", OPERATOR)
        host.launch = workers
        result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
        assert result["status"] == "complete"
        scan = ledger.scan(root)
        probes = [p for p in scan["probes"] if p["status"] == "failed"]
        assert probes and probes[0]["category"] == "interrupted"
        assert ledger.unit_state(scan["units"][unit]) == "completed"


def test_plan_binds_contract_branches_and_conditions(tmp_path):
    host = make_host(tmp_path)
    with history_patch(False):
        root = plan_campaign(tmp_path, host)
    plan = read(root / "plan.json")
    assert plan["runtime"] == plan["registry"]["contract"]
    assert sorted(plan["runtime"]["configurations"]) == ["1", "4"]
    assert plan["budget"] == windows.EXPECTED_WINDOWS_BUDGET
    assert plan["import"]["branches"] == ["import", "rerun"]
    # Mandatory runtime provenance is the pinned plan copy, recorded separately
    # from the optional historical timing evidence.
    assert plan["import"]["plan_copy"] == plan["roots"]["benchmark_plan_copy"]
    assert plan["contract_source"]["file_sha256"] == wsources.BENCHMARK_PLAN_FILE
    assert plan["import"]["rerun"]["pairs"] == 60
    assert plan["import"]["conditions_before_plan"]["3"]["status"] == "passed"
    assert plan["matrix"]["l0-rerun"] == windows.l0_order()
    assert sorted(plan["pre_plan_probes"]) == ["1", "4"]
