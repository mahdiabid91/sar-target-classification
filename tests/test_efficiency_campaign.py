"""Schema-4 DGX campaign orchestration with a fake host and synthetic worker records.

The orchestrator, ledger, validators, aggregation and offline verification run
unchanged. Only host readers and worker processes are replaced: the fake launcher
writes the record a worker would publish. These tests qualify the bookkeeping and
decision logic; they do not qualify the real CUDA path.
"""

import dataclasses
import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from statistics import mean

import pytest
import torch
from torch.nn.functional import cross_entropy

from sar_classification._campaign_artifacts import record_sha256
from sar_classification.compression import dynamic_benchmark as benchmark
from sar_classification.compression import efficiency_aggregate as aggregate
from sar_classification.compression import efficiency_authorization as authorization
from sar_classification.compression import efficiency_campaign as campaign
from sar_classification.compression import efficiency_ledger as ledger
from sar_classification.compression import efficiency_matrix as matrix
from sar_classification.compression import efficiency_memory as memory
from sar_classification.compression import efficiency_runtime as runtime
from sar_classification.compression import efficiency_sources as sources
from sar_classification.compression import efficiency_statistics as stats
from sar_classification.compression.benchmark_campaign import _schedule
from sar_classification.compression.combined_ledger import identity, publish, read
from sar_classification.compression.pruning_plan import SEAL
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training.metrics import classification_metrics
from sar_classification.training.runtime import ordered_identifier_digest

REVISION = "a" * 40
OPERATOR = "operator-1"
REVIEWER = "reviewer-2"
IDS = [f"row-{i:03d}" for i in range(135)]
TARGETS = [0] * 25 + [1] * 84 + [2] * 26
PHASE = {
    "partition": "validation",
    "samples": 135,
    "ordered_identifiers_sha256": ordered_identifier_digest(IDS),
    "ordered_identifier_labels_sha256": ordered_identifier_digest(
        f"{i}\t{t}" for i, t in zip(IDS, TARGETS, strict=True)
    ),
    "class_counts": [25, 84, 26],
}
REGISTERED = {
    "python": "3.12.3",
    "os": "Linux-6.14.0-1015-nvidia-aarch64-with-glibc2.39",
    "torch": "2.6.0a0+ecf3bae40a.nv25.01",
    "torchvision": "0.20.0a0",
    "numpy": "1.26.4",
    "device": "cuda:0",
    "device_name": "NVIDIA GB10",
    "cuda_available": True,
    "cuda_version": "12.8",
    "cudnn_version": 90700,
    "dtype": "torch.float32",
    "amp": False,
    "tf32": False,
    "compiled": False,
    "deterministic_algorithms": True,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "cublas_workspace_config": ":4096:8",
    "cpu_threads": 2,
    "docker_image_id": runtime.REGISTERED_IMAGE,
    "imageio": "2.37.0",
    "tifffile": "2024.5.22",
}
GPU = {"name": "NVIDIA GB10", "uuid": "GPU-1234", "driver_version": "580.126.09"}
POWER = {"ac_online": True, "power_policy": {"policy0": "performance"}}
# What runtime.gpu_state records for a quiet GPU: flags and processes reported.
QUIET_GPU = {
    "throttle_flags": dict.fromkeys(runtime.GPU_BLOCKING, "Not Active"),
    "compute_processes": [],
    "wait": False,
    "wait_reasons": [],
    "unavailable": [],
}
LATENCY = {"C2-FP32": 4_000_000, "C2-P25-W": 3_000_000, "L0-FP32": 6_000_000}
ALLOCATED = {"C2-FP32": 40 * 2**20, "C2-P25-W": 30 * 2**20, "L0-FP32": 60 * 2**20}


# ------------------------------------------------------------------ synthetic data


def topology():
    """GB10-like: ten high-capacity and ten lower-capacity cores, no SMT."""
    return {
        cpu: {
            "cpu_capacity": 1024 if cpu >= 10 else 488,
            "core": str(cpu),
            "part_variant": ["0xd85" if cpu >= 10 else "0xd87", "0x0"],
            "max_frequency_khz": "3900000" if cpu >= 10 else "2800000",
            "caches": [],
        }
        for cpu in range(20)
    }


def replay_record(binding, schedule, predictions):
    logits = [
        [0.25 * (j + 1) + (2.0 if j == p else 0.0) for j in range(3)]
        for p in predictions
    ]
    tensor = torch.tensor(logits, dtype=torch.float32)
    labels = torch.tensor(TARGETS)
    numerator = sum(
        len(x) * cross_entropy(x, y).item()
        for x, y in zip(
            tensor.split(list(schedule)), labels.split(list(schedule)), strict=True
        )
    )
    metrics = classification_metrics(TARGETS, predictions, OPENSARSHIP_CLASSES)
    per = list(metrics["per_class"].values())
    metrics.update(
        unweighted_cross_entropy=numerator / 135,
        cross_entropy_numerator=numerator,
        cross_entropy_denominator=135,
        expected_samples=135,
        processed_samples=135,
        correct_predictions=sum(metrics["confusion_matrix"][i][i] for i in range(3)),
        accuracy_pct=100
        * sum(metrics["confusion_matrix"][i][i] for i in range(3))
        / 135,
        macro_f1=mean(r["f1"] for r in per),
        balanced_accuracy=mean(r["recall"] for r in per),
    )
    return {
        "binding": binding,
        "identifiers": IDS,
        "targets": TARGETS,
        "predictions": predictions,
        "metrics": metrics,
        "batch_sizes": list(schedule),
        "logits": tensor.tolist(),
    }


def predictions_for(model, seed, schedule="primary", degrade=0):
    """Mostly correct predictions; ``degrade`` flips Cargo true positives."""
    predictions = list(TARGETS)
    predictions[25 + seed % 7] = 0  # one Bulk Carrier called Cargo
    for i in range(degrade):
        predictions[i] = 1
    return predictions


def reference(model, seed):
    record = replay_record({}, matrix.PRIMARY_SCHEDULE, predictions_for(model, seed))
    return {
        "kind": "synthetic",
        "row_predictions": True,
        "identifiers": IDS,
        "targets": TARGETS,
        "predictions": record["predictions"],
        "confusion_matrix": record["metrics"]["confusion_matrix"],
        "unweighted_cross_entropy": record["metrics"]["unweighted_cross_entropy"],
    }


def workloads():
    result = {}
    for mode, rows in (("model_only", 135), ("preprocessing_inclusive", 538)):
        schedules = {}
        for size in matrix.BATCH_SIZES:
            batches = _schedule(rows, size, mode)
            sizes = [len(b) for b in batches]
            schedules[str(size)] = {
                "row_indices": batches,
                "schedule_sha256": benchmark._record_digest(batches),
                "warmup_batch_image_counts": sizes[: matrix.WARMUP],
                "timed_batch_image_counts": sizes[matrix.WARMUP :],
                "processed_images": sum(sizes[matrix.WARMUP :]),
            }
        result[mode] = {"schedules": schedules}
    return result


def registry_report():
    entries = {}
    for model in matrix.DGX_MODELS:
        for seed in matrix.SEEDS:
            if model == "C2-P25-W":
                epoch, digest, state, seal = sources.COMPACT[seed]
                seal_record = {
                    "kind": "class_aware_completion",
                    "canonical_sha256": seal,
                }
                qualification = {
                    "kind": "class_aware_gates",
                    "checks": {
                        "structural_verification": True,
                        "five_valid_pairs": True,
                    },
                }
            else:
                epoch, digest = sources.STRATEGY_A[model][seed]
                state = (
                    hashlib.sha256(f"{model}{seed}".encode()).hexdigest()
                    if model == "C2-FP32"
                    else None
                )
                seal_record = {"kind": "fitting_completion_manifest", "sha256": SEAL}
                qualification = {"kind": "reference"}
            entries[f"{model}/{matrix.seed_key(seed)}"] = {
                "model": model,
                "seed": seed,
                "epoch": epoch,
                "checkpoint_sha256": digest,
                "bytes": sources.ARTIFACT_BYTES[model],
                "parameters": sources.COMPLEXITY[model][0],
                "macs_per_image": sources.COMPLEXITY[model][1],
                "tensor_state_sha256": state,
                "seal": seal_record,
                "qualification": qualification,
                "reference": reference(model, seed),
            }
    return {
        "schema_version": matrix.SCHEMA,
        "protocol": {"lf_sha256": matrix.PROTOCOL_SHA256},
        "fitting_completion_sha256": SEAL,
        "selection_registry_blob": sources.registry_blob(),
        "sources": entries,
        "registered_runtime": REGISTERED,
        "validation_phase": PHASE,
        "inputs": {"bundle_inventory_sha256": sources.BUNDLE_INVENTORY},
        "workloads": workloads(),
    }


# ------------------------------------------------------------------ fake workers


class FakeWorkers:
    """Writes the record each worker would publish; faults are injected by unit."""

    def __init__(self):
        self.faults = {}
        self.launches = []
        self.self_check_ok = True
        self.self_check_runtime = {}
        self.incompatible = set()
        self.degrade = {}
        self.source = benchmark._measurement_source_digest(benchmark._REPO)

    def __call__(self, command, log, lock):
        del lock
        args = dict(zip(command[3::2], command[4::2], strict=False))
        root = Path(args["--root"])
        charge = read(ledger.charge_path(root, int(args["--charge"])))
        member = int(args["--member"]) if "--member" in args else None
        self.launches.append((charge.get("unit", "self-check"), member))
        log.write_text("synthetic worker\n", encoding="utf-8")
        fault = self.faults.get((charge.get("unit"), charge.get("attempt"), member))
        if isinstance(fault, int):
            return fault
        if fault == "interrupt":
            # The host interrupts the orchestrator itself while a worker runs.
            raise KeyboardInterrupt
        directory = ledger.attempt_dir(root, charge)
        if charge["kind"] == "self-check":
            record = self.self_check(root, charge)
            if self.self_check_runtime:
                record["runtime"].update(self.self_check_runtime)
            publish(directory / "record.json", record)
            return 0 if self.self_check_ok else 4
        plan = read(root / "plan.json")
        unit = matrix.dgx_units()[charge["unit"]]
        if unit["kind"] == "timing":
            record = self.timing(root, plan, charge, unit, member)
            name = f"member-{member}.json"
        elif unit["kind"] == "memory":
            record, name = self.memory(root, plan, charge, unit), "record.json"
        else:
            record, name = self.admission(root, plan, charge, unit), "record.json"
        if fault == "corrupt":
            record["cells" if unit["kind"] == "timing" else "kind"] = "corrupt"
        elif fault == "runtime":
            record["runtime"]["driver_version"] = "580.999.01"
        elif fault == "checkpoint":
            record["checkpoint"]["checkpoint_sha256"] = "0" * 64
        elif fault == "source":
            record["measurement_source_sha256"] = "f" * 64
        publish(directory / name, record)
        return 0

    def contract(self, root):
        if (root / "plan.json").exists():
            return read(root / "plan.json")["runtime"]
        return read(root / "preflight.json")["runtime"]

    def common(self, root, plan, charge, unit, model, member):
        state = plan["registry"]["sources"][f"{model}/{matrix.seed_key(unit['seed'])}"]
        observed = (
            state["tensor_state_sha256"]
            or hashlib.sha256(f"{model}{unit['seed']}".encode()).hexdigest()
        )
        return {
            "schema_version": matrix.SCHEMA,
            "plan_sha256": identity(root / "plan.json")["canonical_sha256"],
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
            "threads": 2,
            "interop_threads": 1,
            "reviewed_revision": plan["reviewed_revision"],
            "measurement_source_sha256": self.source,
            "runtime": dict(plan["runtime"]["expected"]),
            "numerics": dict(aggregate.NUMERICS),
            "checkpoint": {
                "checkpoint_sha256": state["checkpoint_sha256"],
                "epoch": state["epoch"],
                "bytes": state["bytes"],
                "state_sha256": observed,
                "load_ns": {"total": 1000},
            },
        }

    def self_check(self, root, charge):
        result = {
            "executions": 40,
            "synchronized": {"wall_ns": [2_100_000] * 10, "event_ms": [2.0] * 10},
            "unsynchronized_control": {
                "wall_ns": [90_000 if self.self_check_ok else 3_000_000] * 10,
                "event_ms": [2.0] * 10,
            },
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
        result.update(benchmark.evaluate_self_check(result))
        return {
            "kind": "cuda_self_check",
            "runtime": dict(self.contract(root)["expected"]),
            "numerics": dict(aggregate.NUMERICS),
            "self_check": matrix.SELF_CHECK,
            "result": result,
            "charge_sequence": charge["sequence"],
        }

    def timing(self, root, plan, charge, unit, member):
        model = unit["members"][member]
        record = self.common(root, plan, charge, unit, model, member)
        workload = plan["registry"]["workloads"][unit["workload"]]
        cells = {}
        for position, size in enumerate(map(str, matrix.BATCH_SIZES)):
            scheduled = workload["schedules"][size]
            base = LATENCY[model] * int(size) // 8 + unit["repetition"] * 1000
            raw = [base + (i * 7919) % 50_000 for i in range(matrix.TIMED)]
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
                },
                "power_before": dict(POWER),
                "power_after": dict(POWER),
                "position": position,
            }
            cell.update(stats.presentation(stats.exact_summary(raw, processed)))
            cells[size] = cell
        return {**record, "kind": "timing_worker", "cells": cells}

    def memory(self, root, plan, charge, unit):
        model = unit["model"]
        record = self.common(root, plan, charge, unit, model, None)
        counters = {"alloc": 0, "peak": 0, "reserved": 0, "rss": 500 * 2**20}

        def bump(amount):
            counters["alloc"] += amount
            counters["peak"] = max(counters["peak"], counters["alloc"])
            counters["reserved"] = max(counters["reserved"], counters["alloc"])

        def batch(_):
            bump(unit["batch_size"] * 2**16)
            bump(-unit["batch_size"] * 2**16)
            return "output"

        def reset():
            counters["peak"] = counters["alloc"]

        ops = memory.MemoryOperations(
            inputs=lambda: bump(2**20),
            load=lambda: bump(ALLOCATED[model]),
            warmup_batch=batch,
            observed_batch=batch,
            synchronize=lambda: None,
            host=lambda: {"rss_bytes": counters["rss"], "hwm_bytes": counters["rss"]},
            rss=lambda: counters["rss"],
            reset_hwm=lambda: True,
            system=lambda: {"free_bytes": 10**11, "total_bytes": 128 * 10**9},
            allocator=lambda: {
                "allocated_bytes": counters["alloc"],
                "max_allocated_bytes": counters["peak"],
                "reserved_bytes": counters["reserved"],
                "max_reserved_bytes": counters["reserved"],
            },
            reset_peaks=reset,
        )
        raw = memory.run_phases(ops)
        scheduled = plan["registry"]["workloads"][unit["workload"]]["schedules"][
            str(unit["batch_size"])
        ]
        counts = (
            scheduled["warmup_batch_image_counts"]
            + scheduled["timed_batch_image_counts"]
        )[:40]
        return {
            **record,
            "kind": "memory_worker",
            "schedule_sha256": scheduled["schedule_sha256"],
            "batches": {"warmup": 20, "observed": 20, "image_counts": counts},
            "raw": raw,
            "derived": memory.derive(raw),
        }

    def admission(self, root, plan, charge, unit):
        record = self.common(root, plan, charge, unit, unit["model"], None)
        binding = {
            "plan_sha256": record["plan_sha256"],
            "unit": unit["id"],
            "model": unit["model"],
            "seed": unit["seed"],
            "checkpoint_sha256": record["checkpoint"]["checkpoint_sha256"],
            "state_sha256": record["checkpoint"]["state_sha256"],
        }
        primary = predictions_for(unit["model"], unit["seed"])
        if (unit["model"], unit["seed"]) in self.incompatible:
            primary = list(primary)
            primary[100] = 0
        singleton = predictions_for(
            unit["model"],
            unit["seed"],
            degrade=self.degrade.get((unit["model"], unit["seed"]), 0),
        )
        return {
            **record,
            "kind": "admission_worker",
            "binding": binding,
            "primary": replay_record(binding, matrix.PRIMARY_SCHEDULE, primary),
            "singleton": replay_record(binding, matrix.SINGLETON_SCHEDULE, singleton),
        }


class Clock:
    def __init__(self):
        self.value = datetime(2026, 12, 20, tzinfo=timezone.utc)

    def __call__(self):
        self.value += timedelta(seconds=1)
        return self.value


def make_host(tmp_path, workers=None, idle=0.97):
    report = registry_report()
    staged = tmp_path / "staged"
    staged.mkdir(exist_ok=True)

    @contextmanager
    def resolve_sources(snapshot, class_aware, bundle=None):
        del snapshot, class_aware, bundle
        yield report, staged, (None, None)

    return campaign.Host(
        idle=lambda: idle,
        power=lambda: dict(POWER),
        gpu_state=lambda: json.loads(json.dumps(QUIET_GPU)),
        gpu_identity=lambda: dict(GPU),
        topology=topology,
        dgx_os=lambda: "7.3.1",
        cpu_model=lambda: "part 0xd85 variant 0x0; part 0xd87 variant 0x0",
        matmul_precision=lambda: "highest",
        git=lambda: {"commit": REVISION, "dirty": False},
        launch=workers or FakeWorkers(),
        free_disk=lambda root: 10**13,
        now=Clock(),
        environ={
            "OMP_NUM_THREADS": "2",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "SAR_DGX_IMAGE_ID": runtime.REGISTERED_IMAGE,
        },
        resolve_sources=resolve_sources,
    )


def cli(tmp_path, host, *args):
    root = tmp_path / "out" / "dgx-001"
    inputs = []
    if args[0] in ("self-check", "plan", "admit", "pilot", "continue", "preflight"):
        inputs = [
            "--snapshot",
            str(tmp_path / "fitting"),
            "--class-aware",
            str(tmp_path / "archive"),
            "--bundle",
            str(tmp_path / "bundle"),
            "--confirm-mains-powered",
        ]
    return campaign.main([args[0], "--root", str(root), *inputs, *args[1:]], host=host)


def plan_campaign(tmp_path, host):
    for command in ("self-check", "plan"):
        cli(
            tmp_path,
            host,
            command,
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
    return tmp_path / "out" / "dgx-001"


def backups(tmp_path):
    parent = tmp_path / "bk"
    parent.mkdir(exist_ok=True)
    return parent


def authorize(tmp_path, host, reviewer=REVIEWER, hours="20", **extra):
    args = [
        "authorize",
        "--reviewer",
        reviewer,
        "--available-hours",
        hours,
        "--access-expiry-utc",
        extra.get("expiry", "2027-01-15T00:00:00Z"),
        "--backup-transfer-hours",
        extra.get("reserve", "2"),
        "--backup-parent",
        str(extra.get("parent", backups(tmp_path))),
    ]
    if extra.get("attest", True):
        args.append("--attest-no-comparison")
    return cli(tmp_path, host, *args)


# ------------------------------------------------------------------ full campaign


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("campaign")
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    admitted = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    piloted = cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    pilot_aggregate = cli(tmp_path, host, "aggregate")
    authorized = authorize(tmp_path, host)
    pilot_backup = cli(
        tmp_path, host, "backup", "--kind", "pilot", "--parent", str(tmp_path / "bk")
    )
    continued = cli(
        tmp_path,
        host,
        "continue",
        "--operator",
        OPERATOR,
        "--pilot-backup-transfer-sha256",
        pilot_backup["transfer_sha256"],
    )
    final = cli(tmp_path, host, "aggregate")
    verified = cli(tmp_path, host, "verify")
    definitive = cli(
        tmp_path,
        host,
        "backup",
        "--kind",
        "definitive",
        "--parent",
        str(tmp_path / "bk"),
    )
    return {
        "tmp": tmp_path,
        "host": host,
        "root": root,
        "admitted": admitted,
        "piloted": piloted,
        "pilot_aggregate": pilot_aggregate,
        "authorized": authorized,
        "pilot_backup": pilot_backup,
        "continued": continued,
        "final": final,
        "verified": verified,
        "definitive": definitive,
    }


def test_full_campaign_reaches_the_frozen_planned_budget(completed):
    root = completed["root"]
    scan = ledger.scan(root)
    totals = scan["totals"]
    planned = matrix.EXPECTED_DGX_BUDGET["planned"]
    assert totals["timed_batches"] == planned["timed_batches"] == 40_500
    assert totals["timing_warmup_batches"] == 8_100
    assert totals["memory_warmup_batches"] == totals["memory_observed_batches"] == 1_800
    assert totals["admission_forward_batches"] == 2_100
    assert totals["model_forward_batches"] == planned["model_forward_batches"] == 54_300
    assert totals["admission_launches"] == 15
    assert totals["timing_block_retries"] == totals["memory_worker_retries"] == 0
    # self-check, plan, admit, pilot, continue: one self-check each.
    assert totals["execution_invocations"] == totals["cuda_self_checks"] == 5
    assert totals["cuda_self_check_executions"] == 200
    assert completed["admitted"]["status"] == "complete"
    assert completed["final"]["campaign"]["state"] == "complete"
    assert completed["verified"]["verified_units"] == 150
    assert completed["verified"]["current_aggregate_stored"] is True


def test_launch_order_and_blocks_follow_the_frozen_matrix(completed):
    launches = completed["host"].launch.launches
    units = [u for u, _ in launches if u != "self-check"]
    order = []
    for u in units:
        if not order or order[-1] != u:
            order.append(u)
    assert order == matrix.dgx_execution_order()
    block = [(u, m) for u, m in launches if u == matrix.block_id(57, "G-DEV", 2)]
    assert [m for _, m in block] == [0, 1, 2]
    assert matrix.dgx_block_members(2) == ("C2-P25-W", "C2-FP32", "L0-FP32")


def test_selection_is_reconstructed_from_raw_records(completed):
    root = completed["root"]
    results, pointer = aggregate.aggregate(root)
    assert pointer == completed["final"]["aggregate"]
    c2 = {p["profile"]: p for p in results["selections"]["C2"]}
    assert c2["single_image"]["selected"] == "C2-P25-W"
    assert c2["batch_throughput"]["selected"] == "C2-P25-W"
    assert c2["storage"]["selected"] == "C2-P25-W"
    assert all(p["selected"] == "L0-FP32" for p in results["selections"]["L0"])
    ratio = results["timing"]["matched_ratios"]["C2-P25-W_vs_C2-FP32/G-DEV/B=1"]
    assert ratio["seeds"] == 5 and ratio["latency_speedup"]["seeds_above_one"] == 5
    # Observation-phase peak allocated: inputs + weights + one B=1 activation.
    expected = Fraction(2**20 + 30 * 2**20 + 2**16, 2**20 + 40 * 2**20 + 2**16)
    evidence = c2["single_image"]["evidence"]["memory"]
    assert [stats.from_text(v) for v in evidence] == [expected] * 5
    assert results["memory"]["scope"].startswith("Allocator figures exclude")


def test_pilot_was_authorized_backed_up_and_reproduced(completed):
    root = completed["root"]
    receipt = read(root / "backups" / "pilot.json")
    assert receipt["transfer_sha256"] == completed["pilot_backup"]["transfer_sha256"]
    authorization = read(root / "authorization.json")
    assert authorization["reviewer"] == REVIEWER
    assert authorization["operators"] == [OPERATOR]
    assert all(authorization["criteria"].values())
    pilot_aggregate = completed["pilot_aggregate"]
    assert pilot_aggregate["campaign"]["state"] == "incomplete"
    assert (
        pilot_aggregate["aggregate"]["canonical_sha256"]
        in (completed["verified"]["verified_aggregates"])
    )
    # Pilot records carry into the definitive aggregate and are not repeated.
    scan = ledger.scan(root)
    for uid in matrix.phase_units("pilot"):
        assert len(scan["units"][uid]) == 1


def test_definitive_backup_verifies_after_independent_extraction(completed, tmp_path):
    receipt = read(completed["root"] / "backups" / "definitive.json")
    result = campaign.main(
        [
            "verify-backup",
            "--backup",
            completed["definitive"]["backup"],
            "--transfer-sha256",
            receipt["transfer_sha256"],
            "--scratch",
            str(tmp_path),
        ]
    )
    assert result["campaign"]["state"] == "complete"
    assert result["current_aggregate_stored"] is True


def test_offline_verification_rejects_tampered_raw_durations(completed, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(completed["root"], copy)
    block = matrix.block_id(58, "G-E2E", 3)
    attempt = ledger.scan(copy)["units"][block][-1]
    path = ledger.attempt_dir(copy, attempt["charge"]) / "member-1.json"
    record = read(path)
    record["cells"]["8"]["raw_duration_ns"][0] += 1
    path.unlink()
    publish(path, record)
    with pytest.raises(ValueError, match="differs from its seal"):
        aggregate.verify(copy)


def test_offline_verification_rejects_a_rewritten_aggregate(completed, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(completed["root"], copy)
    digest = completed["final"]["aggregate"]["canonical_sha256"]
    path = copy / "aggregates" / digest / "results.json"
    body = read(path)
    body["selections"]["C2"][0]["selected"] = "C2-FP32"
    path.unlink()
    publish(path, body)
    with pytest.raises(ValueError, match="does not reproduce"):
        aggregate.verify(copy)


def test_status_is_read_only(completed):
    root = completed["root"]
    before = sorted(p.as_posix() for p in root.rglob("*"))
    report = campaign.status(root)
    assert report["phases"]["remaining"]["completed"] == 108
    assert sorted(p.as_posix() for p in root.rglob("*")) == before


# ------------------------------------------------------------------ fault paths


def test_preplan_self_check_failure_blocks_plan(tmp_path):
    workers = FakeWorkers()
    workers.self_check_ok = False
    host = make_host(tmp_path, workers)
    result = cli(
        tmp_path,
        host,
        "plan",
        "--operator",
        OPERATOR,
        "--reviewed-revision",
        REVISION,
    )
    root = tmp_path / "out" / "dgx-001"
    assert result["stopped"] == "Blocked"
    assert not (root / "plan.json").exists()
    scan = ledger.scan(root)
    assert scan["self_checks"][0]["category"] == "self_check"
    assert scan["totals"]["execution_invocations"] == 1


def test_idle_guard_stops_without_charging(tmp_path):
    host = make_host(tmp_path, idle=0.5)
    host.idle = lambda: 0.5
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
    assert ledger.read_charges(tmp_path / "out" / "dgx-001") == []


def test_wrong_revision_or_dirty_checkout_is_refused(tmp_path):
    host = make_host(tmp_path)
    host.git = lambda: {"commit": REVISION, "dirty": True}
    with pytest.raises(ValueError, match="clean reviewed revision"):
        cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )


def test_newly_bound_field_inconsistent_with_validated_environment(tmp_path):
    host = make_host(tmp_path)
    host.gpu_identity = lambda: {**GPU, "driver_version": "580.999.01"}
    result = cli(tmp_path, host, "preflight")
    assert result["stopped"] == "RuntimeContractError"


def test_technical_failure_retries_once_in_a_fresh_sibling(tmp_path):
    workers = FakeWorkers()
    unit = matrix.admission_id("L0-FP32", 58)
    workers.faults[(unit, 1, None)] = 1
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    admitted = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert admitted["status"] == "complete"
    attempts = ledger.scan(root)["units"][unit]
    assert [a["status"] for a in attempts] == ["failed", "completed"]
    assert attempts[1]["charge"]["retry_of"] == attempts[0]["failure"]
    first, second = (ledger.attempt_dir(root, a["charge"]) for a in attempts)
    assert first != second and first.parent == second.parent
    assert ledger.scan(root)["totals"]["admission_launches"] == 16


def test_second_technical_failure_exhausts_the_unit(tmp_path):
    workers = FakeWorkers()
    unit = matrix.admission_id("C2-FP32", 57)
    workers.faults[(unit, 1, None)] = 1
    workers.faults[(unit, 2, None)] = 1
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert result["stopped"] == "Incomplete"
    assert ledger.unit_state(ledger.scan(root)["units"][unit]) == "exhausted"


def test_runtime_contract_failure_blocks_without_retry(tmp_path):
    workers = FakeWorkers()
    unit = matrix.admission_id("C2-P25-W", 57)
    workers.faults[(unit, 1, None)] = 3
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert result["stopped"] == "Blocked"
    attempts = ledger.scan(root)["units"][unit]
    assert len(attempts) == 1 and attempts[0]["category"] == "runtime_contract"
    again = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert again["stopped"] == "Blocked"


def test_corrupt_record_is_a_technical_failure(tmp_path):
    workers = FakeWorkers()
    unit = matrix.admission_id("L0-FP32", 61)
    workers.faults[(unit, 1, None)] = "corrupt"
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    assert cli(tmp_path, host, "admit", "--operator", OPERATOR)["status"] == "complete"
    attempts = ledger.scan(root)["units"][unit]
    assert attempts[0]["category"] == "technical"


def test_interrupted_attempt_is_recovered_and_retried(tmp_path):
    workers = FakeWorkers()
    uid = matrix.admission_id("C2-FP32", 59)
    workers.faults[(uid, 1, None)] = "interrupt"
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    with pytest.raises(KeyboardInterrupt):
        cli(tmp_path, host, "admit", "--operator", OPERATOR)
    first = ledger.scan(root)["units"][uid]
    assert [a["status"] for a in first] == ["interrupted"]
    completed_before = {
        u
        for u, a in ledger.scan(root)["units"].items()
        if a[-1]["status"] == "completed"
    }
    # The unresolved attempt is evidence-consistent and blocks nothing but itself.
    aggregate.check_evidence(root)
    assert cli(tmp_path, host, "admit", "--operator", OPERATOR)["status"] == "complete"
    attempts = ledger.scan(root)["units"][uid]
    assert [a.get("category") for a in attempts] == ["interrupted", None]
    assert ledger.scan(root)["totals"]["execution_invocations"] == 4
    # The interrupted attempt is preserved; the retry ran in a fresh sibling
    # directory under the new invocation, which references every unit it reused.
    first_dir, second_dir = (ledger.attempt_dir(root, a["charge"]) for a in attempts)
    assert first_dir.parts[-5] == "003" and second_dir.parts[-5] == "004"
    assert (first_dir / "failure.json").exists()
    assert first_dir.parent.name == second_dir.parent.name == "seed-0059"
    manifest = read(aggregate.manifest_path(root, 4))
    assert set(manifest["references"]) == completed_before
    for unit, row in manifest["references"].items():
        attempt = ledger.scan(root)["units"][unit][-1]
        assert (
            row["attempt"]
            == ledger.attempt_dir(root, attempt["charge"]).relative_to(root).as_posix()
        )
        assert Path(row["absolute_attempt"]).is_absolute()
    assert manifest["plan_sha256"] == identity(root / "plan.json")["canonical_sha256"]
    assert manifest["cpu_affinity"] == [10, 11, 12, 13]
    aggregate.verify(root)


def test_hard_admission_failure_stops_before_timing(tmp_path):
    workers = FakeWorkers()
    workers.incompatible.add(("L0-FP32", 60))
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    admitted = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert admitted["status"] == "hard_failure"
    assert admitted["hard_failures"] == [matrix.admission_id("L0-FP32", 60)]
    assert cli(tmp_path, host, "pilot", "--operator", OPERATOR)["stopped"] == "Blocked"
    results, _ = aggregate.aggregate(root)
    assert results["campaign"]["state"] == "failed"
    assert {p["decision"] for p in results["selections"]["C2"]} == {"no_decision"}


def test_singleton_ineligibility_is_profile_specific(tmp_path):
    workers = FakeWorkers()
    for seed in matrix.SEEDS:
        workers.degrade[("C2-P25-W", seed)] = 6  # six Cargo true positives lost
    host = make_host(tmp_path, workers)
    plan_campaign(tmp_path, host)
    admitted = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert admitted["status"] == "complete"
    profiles = admitted["profiles"]
    assert profiles["single_image"]["eligible"] == {"C2-P25-W": False}
    assert profiles["batch_throughput"]["eligible"] == {"C2-P25-W": True}


# ------------------------------------------------------------------ pilot gate
#
# ``piloted`` is shared: the refusal tests below use it before ``backed_up``
# authorizes and backs it up. Every fault injected into ``backed_up`` is undone.


@pytest.fixture(scope="module")
def piloted(tmp_path_factory):
    """Plan, admission and the seed-57 pilot; not yet authorized."""
    tmp_path = tmp_path_factory.mktemp("piloted")
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    cli(tmp_path, host, "admit", "--operator", OPERATOR)
    cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    return {"tmp": tmp_path, "host": host, "root": root}


def charge_count(root):
    return len(ledger.read_charges(root))


def test_authorization_requires_an_independent_reviewer_and_capacity(piloted):
    tmp_path, host, root = piloted["tmp"], piloted["host"], piloted["root"]
    with pytest.raises(ValueError, match="independent"):
        authorize(tmp_path, host, reviewer=OPERATOR.upper())
    with pytest.raises(ValueError, match="attestation"):
        authorize(tmp_path, host, attest=False)
    with pytest.raises(ValueError, match="capacity_hours"):
        authorize(tmp_path, host, hours="0.0001")
    with pytest.raises(ValueError, match="capacity_before_expiry"):
        authorize(tmp_path, host, expiry="2026-12-20T00:10:00Z")
    with pytest.raises(ValueError, match="backup parent does not exist"):
        authorize(tmp_path, host, parent=tmp_path / "absent")
    with pytest.raises(ValueError, match="overlaps"):
        authorize(tmp_path, host, parent=root / "ledger")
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
    assert not (root / "authorization.json").exists()


@pytest.mark.parametrize(
    ("hours", "reserve", "expiry", "message"),
    [
        ("0", "2", "2027-01-15T00:00:00Z", "hours must be positive"),
        ("-3", "2", "2027-01-15T00:00:00Z", "hours must be positive"),
        ("20", "0", "2027-01-15T00:00:00Z", "transfer hours must be positive"),
        ("20", "-0.5", "2027-01-15T00:00:00Z", "transfer hours must be positive"),
        ("20", "2", "2027-01-15T00:00:00", "UTC offset"),
        ("20", "2", "2026-01-01T00:00:00Z", "after the authorization time"),
        ("20", "2", "tomorrow", "Invalid DGX access expiry"),
    ],
)
def test_authorization_validates_hours_reserve_and_expiry(
    piloted, hours, reserve, expiry, message
):
    with pytest.raises(ValueError, match=message):
        authorize(
            piloted["tmp"],
            piloted["host"],
            hours=hours,
            reserve=reserve,
            expiry=expiry,
        )
    assert not (piloted["root"] / "authorization.json").exists()


def _disk_requirement(root):
    evidence = aggregate.check_evidence(root)
    inventory = authorization.root_inventory(root)
    _, measurement = authorization.pilot_review(
        root, evidence["scan"], evidence["admission"], evidence["completed"], inventory
    )
    ample = {"path": "x", "free_bytes": 10**15}
    fits = authorization.capacity(
        measurement,
        authorization.operator_inputs(20, "2027-01-15T00:00:00Z", 2),
        {"output": {**ample, "device": 1}, "backup": {**ample, "device": 2}},
        datetime(2026, 12, 20, tzinfo=timezone.utc),
    )
    checks = fits["disk"]["checks"]
    return checks["output"]["required_bytes"], checks["backup"]["required_bytes"]


def test_capacity_checks_each_filesystem_and_their_sum(piloted):
    tmp_path, root = piloted["tmp"], piloted["root"]
    before = charge_count(root)
    output, backup = _disk_requirement(root)
    parent = backups(tmp_path)
    assert backup > output > 0

    def host_with(devices, free):
        def which(path):
            return "backup" if Path(path) == parent else "output"

        return dataclasses.replace(
            piloted["host"],
            filesystem=lambda path: devices[which(path)],
            free_disk=lambda path: free[which(path)],
        )

    cases = [
        # Separate filesystems: the output side lacks one byte.
        ({"output": 1, "backup": 2}, {"output": output - 1, "backup": 10**15}),
        # Separate filesystems: the backup side lacks one byte (archives and
        # the temporary extraction are charged to the backup filesystem).
        ({"output": 1, "backup": 2}, {"output": 10**15, "backup": backup - 1}),
        # One shared filesystem: each requirement alone fits, their sum does not.
        ({"output": 7, "backup": 7}, {"output": backup + 1, "backup": backup + 1}),
    ]
    for devices, free in cases:
        with pytest.raises(ValueError, match="capacity_disk"):
            authorize(tmp_path, host_with(devices, free))
    assert charge_count(root) == before
    assert not (root / "authorization.json").exists()


@pytest.fixture(scope="module")
def backed_up(piloted):
    """``piloted`` after the independent authorization and the pilot backup."""
    tmp_path, host = piloted["tmp"], piloted["host"]
    authorized = authorize(tmp_path, host)
    made = cli(
        tmp_path, host, "backup", "--kind", "pilot", "--parent", str(backups(tmp_path))
    )
    return {
        **piloted,
        "authorized": authorized,
        "backup": Path(made["backup"]),
        "transfer": made["transfer_sha256"],
    }


def resume(env, transfer=None, operator=OPERATOR):
    return cli(
        env["tmp"],
        env["host"],
        "continue",
        "--operator",
        operator,
        "--pilot-backup-transfer-sha256",
        transfer or env["transfer"],
    )


@contextmanager
def restored(*paths):
    saved = {p: p.read_bytes() for p in paths}
    try:
        yield
    finally:
        for path, data in saved.items():
            path.unlink(missing_ok=True)
            path.write_bytes(data)


def refused(env, match, **kwargs):
    before = charge_count(env["root"])
    with pytest.raises(ValueError, match=match):
        resume(env, **kwargs)
    assert charge_count(env["root"]) == before, "a refused continuation charged"


def test_pilot_backup_receipt_binds_the_registered_location(backed_up):
    receipt = read(backed_up["root"] / "backups" / "pilot.json")
    auth = read(backed_up["root"] / "authorization.json")
    assert receipt["parent"] == auth["backup_parent"] == str(backups(backed_up["tmp"]))
    assert receipt["destination"] == backed_up["backup"].name
    assert receipt["root_name"] == "dgx-001"
    assert auth["capacity"]["disk"]["temporary_extraction_bytes"] > 0
    assert auth["criteria"]["capacity_disk"] is True
    audit = ledger.audit_backup(backed_up["backup"], receipt, backed_up["transfer"])
    assert audit["members"] == receipt["members"]
    # Extraction scratch lives under the backup parent and is removed afterwards.
    assert not list(backups(backed_up["tmp"]).glob(".verify-*"))


def test_continuation_refuses_a_missing_backup(backed_up):
    backup = backed_up["backup"]
    moved = backup.with_name(backup.name + "-moved")
    backup.rename(moved)
    try:
        refused(backed_up, "Backup location is missing")
    finally:
        moved.rename(backup)
    archive = backup / "evidence.tar.gz"
    with restored(archive):
        archive.unlink()
        refused(backed_up, "Backup files are missing")


def test_continuation_refuses_a_corrupted_archive(backed_up):
    archive = backed_up["backup"] / "evidence.tar.gz"
    with restored(archive):
        data = bytearray(archive.read_bytes())
        data[len(data) // 2] ^= 0xFF
        archive.write_bytes(bytes(data))
        refused(backed_up, "evidence.tar.gz differs from its transfer inventory")
    with restored(archive):
        archive.write_bytes(archive.read_bytes()[:-64])
        refused(backed_up, "evidence.tar.gz differs")


def test_continuation_refuses_an_incorrect_transfer_inventory(backed_up):
    transfer = backed_up["backup"] / "TRANSFER.sha256"
    files = backed_up["backup"] / "FILES.sha256"
    with restored(transfer):
        lines = transfer.read_text(encoding="ascii").splitlines()
        transfer.write_text(lines[0] + "\n", encoding="ascii", newline="\n")
        refused(backed_up, "transfer inventory differs from the sealed receipt")
        # The operator supplying the altered inventory's digest is refused too.
        forged = hashlib.sha256(transfer.read_bytes()).hexdigest()
        refused(backed_up, "transfer digest differs from the receipt", transfer=forged)
    with restored(files, transfer):
        # A consistent but different backup: FILES and TRANSFER regenerated.
        entries = files.read_text(encoding="ascii").splitlines()
        files.write_text("\n".join(entries[1:]) + "\n", encoding="ascii", newline="\n")
        archive = hashlib.sha256((files.parent / "evidence.tar.gz").read_bytes())
        transfer.write_text(
            f"{archive.hexdigest()}  evidence.tar.gz\n"
            f"{hashlib.sha256(files.read_bytes()).hexdigest()}  FILES.sha256\n",
            encoding="ascii",
            newline="\n",
        )
        refused(backed_up, "transfer inventory differs from the sealed receipt")
    refused(backed_up, "transfer digest differs", transfer="1" * 64)


def test_continuation_refuses_changed_pilot_evidence_or_receipt(backed_up):
    root = backed_up["root"]
    log = next(root.glob("invocations/*/timing/*/*/rep-1/attempt-1/member-0.log"))
    with restored(log):
        log.write_text("changed\n", encoding="utf-8")
        refused(backed_up, "changed")
    receipt = root / "backups" / "pilot.json"
    with restored(receipt):
        rewrite(receipt, lambda body: body.update(parent=str(backed_up["tmp"])))
        refused(backed_up, "not bound to the authorization")


def test_reviewer_cannot_operate_after_authorizing(backed_up):
    refused(backed_up, "reviewer cannot act as an operator", operator=REVIEWER.upper())
    # Every fault above was undone: the evidence and the backup still verify.
    aggregate.check_evidence(backed_up["root"])
    receipt = read(backed_up["root"] / "backups" / "pilot.json")
    ledger.audit_backup(backed_up["backup"], receipt, backed_up["transfer"])


def test_invocation_cap_ends_the_campaign_as_incomplete(tmp_path):
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    for _ in range(10):
        assert "stopped" not in cli(
            tmp_path,
            host,
            "self-check",
            "--operator",
            OPERATOR,
            "--reviewed-revision",
            REVISION,
        )
    assert ledger.scan(root)["totals"]["execution_invocations"] == 12
    result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert result["stopped"] == "Incomplete"
    assert ledger.scan(root)["totals"]["execution_invocations"] == 12


def test_plan_binds_contract_budget_and_registry(tmp_path):
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    plan = read(root / "plan.json")
    assert plan["budget"] == matrix.EXPECTED_DGX_BUDGET
    assert plan["runtime"]["core_selection"]["selected"] == [10, 11, 12, 13]
    assert plan["runtime"]["expected"]["cpu_affinity"] == [10, 11, 12, 13]
    assert plan["runtime"]["expected"]["gpu_uuid"] == GPU["uuid"]
    assert plan["published_after_sequence"] == 4
    assert plan["pre_plan_self_check"]["charge"] == 4
    assert plan["matrix"]["pilot"] == matrix.phase_units("pilot")
    assert json.loads(json.dumps(plan)) == plan
    with pytest.raises(ValueError, match="already published"):
        plan_campaign(tmp_path, host)


# ------------------------------------------------------------------ partial results


def _stage(root, upto, plan=None, mutate=None):
    stored, plan_sha = aggregate.load_plan(root)
    plan = plan or stored
    _, _, view, admission, completed = aggregate.collect(root, upto=upto)
    if mutate:
        admission, completed = mutate(admission, completed)
    return aggregate.compute(plan, plan_sha, view, admission, completed, upto)


def _decisions(results):
    return {
        arch: {p["profile"]: (p["decision"], p["selected"]) for p in rows}
        for arch, rows in results["selections"].items()
    }


def _reasons(results, arch, profile):
    return next(
        p["reasons"] for p in results["selections"][arch] if p["profile"] == profile
    )


def test_incomplete_campaigns_make_no_decision_for_c2_or_l0(completed):
    root = completed["root"]
    plan = read(root / "plan.json")
    admission = read(root / "admission.json")
    auth = read(root / "authorization.json")
    first_remaining = min(
        c["sequence"]
        for c in ledger.read_charges(root)
        if c.get("phase") == "remaining"
    )
    stages = {
        "empty": plan["published_after_sequence"],
        "admission-only": admission["sealed_after_sequence"],
        "pilot-only": auth["ledger_sequence"],
        "partially completed": first_remaining + 40,
    }
    undecided = {
        arch: dict.fromkeys(
            ("single_image", "batch_throughput", "storage"), ("no_decision", None)
        )
        for arch in ("C2", "L0")
    }
    for name, upto in stages.items():
        results = _stage(root, upto)
        assert results["campaign"]["state"] == "incomplete", name
        assert _decisions(results) == undecided, name
        assert results["summary"]["runtime_profile_winner"] == {
            "C2": "undecided",
            "L0": "undecided",
        }
    empty = _stage(root, stages["empty"])
    assert "admission evidence missing" in _reasons(empty, "L0", "single_image")
    assert "admission evidence missing" in _reasons(empty, "C2", "single_image")
    for name in ("admission-only", "pilot-only", "partially completed"):
        results = _stage(root, stages[name])
        for arch in ("C2", "L0"):
            assert "FP32 reference measurements missing" in _reasons(
                results, arch, "batch_throughput"
            ), (name, arch)
    final = _stage(root, len(ledger.read_charges(root)))
    assert final["campaign"]["state"] == "complete"
    assert _decisions(final)["L0"] == dict.fromkeys(
        ("single_image", "batch_throughput", "storage"), ("selected", "L0-FP32")
    )
    assert all("only registered DGX L0" in p["note"] for p in final["selections"]["L0"])


def _without(*uids):
    def mutate(admission, completed):
        return admission, {u: v for u, v in completed.items() if u not in uids}

    return mutate


def test_missing_reference_memory_is_missing_evidence(completed):
    root = completed["root"]
    upto = len(ledger.read_charges(root))
    # L0-FP32: one B=1 pure-inference memory worker missing.
    results = _stage(
        root, upto, mutate=_without(matrix.memory_id(59, "G-DEV", 1, "L0-FP32"))
    )
    l0 = _decisions(results)["L0"]
    assert l0["single_image"] == ("no_decision", None)
    assert l0["batch_throughput"] == ("selected", "L0-FP32")
    assert l0["storage"] == ("no_decision", None)

    # C2: the candidate is predictively ineligible for single-image, so no
    # candidate ratio is required, yet the reference memory still is.
    def ineligible(admission, completed):
        admission = json.loads(json.dumps(admission))
        profile = admission["profiles"]["single_image"]
        profile["eligible"] = {"C2-P25-W": False}
        profile["ineligible_reasons"] = {"C2-P25-W": "singleton predicate failed"}
        return admission, completed

    determined = _stage(root, upto, mutate=ineligible)
    single = next(
        p for p in determined["selections"]["C2"] if p["profile"] == "single_image"
    )
    assert (single["decision"], single["selected"]) == ("selected", "C2-FP32")
    assert single["candidates"]["C2-P25-W"]["eligible"] is False

    def ineligible_and_missing(admission, completed):
        admission, completed = ineligible(admission, completed)
        return _without(matrix.memory_id(60, "G-DEV", 1, "C2-FP32"))(
            admission, completed
        )

    missing = _stage(root, upto, mutate=ineligible_and_missing)
    assert _decisions(missing)["C2"]["single_image"] == ("no_decision", None)
    assert "FP32 reference measurements missing" in _reasons(
        missing, "C2", "single_image"
    )
    assert _decisions(missing)["C2"]["batch_throughput"] == ("selected", "C2-P25-W")


def test_original_qualification_evaluates_every_gate(completed):
    root = completed["root"]
    plan = read(root / "plan.json")
    assert aggregate.original_qualification(plan, "C2-P25-W") is True
    failed = json.loads(json.dumps(plan))
    key = f"C2-P25-W/{matrix.seed_key(59)}"
    failed["registry"]["sources"][key]["qualification"]["checks"][
        "five_valid_pairs"
    ] = False
    # A dictionary-values object is truthy; every Boolean must be evaluated.
    assert aggregate.original_qualification(failed, "C2-P25-W") is False
    results = _stage(root, len(ledger.read_charges(root)), plan=failed)
    c2 = {p["profile"]: p for p in results["selections"]["C2"]}
    # A genuinely ineligible candidate is a determined outcome, not missing data.
    for profile in ("single_image", "batch_throughput"):
        assert (c2[profile]["decision"], c2[profile]["selected"]) == (
            "selected",
            "C2-FP32",
        )
        assert c2[profile]["candidates"]["C2-P25-W"]["why"] == [
            "did not pass its original predictive qualification"
        ]
    assert (c2["storage"]["decision"], c2["storage"]["selected"]) == (
        "selected",
        "C2-FP32",
    )
    for checks in ({}, {"a": True, "b": "yes"}, None):
        broken = json.loads(json.dumps(plan))
        broken["registry"]["sources"][key]["qualification"]["checks"] = checks
        assert aggregate.original_qualification(broken, "C2-P25-W") is False


# ------------------------------------------------------------------ evidence checks


def rewrite(path, change):
    body = read(path)
    change(body)
    path.unlink()
    publish(path, body)


def _first_unit_invocation(root):
    charges = ledger.read_charges(root)
    return next(c["invocation"] for c in charges if c["kind"] in ledger.UNIT_KINDS)


def _forge_charge(root):
    charges = ledger.read_charges(root)
    invocation = {
        "schema_version": matrix.SCHEMA,
        "sequence": len(charges) + 1,
        "kind": "invocation",
        # Skips an invocation number.
        "invocation": 2 + sum(c["kind"] == "invocation" for c in charges),
        "command": "continue",
        "operator": OPERATOR,
        "plan": charges[-1]["plan"],
        "utc": ledger.utc_now(),
    }
    publish(ledger.charge_path(root, invocation["sequence"]), invocation)


TAMPERING = {
    "admission receipts": (
        lambda root: rewrite(
            root / "admission.json",
            lambda b: b["receipts"].update(
                {matrix.admission_id("C2-FP32", 57): {"canonical_sha256": "0" * 64}}
            ),
        ),
        "Admission receipts differ",
    ),
    "authorization capacity": (
        lambda root: rewrite(
            root / "authorization.json",
            lambda b: b["capacity"].update(fits_free_disk=False),
        ),
        "does not reconstruct",
    ),
    "authorization free disk": (
        lambda root: rewrite(
            root / "authorization.json",
            lambda b: b["filesystems"]["backup"].update(free_bytes=1),
        ),
        "capacity_disk",
    ),
    "authorization attestation": (
        lambda root: rewrite(
            root / "authorization.json", lambda b: b.update(attestation="ok")
        ),
        "attestation",
    ),
    "authorization reviewer": (
        lambda root: rewrite(
            root / "authorization.json", lambda b: b.update(reviewer=OPERATOR)
        ),
        "independent",
    ),
    "authorization pilot receipt": (
        lambda root: rewrite(
            root / "authorization.json",
            lambda b: b["pilot_receipts"].pop(matrix.phase_units("pilot")[0]),
        ),
        "does not reconstruct",
    ),
    "authorized evidence": (
        lambda root: next(
            root.glob("invocations/*/admission/*/*/attempt-1/worker.log")
        ).write_text("changed\n", encoding="utf-8"),
        "Authorized evidence changed",
    ),
    "manifest references": (
        lambda root: rewrite(
            aggregate.manifest_path(root, 5),
            lambda b: b["references"].pop(next(iter(b["references"]))),
        ),
        "references differ",
    ),
    "manifest affinity": (
        lambda root: rewrite(
            aggregate.manifest_path(root, 4),
            lambda b: b.update(cpu_affinity=[0, 1, 2, 3]),
        ),
        "manifest differs",
    ),
    "missing manifest": (
        lambda root: aggregate.manifest_path(
            root, _first_unit_invocation(root)
        ).unlink(),
        "without its resume manifest",
    ),
    "misnumbered invocation": (_forge_charge, "misnumbered"),
    "pilot receipt inventory": (
        lambda root: rewrite(
            root / "backups" / "pilot.json",
            lambda b: b["evidence"].popitem(),
        ),
        "inventory is inconsistent",
    ),
}


@pytest.mark.parametrize("name", sorted(TAMPERING))
def test_evidence_check_rejects_tampering(completed, tmp_path, name):
    import shutil

    copy = tmp_path / "dgx-001"
    # The untampered root passes (the fixture's own verify ran check_evidence).
    shutil.copytree(completed["root"], copy)
    tamper, message = TAMPERING[name]
    tamper(copy)
    with pytest.raises(ValueError, match=message):
        aggregate.check_evidence(copy)


def test_forged_journal_is_refused_before_any_charge(tmp_path):
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    cli(tmp_path, host, "admit", "--operator", OPERATOR)
    plan_sha = identity(root / "plan.json")["canonical_sha256"]
    invocation = ledger.charge_invocation(root, "pilot", OPERATOR, plan_sha)
    unit = matrix.dgx_units()[matrix.phase_units("pilot")[0]]
    ledger.charge_unit(root, invocation, plan_sha, unit, "pilot")
    before = charge_count(root)
    with pytest.raises(ValueError, match="without a passed self-check"):
        cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    assert charge_count(root) == before


def test_tampered_completed_unit_is_refused_before_reuse(tmp_path):
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    cli(tmp_path, host, "admit", "--operator", OPERATOR)
    attempt = ledger.scan(root)["units"][matrix.admission_id("C2-P25-W", 60)][-1]
    record = ledger.attempt_dir(root, attempt["charge"]) / "record.json"
    rewrite(record, lambda b: b["primary"]["predictions"].reverse())
    before = charge_count(root)
    with pytest.raises(ValueError, match="differs from its seal"):
        cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    assert charge_count(root) == before


def test_memory_samples_are_stored_and_reconstructed(completed):
    root = completed["root"]
    plan = read(root / "plan.json")
    uid = matrix.memory_id(58, "G-E2E", 8, "L0-FP32")
    unit = matrix.dgx_units()[uid]
    attempt = ledger.scan(root)["units"][uid][-1]
    record = read(ledger.attempt_dir(root, attempt["charge"]) / "record.json")
    raw = record["raw"]
    assert raw["sampler_log"][0] == ["open", "loading"]
    rebuilt = memory.summarize_samples(raw["sampler_log"])
    assert {k: raw[k] for k in rebuilt} == rebuilt
    assert aggregate.check_memory(record, plan, unit) > 0

    def changed(change):
        copy = json.loads(json.dumps(record))
        change(copy)
        return copy

    samples = [i for i, e in enumerate(raw["sampler_log"]) if e[0] == "sample"]
    cases = [
        (lambda r: r["raw"]["sample_counts"].update(loading=10**6), "summaries"),
        (lambda r: r["batches"]["image_counts"].pop(), "batch counts"),
        (lambda r: r["batches"].update(observed=19), "batch counts"),
        (lambda r: r["raw"].update(sampler_interval_s=0.0005), "summaries"),
        (
            lambda r: r["raw"]["sampler_log"].insert(1, ["sample", "warmup", 1]),
            "not open",
        ),
        (lambda r: r["raw"]["sampler_log"].pop(), "every sampled phase"),
    ]
    if samples:  # the synthetic worker is fast; the sampler may not tick at all
        cases.append(
            (
                lambda r: r["raw"]["sampler_log"][samples[0]].__setitem__(2, 10**15),
                "differ",
            )
        )
    for change, message in cases:
        with pytest.raises(ValueError, match=message):
            aggregate.check_memory(changed(change), plan, unit)


# ------------------------------------------------------------------ blocking outcomes


@pytest.mark.parametrize(
    ("fault", "category"),
    [
        ("runtime", "runtime_contract"),
        ("checkpoint", "source_identity"),
        ("source", "source_identity"),
        (5, "source_identity"),
    ],
)
def test_contract_and_identity_failures_block_without_retry(tmp_path, fault, category):
    workers = FakeWorkers()
    uid = matrix.admission_id("C2-FP32", 58)
    workers.faults[(uid, 1, None)] = fault
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert result["stopped"] == "Blocked"
    attempts = ledger.scan(root)["units"][uid]
    assert [a["category"] for a in attempts] == [category]
    assert ledger.unit_state(attempts) == "blocked"
    before = charge_count(root)
    assert cli(tmp_path, host, "admit", "--operator", OPERATOR)["stopped"] == "Blocked"
    assert charge_count(root) == before
    # The blocked campaign is still evidence-consistent and verifiable offline.
    assert aggregate.verify(root)["campaign"]["state"] == "failed"


def test_self_check_runtime_difference_blocks(tmp_path):
    workers = FakeWorkers()
    workers.self_check_runtime = {"driver_version": "580.999.01"}
    host = make_host(tmp_path, workers)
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
    scan = ledger.scan(tmp_path / "out" / "dgx-001")
    assert scan["self_checks"][0]["category"] == "runtime_contract"


# ------------------------------------------------------------------ pre-launch rule


def _receipt(root, kind):
    """The charge and receipt body of the first completed attempt of ``kind``."""
    scan = ledger.scan(root)
    if kind == "self-check":
        item = next(c for c in scan["self_checks"] if c["status"] == "completed")
        return item["charge"], item["body"]
    for attempts in scan["units"].values():
        last = attempts[-1]
        if last["status"] == "completed" and last["charge"]["kind"] == kind:
            return last["charge"], last["body"]
    raise AssertionError(kind)


def _row(body, series=0, row=-1):
    return body["prelaunch"][series][row]


def _unavailable_gpu(row):
    row["gpu_state"] = {
        "throttle_flags": dict.fromkeys(runtime.GPU_BLOCKING),
        "compute_processes": None,
        "wait": False,
        "wait_reasons": [],
        "unavailable": sorted([*runtime.GPU_BLOCKING, "compute_processes"]),
    }


def _active_flag(row, summarized):
    flag = runtime.GPU_BLOCKING[1]
    row["gpu_state"]["throttle_flags"][flag] = "Active"
    if summarized:
        row["gpu_state"].update(wait=True, wait_reasons=[flag])


def _unsatisfied_first(body, count=1):
    for _ in range(count):
        first = json.loads(json.dumps(_row(body)))
        first.update(idle_fraction=0.5, satisfied=False)
        body["prelaunch"][0].insert(0, first)


PRELAUNCH_CASES = {
    # name: (mutation of a timing receipt body, expected refusal or None)
    "valid": (lambda b: None, None),
    "valid after an unsatisfied observation": (_unsatisfied_first, None),
    "unavailable telemetry does not block": (
        lambda b: _unavailable_gpu(_row(b)),
        None,
    ),
    "forged satisfied with insufficient idle": (
        lambda b: _row(b).update(idle_fraction=0.89),
        "differs from its reconstruction",
    ),
    "forged satisfied with a power mismatch": (
        lambda b: _row(b)["power"].update(ac_online=False),
        "differs from its reconstruction",
    ),
    "forged satisfied with a power policy change": (
        lambda b: _row(b)["power"].update(power_policy={"policy0": "powersave"}),
        "differs from its reconstruction",
    ),
    "forged satisfied with a blocking GPU condition": (
        lambda b: _active_flag(_row(b), summarized=True),
        "differs from its reconstruction",
    ),
    "GPU summary hides an active flag": (
        lambda b: _active_flag(_row(b), summarized=False),
        "GPU wait conditions differ",
    ),
    "GPU summary hides a compute process": (
        lambda b: _row(b)["gpu_state"].update(compute_processes=["4242"]),
        "GPU wait conditions differ",
    ),
    "unavailable telemetry not recorded": (
        lambda b: (
            _unavailable_gpu(_row(b)),
            _row(b)["gpu_state"].update(unavailable=[]),
        ),
        "GPU wait conditions differ",
    ),
    "GPU summary without its evidence": (
        lambda b: _row(b)["gpu_state"].pop("throttle_flags"),
        "GPU state is malformed",
    ),
    "satisfied is not a Boolean": (
        lambda b: _row(b).update(satisfied=1),
        "not a Boolean",
    ),
    "non-finite idle fraction": (
        lambda b: _row(b).update(idle_fraction=float("nan")),
        "idle fraction is invalid",
    ),
    "a satisfied observation before the last": (
        lambda b: b["prelaunch"][0].insert(0, json.loads(json.dumps(_row(b)))),
        "first satisfied observation",
    ),
    "series longer than the frozen sample count": (
        lambda b: _unsatisfied_first(b, count=10),
        "series length is invalid",
    ),
    "missing series for a timing member": (
        lambda b: b["prelaunch"].pop(),
        "do not match the launches",
    ),
    "member observed before its charge": (
        lambda b: _row(b, series=1).update(utc="2000-01-01T00:00:00.000000Z"),
        "out of order",
    ),
}


@pytest.mark.parametrize("name", sorted(PRELAUNCH_CASES))
def test_prelaunch_results_are_reconstructed(completed, name):
    root = completed["root"]
    plan = read(root / "plan.json")
    charge, body = _receipt(root, "timing")
    body = json.loads(json.dumps(body))
    mutate, message = PRELAUNCH_CASES[name]
    mutate(body)
    if message is None:
        authorization.check_prelaunch(plan, charge, body)
    else:
        with pytest.raises(ValueError, match=message):
            authorization.check_prelaunch(plan, charge, body)


def test_self_check_prelaunch_is_reconstructed(completed):
    root = completed["root"]
    plan = read(root / "plan.json")
    charge, body = _receipt(root, "self-check")
    authorization.check_prelaunch(plan, charge, body)
    forged = json.loads(json.dumps(body))
    _row(forged).update(idle_fraction=0.42)
    with pytest.raises(ValueError, match="differs from its reconstruction"):
        authorization.check_prelaunch(plan, charge, forged)
    changed = json.loads(json.dumps(plan))
    changed["idle"]["threshold"] = 0.5
    with pytest.raises(ValueError, match="frozen protocol"):
        authorization.check_prelaunch(changed, charge, body)


def test_frozen_prelaunch_rule_matches_the_orchestrator():
    assert authorization.FROZEN_IDLE == {
        "threshold": campaign.IDLE_THRESHOLD,
        "samples": campaign.IDLE_SAMPLES,
        "sample_seconds": 2,
    }


def _forge_receipt_prelaunch(root, kind, phase=None):
    scan = ledger.scan(root)
    if kind == "self-check":
        charge = next(c for c in scan["self_checks"] if c["status"] == "completed")[
            "charge"
        ]
    else:
        charge = next(
            a[-1]["charge"]
            for a in scan["units"].values()
            if a[-1]["status"] == "completed"
            and a[-1]["charge"]["kind"] == kind
            and (phase is None or a[-1]["charge"]["phase"] == phase)
        )
    # A consistent forgery: the completion keeps satisfied=True with an idle
    # fraction below the threshold, and its receipt is re-pointed to it.
    completion = ledger.attempt_dir(root, charge) / "completion.json"
    rewrite(completion, lambda b: b["prelaunch"][0][-1].update(idle_fraction=0.5))
    rewrite(
        ledger.receipt_path(root, charge["sequence"]),
        lambda b: b.update(identity(completion)),
    )
    return charge


@pytest.mark.parametrize(
    ("kind", "phase"),
    [("self-check", None), ("admission", None), ("memory", "pilot"), ("timing", None)],
)
def test_offline_verification_reconstructs_prelaunch_evidence(
    completed, tmp_path, kind, phase
):
    import shutil

    copy = tmp_path / "dgx-001"
    shutil.copytree(completed["root"], copy)
    _forge_receipt_prelaunch(copy, kind, phase)
    with pytest.raises(ValueError, match="differs from its reconstruction"):
        aggregate.check_evidence(copy)
    with pytest.raises(ValueError, match="differs from its reconstruction"):
        aggregate.verify(copy)


def test_authorization_criterion_reconstructs_prelaunch_evidence(completed, tmp_path):
    import shutil

    copy = tmp_path / "dgx-001"
    shutil.copytree(completed["root"], copy)
    auth = read(copy / "authorization.json")
    _, _, view, admission, done = aggregate.collect(copy, upto=auth["ledger_sequence"])
    inventory = authorization.root_inventory(copy)
    criteria, _ = authorization.pilot_review(copy, view, admission, done, inventory)
    assert criteria["idle_power_gpu_observations_recorded_within_rules"] is True
    _forge_receipt_prelaunch(copy, "memory", "pilot")
    _, _, view, admission, done = aggregate.collect(copy, upto=auth["ledger_sequence"])
    criteria, _ = authorization.pilot_review(copy, view, admission, done, inventory)
    assert criteria["idle_power_gpu_observations_recorded_within_rules"] is False


def test_forged_prelaunch_is_refused_before_authorization(tmp_path):
    host = make_host(tmp_path)
    root = plan_campaign(tmp_path, host)
    cli(tmp_path, host, "admit", "--operator", OPERATOR)
    cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    _forge_receipt_prelaunch(root, "timing", "pilot")
    before = charge_count(root)
    with pytest.raises(ValueError, match="differs from its reconstruction"):
        authorize(tmp_path, host)
    assert not (root / "authorization.json").exists()
    assert charge_count(root) == before


# ------------------------------------------------------------------ admission seal


def _tree(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def interrupted(tmp_path_factory):
    """``admit`` interrupted immediately before ``admission.json`` is published."""
    tmp_path = tmp_path_factory.mktemp("interrupted")
    workers = FakeWorkers()
    host = make_host(tmp_path, workers)
    root = plan_campaign(tmp_path, host)
    real = campaign.publish

    def publish_until_seal(path, body):
        if path.name == "admission.json":
            raise KeyboardInterrupt
        return real(path, body)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(campaign, "publish", publish_until_seal)
        with pytest.raises(KeyboardInterrupt):
            cli(tmp_path, host, "admit", "--operator", OPERATOR)
    return {"tmp": tmp_path, "host": host, "root": root, "workers": workers}


def _unsealed_copy(interrupted, tmp_path):
    import shutil

    copy = tmp_path / "dgx-001"
    shutil.copytree(interrupted["root"], copy)
    # A recovered seal is the only change recovery makes; removing it restores
    # the interrupted state, whatever the test order.
    (copy / "admission.json").unlink(missing_ok=True)
    return copy


def _first_admission(root):
    return next(
        a[-1]["charge"]
        for u, a in ledger.scan(root)["units"].items()
        if u in matrix.phase_units("admission")
    )


def _rewrite_admission_record(root):
    charge = _first_admission(root)
    unit = matrix.dgx_units()[charge["unit"]]
    name = aggregate.record_names(unit)[0]
    path = ledger.attempt_dir(root, charge) / name
    rewrite(path, lambda b: b.update(forged=True))
    return path


def _later_invocation(root):
    charges = ledger.read_charges(root)
    invocation = {
        "schema_version": matrix.SCHEMA,
        "sequence": len(charges) + 1,
        "kind": "invocation",
        "invocation": 1 + sum(c["kind"] == "invocation" for c in charges),
        "command": "pilot",
        "operator": OPERATOR,
        "plan": charges[-1]["plan"],
        "utc": ledger.utc_now(),
    }
    publish(ledger.charge_path(root, invocation["sequence"]), invocation)


def _stored_aggregate(root):
    folder = root / "aggregates" / ("0" * 64)
    folder.mkdir(parents=True)
    publish(
        folder / "results.json",
        {"ledger_sequence": len(ledger.read_charges(root))},
    )


RECOVERY_REFUSALS = {
    "corrupted admission record": (_rewrite_admission_record, "differ|Sealed"),
    "forged admission pre-launch": (
        lambda root: _forge_receipt_prelaunch(root, "admission"),
        "differs from its reconstruction",
    ),
    "later charge": (_later_invocation, "admission seal|self-check"),
    "authorization present": (
        lambda root: publish(root / "authorization.json", {"forged": True}),
        "authorization.json is inconsistent",
    ),
    "pilot backup receipt present": (
        lambda root: (
            (root / "backups").mkdir(exist_ok=True),
            publish(root / "backups" / "pilot.json", {"forged": True}),
        ),
        "pilot.json is inconsistent",
    ),
    "stored aggregate after the replays": (
        _stored_aggregate,
        "stored aggregate is inconsistent",
    ),
}


@pytest.mark.parametrize("name", sorted(RECOVERY_REFUSALS))
def test_admission_recovery_refuses_inconsistent_evidence(interrupted, tmp_path, name):
    copy = _unsealed_copy(interrupted, tmp_path)
    aggregate.recover_admission(copy)  # the untampered copy is recoverable
    tamper, message = RECOVERY_REFUSALS[name]
    tamper(copy)
    with pytest.raises(ValueError, match=message):
        aggregate.recover_admission(copy)
    assert not (copy / "admission.json").exists()


def test_interrupted_admission_seal_is_recovered_without_charges(interrupted):
    tmp_path, host, root = interrupted["tmp"], interrupted["host"], interrupted["root"]
    workers = interrupted["workers"]
    ids = matrix.phase_units("admission")
    units = ledger.scan(root)["units"]
    assert not (root / "admission.json").exists()
    assert all(ledger.unit_state(units[u]) == "completed" for u in ids)
    charges, launches = charge_count(root), len(workers.launches)
    assert ledger.read_charges(root)[-1]["kind"] == "admission"

    # Read-only commands stay read-only and report the missing seal.
    before = _tree(root)
    report = cli(tmp_path, host, "status")
    assert report["admission"] is None and report["admission_seal_missing"] is True
    with pytest.raises(ValueError, match="not sealed"):
        cli(tmp_path, host, "verify")
    assert _tree(root) == before

    # Nothing else proceeds on the unsealed admission, and nothing is charged.
    with pytest.raises(ValueError, match="not sealed"):
        cli(tmp_path, host, "aggregate")
    assert not (root / "aggregates").exists()
    with pytest.raises(ValueError, match="not sealed"):
        cli(tmp_path, host, "pilot", "--operator", OPERATOR)
    assert (charge_count(root), len(workers.launches)) == (charges, launches)

    # Corrupted admission evidence refuses recovery under the real command.
    path = _rewrite_admission_record(root)
    original = before[path.relative_to(root).as_posix()]
    with pytest.raises(ValueError):
        cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert not (root / "admission.json").exists()
    path.unlink()
    path.write_bytes(original)
    assert _tree(root) == before

    # Recovery: no invocation, self-check, worker launch or allowance.
    result = cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert result["recovered"] is True and result["status"] == "complete"
    assert (charge_count(root), len(workers.launches)) == (charges, launches)
    assert (
        ledger.scan(root)["totals"]["model_forward_batches"]
        == (matrix.EXPECTED_DGX_BUDGET["planned"]["admission_forward_batches"])
    )
    sealed = read(root / "admission.json")
    evidence = aggregate.check_evidence(root)
    assert evidence["admission"] == sealed
    assert sealed["sealed_after_sequence"] == charges
    assert sealed == aggregate.admission_seal_body(
        root, evidence["plan"], evidence["scan"], evidence["completed"]
    )
    assert set(_tree(root)) - set(before) == {"admission.json"}
    with pytest.raises(ValueError, match="already sealed"):
        cli(tmp_path, host, "admit", "--operator", OPERATOR)
    assert cli(tmp_path, host, "status")["admission_seal_missing"] is False
    assert aggregate.verify(root)["verified_units"] == len(ids)
