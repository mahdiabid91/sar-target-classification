from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sar_classification.compression import benchmark_campaign as campaign
from sar_classification.compression import benchmark_evidence as evidence
from sar_classification.compression import dynamic_benchmark as benchmark
from sar_classification.compression.campaign_results import SEEDS
from sar_classification.data import preprocessing

POWER = {"ac_online": True, "power_policy": "fixed"}
MEMORY = {
    "total_physical_bytes": 1000,
    "available_physical_bytes": 600,
    "memory_load_percent": 40,
}


def partition(size):
    samples = tuple(
        SimpleNamespace(identifier=str(i), tiff=Path(f"{i}.tiff")) for i in range(size)
    )
    return SimpleNamespace(
        samples=samples,
        record={
            "input_files": {
                r.tiff.as_posix(): {"sha256": r.identifier} for r in samples
            }
        },
    )


def runtime(threads):
    return {
        "cpu_threads": threads,
        "interop_threads": 1,
        "parallel_info": f"at::get_num_threads() : {threads}\n",
        "cpu_affinity": campaign._CORES,
        "thread_environment": dict.fromkeys(
            benchmark._THREAD_ENVIRONMENT, str(threads)
        ),
    }


@pytest.fixture
def plan():
    selected = evidence.SELECTED
    dataset = {
        "model_only": campaign._workload(partition(135), "model_only"),
        "preprocessing_inclusive": campaign._workload(
            partition(538), "preprocessing_inclusive"
        ),
    }
    return {
        "schema_version": 3,
        "benchmark_source_sha256": "source_file",
        "measurement_source_sha256_lf": "sources",
        "groups": [
            [list(identity) for identity in group]
            for group in campaign._groups(SEEDS, selected)
        ],
        "checkpoints": {
            str(seed): {
                arch: {
                    "path": f"/fitting/{seed}/{arch}",
                    "sha256": f"checkpoint/{seed}/{arch}",
                    "serialized_size_bytes": 8,
                }
                for arch in selected
            }
            for seed in SEEDS
        },
        "archives": {
            str(seed): {
                name: {
                    "path": f"/campaign/{seed}/{name}",
                    "read_path": f"/backup/{seed}/{name}",
                    "sha256": f"archive/{seed}/{name}",
                    "bytes": 6,
                }
                for name in selected.values()
            }
            for seed in SEEDS
        },
        "workloads": dataset,
        "predictive": {"selected": selected},
        "seeds": list(SEEDS),
        "intra_op_threads": [1, 4],
        "batch_sizes": [1, 8, 32],
        "warmup_batches": 20,
        "timed_batches": 100,
        "affinity": campaign._CORES,
        "cpu_isa": {"avx2": True},
        "runtime": campaign._runtime(runtime(4)),
        "power": POWER,
        "totals": {"processes": 240},
    }


def fake_record(plan, identity):
    mode, threads = identity[1], identity[3]
    cells = {}
    for size, schedule in plan["workloads"][mode]["schedules"].items():
        duration = 200 if identity[2].endswith("FP32") else 100
        raw = [duration * identity[-1]] * 100
        cells[size] = {
            **benchmark.latency_summary(
                raw, processed_images=schedule["processed_images"]
            ),
            **{
                key: schedule[key]
                for key in (
                    "schedule_sha256",
                    "timed_batch_image_counts",
                    "processed_images",
                )
            },
            "raw_duration_ns": raw,
            "warmup_batches": 20,
            "timed_batches": 100,
            "rss_status": "unavailable",
            "rss_baseline_bytes": None,
            "rss_sampled_peak_bytes": None,
            "rss_sampling_interval": campaign._RSS_INTERVAL,
            "rss_sampling_method": campaign._RSS_METHOD,
        }
    return {
        **campaign._expected_worker(identity, plan, benchmark._record_digest(plan)),
        "status": "completed",
        "pid": 42,
        "model_load_ns": 200,
        "environment": runtime(threads),
        "cpu_isa": plan["cpu_isa"],
        "power_before": POWER,
        "power_after": POWER,
        "memory_before": MEMORY,
        "memory_after": MEMORY,
        mode: cells,
    }


def test_five_seed_workload_and_exact_pairing(plan):
    groups = plan["groups"]
    assert len(groups) == 120
    assert len({tuple(identity) for group in groups for identity in group}) == 240
    assert {row[2] for group in groups for row in group} == {
        "C2-FP32",
        "C2-DYN-LIN",
        "L0-FP32",
        "L0-DYN-LIN",
    }
    for first, last in groups:
        seed, mode, candidate, threads, rep = first
        assert last[:2] == [seed, mode] and last[3:] == [threads, rep]
        assert candidate.endswith("FP32") == bool(rep % 2)
        assert last[2].endswith("FP32") != bool(rep % 2)
        for variant in (candidate, last[2]):
            checkpoint, archive = campaign._model_identity(plan, seed, variant)
            assert checkpoint["sha256"] == f"checkpoint/{seed}/{variant[:2]}"
            assert archive["sha256"] == (
                checkpoint["sha256"]
                if variant.endswith("FP32")
                else f"archive/{seed}/{variant}"
            )
    work = plan["workloads"]
    for mode, expected in (
        ("model_only", [100, 800, 3200]),
        ("preprocessing_inclusive", [100, 794, 3170]),
    ):
        for schedule, n in zip(work[mode]["schedules"].values(), expected, strict=True):
            assert (
                len(schedule["row_indices"]) == 120
                and schedule["processed_images"] == n
            )
    fit = work["preprocessing_inclusive"]["schedules"]["32"]["row_indices"]
    assert fit[16] == list(range(512, 538))
    assert fit[20] == list(range(32))


def test_both_timer_boundaries_and_unreused_preprocessing(tmp_path, monkeypatch):
    p = partition(3)
    events = []
    ticks = count(1)

    def clock():
        events.append("clock")
        return next(ticks)

    def decode_and_transform(path, channels):
        assert path.parent == tmp_path and channels == 1
        events.append(("decode", path.name))
        return torch.zeros(1, 2, 2)

    def forward(images):
        assert images.is_contiguous()
        events.append(("forward", len(images)))

    monkeypatch.setattr(benchmark.time, "perf_counter_ns", clock)
    monkeypatch.setattr(benchmark, "_rss_bytes", lambda: 1024)
    monkeypatch.setattr(preprocessing, "preprocess_image", decode_and_transform)
    mode = "preprocessing_inclusive"
    work = campaign._workload(p, mode)
    batches, collate = campaign._prepare_batches(torch, p, None, tmp_path, mode, work)
    assert events == []
    spec = work["schedules"]["8"]
    cell = benchmark._measure_batches(
        torch,
        lambda paths: forward(collate(paths)),
        batches["8"],
        [3] * 120,
        record_counts=True,
    )
    decoded_batch = [("decode", f"{i}.tiff") for i in range(3)] + [("forward", 3)]
    assert events == decoded_batch * 20 + (["clock", *decoded_batch, "clock"] * 100)
    assert cell["processed_images"] == spec["processed_images"] == 300
    assert cell["images_per_second"] == 3e9
    assert cell["rss_baseline_bytes"] == cell["rss_sampled_peak_bytes"] == 1024

    events.clear()
    benchmark._measure(torch, forward, torch.zeros(8, 1, 2, 2), 8)
    assert events == [("forward", 8)] * 20 + ["clock", ("forward", 8), "clock"] * 100


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("median_ms", 2),
        ("p95_ms", 3),
        ("images_per_second", 4),
        ("processed_images", 101),
        ("schedule_sha256", "changed"),
    ],
)
def test_verify_recomputes_worker_metrics(tmp_path, plan, field, value):
    identity = plan["groups"][0][0]
    path = campaign._process_record(tmp_path, *identity)
    row = fake_record(plan, identity)
    benchmark._write(path, row)
    digest = benchmark._record_digest(plan)
    campaign._validate_process(path, identity, plan, digest)
    row["model_only"]["1"][field] = value
    benchmark._write(path, row)
    with pytest.raises(ValueError):
        campaign._validate_process(path, identity, plan, digest)


def test_worker_gate_precedes_experiment_input(tmp_path, plan, monkeypatch):
    from sar_classification.compression import (
        dynamic_numerics,
        dynamic_pilot,
        mixed_admission,
    )

    def rejected():
        raise RuntimeError("arithmetic rejected")

    def input_touched():
        pytest.fail("Worker attempted to resolve experiment inputs")

    monkeypatch.setattr(campaign, "_windows_host", lambda: campaign._CORES)
    monkeypatch.setattr(benchmark, "_pin", lambda cores: None)
    monkeypatch.setattr(benchmark, "_measurement_source_digest", lambda repo: "sources")
    monkeypatch.setattr(dynamic_pilot, "configure_cpu", lambda threads: None)
    monkeypatch.setattr(dynamic_pilot, "registered_inputs", input_touched)
    monkeypatch.setattr(mixed_admission, "_environment", lambda: runtime(1))
    monkeypatch.setattr(dynamic_numerics, "require_dynamic_numerics", rejected)
    monkeypatch.setattr(
        torch.cpu, "get_capabilities", lambda: plan["cpu_isa"], raising=False
    )
    plan["hostname"] = campaign.platform.node()
    benchmark._write(tmp_path / benchmark._PLAN, plan)
    with pytest.raises(RuntimeError, match="arithmetic rejected"):
        campaign._worker(tmp_path, 0, 0, benchmark._record_digest(plan))
    with pytest.raises(ValueError, match="runtime"):
        campaign._runtime_check(runtime(4), plan, 1)


def test_power_and_idle_guards(monkeypatch):
    monkeypatch.setattr(benchmark, "_power", lambda: POWER | {"ac_online": False})
    with pytest.raises(ValueError, match="AC power"):
        campaign._require_power(POWER)
    samples = iter([0.6, 0.85, 0.95])
    monkeypatch.setattr(benchmark, "_idle_fraction", lambda: next(samples))
    observations = []
    assert benchmark._require_idle(observations) == 0.95
    assert observations == [0.6, 0.85, 0.95]
    monkeypatch.setattr(benchmark, "_idle_fraction", lambda: 0.7)
    with pytest.raises(RuntimeError, match="did not settle"):
        benchmark._require_idle()


def test_resume_preserves_incomplete_pair_and_detects_resealed_summary(
    tmp_path, plan, monkeypatch
):
    attempted = []

    def worker(directory, index, member, identity, plan, digest, lock):
        attempted.append((index, member))
        path = campaign._process_record(directory, *identity)
        benchmark._write(path, fake_record(plan, identity))
        if directory.name == "original" and index == 1 and member == 0:
            raise RuntimeError("interrupted")
        return {
            "record": path.name,
            "record_sha256": benchmark._file_digest(path),
            "aggregate_idle_fraction_before_process": 0.95,
            "aggregate_utilization_fraction_before_process": 1 - 0.95,
            "aggregate_idle_observations": [0.82, 0.95],
            "power_before_process": POWER,
            "power_after_process": POWER,
            "system_memory_before_process": MEMORY,
        }

    monkeypatch.setattr(campaign, "_run_one", worker)
    original, resumed = (tmp_path / name for name in ("original", "resumed"))
    inputs = {
        k: tmp_path / k
        for k in (
            "bundle",
            "snapshot",
            "predictive_original",
            "predictive_backup",
            "dynamic",
        )
    }
    args = SimpleNamespace(output=original, resume_from=None, **inputs)
    with pytest.raises(RuntimeError, match="interrupted"):
        campaign._run(args, plan)
    partial = campaign._process_record(original, *plan["groups"][1][0])
    assert partial.exists()
    digest = benchmark._file_digest(partial)
    attempted.clear()
    args = SimpleNamespace(output=resumed, resume_from=original, **inputs)
    for key in ("runtime", "measurement_source_sha256_lf", "workloads"):
        with pytest.raises(ValueError, match="Incompatible"):
            campaign._run(args, plan | {key: "changed"})
    assert not resumed.exists()
    campaign._run(args, plan)
    assert attempted[:2] == [(1, 0), (1, 1)] and len(attempted) == 238
    assert benchmark._file_digest(partial) == digest
    campaign._verify(resumed, plan)
    result_path = resumed / "benchmark.json"
    published = benchmark._read(result_path)
    stats = published["model_only"]["C2"]["across_seed_descriptive_statistics"]["int8"][
        "1"
    ]["32"]["median_paired_speedup"]
    assert stats["n"] == 5 and stats["mean"] == 2 and stats["sample_sd"] == 0
    stats["mean"] = 3
    published["record_sha256"] = benchmark._record_digest(published)
    benchmark._write(result_path, published)
    with pytest.raises(ValueError, match="Final benchmark summary differs"):
        campaign._verify(resumed, plan)


def test_historical_backup_rejects_resealed_record(tmp_path):
    path = tmp_path / "completed.json"
    benchmark._write(path, {"result": "reviewed"})
    inventory = {path.name: (path.stat().st_size, benchmark._file_digest(path))}
    assert b"reviewed" in evidence._checked_bytes(tmp_path, path.name, inventory)
    row = {"result": "tampered"}
    row["record_sha256"] = benchmark._record_digest(row)
    benchmark._write(path, row)
    with pytest.raises(ValueError, match="inventory and file differ"):
        evidence._checked_bytes(tmp_path, path.name, inventory)
