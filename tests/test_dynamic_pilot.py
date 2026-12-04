import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from sar_classification.compression import (
    dynamic_benchmark,
    dynamic_pilot,
    quantize_dynamic,
)
from sar_classification.compression.dynamic_benchmark import (
    _MEASUREMENT_CONFIGS,
    _PLAN,
    _PROGRESS,
    _SCHEMA_VERSION,
    _measurement_plan,
    _measurement_source_digest,
    _paired_groups,
    _process_record,
    _record_digest,
    _reusable_groups,
    batch_schedule,
    benchmark_summary,
    latency_summary,
)
from sar_classification.compression.dynamic_pilot import (
    choose_candidate,
    metric_deltas,
    qualification,
)


def _scores(macro_f1=0.5, balanced_accuracy=0.6, f1=0.4, correct=8, precision=None):
    row = {
        "precision": precision,
        "recall": 0.6,
        "f1": f1,
        "correct": correct,
    }
    return {
        "accuracy_pct": 70.0,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "unweighted_cross_entropy": 0.6,
        "per_class": {"Cargo": row, "Bulk Carrier": row, "Container Ship": row},
    }


def test_qualification_inclusive_thresholds_and_undefined_precision():
    delta = metric_deltas(
        _scores(
            macro_f1=0.49, balanced_accuracy=0.59, f1=0.38, correct=7, precision=0.2
        ),
        _scores(),
    )
    assert delta["macro_f1"] == pytest.approx(-1)
    assert delta["per_class"]["Cargo"]["precision"] is None
    assert all(qualification(delta, size=1, restricted_reload=True).values())

    failed = metric_deltas(
        _scores(macro_f1=0.489, balanced_accuracy=0.589, f1=0.379, correct=6), _scores()
    )
    assert not any(qualification(failed, size=0, restricted_reload=False).values())


def test_candidate_ranking_and_fp32_fallback():
    def row(name, size, f1, ce, passes=True):
        return {
            "candidate": name,
            "artifact": {"bytes": size},
            "metrics": {"32": {"macro_f1": f1, "unweighted_cross_entropy": ce}},
            "qualification": {"passes": passes},
        }

    baseline = row("L0-FP32", 100, 0.9, 0.1)
    rejected = row("rejected", 1, 0.9, 0.1, False)
    rows = [
        baseline,
        rejected,
        row("larger", 95, 0.9, 0.1),
        row("lower F1", 90, 0.7, 0.1),
        row("higher CE", 90, 0.8, 0.3),
        row("first", 90, 0.8, 0.2),
        row("second", 90, 0.8, 0.2),
    ]
    assert choose_candidate(rows) == "first"
    assert choose_candidate(rows[:2]) == "L0-FP32"


def test_benchmark_schedule_and_latency_accounting():
    schedule = batch_schedule(samples=135, size=32)
    assert len(schedule) == 120
    assert schedule[0] == list(range(32))
    assert schedule[4] == [*range(128, 135), *range(25)]
    assert all(len(batch) == 32 for batch in schedule)

    durations = [i * 1_000_000 for i in range(1, 101)]
    assert latency_summary(durations, 32) == {
        "median_ms": 50.5,
        "p95_ms": 95.0,
        "images_per_second": pytest.approx(3200 / 5.05),
    }


def _write_record(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _source_tree(root, newline=b"\n", *, reverse=False):
    sources = {
        "src/sar_classification/models/model.py": b"WIDTH = 32",
        "src/sar_classification/data/preprocessing.py": b"CHANNEL = 1",
        **dict.fromkeys(_MEASUREMENT_CONFIGS, b"{}"),
    }
    for name in sorted(sources, reverse=reverse):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sources[name] + newline)
    return root


def test_measurement_source_digest_is_independent_of_location_order_and_crlf(tmp_path):
    first = _source_tree(tmp_path / "first")
    second = _source_tree(tmp_path / "second", b"\r\n", reverse=True)
    assert _measurement_source_digest(first) == _measurement_source_digest(second)


def test_measurement_source_digest_ignores_generated_files(tmp_path):
    repo = _source_tree(tmp_path)
    expected = _measurement_source_digest(repo)
    for name in (
        "src/sar_classification/__pycache__/generated.py",
        "src/sar_classification/models/model.pyc",
        "src/sar_classification/example.pt",
        "artifacts/experiment.py",
        "artifacts/benchmark.json",
    ):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"generated")
    assert _measurement_source_digest(repo) == expected


@pytest.fixture
def benchmark_attempt(tmp_path, monkeypatch):
    repo = _source_tree(tmp_path / "repo")
    monkeypatch.setattr(dynamic_benchmark, "_REPO", repo)
    bundle, snapshot, previous = (tmp_path / name for name in ("b", "s", "p"))
    for path in (bundle, snapshot, previous):
        path.mkdir()
    environment = {
        "torch": "CPU build",
        "os": "test",
        "cpu": "test CPU",
        "git": {"commit": "same HEAD", "dirty": True},
        "cpu_threads": 4,
        "interop_threads": 1,
        "parallel_info": "ATen/Parallel:\n\tat::get_num_threads() : 4\n",
        "quantization_backend": "onednn",
    }

    def file(path, data):
        path.write_bytes(data)
        return {"sha256": sha256(data).hexdigest(), "path": str(path)}

    groups = {}
    for arch in ("C2", "L0"):
        checkpoint = file(snapshot / f"{arch}.pt", arch.encode())
        artifact = file(tmp_path / f"{arch}-DYN-LIN.pt", f"{arch} INT8".encode())
        groups[arch] = [
            {"candidate": f"{arch}-FP32", "artifact": checkpoint, "source": checkpoint},
            {
                "candidate": f"{arch}-DYN-LIN",
                "artifact": artifact,
                "source": checkpoint,
            },
        ]
    manifest = file(bundle / "valid.txt", b"validation")
    inventory = file(bundle / "inventory.json", b"inventory")
    pilot = {
        "groups": groups,
        "source_sha256_lf": {
            module.__name__.rsplit(".", 1)[-1] + ".py": dynamic_pilot._lf_sha256(
                Path(module.__file__)
            )
            for module in (dynamic_pilot, quantize_dynamic)
        },
        "fitting_completion_manifest_sha256": "fitting seal",
        "input": {
            "samples": 135,
            "ordered_identifiers_sha256": "ordered rows",
            "manifest_path": manifest["path"],
            "manifest_sha256": manifest["sha256"],
            "bundle_inventory_sha256": inventory["sha256"],
        },
        "environment": environment,
    }
    pilot_path = tmp_path / "pilot.json"
    _write_record(pilot_path, pilot)
    args = SimpleNamespace(
        pilot=pilot_path, bundle=bundle, snapshot=snapshot, cores=[0, 2, 4, 6]
    )
    power = {"ac_online": True, "power_policy": "Balanced"}
    plan = _measurement_plan(args, pilot, power)
    plan_digest = _record_digest(plan)
    _write_record(previous / _PLAN, plan)
    groups = list(_paired_groups(pilot))
    return SimpleNamespace(
        repo=repo,
        args=args,
        pilot=pilot,
        previous=previous,
        power=power,
        plan=plan,
        plan_digest=plan_digest,
        groups=groups,
        group=groups[0],
        environment=environment,
    )


def _process_data(attempt, identity, raw):
    candidate, threads, rep = identity
    plan = attempt.plan
    return {
        "schema_version": _SCHEMA_VERSION,
        "candidate": candidate,
        "threads": threads,
        "repetition": rep,
        "status": "completed",
        "affinity": plan["affinity"],
        **plan["candidates"][candidate],
        "pilot_sha256": plan["pilot_sha256"],
        "ordered_identifiers_sha256": plan["ordered_identifiers_sha256"],
        "validation_input_sha256": plan["validation_input_sha256"],
        "measurement_sha256": attempt.plan_digest,
        "benchmark_source_sha256": plan["benchmark_source_sha256"],
        "thread_environment": {
            "OMP_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads),
        },
        "environment": {**attempt.environment, "cpu_threads": threads},
        "model_only": {
            size: {
                **latency_summary(raw, int(size)),
                "schedule_sha256": digest,
                "raw_duration_ns": raw,
                "warmup_batches": plan["warmup_batches"],
                "timed_batches": plan["timed_batches"],
            }
            for size, digest in plan["schedule_sha256"].items()
        },
    }


@pytest.fixture
def interrupted_benchmark(benchmark_attempt):
    attempt = benchmark_attempt
    group = []
    for identity in attempt.group:
        path = _process_record(attempt.previous, *identity)
        data = _process_data(attempt, identity, [1_000_000] * 100)
        _write_record(path, data)
        group.append(
            {"record": path.name, "aggregate_idle_fraction_before_process": 0.95}
        )
    _write_record(attempt.previous / _PROGRESS, {"groups": [group]})
    return attempt


def _resume(attempt):
    return _reusable_groups(
        attempt.previous, attempt.plan, attempt.groups, attempt.plan_digest, set()
    )


def test_benchmark_resume_reuses_only_confirmed_groups(interrupted_benchmark):
    attempt = interrupted_benchmark
    pending = attempt.groups[1][0]
    path = _process_record(attempt.previous, *pending)
    _write_record(path, {"status": "running"})
    reused, records = _resume(attempt)
    assert len(reused) == 1
    assert [entry["record"] for entry in reused[0]] == [
        str(_process_record(attempt.previous, *identity)) for identity in attempt.group
    ]
    assert [row["candidate"] for row in records] == [
        identity[0] for identity in attempt.group
    ]
    assert all(
        entry["reused"] and entry["aggregate_idle_fraction_before_process"] == 0.95
        for entry in reused[0]
    )


def test_benchmark_resume_runs_pending_groups_only(interrupted_benchmark, monkeypatch):
    attempt = interrupted_benchmark
    ran = []

    def fake_worker(args, output, *identity):
        ran.append(identity)
        path = _process_record(output, *identity)
        _write_record(path, _process_data(attempt, identity, [1_000_000] * 100))
        return {"record": path.name, "aggregate_idle_fraction_before_process": 0.95}

    monkeypatch.setattr(dynamic_benchmark, "_power", lambda: attempt.power)
    monkeypatch.setattr(dynamic_benchmark, "_run_one", fake_worker)
    args = attempt.args
    args.resume_from = attempt.previous
    args.output = attempt.previous.with_name("resumed")
    dynamic_benchmark._orchestrate(args)

    summary = json.loads((args.output / "benchmark.json").read_text())
    assert ran == [identity for group in attempt.groups[1:] for identity in group]
    assert len(summary["execution_order"]) == len(ran) + len(attempt.group)
    assert summary["measurement_sha256"] == attempt.plan_digest
    assert summary["model_only"]["C2-DYN-LIN"]["1"]["32"]["median_paired_speedup"] == 1
    assert len(json.loads((args.output / _PROGRESS).read_text())["groups"]) == len(
        attempt.groups
    )


def test_benchmark_resume_requires_persisted_plan(interrupted_benchmark):
    attempt = interrupted_benchmark
    (attempt.previous / _PLAN).unlink()
    with pytest.raises(ValueError, match="Missing benchmark measurement plan"):
        _resume(attempt)


def test_benchmark_resume_requires_measurement_source_fingerprint(
    interrupted_benchmark,
):
    attempt = interrupted_benchmark
    old_plan = dict(attempt.plan)
    del old_plan["measurement_source_sha256_lf"]
    _write_record(attempt.previous / _PLAN, old_plan)
    with pytest.raises(ValueError, match="Missing measurement dependency fingerprint"):
        _resume(attempt)


@pytest.mark.parametrize("change", ["edit", "add", "delete", "rename", "config"])
def test_benchmark_resume_rejects_measurement_dependency_drift(
    interrupted_benchmark, change
):
    attempt = interrupted_benchmark
    source = attempt.repo / "src/sar_classification/data/preprocessing.py"
    if change == "edit":
        source.write_bytes(b"CHANNEL = 0\n")
    elif change == "add":
        source.with_name("new_transform.py").write_bytes(source.read_bytes())
    elif change == "delete":
        source.unlink()
    elif change == "rename":
        source.rename(source.with_name("new_transform.py"))
    else:
        (attempt.repo / _MEASUREMENT_CONFIGS[0]).write_bytes(b'{"changed": true}\n')

    current_plan = _measurement_plan(attempt.args, attempt.pilot, attempt.power)
    assert current_plan == {
        **attempt.plan,
        "measurement_source_sha256_lf": current_plan["measurement_source_sha256_lf"],
    }
    assert current_plan["runtime"]["git"] == {"commit": "same HEAD", "dirty": True}
    with pytest.raises(
        ValueError, match="Incompatible measurement dependency fingerprint"
    ):
        _reusable_groups(
            attempt.previous,
            current_plan,
            attempt.groups,
            _record_digest(current_plan),
            set(),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("benchmark_source_sha256", "other revision", "source fingerprint"),
        (
            "power",
            {"ac_online": True, "power_policy": "Other"},
            "measurement configuration",
        ),
        ("timed_batches", 99, "measurement configuration"),
    ],
)
def test_benchmark_rejects_mismatched_prior_plan(
    interrupted_benchmark, field, value, message
):
    attempt = interrupted_benchmark
    _write_record(attempt.previous / _PLAN, {**attempt.plan, field: value})
    with pytest.raises(ValueError, match=message):
        _resume(attempt)


@pytest.mark.parametrize(
    "filename", ["C2.pt", "C2-DYN-LIN.pt", "valid.txt", "inventory.json"]
)
def test_benchmark_plan_verifies_live_inputs(benchmark_attempt, filename):
    attempt = benchmark_attempt
    roots = (attempt.args.snapshot, attempt.args.pilot.parent, attempt.args.bundle)
    (path,) = [root / filename for root in roots if (root / filename).is_file()]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input differs"):
        _measurement_plan(attempt.args, attempt.pilot, attempt.power)


@pytest.mark.parametrize("problem", ["missing", "malformed", "duplicate", "incomplete"])
def test_benchmark_rejects_invalid_confirmed_group(interrupted_benchmark, problem):
    attempt = interrupted_benchmark
    path = _process_record(attempt.previous, *attempt.group[0])
    progress = attempt.previous / _PROGRESS
    group = json.loads(progress.read_text())["groups"][0]
    if problem == "missing":
        path.unlink()
    elif problem == "malformed":
        path.write_text("{", encoding="utf-8")
    elif problem == "duplicate":
        _write_record(progress, {"groups": [[group[0], group[0]]]})
    else:
        _write_record(progress, {"groups": [[group[0]]]})
    with pytest.raises(
        ValueError, match="read benchmark record|duplicate benchmark|Incomplete matched"
    ):
        _resume(attempt)


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("status",), "running"),
        (("candidate",), "L0-FP32"),
        (("repetition",), 2),
        (("benchmark_source_sha256",), "different source"),
        (("measurement_sha256",), "different plan"),
        (("checkpoint_sha256",), "different checkpoint"),
        (("artifact_sha256",), "different archive"),
        (("validation_input_sha256",), "different input"),
        (("affinity",), [1, 2, 3, 4]),
        (("environment", "cpu_threads"), 2),
        (("environment", "interop_threads"), 2),
        (("environment", "torch"), "other CPU build"),
        (("thread_environment", "OMP_NUM_THREADS"), "4"),
        (("model_only", "1", "schedule_sha256"), "different schedule"),
        (("model_only", "1", "warmup_batches"), 19),
        (("model_only", "1", "timed_batches"), 99),
    ],
)
def test_benchmark_rejects_incompatible_process(interrupted_benchmark, keys, value):
    attempt = interrupted_benchmark
    path = _process_record(attempt.previous, *attempt.group[0])
    row = json.loads(path.read_text())
    cell = row
    for key in keys[:-1]:
        cell = cell[key]
    cell[keys[-1]] = value
    _write_record(path, row)
    with pytest.raises(ValueError, match="Incompatible"):
        _resume(attempt)


@pytest.mark.parametrize("sample", [0, -1, 1.0, "1", True, None])
def test_benchmark_rejects_invalid_duration(interrupted_benchmark, sample):
    attempt = interrupted_benchmark
    path = _process_record(attempt.previous, *attempt.group[0])
    row = json.loads(path.read_text())
    row["model_only"]["8"]["raw_duration_ns"][0] = sample
    _write_record(path, row)
    with pytest.raises(ValueError, match="Invalid raw durations"):
        _resume(attempt)


@pytest.mark.parametrize("length", [99, 101])
def test_benchmark_rejects_wrong_duration_count(interrupted_benchmark, length):
    attempt = interrupted_benchmark
    path = _process_record(attempt.previous, *attempt.group[0])
    row = json.loads(path.read_text())
    row["model_only"]["8"]["raw_duration_ns"] = [1] * length
    _write_record(path, row)
    with pytest.raises(ValueError, match="Invalid raw durations"):
        _resume(attempt)


@pytest.mark.parametrize("field", ["median_ms", "p95_ms", "images_per_second"])
def test_benchmark_rejects_summary_that_differs_from_raw_samples(
    interrupted_benchmark, field
):
    attempt = interrupted_benchmark
    path = _process_record(attempt.previous, *attempt.group[0])
    row = json.loads(path.read_text())
    row["model_only"]["32"][field] *= 2
    _write_record(path, row)
    with pytest.raises(ValueError, match=f"Inconsistent {field}"):
        _resume(attempt)


def test_benchmark_recomputes_process_and_repetition_statistics(benchmark_attempt):
    attempt = benchmark_attempt
    completed = []
    medians = {
        "C2-FP32": [2, 4, 12],
        "C2-DYN-LIN": [2, 2, 4],
        "L0-FP32": [1] * 3,
        "L0-DYN-LIN": [1] * 3,
    }
    for group in attempt.groups:
        entries = []
        for identity in group:
            candidate, _threads, rep = identity
            path = _process_record(attempt.previous, *identity)
            center = medians[candidate][rep - 1] * 1_000_000
            raw = [center] * 90 + [center * 2] * 10
            data = _process_data(attempt, identity, raw)
            data["model_only"]["32"]["median_ms"] += 1e-13
            _write_record(path, data)
            entries.append(
                {"record": path.name, "aggregate_idle_fraction_before_process": 0.95}
            )
        completed.append(entries)
    _write_record(attempt.previous / _PROGRESS, {"groups": completed})

    _, records = _resume(attempt)
    baseline = [row for row in records if row["candidate"] == "C2-FP32"]
    candidate = [row for row in reversed(records) if row["candidate"] == "C2-DYN-LIN"]
    assert benchmark_summary(candidate, baseline)["1"]["32"] == {
        "median_ms": 2.0,
        "p95_ms": 4.0,
        "images_per_second": pytest.approx(3200 / 0.22),
        "repetition_median_ms": [2.0, 2.0, 4.0],
        "repetition_speedup": [1.0, 2.0, 3.0],
        "median_paired_speedup": 2.0,
    }
