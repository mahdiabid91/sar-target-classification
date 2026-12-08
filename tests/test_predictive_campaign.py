"""Synthetic verification of the Windows predictive campaign and its evidence adapter."""

import json
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from test_mixed_admission import _proof

from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification.compression import (
    campaign_execution as execution,
)
from sar_classification.compression import (
    campaign_history as history,
)
from sar_classification.compression import (
    campaign_results as results,
)
from sar_classification.compression import (
    predictive_campaign as campaign,
)
from sar_classification.compression import (
    quantize_mixed,
)
from sar_classification.compression.static_pilot import _reload_parity, _score_candidate
from sar_classification.compression.static_pilot_inputs import MaterializedPartition


@pytest.mark.parametrize("failure", ["static", "dynamic"])
def test_both_production_gates_before_any_paths(monkeypatch, failure):
    seen = []

    def gate(kind):
        seen.append(kind)
        if kind == failure:
            raise RuntimeError(kind)

    class Untouched:
        def __fspath__(self):
            pytest.fail("Preflight touched campaign paths")

    monkeypatch.setattr(campaign, "_require_uncapped_windows", lambda: None)
    for kind in ("static", "dynamic"):
        monkeypatch.setattr(
            getattr(quantize_mixed, kind + "_numerics"),
            "require_" + kind + "_numerics",
            lambda k=kind: gate(k),
        )
    with pytest.raises(RuntimeError, match=failure):
        campaign.run("preflight", Untouched(), Untouched(), Untouched())
    assert seen == (["static"] if failure == "static" else ["static", "dynamic"])


def test_registered_work_count_and_dependencies():
    assert results.SEEDS == (57, 58, 59, 60, 61)
    assert len(set(campaign.TASKS)) == 10
    for i, name in enumerate(campaign.TASKS):
        assert set(results.dependencies(name)) <= set(campaign.TASKS[:i])
    assert results.dependencies(results.ADMISSION) == results.REFERENCES
    assert results.dependencies("L0-MIXED") == ("L0-FP32", results.ADMISSION)
    assert list(campaign._remaining({}).values()) == [36, 72, 4]


@pytest.fixture(scope="module")
def scores():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    labels = (0,) * 25 + (1,) * 84 + (2,) * 26
    logits = torch.nn.functional.one_hot(torch.tensor(labels), 3).float()
    scored = _score_candidate(torch.nn.Identity(), labels, logits)
    yield labels, logits, scored
    torch.set_num_threads(previous)


def test_seed57_schema_adapter_replays_available_evidence_and_rejects_tampering(
    tmp_path, monkeypatch, scores
):
    labels, _, scored = scores
    name = "L0-DYN-LIN"
    archive = tmp_path / (name + ".pt")
    archive.write_bytes(b"synthetic archive")
    artifact = {"sha256": fingerprint(archive), "bytes": archive.stat().st_size}
    old = {
        "metrics": deepcopy(scored["metrics"]),
        "artifact": artifact,
        "reload_parity": {
            "bit_exact": True,
            "weights_only": True,
            "batch_sizes": [1, 8, 32, 7],
        },
        "coverage": {},
    }
    row = history._historical_row(old, archive, labels, "dynamic", name)
    assert row["reload_exact"] and "predictions" not in row
    # Older reports use the confusion matrix and CE numerator. Newer reports
    # additionally cross-check order, fingerprints and loss against FP32 logits.
    old["metrics"]["32"]["macro_f1"] -= 0.01
    with pytest.raises(ValueError, match="metrics"):
        history._historical_row(old, archive, labels, "dynamic", name)
    old.update(scored)
    assert (
        history._historical_row(old, archive, labels, "predictive", name)["predictions"]
        == scored["predictions"]
    )
    old["predictions"] = deepcopy(scored["predictions"])
    old["predictions"]["32"]["logits"].reverse()
    with pytest.raises(ValueError, match="logits"):
        history._historical_row(old, archive, labels, "predictive", name)
    archive.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive"):
        history._historical_row(old, archive, labels, "dynamic", name)
    report = tmp_path / "predictive.json"
    record = {"fixture": True}
    seal = record_sha256(record)
    report.write_text(json.dumps({**record, "record_sha256": seal}))
    monkeypatch.setitem(history.REPORTS, "predictive", fingerprint(report))
    monkeypatch.setitem(history.SEALS, "predictive", seal)
    assert history._report(tmp_path, "predictive")["fixture"]
    report.write_text("{}")
    with pytest.raises(ValueError, match="reviewed Windows"):
        history._report(tmp_path, "predictive")
    monkeypatch.setitem(history.REPORTS, "predictive", fingerprint(report))
    report.write_text(json.dumps({**record, "record_sha256": "0" * 64}))
    monkeypatch.setitem(history.REPORTS, "predictive", fingerprint(report))
    with pytest.raises(ValueError, match="seal"):
        history._report(tmp_path, "predictive")


@pytest.fixture
def simulation(tmp_path, monkeypatch, scores):
    """Run every campaign branch with tiny deterministic models and byte archives."""
    labels, logits, _ = scores
    events = []
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"f" * 900)
    digest = fingerprint(checkpoint_path)
    source = {
        "path": str(checkpoint_path),
        "sha256": digest,
        "serialized_size_bytes": 900,
    }
    plan = {
        "runtime": {"cpu": "fixture"},
        "source_revision": "fixture",
        "source_lf": {},
        "inputs": {"ordered_calibration_sha256": "c" * 64},
        "historical_evidence": {
            "ordered_rows_sha256": {"calibration": "f", "validation": "v"}
        },
        "checkpoints": {"58": {"C2": source, "L0": source}},
    }
    fit_samples = tuple(
        SimpleNamespace(identifier=f"f-{i}", label=i % 3) for i in range(538)
    )
    fit_rows = [{"identifier": s.identifier, "label": s.label} for s in fit_samples]
    fit = MaterializedPartition(
        torch.arange(538)[:, None],
        fit_samples,
        {"partition": "train", "ordered_rows_sha256": "f", "rows": fit_rows},
    )
    val = MaterializedPartition(
        logits,
        tuple(SimpleNamespace(label=i) for i in labels),
        {"ordered_rows_sha256": "v"},
    )

    def partition(p):
        def materialize(_):
            events.append(("decode", p.record["ordered_rows_sha256"]))
            return p

        return SimpleNamespace(samples=p.samples, materialize=materialize)

    class Model(torch.nn.Identity):
        @property
        def model(self):
            return self

    cp = SimpleNamespace(
        model=Model(), path=checkpoint_path, sha256=digest, serialized_size_bytes=900
    )

    def restore(_):
        events.append(("restore",))
        return cp

    monkeypatch.setattr(campaign, "SEEDS", (57, 58))
    monkeypatch.setattr(campaign, "_restore", restore)
    monkeypatch.setattr(
        campaign,
        "_environment_identity",
        lambda: (plan["runtime"], plan["source_revision"]),
    )
    monkeypatch.setattr(campaign, "_source_manifest", lambda: plan["source_lf"])
    monkeypatch.setattr(campaign, "_require_uncapped_windows", lambda: None)
    monkeypatch.setattr(campaign, "require_mixed_numerics", lambda: None)
    monkeypatch.setattr(
        campaign,
        "_prepare",
        lambda *_: (plan, {}, fit_rows, (partition(fit), partition(val), None)),
    )
    models = {}

    def convert(model, name, batches, *, calibration, source_checkpoint_sha256):
        seen = list(batches)
        assert [len(x) for x, _ in seen] == [32] * 16 + [26]
        assert [i for _, ids in seen for i in ids] == [
            s.identifier for s in fit_samples
        ]
        events.append(("calibrate", name))
        result = Model()
        result.candidate = name
        result.source = {
            "checkpoint_sha256": source_checkpoint_sha256,
            "state_sha256": execution._state_sha256(model.state_dict()),
        }
        result.calibration = execution._calibration_record(
            calibration, calibration.expected_inventory_sha256
        )
        result.activation_qparams = {"input": (0.5, 0)}
        models[name] = result
        return result

    monkeypatch.setattr(execution, "quantize_static_model", convert)
    monkeypatch.setattr(
        execution,
        "quantize_mixed_model",
        lambda model, batches, **kw: convert(model, "L0-MIXED", batches, **kw),
    )

    def archive(path, name, size):
        path.write_bytes(name.encode().ljust(size, b" "))
        return {"path": path.name, "bytes": size, "sha256": fingerprint(path)}

    settings = {"mixed_bytes": 90}

    def static_round_trip(path, model, checkpoint, recipe, images):
        return (
            model,
            archive(path, path.stem, 101),
            _reload_parity(model, model, images),
        )

    monkeypatch.setattr(execution, "_archive_round_trip", static_round_trip)

    def reload_static(stream, *, candidate):
        assert stream.read().rstrip() == candidate.encode()
        events.append(("reload static", candidate))
        return models[candidate]

    monkeypatch.setattr(
        execution.static_artifact, "load_static_artifact", reload_static
    )
    monkeypatch.setattr(
        execution.quantize_dynamic, "quantize_dynamic_model", lambda *a: Model()
    )
    monkeypatch.setattr(
        execution.quantize_dynamic,
        "save_dynamic_artifact",
        lambda path, model: archive(path, path.stem, 152),
    )
    monkeypatch.setattr(
        execution.quantize_dynamic, "load_dynamic_artifact", lambda *a, **kw: Model()
    )
    monkeypatch.setattr(
        execution.mixed_artifact,
        "save_mixed_artifact",
        lambda path, model: archive(path, path.stem, settings["mixed_bytes"]),
    )

    def reload_mixed(stream):
        events.append(("reload mixed", sha256(stream.read()).hexdigest()))
        return models["L0-MIXED"]

    monkeypatch.setattr(execution.mixed_artifact, "load_mixed_artifact", reload_mixed)

    def standalone_smoke(name, *args, **kwargs):
        if settings.get("smoke_failure") == name:
            raise ValueError(f"{name} synthetic smoke failure")
        return _proof(name, fit_rows)

    monkeypatch.setattr(execution, "smoke", standalone_smoke)

    def coverage(name):
        counts = execution._native_counts(name)
        keys = (
            "aten::conv2d",
            "quantized::conv2d_relu",
            "aten::quantized_max_pool2d",
            "aten::lstm",
            "aten::quantized_lstm",
            "quantized::linear_dynamic",
            "quantized::linear",
        )
        return {
            "traced_operators": dict(zip(keys, counts.values(), strict=True)),
            "parameters": 6_168_579,
            "eligible_weight_elements": 6_167_168,
        }

    root = tmp_path / "campaign"
    current = {}
    real_execute = execution.execute

    def step(name, checkpoint, fitting, validation, recipe, deps, attempt, archives):
        events.append(("execute", name))
        current["name"] = name
        if name == "L0-MIXED":
            admission = attempt.parents[1] / results.ADMISSION / "completed.json"
            assert admission.is_file()
        if settings.get("interrupt") == name:
            raise InterruptedError(name)
        return real_execute(
            name, checkpoint, fitting, validation, recipe, deps, attempt, archives
        )

    monkeypatch.setattr(campaign, "execute", step)
    monkeypatch.setattr(
        execution, "_trace_coverage", lambda *a: coverage(current["name"])
    )
    monkeypatch.setattr(
        execution, "weight_coverage", lambda *a: coverage(current["name"])
    )

    def score(*args):
        events.append(("score", current["name"]))
        return _score_candidate(*args)

    monkeypatch.setattr(execution, "_score_candidate", score)
    return SimpleNamespace(
        run=lambda mode: campaign.run(
            mode, tmp_path / "snap", tmp_path / "bundle", root
        ),
        root=root,
        settings=settings,
        events=events,
        plan=plan,
    )


@pytest.mark.parametrize(
    "size,expected_status", [(90, "admitted"), (91, "admission_rejected")]
)
def test_interruption_resume_and_sealed_admission(simulation, size, expected_status):
    case = simulation
    case.settings.update(mixed_bytes=size, interrupt="C2-STATIC")
    with pytest.raises(InterruptedError):
        case.run("run")
    folder = case.root / "seed-0058"
    (failure,) = (folder / "C2-STATIC").glob("*/failure.json")
    assert json.loads(failure.read_bytes())["status"] == "execution_failed"
    markers = {p: p.read_bytes() for p in folder.glob("*/completed.json")}
    assert len(markers) == 2
    case.settings.pop("interrupt")
    case.run("resume")
    assert all(p.read_bytes() == original for p, original in markers.items())
    assert (
        failure.exists()
        and json.loads((folder / "C2-STATIC/completed.json").read_bytes())["attempt"]
        != failure.parent.name
    )
    assert case.events.count(("execute", "C2-FP32")) == 1
    assert case.events.count(("restore",)) == 3  # C2 per invocation; L0 once.
    assert [n for event, *n in case.events if event == "calibrate"] == [
        ["C2-STATIC"],
        ["L0-STATIC"],
        ["L0-MIXED"],
    ]
    admission = json.loads(
        (folder / results.ADMISSION / "completed.json").read_bytes()
    )["result"]
    assert admission["gate"]["maximum_mixed_bytes"] == 90
    assert admission["status"] == expected_status
    mixed = json.loads((folder / "L0-MIXED/completed.json").read_bytes())["result"]
    if size == 90:
        assert (
            mixed["artifact"] == admission["artifact"]
            and mixed["status"] == "evaluated"
        )
        assert case.events.count(("reload mixed", admission["artifact"]["sha256"])) == 2
    else:
        assert mixed == {"status": "admission_rejected"}
        assert ("score", "L0-MIXED") not in case.events
    case.events.clear()
    case.run("resume")
    assert case.events == [
        ("reload static", "C2-STATIC"),
        ("reload static", "L0-STATIC"),
        ("reload mixed", admission["artifact"]["sha256"]),
    ]
    with pytest.raises(FileExistsError):
        case.run("run")
    # An untrusted edit with a recomputed record seal still fails metric replay.
    path = folder / "C2-FP32/completed.json"
    case.events.clear()
    saved = json.loads(path.read_bytes())
    saved["result"]["metrics"]["32"]["balanced_accuracy"] = 0.1
    del saved["record_sha256"]
    saved["record_sha256"] = record_sha256(saved)
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="metrics"):
        case.run("resume")
    assert not case.events


def _edit_completed(path, edit):
    record = json.loads(path.read_bytes())
    edit(record["result"])
    del record["record_sha256"]
    record["record_sha256"] = record_sha256(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_standalone_smoke_failure_interrupts_before_scoring(simulation):
    case = simulation
    name = "L0-DYN-LIN"
    case.settings["smoke_failure"] = name
    with pytest.raises(ValueError, match="synthetic smoke failure"):
        case.run("run")
    group = case.root / "seed-0058" / name
    (failure,) = group.glob("*/failure.json")
    record = json.loads(failure.read_bytes())
    assert record["status"] == "execution_failed" and record["task"] == name
    assert "synthetic smoke failure" in record["error"]
    assert ("score", name) not in case.events
    assert ("execute", results.ADMISSION) not in case.events
    assert not (group / "completed.json").exists()
    assert not (case.root / "aggregate.json").exists()
    case.settings.pop("smoke_failure")
    case.run("resume")
    saved = json.loads((group / "completed.json").read_bytes())
    assert saved["result"]["status"] == "evaluated"
    assert saved["attempt"] != failure.parent.name and failure.is_file()


def test_resume_rejects_resealed_failed_standalone_smoke(simulation):
    case = simulation
    case.run("run")
    path = case.root / "seed-0058/L0-DYN-LIN/completed.json"
    _edit_completed(
        path, lambda row: row.update(standalone_smoke={"failure": "synthetic"})
    )
    case.events.clear()
    with pytest.raises(ValueError, match="failed required standalone smoke"):
        case.run("resume")
    assert ("execute", "L0-DYN-LIN") not in case.events


@pytest.mark.parametrize("name", ["L0-STATIC", results.ADMISSION, "L0-MIXED"])
@pytest.mark.parametrize("field", ["activation_qparams", "source_tensor_identity"])
def test_resume_rejects_resealed_metadata_inconsistent_with_archive(
    simulation, name, field
):
    case = simulation
    case.run("run")
    path = case.root / "seed-0058" / name / "completed.json"

    def edit(row):
        if field == "activation_qparams":
            row[field]["input"]["scale"] = 0.25
        else:
            row[field]["state_sha256"] = "b" * 64

    _edit_completed(path, edit)
    case.events.clear()
    expected = (
        "Mixed evidence differs from admission"
        if name == "L0-MIXED"
        else "Completion metadata differs from restricted"
    )
    with pytest.raises(ValueError, match=expected):
        case.run("resume")
    assert all(event[0].startswith("reload") for event in case.events)


@pytest.mark.parametrize(
    "changed",
    ["runtime", "source_lf", "inputs", "source_revision", "checkpoints", "archive"],
)
def test_changed_identity_prevents_resume(simulation, changed):
    case = simulation
    case.settings["interrupt"] = "C2-STATIC"
    with pytest.raises(InterruptedError):
        case.run("run")
    if changed == "archive":
        (path,) = (case.root / "seed-0058/C2-DYN-LIN").glob("*/*.pt")
        path.write_bytes(b"corrupt")
    else:
        case.plan[changed] = "changed"
    case.events.clear()
    with pytest.raises(ValueError, match="corrupt plan|Archive identity"):
        case.run("resume")
    assert not case.events


def test_complete_five_seed_run_and_read_only_preflight(
    simulation, scores, monkeypatch
):
    case = simulation
    _, _, scored = scores
    monkeypatch.setattr(campaign, "SEEDS", results.SEEDS)
    case.plan["tasks"] = [
        {"name": name, "dependencies": list(results.dependencies(name))}
        for name in campaign.TASKS
    ]
    for seed in results.SEEDS:
        case.plan["checkpoints"][str(seed)] = case.plan["checkpoints"]["58"]
    imported = {}
    for group in results.GROUPS.values():
        baseline = {
            **scored,
            "status": "evaluated",
            "reload_exact": False,
            "artifact": {"bytes": 900},
        }
        imported[group[0]] = baseline
        for name in group[1:]:
            row = {
                **scored,
                "status": "evaluated",
                "reload_exact": True,
                "artifact": {"bytes": 101},
            }
            row.update(results.paired(row, baseline))
            if name == "L0-MIXED":
                row.update(admitted=True, admission_seal="a" * 64)
            imported[name] = row
    plan, _, rows, partitions = campaign._prepare(None, None, None)
    monkeypatch.setattr(
        campaign, "_prepare", lambda *_: (plan, imported, rows, partitions)
    )
    preview = case.run("preflight")
    assert (
        not case.root.exists()
        and not case.events
        and len(preview["verified_imports"]) == 9
    )
    assert preview["remaining_schedule_passes_at_most"] == 72
    case.settings["mixed_bytes"] = 91
    assert case.run("run")["status"] == "complete"
    assert case.events.count(("restore",)) == 8
    assert case.events.count(("decode", "f")) == case.events.count(("decode", "v")) == 1
    assert case.events.count(("score", "L0-MIXED")) == 0
    aggregate = json.loads((case.root / "aggregate.json").read_bytes())
    assert aggregate["predictive_preference"] == {"C2": "C2-STATIC", "L0": "L0-STATIC"}
    assert aggregate["candidates"]["L0-MIXED"]["rejected_admission_seeds"] == [
        58,
        59,
        60,
        61,
    ]
    assert len(aggregate["completion_seals"]) == 40
    case.events.clear()
    assert case.run("preflight")["remaining_schedule_passes_at_most"] == 0
    assert [event[0] for event in case.events] == [
        "reload static",
        "reload static",
        "reload mixed",
    ] * 4


def test_five_seed_means_individual_losses_and_diagnostic_role(scores):
    _, _, scored = scores
    records = {}
    for seed in results.SEEDS:
        for group in results.GROUPS.values():
            baseline = {
                **scored,
                "status": "evaluated",
                "artifact": {"bytes": 100},
                "reload_exact": False,
            }
            records[seed, group[0]] = baseline
            for name in group[1:]:
                row = {
                    **deepcopy(scored),
                    "status": "evaluated",
                    "artifact": {"bytes": 1 if name == "L0-DYN-LSTM" else 10},
                    "reload_exact": True,
                }
                if seed == 57:
                    row["metrics"]["32"]["macro_f1"] -= 0.04
                    if name == "L0-STATIC":
                        row["metrics"]["32"]["per_class"]["Cargo"]["correct"] -= 2
                row.update(results.paired(row, baseline))
                if name == "L0-MIXED":
                    row.update(admission_seal="a" * 64, admitted=True)
                records[seed, name] = row
    report = results.aggregate(records)
    assert report["predictive_preference"] == {"C2": "C2-DYN-LIN", "L0": "L0-DYN-LIN"}
    assert report["candidates"]["L0-DYN-LSTM"]["role"] == "diagnostic"
    assert (
        report["candidates"]["L0-STATIC"]["status"] == "failed_predictive_qualification"
    )
    distribution = report["candidates"]["L0-DYN-LIN"]["paired_statistics"]["32"][
        "macro_f1"
    ]
    assert distribution["n"] == 5 and distribution["mean"] == pytest.approx(-0.8)
    assert distribution["median"] == 0 and distribution["sample_sd"] == pytest.approx(
        4 / (5**0.5)
    )
    row = records[57, "C2-DYN-LIN"]
    row["metrics"]["32"]["per_class"]["Cargo"]["precision"] = None
    row.update(results.paired(row, records[57, "C2-FP32"]))
    missing = results.aggregate(records)["candidates"]["C2-DYN-LIN"]
    assert (
        missing["paired_statistics"]["32"]["per_class"]["Cargo"]["precision"]["n"] == 4
    )
    assert (
        missing["per_seed"]["57"]["deltas_vs_matched_fp32"]["32"]["per_class"]["Cargo"][
            "precision"
        ]
        is None
    )
    records[61, "L0-MIXED"] = {
        "status": "admission_rejected",
        "admission_seal": "a" * 64,
        "admitted": False,
    }
    rejected = results.aggregate(records)["candidates"]["L0-MIXED"]
    assert rejected["status"] == "failed_mixed_admission" and rejected[
        "rejected_admission_seeds"
    ] == [61]
    assert rejected["paired_statistics"]["32"]["macro_f1"]["n"] == 4
    del records[60, "C2-DYN-LIN"]
    report = results.aggregate(records)
    assert report["status"] == "incomplete" and report["predictive_preference"] is None


def test_atomic_record_publication_preserves_first_writer(tmp_path):
    dest = tmp_path / "plan.json"
    campaign._publish(dest, {"original": True})
    with pytest.raises(FileExistsError):
        campaign._publish(dest, {"second": True})
    assert json.loads(dest.read_bytes()) == {"original": True}
