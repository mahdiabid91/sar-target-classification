"""Synthetic and mocked checks for seed-57 admission and evidence reuse."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sar_classification._campaign_artifacts import record_sha256
from sar_classification.compression import dynamic_pilot, quantize_mixed, static_pilot
from sar_classification.compression import mixed_admission as admission
from sar_classification.compression.mixed_admission_smoke import (
    MIXED_SLICES,
    STANDALONE_SLICES,
    WEIGHT_ELEMENTS,
    expected_counts,
    slice_record,
)
from sar_classification.compression.quantize_static import ordered_calibration_sha256
from sar_classification.compression.static_pilot_inputs import (
    MaterializedPartition,
    _Sample,
)
from sar_classification.training.fixed_budget_artifacts import _label_digest


def _unexpected(*args, **kwargs):
    pytest.fail("Execution advanced past a failed prerequisite or reached scoring")


@pytest.mark.parametrize("fail_gate", ["static", "dynamic"])
def test_both_production_gates_precede_input_and_output(monkeypatch, fail_gate):
    calls = []

    def gate(name):
        calls.append(name)
        if name == fail_gate:
            raise RuntimeError(f"{name} numerics failed")

    monkeypatch.setattr(
        quantize_mixed.static_numerics,
        "require_static_numerics",
        lambda: gate("static"),
    )
    monkeypatch.setattr(
        quantize_mixed.dynamic_numerics,
        "require_dynamic_numerics",
        lambda: gate("dynamic"),
    )
    for name in (
        "registered_inputs",
        "resolve_source",
        "_reference_inputs",
        "resolve_fitting",
        "new_directory",
    ):
        monkeypatch.setattr(admission, name, _unexpected)

    class Untouched:
        __fspath__ = _unexpected

    with pytest.raises(RuntimeError, match=f"{fail_gate} numerics failed"):
        admission.run_admission(*(Untouched(),) * 5)
    assert calls == (["static"] if fail_gate == "static" else ["static", "dynamic"])


def test_registered_reference_measurements_set_inclusive_ceiling():
    archives = {
        key: {"bytes": count} for key, (count, _) in admission._REFERENCES.items()
    }
    ceiling = 11_414_205
    gate = admission._gate(
        ceiling, archives, numerics=True, standalone=True, mixed=True
    )
    assert gate["admitted"] and gate["maximum_mixed_bytes"] == ceiling
    assert gate["margin_bytes"] == 0
    rejected = admission._gate(
        ceiling + 1, archives, numerics=True, standalone=True, mixed=True
    )
    assert not rejected["admitted"] and rejected["margin_bytes"] == -1
    for checks in (
        {"numerics": False, "standalone": True, "mixed": True},
        {"numerics": True, "standalone": False, "mixed": True},
        {"numerics": True, "standalone": True, "mixed": False},
    ):
        assert not admission._gate(ceiling, archives, **checks)["admitted"]


def test_source_fingerprint_preserves_raw_bytes_and_normalizes_crlf(
    tmp_path, monkeypatch
):
    source = tmp_path / "src/sar_classification/example.py"
    source.parent.mkdir(parents=True)
    registry = tmp_path / "registry"
    (registry / "records").mkdir(parents=True)
    for path in (
        registry / "records/fitting_completion_manifest.json",
        registry / "publication_provenance.json",
        tmp_path / "protocol.md",
        tmp_path / "study.json",
    ):
        path.write_bytes(b"fixture\n")
    monkeypatch.setattr(admission, "_REPO", tmp_path)
    monkeypatch.setattr(admission, "_REGISTRY", registry)
    monkeypatch.setattr(admission, "_PROTOCOL", tmp_path / "protocol.md")
    monkeypatch.setattr(admission, "_STUDY", tmp_path / "study.json")
    source.write_bytes(b"a = 1\nb = 2\n")
    lf = admission._sources()
    source.write_bytes(b"a = 1\r\nb = 2\r\n")
    crlf = admission._sources()
    assert lf["raw"] != crlf["raw"]
    assert lf["lf_normalized"] == crlf["lf_normalized"]
    assert lf["lf_normalized"]["version"] == 1


def _proof(candidate, rows):
    mixed = candidate == "L0-MIXED"
    checks = [
        {**slice_record(rows, start, size), "fp32_logits_sha256": "a" * 64}
        for start, size in (MIXED_SLICES if mixed else STANDALONE_SLICES)
    ]
    return {
        "finite_fp32_logits": True,
        "weights_only": True,
        "converted_vs_reloaded_bit_exact": mixed or candidate.startswith("L0-DYN-"),
        "trace_batch_size": 1,
        "operator_counts": expected_counts(candidate),
        "int8_weight_elements": WEIGHT_ELEMENTS[candidate],
        "fp32_boundaries_and_sequence_axes": True,
        "fresh_zero_states": True,
        "checks": checks,
        "repeated_first_fp32_logits_sha256": "a" * 64,
    }


@pytest.fixture
def admission_inputs(tmp_path, monkeypatch):
    snapshot, bundle, dynamic, static, output = (
        tmp_path / name
        for name in ("snapshot", "bundle", "dynamic", "static", "output")
    )
    checkpoint_path = snapshot / admission._CHECKPOINT
    checkpoint_path.parent.mkdir(parents=True)
    dynamic.mkdir()
    static.mkdir()
    suite = {
        "L0-FP32": (checkpoint_path, b"f" * 140),
        "L0-DYN-LIN": (dynamic / "L0-DYN-LIN.pt", b"d" * 120),
        "L0-DYN-BOTH": (dynamic / "L0-DYN-BOTH.pt", b"b" * 95),
        "L0-STATIC": (static / "L0-STATIC.pt", b"s" * 100),
    }
    refs = {}
    for candidate, (path, data) in suite.items():
        path.write_bytes(data)
        refs[candidate] = len(data), sha256(data).hexdigest()
    monkeypatch.setattr(admission, "_REFERENCES", refs)
    fp32_bytes, checkpoint_sha = refs["L0-FP32"]
    selected = {
        "sha256": checkpoint_sha,
        "epoch": 20,
        "role": "validation_selected_best",
        "serialized_size_bytes": fp32_bytes,
    }
    hashes = {"best_model.pt": checkpoint_sha, "validation/predictions.csv": "e" * 64}
    checkpoint = SimpleNamespace(
        **selected,
        registered_sha256=checkpoint_sha,
        path=checkpoint_path,
        fitting_artifact_sha256=hashes,
        model=torch.nn.Linear(1, 1),
        config=SimpleNamespace(
            model=SimpleNamespace(in_channels=1),
            protocol=SimpleNamespace(partition="train", batch_size=32, shuffle=False),
        ),
    )
    state_sha = admission._state_sha256(checkpoint.model.state_dict())
    source = {
        **selected,
        "path": str(checkpoint_path),
        "fitting_revision": "a" * 40,
        "fitting_attempt": 1,
        "configuration_blobs": {},
        "fitting_artifact_sha256": hashes,
    }
    identifiers = tuple(f"ship-{i}" for i in range(538))
    labels = [0] * 99 + [1] * 335 + [2] * 104
    manifest = {
        "path": "train_split.txt",
        "bytes": 8,
        "kind": "manifest",
        "sha256": "b" * 64,
    }
    files = {
        manifest["path"]: {
            key: value for key, value in manifest.items() if key != "path"
        }
    }
    phases = {
        "fitting": {
            "partition": "train",
            "samples": 538,
            "class_counts": [99, 335, 104],
            "ordered_identifier_labels_sha256": _label_digest(identifiers, labels),
        },
    }
    samples = tuple(
        _Sample(name, label, Path(f"{name}.tif"), Path("scene.xml"))
        for name, label in zip(identifiers, labels, strict=True)
    )
    rows = [
        {
            "identifier": row.identifier,
            "label": row.label,
            "preprocessed_fp32_sha256": "c" * 64,
        }
        for row in samples
    ]
    fitting_record = {
        **phases["fitting"],
        "rows": rows,
        "manifest": manifest["path"],
        "ordered_rows_sha256": record_sha256(rows),
        "input_files": files,
        "input_files_sha256": record_sha256(files),
    }
    materialized = MaterializedPartition(
        torch.arange(538)[:, None], samples, fitting_record
    )
    calibration_sha = ordered_calibration_sha256(identifiers)
    monkeypatch.setattr(admission, "_CALIBRATION", calibration_sha)
    inventory, seal = "0" * 64, "1" * 64
    fitting = {
        "bundle": {"inventory_sha256": inventory},
        "fitting_git": {"commit": source["fitting_revision"]},
        "campaigns": [
            {
                "strategy": "A",
                "candidate_id": "L0",
                "configuration_blobs": {},
                "runs": [
                    {
                        "seed": 57,
                        "attempt": 1,
                        "artifact_sha256": hashes,
                        "checkpoint": selected,
                    }
                ],
            }
        ],
    }
    study = {"phases": phases, "manifests": {"train": manifest}}
    reports = {}
    report_data = {}
    for kind, directory, candidates in (
        ("dynamic", dynamic, ("L0-FP32", "L0-DYN-LIN", "L0-DYN-BOTH")),
        ("static", static, ("L0-FP32", "L0-STATIC")),
    ):
        group = [
            {
                "candidate": name,
                "source": source,
                "artifact": admission._artifact_record(suite[name][0]),
            }
            for name in candidates
        ]
        data = {
            "schema_version": 1,
            "seed": 57,
            "status": "completed",
            "fitting_completion_manifest_sha256": seal,
            "groups": {"L0": group},
            "input": {"calibration": fitting_record},
        }
        path = directory / "pilot.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        reports[kind] = admission._artifact_record(path)["sha256"]
        report_data[kind] = data
    monkeypatch.setattr(admission, "_REPORTS", reports)
    fitting_partition = SimpleNamespace(
        identifiers=identifiers, materialize=lambda verify: materialized
    )
    model = SimpleNamespace(
        candidate="L0-MIXED",
        calibration=admission._calibration(),
        source={"checkpoint_sha256": checkpoint_sha, "state_sha256": state_sha},
        activation_qparams={"input_quant": (0.25, 3)},
    )
    environment = {
        **admission._CPU_SETTINGS,
        "os": "Windows-synthetic",
        "git": {"commit": "a" * 40, "dirty": True},
    }
    fingerprints = {"synthetic.py": "a" * 64}
    source_records = {
        "files_sha256": fingerprints,
        "manifest_sha256": record_sha256(fingerprints),
    }
    events, exact_payload = [], b"m" * 90

    def mock_resolve(path, record, architecture, *, verify_predictions):
        assert (path, record, architecture) == (snapshot, fitting, "L0")
        assert verify_predictions is False
        return checkpoint, source

    def mock_calibrate(fp32, batches, *, calibration, source_checkpoint_sha256):
        assert fp32 is checkpoint.model and source_checkpoint_sha256 == checkpoint_sha
        assert calibration.expected_inventory_sha256 == calibration_sha
        received = list(batches)
        assert [len(batch) for batch, _ in received] == [32] * 16 + [26]
        assert tuple(name for _, names in received for name in names) == identifiers
        assert received[-1][0].flatten().tolist() == list(range(512, 538))
        events.append("calibration")
        return model

    def mock_reload(stream):
        assert stream.getvalue() == exact_payload
        events.append("exact reload")
        return model

    def mock_smoke(candidate, restored, partition, *, converted):
        assert candidate == "L0-MIXED" and restored is converted is model
        assert partition is materialized
        events.append("mixed smoke")
        return _proof(candidate, rows)

    monkeypatch.setattr(admission, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(admission, "require_mixed_numerics", lambda: None)
    monkeypatch.setattr(admission, "_require_runtime", lambda: None)
    monkeypatch.setattr(admission, "_runtime_record", lambda: deepcopy(environment))
    monkeypatch.setattr(
        admission,
        "_sources",
        lambda: {
            "raw": source_records,
            "lf_normalized": {"version": 1, **source_records},
        },
    )
    monkeypatch.setattr(admission, "registered_inputs", lambda: (seal, fitting, study))
    monkeypatch.setattr(admission, "resolve_source", mock_resolve)
    monkeypatch.setattr(
        admission,
        "resolve_fitting",
        lambda *args: (fitting_partition, inventory, _unexpected),
    )
    monkeypatch.setattr(
        admission,
        "_standalone_smoke",
        lambda *args: {candidate: _proof(candidate, rows) for candidate in refs},
    )
    monkeypatch.setattr(admission, "quantize_mixed_model", mock_calibrate)
    monkeypatch.setattr(
        admission,
        "save_mixed_artifact",
        lambda path, model: path.write_bytes(exact_payload),
    )
    monkeypatch.setattr(admission, "load_mixed_artifact", mock_reload)
    monkeypatch.setattr(admission, "smoke", mock_smoke)
    monkeypatch.setattr(dynamic_pilot, "_score", _unexpected)
    monkeypatch.setattr(dynamic_pilot, "validation_data", _unexpected)
    monkeypatch.setattr(static_pilot, "_score", _unexpected)
    return SimpleNamespace(
        args=(snapshot, bundle, dynamic, static, output),
        output=output,
        checkpoint=checkpoint,
        source=source,
        seal=seal,
        suite=suite,
        reports=reports,
        report_data=report_data,
        events=events,
        rows=rows,
    )


def test_admission_publishes_and_reuses_exact_archive_without_recalibration(
    admission_inputs, monkeypatch
):
    case = admission_inputs
    report = admission.run_admission(*case.args)
    assert report["gate"]["admitted"] and report["gate"]["maximum_mixed_bytes"] == 90
    assert case.events == ["calibration", "exact reload", "mixed smoke"]
    assert {path.name for path in case.output.iterdir()} == {
        "admission.json",
        "L0-MIXED.pt",
    }
    assert report["mixed"]["smoke"]["checks"][3] == {
        **slice_record(case.rows, 512, 26),
        "fp32_logits_sha256": "a" * 64,
    }
    monkeypatch.setattr(admission, "quantize_mixed_model", _unexpected)
    verified, _ = admission.verify_admission(
        case.output, expected_record_sha256=report["record_sha256"]
    )
    assert verified == report
    assert case.events[-1] == "exact reload"
    with pytest.raises(FileExistsError):
        admission.run_admission(*case.args)
    assert (case.output / "L0-MIXED.pt").read_bytes() == b"m" * 90


def test_completed_size_rejection_is_published(admission_inputs, monkeypatch):
    case = admission_inputs
    loader = admission.load_mixed_artifact
    monkeypatch.setattr(
        admission,
        "save_mixed_artifact",
        lambda path, model: path.write_bytes(b"m" * 90 + b"x"),
    )

    def reload(stream):
        assert stream.getvalue() == b"m" * 90 + b"x"
        stream.truncate(90)
        return loader(stream)

    monkeypatch.setattr(admission, "load_mixed_artifact", reload)
    report = admission.run_admission(*case.args)
    assert report["status"] == "completed" and not report["gate"]["admitted"]
    assert report["gate"]["margin_bytes"] == -1
    with pytest.raises(ValueError, match="failed the admission size gate"):
        admission.verify_admission(case.output)
    assert (case.output / "admission.json").is_file()


@pytest.mark.parametrize(
    "fault", ["bytes", "digest", "report", "seed", "source", "identity"]
)
def test_reference_mismatch_fails_before_output(admission_inputs, monkeypatch, fault):
    case = admission_inputs
    path, data = case.suite["L0-DYN-BOTH"]
    if fault == "bytes":
        path.write_bytes(data + b"x")
    elif fault == "digest":
        path.write_bytes(b"x" + data[1:])
    else:
        report = path.parent / "pilot.json"
        record = deepcopy(case.report_data["dynamic"])
        if fault == "seed":
            record["seed"] = 58
        elif fault == "source":
            record["groups"]["L0"][-1]["source"]["epoch"] = 19
        else:
            record["groups"]["L0"][-1]["artifact"]["path"] = "L0-DYN-LSTM.pt"
        report.write_text(json.dumps(record), encoding="utf-8")
        if fault != "report":
            case.reports["dynamic"] = admission._artifact_record(report)["sha256"]
    monkeypatch.setattr(admission, "resolve_fitting", _unexpected)
    with pytest.raises(ValueError, match="Wrong"):
        admission.run_admission(*case.args)
    assert not case.output.exists()


def test_wrong_checkpoint_and_failed_standalone_smoke_prevent_publication(
    admission_inputs, monkeypatch
):
    case = admission_inputs
    case.checkpoint.epoch = 19
    with pytest.raises(ValueError, match="Incorrect registered L0"):
        admission.run_admission(*case.args)
    assert not case.output.exists()
    case.checkpoint.epoch = 20
    smoke = admission._standalone_smoke

    def fail_smoke(*args):
        evidence = smoke(*args)
        evidence["L0-DYN-BOTH"]["fresh_zero_states"] = False
        return evidence

    monkeypatch.setattr(admission, "_standalone_smoke", fail_smoke)
    monkeypatch.setattr(admission, "quantize_mixed_model", _unexpected)
    with pytest.raises(ValueError, match="Inconsistent L0-DYN-BOTH smoke"):
        admission.run_admission(*case.args)
    assert not case.output.exists()


@pytest.mark.parametrize("fault", ["mixed smoke", "competing report"])
def test_incomplete_or_competing_admission_is_never_replaced(
    admission_inputs, monkeypatch, fault
):
    case = admission_inputs
    if fault == "mixed smoke":

        def fail(*args, **kwargs):
            raise ValueError("Mixed smoke failed")

        monkeypatch.setattr(admission, "smoke", fail)
        with pytest.raises(ValueError, match="Mixed smoke failed"):
            admission.run_admission(*case.args)
        assert not (case.output / "admission.json").exists()
    else:
        publish = admission._publish_new_record

        def competing(path, record, recheck):
            path.write_bytes(b"earlier report")
            publish(path, record, recheck)

        monkeypatch.setattr(admission, "_publish_new_record", competing)
        with pytest.raises(FileExistsError):
            admission.run_admission(*case.args)
        assert (case.output / "admission.json").read_bytes() == b"earlier report"
    assert (case.output / "L0-MIXED.pt").read_bytes() == b"m" * 90


@pytest.mark.parametrize("fault", ["archive", "seal", "gate", "tail", "qparams"])
def test_verified_admission_rejects_tampering(admission_inputs, fault):
    case = admission_inputs
    record = admission.run_admission(*case.args)
    if fault == "archive":
        (case.output / "L0-MIXED.pt").write_bytes(b"x" * 90)
    else:
        if fault == "seal":
            record["seed"] += 1
        elif fault == "gate":
            record["gate"]["maximum_mixed_bytes"] += 1
        elif fault == "tail":
            record["mixed"]["smoke"]["checks"][3]["start_index"] -= 1
        else:
            record["mixed"]["activation_qparams"]["input_quant"]["zero_point"] += 1
        if fault != "seal":
            del record["record_sha256"]
            record["record_sha256"] = record_sha256(record)
        (case.output / "admission.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    with pytest.raises(ValueError, match="differs|Inconsistent|changed"):
        admission.verify_admission(case.output)
