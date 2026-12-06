"""Synthetic verification of the registered mixed predictive runner."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_mixed_admission
import test_static_pilot
import torch

from sar_classification._campaign_artifacts import record_sha256
from sar_classification.compression import mixed_admission as admission
from sar_classification.compression import mixed_predictive as predictive
from sar_classification.compression import quantize_mixed, static_pilot
from sar_classification.compression.static_pilot_inputs import fp32_sha256
from sar_classification.training.corrected_experiment import _score

admission_inputs = test_mixed_admission.admission_inputs
development_bundle = test_static_pilot.development_bundle


def _unexpected(*args, **kwargs):
    pytest.fail("Reached an operation outside the verified predictive path")


@pytest.mark.parametrize("fail_gate", ["static", "dynamic"])
def test_production_numerical_gates_precede_path_access(monkeypatch, fail_gate):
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
    monkeypatch.setattr(predictive, "new_directory", _unexpected)
    monkeypatch.setattr(predictive, "_resolve_validation", _unexpected)

    class Untouched:
        __fspath__ = _unexpected

    with pytest.raises(RuntimeError, match=f"{fail_gate} numerics failed"):
        predictive.run_predictive(*(Untouched(),) * 5, "a" * 64)
    assert calls == (["static"] if fail_gate == "static" else ["static", "dynamic"])


def test_cli_requires_independent_seal(monkeypatch, capsys):
    monkeypatch.setattr(predictive, "configure_cpu", _unexpected)
    with pytest.raises(SystemExit) as exc:
        predictive.main(
            [
                option
                for name in ("snapshot", "bundle", "admission", "static", "output")
                for option in (f"--{name}", name)
            ]
        )
    assert exc.value.code == 2
    assert "--expected-admission-record-sha256" in capsys.readouterr().err


@pytest.fixture
def predictive_inputs(admission_inputs, monkeypatch, tmp_path):
    case = admission_inputs
    snapshot, bundle, _, static, admission_dir = case.args
    monkeypatch.setattr(predictive, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(predictive, "_require_runtime", lambda: None)
    monkeypatch.setattr(predictive, "require_mixed_numerics", lambda: None)
    for key in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"):
        monkeypatch.delenv(key, raising=False)
    runtime = {
        **admission._runtime_record(),
        "torch": "torch test",
        "torch_git_version": "test build",
        "onednn_version": "test oneDNN",
        "cpu_capability": "test CPU",
        "float32_matmul_precision": "highest",
    }
    fingerprint = deepcopy(admission._sources())
    monkeypatch.setattr(admission, "_runtime_record", lambda: deepcopy(runtime))
    admitted = admission.run_admission(*case.args)
    case.events.clear()
    case.admitted = admitted
    case.json_path = admission_dir / "admission.json"
    case.archive_path = admission_dir / "L0-MIXED.pt"
    monkeypatch.setattr(
        predictive, "_ADMISSION_SHA256", sha256(case.json_path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        predictive, "_MIXED_SHA256", admitted["mixed"]["artifact"]["sha256"]
    )
    runtime["git"] = {"commit": "b" * 40, "dirty": True}
    for entry in fingerprint.values():
        entry["files_sha256"] = {
            **entry["files_sha256"],
            "mixed_predictive.py": "b" * 64,
        }
        entry["manifest_sha256"] = record_sha256(entry["files_sha256"])
    monkeypatch.setattr(predictive, "_sources", lambda: deepcopy(fingerprint))
    monkeypatch.setattr(predictive, "registered_inputs", admission.registered_inputs)
    monkeypatch.setattr(predictive, "resolve_source", admission.resolve_source)

    def verify_fitting(path, hashes, *, verify_predictions):
        assert path == case.checkpoint.path.parent
        assert hashes == case.checkpoint.fitting_artifact_sha256
        assert verify_predictions is False

    monkeypatch.setattr(predictive, "verify_fitting_identity", verify_fitting)
    for name in (
        "quantize_mixed_model",
        "save_mixed_artifact",
        "quantize_dynamic_model",
        "resolve_fitting",
    ):
        monkeypatch.setattr(admission, name, _unexpected)
    monkeypatch.setattr(static_pilot, "quantize_static_model", _unexpected)
    monkeypatch.setattr(static_pilot, "_score", _score)

    # Distinct indices make it possible to assert the actual tail and full ordering.
    labels = (0,) * 25 + (1,) * 84 + (2,) * 26
    images = torch.arange(135, dtype=torch.float32).reshape(-1, 1)
    ids = tuple(f"valid/ship-{i}" for i in range(135))
    rows = [
        {"identifier": key, "label": label}
        for key, label in zip(ids, labels, strict=True)
    ]
    partition_record = {
        "partition": "validation",
        "samples": 135,
        "class_counts": [25, 84, 26],
    }
    validation = SimpleNamespace(
        labels=labels,
        images=images,
        record={
            **partition_record,
            "rows": rows,
            "ordered_rows_sha256": record_sha256(rows),
        },
    )
    _, fitting, study = admission.registered_inputs()
    inventory = admitted["fitting_input"]["bundle_inventory_sha256"]
    verify = object()

    def materialize(token):
        assert token is verify
        assert case.events == ["exact reload"]
        return validation

    def resolve_validation(path, fitting_record, study_record, names):
        assert (path, fitting_record, study_record, names) == (
            bundle,
            fitting,
            study,
            ("validation",),
        )
        return (
            {
                "validation": SimpleNamespace(
                    identifiers=ids, record=partition_record, materialize=materialize
                )
            },
            inventory,
            {},
            verify,
        )

    monkeypatch.setattr(predictive, "_resolve_partitions", resolve_validation)
    logits = (
        torch.nn.functional.one_hot(torch.tensor(labels), num_classes=3).float() * 4
    )
    case.checkpoint.model.forward = lambda images: logits[images[:, 0].long()]
    history = static_pilot._score_candidate(case.checkpoint.model, labels, images)
    historical_report = case.report_data["static"]
    historical_report["input"].update(
        {
            "bundle_inventory_sha256": inventory,
            "preprocessing": {
                "identity": admitted["mixed"]["calibration"]["preprocessing"],
                **static_pilot._PREPROCESSING,
            },
            "validation": validation.record,
        }
    )
    historical_report["groups"]["L0"][0].update(history)
    static_report = static / "pilot.json"
    static_report.write_text(json.dumps(historical_report), encoding="utf-8")
    # Keep admission's registered static hash pinned while using a synthetic predictive reference.
    monkeypatch.setattr(
        predictive,
        "_REPORTS",
        {"static": sha256(static_report.read_bytes()).hexdigest()},
    )
    case.args = (
        snapshot,
        bundle,
        admission_dir,
        static,
        tmp_path / "predictive",
        admitted["record_sha256"],
    )
    case.logits = logits
    return case


@pytest.mark.parametrize("passes", [True, False])
def test_complete_predictive_report_with_both_qualification_outcomes(
    predictive_inputs, monkeypatch, passes
):
    case = predictive_inputs
    calls = {}

    def observe(forward, adapter, candidate, images, states, *, trace=False):
        ids = images[:, 0].long()
        calls.setdefault(candidate, []).append(ids.tolist())
        if candidate == "L0-FP32":
            logits = forward(images)
        else:
            logits = case.logits[ids].clone()
            if not passes and len(images) != 1:
                # Miss two primary Cargo rows. Singleton retains the FP32 predictions.
                logits[ids < 2] = torch.tensor([0.0, 4.0, 0.0])
        operators = {}
        if trace:
            names = (
                ("aten::conv2d", "aten::lstm")
                if candidate == "L0-FP32"
                else (
                    "quantized::conv2d_relu",
                    "quantized::max_pool2d",
                    "aten::quantized_lstm",
                    "quantized::linear_dynamic",
                )
            )
            operators = dict(
                zip(
                    names,
                    (3, 1) if candidate == "L0-FP32" else (3, 3, 1, 2),
                    strict=True,
                )
            )
        return logits, operators

    monkeypatch.setattr(predictive, "_checked_forward", observe)
    monkeypatch.setattr(predictive, "logits_forward", lambda model: model)
    monkeypatch.setattr(
        predictive,
        "_weight_elements",
        lambda adapter, candidate: int(candidate == "L0-MIXED"),
    )
    report = predictive.run_predictive(*case.args)
    out = case.args[-2]
    saved = json.loads((out / "predictive.json").read_bytes())
    assert saved == report
    assert set(out.iterdir()) == {out / "predictive.json"}
    assert saved["schema_version"] == 1 and saved["status"] == "completed"
    assert saved.pop("record_sha256") == record_sha256(saved)
    assert saved["admission"]["record_sha256"] == case.args[-1]
    assert saved["admission"]["archive"]["bytes"] == 90
    assert saved["admission"]["gate"]["maximum_mixed_bytes"] == 90
    assert saved["admission"]["reload_evidence"]["converted_vs_reloaded_bit_exact"]
    assert saved["admission"]["environment"]["git"]["commit"] == "a" * 40
    assert saved["environment"]["git"]["commit"] == "b" * 40
    assert saved["source_reconciliation"]["added_source_paths"] == [
        "mixed_predictive.py"
    ]
    assert (
        saved["checkpoint"]["fp32_state_sha256"]
        == case.admitted["mixed"]["source"]["state_sha256"]
    )
    assert case.events == ["exact reload"]
    assert set(saved["candidates"]) == {"L0-FP32", "L0-MIXED"}
    expected_batches = [
        list(range(start, min(start + 32, 135))) for start in range(0, 135, 32)
    ]
    expected_batches.extend([index] for index in range(135))
    for name, result in saved["candidates"].items():
        assert calls[name] == [
            *expected_batches,
            list(range(32)),
            list(range(128, 135)),
            [0],
        ]
        assert result["predictions"]["32"]["batch_schedule"] == [32, 32, 32, 32, 7]
        assert result["predictions"]["1"]["batch_schedule"] == [1] * 135
        for size in ("32", "1"):
            output = result["predictions"][size]
            assert output["fp32_logits_sha256"] == fp32_sha256(
                torch.tensor(output["logits"])
            )
    mixed = saved["candidates"]["L0-MIXED"]
    primary = mixed["metrics"]["32"]
    lost = 0 if passes else 2
    assert primary["confusion_matrix"] == [[25 - lost, lost, 0], [0, 84, 0], [0, 0, 26]]
    assert primary["per_class"]["Cargo"]["support"] == 25
    assert primary["per_class"]["Cargo"]["correct"] == 25 - lost
    assert primary["accuracy_pct"] == pytest.approx((135 - lost) / 135 * 100)
    assert primary["balanced_accuracy"] == pytest.approx(1 - lost / 75)
    assert primary["macro_f1"] == pytest.approx(
        ((2 * (25 - lost) / (50 - lost)) + (168 / (168 + lost)) + 1) / 3
    )
    expected_ce = torch.logsumexp(torch.tensor([4.0, 0.0, 0.0]), dim=0).item() - 4
    assert primary["unweighted_cross_entropy"] == pytest.approx(
        expected_ce + 4 * lost / 135, abs=1e-6
    )
    assert mixed["singleton_comparison"]["changed_predictions"] == lost
    assert mixed["singleton_comparison"]["max_absolute_logit_difference"] == (
        0 if passes else 4
    )
    assert mixed["coverage"]["same_batch_repeat_traces"][1]["batch_size"] == 7
    assert saved["historical_windows"]["fp32_comparison"]["32"][
        "logit_fingerprints_match"
    ]
    checks = saved["qualification"]["checks"]
    assert (
        len(checks) == 8 and checks["smaller_archive"] and checks["restricted_reload"]
    )
    assert checks["Cargo true positives"] is passes
    assert saved["qualification"]["passed"] is passes
    with pytest.raises(FileExistsError, match="overwrite"):
        predictive.run_predictive(*case.args)
    assert json.loads((out / "predictive.json").read_bytes()) == report


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("seal", "reviewed seal"),
        ("archive", "differs from admission evidence"),
        ("resealed", "reviewed admission JSON"),
        ("rejected", "failed the admission size gate"),
        ("incomplete", "admission identity"),
        ("candidate", "admission identity"),
        ("gate", "Inconsistent admission size gate"),
        ("reload", "Inconsistent L0-MIXED smoke"),
        ("epoch", "Incorrect registered L0"),
        ("tensors", "FP32 checkpoint"),
        ("sources", "Reviewed admission sources"),
        ("runtime", "reviewed admission runtime"),
        ("isa", "Unset oneDNN ISA caps"),
        ("static", "preserved Windows static report"),
    ],
)
def test_invalid_preflight_never_reaches_validation(
    predictive_inputs, monkeypatch, fault, error
):
    case = predictive_inputs
    args = list(case.args)
    if fault == "seal":
        args[-1] = "f" * 64
    elif fault == "archive":
        case.archive_path.write_bytes(b"x" * 90)
    elif fault == "epoch":
        case.checkpoint.epoch = 19
    elif fault == "tensors":
        with torch.no_grad():
            case.checkpoint.model.weight.add_(1)
    elif fault == "runtime":
        env = predictive._environment
        monkeypatch.setattr(
            predictive, "_environment", lambda: {**env(), "onednn_version": "other"}
        )
    elif fault == "isa":
        monkeypatch.setenv("ONEDNN_MAX_CPU_ISA", "AVX2")
    elif fault == "static":
        (args[3] / "pilot.json").write_bytes(b"substituted")
    elif fault == "sources":
        sources = predictive._sources()
        sources["lf_normalized"]["files_sha256"]["synthetic.py"] = "e" * 64
        monkeypatch.setattr(predictive, "_sources", lambda: sources)
    else:
        record = case.admitted
        if fault == "resealed":
            record["run_id"] = "0b423e97-fc3f-4e27-ac64-af855ea4cebd"
        elif fault == "rejected":
            record["mixed"]["artifact"]["bytes"] += 1
            record["gate"] = admission._gate(
                91,
                record["references"]["archives"],
                numerics=True,
                standalone=True,
                mixed=True,
            )
        elif fault == "incomplete":
            record["status"] = "incomplete"
        elif fault == "candidate":
            record["candidate"] = "L0-STATIC"
        elif fault == "gate":
            record["gate"]["maximum_mixed_bytes"] += 1
        elif fault == "reload":
            record["mixed"]["smoke"]["converted_vs_reloaded_bit_exact"] = False
        del record["record_sha256"]
        args[-1] = record["record_sha256"] = record_sha256(record)
        case.json_path.write_bytes(json.dumps(record).encode())
        if fault != "resealed":
            # Exercise the semantic checks after the independent file identity boundary.
            monkeypatch.setattr(
                predictive,
                "_ADMISSION_SHA256",
                sha256(case.json_path.read_bytes()).hexdigest(),
            )
    monkeypatch.setattr(predictive, "_resolve_validation", _unexpected)
    monkeypatch.setattr(predictive, "new_directory", _unexpected)
    with pytest.raises(ValueError, match=error):
        predictive.run_predictive(*args)
    assert not args[-2].exists()


@pytest.mark.parametrize(
    "fault", [None, "overlap", "preprocessing", "input mapping", "tensor fingerprint"]
)
def test_validation_only_resolution_and_fitting_disjointness(
    development_bundle, monkeypatch, fault
):
    bundle, fitting, study = development_bundle
    partitions, inventory, _, verify = predictive._resolve_partitions(
        bundle, fitting, study, ("validation",)
    )
    partition = partitions["validation"]
    reference = {
        "bundle_inventory_sha256": inventory,
        "preprocessing": {"identity": "fixture", **static_pilot._PREPROCESSING},
        "validation": partition.materialize(verify).record,
    }
    fitting_rows = [{"identifier": f"fit/{idx}"} for idx in range(538)]
    admitted = {
        "fitting_input": {
            "bundle_inventory_sha256": inventory,
            "rows": fitting_rows,
            "ordered_rows_sha256": record_sha256(fitting_rows),
        },
        "mixed": {"calibration": {"preprocessing": "fixture"}},
    }
    original = Path.open

    def validation_only(path, *args, **kwargs):
        if path.is_relative_to(bundle):
            assert path.name in {"inventory.json", "valid_split.txt", "Ship.xml"} or (
                path.suffix == ".tif"
                and int(path.stem.split("_x")[1].split("_")[0]) >= 538
            ), f"Opened an input outside validation: {path}"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", validation_only)
    if fault == "overlap":
        fitting_rows[-1]["identifier"] = partition.identifiers[-1].replace("/", "\\")
    elif fault == "preprocessing":
        reference["preprocessing"]["decoded_channel_index"] = 0
    elif fault == "input mapping":
        reference["validation"]["input_files_sha256"] = "0" * 64
    elif fault == "tensor fingerprint":
        reference["validation"]["rows"][0]["preprocessed_fp32_sha256"] = "0" * 64
    args = bundle, fitting, study, admitted, reference
    if fault:
        with pytest.raises(
            ValueError,
            match={
                "overlap": "identifiers overlap",
                "preprocessing": "inventory or preprocessing",
                "input mapping": "input file fingerprints",
                "tensor fingerprint": "preprocessed fingerprints",
            }[fault],
        ):
            predictive._resolve_validation(*args)
    else:
        validation, evidence = predictive._resolve_validation(*args)
        assert len(validation.images) == 135
        assert evidence["validation"] == reference["validation"]
        assert evidence["fitting_validation_overlap_count"] == 0
