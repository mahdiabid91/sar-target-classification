"""Score the reviewed Windows seed-57 L0-MIXED archive on registered validation."""

import argparse
import os
import sys
from pathlib import Path
from uuid import uuid4

import torch
from torch import nn

from .._campaign_artifacts import record_sha256
from ..data.manifests import find_partition_overlaps
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..final_fitting_completion import _publish_new_record
from ..training.checkpoint import new_directory
from ..training.checkpoint_resolution import verify_fitting_identity
from ..training.corrected_artifacts import (
    decode_record,
    require,
    same_record,
    sha256_digest,
)
from ..training.runtime_records import match_fields
from .dynamic_pilot import (
    _REPO,
    _SEED,
    _artifact_record,
    configure_cpu,
    logits_forward,
    metric_deltas,
    qualification,
    registered_inputs,
    resolve_source,
)
from .mixed_admission import (
    _ARCHIVE,
    _CPU_SETTINGS,
    _REPORTS,
    _check_checkpoint,
    _environment,
    _read_bytes,
    _sources,
    verify_admission,
)
from .mixed_admission_smoke import (
    _checked_forward,
    _weight_elements,
    expected_counts,
    operator_counts,
    slice_record,
)
from .quantize_mixed import MIXED_CANDIDATE, require_mixed_numerics
from .quantize_static import _state_sha256
from .static_pilot import _PREPROCESSING, _require_runtime, _score_candidate
from .static_pilot_inputs import _resolve_partitions, fp32_sha256

_ADMISSION_SHA256 = "fe40030752c08b4d203e3a3fe38aa8fedb0e7e5744c63d936648804c54d146dc"
_MIXED_SHA256 = "64a20f344580524c86e611163b80614746e3515ce598fbbd3fda85655aefff54"
_BASELINE = "L0-FP32"
_HISTORICAL_MACRO_F1_PCT = {
    _BASELINE: 68.2046,
    "L0-DYN-LIN": 68.0286,
    "L0-DYN-LSTM": 65.9073,
    "L0-DYN-BOTH": 65.9073,
    "L0-STATIC": 65.3832,
}


def _require_uncapped_windows():
    require(
        sys.platform == "win32",
        "Registered mixed predictive evaluation requires Windows",
    )
    require(
        all(
            os.environ.get(key) is None
            for key in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
        ),
        "Unset oneDNN ISA caps for the registered evaluation",
    )
    _require_runtime()


def _verified_admission(directory, expected_seal):
    data, report = _read_bytes(directory / "admission.json")
    require(
        report["sha256"] == _ADMISSION_SHA256, "Wrong reviewed admission JSON SHA-256"
    )
    reviewed = decode_record(data.decode("utf-8"))
    archive = reviewed["mixed"]["artifact"]
    require(
        archive["sha256"] == _MIXED_SHA256 and archive["path"] == _ARCHIVE,
        "Wrong reviewed mixed archive identity",
    )
    # The verifier checks the seal and hashes the very bytes handed to the restricted loader.
    record, model = verify_admission(directory, expected_record_sha256=expected_seal)
    require(same_record(record, reviewed), "Admission changed during verification")
    return record, model, report, {**archive, "path": str(directory / _ARCHIVE)}


def _source_reconciliation(admission, current):
    previous = admission["source_fingerprints"]
    before = previous["lf_normalized"]
    after = current["lf_normalized"]
    require(before["version"] == after["version"], "Source fingerprint versions differ")
    old, new = before["files_sha256"], after["files_sha256"]
    changed = sorted(path for path in old if old[path] != new.get(path))
    require(
        not changed, f"Reviewed admission sources changed or are missing: {changed}"
    )
    raw_before = previous["raw"]["files_sha256"]
    raw_after = current["raw"]["files_sha256"]
    return {
        "admission_manifest_sha256": {
            mode: entry["manifest_sha256"] for mode, entry in previous.items()
        },
        "added_source_paths": sorted(new.keys() - old.keys()),
        "line_ending_only_changes": sorted(
            path for path in old if raw_before[path] != raw_after[path]
        ),
    }


def _resolve_baseline(snapshot, fitting, admission, mixed):
    checkpoint, source = resolve_source(
        snapshot, fitting, "L0", verify_predictions=False
    )
    _check_checkpoint(snapshot, checkpoint)
    source = {
        **source,
        "fp32_state_sha256": _state_sha256(checkpoint.model.state_dict()),
    }
    recorded = admission["checkpoint"]
    require(
        same_record(source, {**recorded, "path": source["path"]})
        and mixed.source["checkpoint_sha256"] == checkpoint.sha256
        and mixed.source["state_sha256"] == source["fp32_state_sha256"],
        "FP32 checkpoint, configuration or tensors differ from the admitted mixed source",
    )
    return checkpoint, source


def _historical_static(directory, seal, source):
    data, identity = _read_bytes(directory / "pilot.json")
    require(
        identity["sha256"] == _REPORTS["static"],
        "Wrong preserved Windows static report",
    )
    record = decode_record(data.decode("utf-8"))
    (baseline,) = (
        row for row in record["groups"]["L0"] if row["candidate"] == _BASELINE
    )
    require(
        record["schema_version"] == 1
        and record["status"] == "completed"
        and record["seed"] == _SEED
        and record["fitting_completion_manifest_sha256"] == seal
        and same_record(
            baseline["source"],
            {
                **{
                    key: value
                    for key, value in source.items()
                    if key != "fp32_state_sha256"
                },
                "path": baseline["source"]["path"],
            },
        ),
        "Static reference differs from the registered seed-57 FP32 source",
    )
    return record["input"], baseline, identity


def _resolve_validation(bundle, fitting, study, admission, historical):
    partitions, inventory, _, verify = _resolve_partitions(
        bundle, fitting, study, ("validation",)
    )
    partition = partitions["validation"]
    fitting_input = admission["fitting_input"]
    preprocessing = {
        "identity": admission["mixed"]["calibration"]["preprocessing"],
        **_PREPROCESSING,
    }
    require(
        inventory
        == fitting_input["bundle_inventory_sha256"]
        == historical["bundle_inventory_sha256"]
        and same_record(preprocessing, historical["preprocessing"]),
        "Validation inventory or preprocessing differs from preserved Windows evidence",
    )
    require(
        not find_partition_overlaps(
            {
                "fitting": [row["identifier"] for row in fitting_input["rows"]],
                "validation": partition.identifiers,
            }
        ),
        "Validation identifiers overlap admitted fitting identifiers",
    )
    reference = historical["validation"]
    require(
        same_record(
            partition.record, {key: reference[key] for key in partition.record}
        ),
        "Validation partition or input file fingerprints differ from Windows evidence",
    )
    validation = partition.materialize(verify)
    require(
        same_record(validation.record, reference),
        "Validation row order, labels or preprocessed fingerprints differ from Windows evidence",
    )
    return validation, {
        "bundle": str(bundle),
        "bundle_inventory_sha256": inventory,
        "class_order": list(OPENSARSHIP_CLASSES),
        "preprocessing": preprocessing,
        "validation": validation.record,
        "admitted_fitting_ordered_rows_sha256": fitting_input["ordered_rows_sha256"],
        "fitting_validation_overlap_count": 0,
    }


def _logit_comparison(current, previous):
    actual = torch.tensor(current["logits"], dtype=torch.float32)
    expected = torch.tensor(previous["logits"], dtype=torch.float32)
    differences = (actual.double() - expected.double()).abs()
    return {
        "changed_predictions": sum(
            a != b
            for a, b in zip(
                current["predictions"], previous["predictions"], strict=True
            )
        ),
        "max_absolute_logit_difference": differences.max().item(),
        "mean_absolute_logit_difference": differences.mean().item(),
        "logit_fingerprints_match": current["fp32_logits_sha256"]
        == previous["fp32_logits_sha256"],
    }


@torch.inference_mode()
def _score_validation(candidate, model, validation, parameters):
    forward = logits_forward(model)
    adapter = getattr(model, "model", model)
    count = _weight_elements(adapter, candidate)
    states = {}

    class CheckedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.deployed = model

        def forward(self, images):
            logits, _ = _checked_forward(forward, adapter, candidate, images, states)
            return logits

    scored = _score_candidate(CheckedModel(), validation.labels, validation.images)
    predictions = scored["predictions"]
    require(
        predictions["32"]["batch_schedule"] == [32] * 4 + [7]
        and predictions["1"]["batch_schedule"] == [1] * 135,
        "Unexpected registered validation schedules",
    )
    repeats = []
    for schedule, start, size in (("32", 0, 32), ("32", 128, 7), ("1", 0, 1)):
        end = start + size
        logits, observed = _checked_forward(
            forward,
            adapter,
            candidate,
            validation.images[start:end],
            states,
            trace=True,
        )
        counts = operator_counts(observed)
        require(
            counts == expected_counts(candidate),
            f"Unexpected {candidate} operators: {observed}",
        )
        digest = fp32_sha256(logits)
        require(
            digest
            == fp32_sha256(
                torch.tensor(
                    predictions[schedule]["logits"][start:end], dtype=torch.float32
                )
            ),
            f"{candidate} repeated validation logits differ at B={size}, start={start}",
        )
        repeats.append(
            {
                **slice_record(validation.record["rows"], start, size),
                "evaluation_batch_size": int(schedule),
                "fp32_logits_sha256": digest,
                "operator_counts": counts,
                "traced_operators": observed,
            }
        )
    return {
        **scored,
        "singleton_comparison": _logit_comparison(predictions["1"], predictions["32"]),
        "coverage": {
            "parameters": parameters,
            "int8_weight_elements": count,
            "int8_over_parameters": count / parameters,
            "fresh_fp32_zero_states": True,
            "same_batch_repeat_traces": repeats,
        },
    }


def _baseline_comparison(baseline, historical):
    return {
        size: {
            **_logit_comparison(
                baseline["predictions"][size], historical["predictions"][size]
            ),
            "historical_fp32_logits_sha256": historical["predictions"][size][
                "fp32_logits_sha256"
            ],
            "confusion_matrix_matches": (
                baseline["metrics"][size]["confusion_matrix"]
                == historical["metrics"][size]["confusion_matrix"]
            ),
            "metrics_minus_historical": metric_deltas(
                baseline["metrics"][size], historical["metrics"][size]
            ),
        }
        for size in ("32", "1")
    }


def run_predictive(
    snapshot, bundle, admission, static, output, expected_admission_record_sha256
):
    """Verify admission and publish completed validation evidence on a configured process."""
    require_mixed_numerics()
    _require_uncapped_windows()
    require(
        sha256_digest(expected_admission_record_sha256),
        "Supply the independently reviewed admission record SHA-256",
    )
    snapshot, bundle, admission, static, output = (
        Path(path).resolve() for path in (snapshot, bundle, admission, static, output)
    )
    protected = (
        snapshot,
        bundle,
        admission,
        static,
        _REPO / "docs",
        _REPO / "artifacts/opensarship-dynamic-int8",
        _REPO / "artifacts/opensarship-static-int8",
    )
    require(
        not any(output.is_relative_to(path.resolve()) for path in protected),
        "Predictive output must be outside the registered inputs and historical evidence",
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite predictive output: {output}")

    admitted, mixed, admission_json, archive = _verified_admission(
        admission, expected_admission_record_sha256
    )
    environment, sources = _environment(), _sources()
    reviewed_runtime = admitted["environment"]
    match_fields(environment, _CPU_SETTINGS, "predictive CPU settings")
    match_fields(
        environment,
        {
            key: reviewed_runtime[key]
            for key in (
                "torch",
                "torch_git_version",
                "onednn_version",
                "cpu_capability",
                "float32_matmul_precision",
                "isa_environment",
            )
        },
        "reviewed admission runtime",
    )
    require(environment["git"]["commit"], "Cannot determine predictive source revision")
    reconciliation = _source_reconciliation(admitted, sources)
    seal, fitting, study = registered_inputs()
    require(
        seal == admitted["fitting_completion_manifest_sha256"],
        "Fitting seal differs from admission",
    )
    checkpoint, source = _resolve_baseline(snapshot, fitting, admitted, mixed)
    historical, historical_baseline, static_json = _historical_static(
        static, seal, source
    )
    validation, inputs = _resolve_validation(
        bundle, fitting, study, admitted, historical
    )
    out = new_directory(output, *protected)

    parameters = sum(parameter.numel() for parameter in checkpoint.model.parameters())
    baseline = _score_validation(_BASELINE, checkpoint.model, validation, parameters)
    candidate = _score_validation(MIXED_CANDIDATE, mixed, validation, parameters)
    deltas = {
        size: metric_deltas(candidate["metrics"][size], baseline["metrics"][size])
        for size in ("32", "1")
    }
    saved = checkpoint.serialized_size_bytes - archive["bytes"]
    smoke = admitted["mixed"]["smoke"]
    checks = qualification(
        deltas["32"],
        saved,
        smoke["weights_only"] and smoke["converted_vs_reloaded_bit_exact"],
    )
    report = {
        "schema_version": 1,
        "status": "completed",
        "experiment": "opensarship-strategy-a-seed-57-mixed-predictive",
        "run_id": str(uuid4()),
        "seed": _SEED,
        "admission": {
            "run_id": admitted["run_id"],
            "record_sha256": expected_admission_record_sha256,
            "report": admission_json,
            "archive": archive,
            "environment": reviewed_runtime,
            "gate": admitted["gate"],
            "reload_evidence": smoke,
            "calibration": admitted["mixed"]["calibration"],
            "activation_qparams": admitted["mixed"]["activation_qparams"],
        },
        "environment": environment,
        "source_fingerprints": sources,
        "source_reconciliation": reconciliation,
        "fitting_completion_manifest_sha256": seal,
        "checkpoint": source,
        "input": inputs,
        "numerics": {"static_onednn": True, "dynamic_onednn": True},
        "candidates": {
            _BASELINE: baseline,
            MIXED_CANDIDATE: {**candidate, "deltas_vs_matched_fp32": deltas},
        },
        "historical_windows": {
            "primary_macro_f1_pct": _HISTORICAL_MACRO_F1_PCT,
            "static_report": static_json,
            "fp32_comparison": _baseline_comparison(baseline, historical_baseline),
        },
        "qualification": {
            "scope": "preliminary_single_seed",
            "batch_size": 32,
            "checks": checks,
            "passed": all(checks.values()),
        },
    }
    report["record_sha256"] = record_sha256(report)

    def recheck():
        _require_uncapped_windows()
        current = _environment()
        current["git"]["dirty"] = environment["git"]["dirty"]
        require(
            current == environment and _sources() == sources,
            "Predictive runtime or source files changed before publication",
        )
        verify_fitting_identity(
            checkpoint.path.parent,
            checkpoint.fitting_artifact_sha256,
            verify_predictions=False,
        )
        for measured in (admission_json, archive, static_json):
            require(
                _artifact_record(Path(measured["path"])) == measured,
                "Admission or historical reference changed before publication",
            )

    _publish_new_record(out / "predictive.json", report, recheck)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "bundle", "admission", "static", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expected-admission-record-sha256", required=True)
    args = parser.parse_args(argv)
    configure_cpu(4)
    with torch.device("cpu"), torch.autocast(device_type="cpu", enabled=False):
        report = run_predictive(**vars(args))
    decision = (
        "passed preliminary qualification"
        if report["qualification"]["passed"]
        else "failed preliminary qualification"
    )
    print(f"{args.output / 'predictive.json'} ({decision})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
