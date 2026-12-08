"""Conversion, admission and scoring steps shared by the Windows campaign."""

from io import BytesIO
from pathlib import Path

import torch

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import require, same_record, sha256_digest
from . import mixed_artifact, quantize_dynamic, static_artifact
from .campaign_results import (
    ADMISSION,
    REFERENCES,
    SCHEDULES,
    baseline_name,
    paired,
    replay_metrics,
)
from .dynamic_pilot import metric_deltas, weight_coverage
from .mixed_admission import _check_smoke, _gate, _qparams, _read_bytes
from .mixed_admission_smoke import operator_counts, smoke
from .quantize_mixed import MIXED_CANDIDATE, quantize_mixed_model
from .quantize_static import (
    StaticCalibration,
    _calibration_record,
    _state_sha256,
    quantize_static_model,
)
from .static_pilot import (
    _archive_round_trip,
    _reload_parity,
    _score_candidate,
    _trace_coverage,
)
from .static_pilot_inputs import fp32_sha256


def _check_archive(artifact, path):
    require(
        artifact["path"] == str(path)
        and path.resolve() == path
        and path.is_file()
        and artifact["bytes"] == path.stat().st_size
        and artifact["sha256"] == fingerprint(path),
        f"Archive identity differs: {path}",
    )


def _calibrated_metadata(model, candidate):
    require(model.candidate == candidate, f"Wrong reloaded candidate for {candidate}")
    return {
        "source_tensor_identity": model.source,
        "calibration": model.calibration,
        "activation_qparams": _qparams(model),
    }


def _archive_key(artifact, candidate):
    return (artifact["path"], artifact["sha256"], artifact["bytes"], candidate)


def _verify_calibrated_archive(
    row, path, candidate, checkpoint, calibration_digest, archives
):
    artifact = row["artifact"]
    key = _archive_key(artifact, candidate)
    if key in archives:
        # Recheck the file even when its restricted reload metadata is cached.
        _check_archive(artifact, path)
    else:
        data, measured = _read_bytes(path)
        require(same_record(artifact, measured), f"Archive identity differs: {path}")
        stream = BytesIO(data)
        model = (
            mixed_artifact.load_mixed_artifact(stream)
            if candidate == MIXED_CANDIDATE
            else static_artifact.load_static_artifact(stream, candidate=candidate)
        )
        archives[key] = _calibrated_metadata(model, candidate)
    payload = archives[key]
    metadata = (
        mixed_artifact._metadata()
        if candidate == MIXED_CANDIDATE
        else static_artifact._metadata(
            candidate, static_artifact._candidate_spec(candidate)[0]
        )
    )
    recipe = StaticCalibration.strategy_a(calibration_digest)
    require(
        all(same_record(row[k], value) for k, value in payload.items())
        and same_record(row["artifact_metadata"], metadata)
        and same_record(
            payload["calibration"], _calibration_record(recipe, calibration_digest)
        )
        and payload["source_tensor_identity"]["checkpoint_sha256"]
        == checkpoint["sha256"],
        f"Completion metadata differs from restricted {candidate} archive or registered inputs",
    )


def _native_counts(name):
    static = name.endswith("-STATIC")
    hybrid = name.startswith("L0")
    recurrent = name.endswith(("-LSTM", "-BOTH"))
    return {
        "fp32_convolutions": 0 if static else 3,
        "fused_int8_convolutions": 3 if static else 0,
        "int8_pools": 3 if static else 0,
        "fp32_lstm": int(hybrid and not recurrent),
        "dynamic_int8_lstm": int(recurrent),
        "dynamic_int8_linears": (2 if hybrid else 3)
        if name.endswith(("-LIN", "-BOTH"))
        else 0,
        "static_int8_linears": 3 if static and not hybrid else 0,
    }


def _mixed_coverage(smoke_evidence, baseline):
    fp32 = baseline["coverage"]
    elements = smoke_evidence["int8_weight_elements"]
    eligible = fp32["eligible_weight_elements"]
    require(elements == eligible, "Mixed conversion did not cover all eligible weights")
    return {
        **smoke_evidence,
        "parameters": fp32["parameters"],
        "eligible_weight_elements": eligible,
        "int8_over_parameters": elements / fp32["parameters"],
        "int8_over_eligible_weights": elements / eligible,
        "estimated_weight_payload_bytes": 4 * eligible - 3 * elements,
        "estimated_weight_payload_saved_bytes": 3 * elements,
    }


def _admit(checkpoint, fit, recipe, deps, attempt, archives):
    refs = {n: deps[n]["artifact"] for n in REFERENCES}
    for artifact in refs.values():
        _check_archive(artifact, Path(artifact["path"]))
    converted = quantize_mixed_model(
        checkpoint.model,
        fit.calibration_batches(recipe),
        calibration=recipe,
        source_checkpoint_sha256=checkpoint.sha256,
    )
    path = attempt / (MIXED_CANDIDATE + ".pt")
    mixed_artifact.save_mixed_artifact(path, converted)
    data, artifact = _read_bytes(path)
    restored = mixed_artifact.load_mixed_artifact(BytesIO(data))
    require(
        restored.source == converted.source
        and restored.source["state_sha256"]
        == _state_sha256(checkpoint.model.state_dict())
        and restored.calibration == converted.calibration
        and _qparams(restored) == _qparams(converted),
        "Mixed reload changed conversion state",
    )
    payload = _calibrated_metadata(restored, MIXED_CANDIDATE)
    archives[_archive_key(artifact, MIXED_CANDIDATE)] = payload
    try:
        evidence = smoke(MIXED_CANDIDATE, restored, fit, converted=converted)
    except ValueError as exc:
        evidence = {"failure": str(exc)}
    gate = _gate(
        artifact["bytes"],
        refs,
        numerics=True,
        standalone=True,
        mixed="failure" not in evidence,
    )
    return {
        "status": "admitted" if gate["admitted"] else "admission_rejected",
        "artifact": artifact,
        "references": refs,
        "smoke": evidence,
        "gate": gate,
        **payload,
        "artifact_metadata": mixed_artifact._metadata(),
    }


def execute(name, checkpoint, fit, validation, recipe, deps, attempt, archives):
    fp32 = checkpoint.model.eval()
    if name == ADMISSION:
        return _admit(checkpoint, fit, recipe, deps, attempt, archives)
    row = {"status": "evaluated"}
    static = name.endswith("-STATIC")
    converted = None
    if name == MIXED_CANDIDATE:
        admission = deps[ADMISSION]
        if admission["status"] == "admission_rejected":
            return {"status": "admission_rejected"}
        data, artifact = _read_bytes(Path(admission["artifact"]["path"]))
        require(
            artifact == admission["artifact"], "Admitted archive changed before scoring"
        )
        model = mixed_artifact.load_mixed_artifact(BytesIO(data))
        require(
            model.source == admission["source_tensor_identity"]
            and model.calibration == admission["calibration"]
            and _qparams(model) == admission["activation_qparams"],
            "Frozen mixed archive state differs",
        )
        row.update(
            artifact=artifact,
            reload_exact=True,
            coverage=_mixed_coverage(admission["smoke"], deps["L0-FP32"]),
            calibration=model.calibration,
            source_tensor_identity=model.source,
            activation_qparams=admission["activation_qparams"],
            artifact_metadata=admission["artifact_metadata"],
        )
    elif name == baseline_name(name):
        model = fp32
        row.update(
            artifact={
                "path": str(checkpoint.path),
                "sha256": checkpoint.sha256,
                "bytes": checkpoint.serialized_size_bytes,
            },
            reload_exact=False,
        )
    elif static:
        converted = quantize_static_model(
            fp32,
            name,
            fit.calibration_batches(recipe),
            calibration=recipe,
            source_checkpoint_sha256=checkpoint.sha256,
        )
        path = attempt / (name + ".pt")
        model, artifact, parity = _archive_round_trip(
            path, converted, checkpoint, recipe, validation.images
        )
        artifact = {**artifact, "path": str(path)}
        payload = _calibrated_metadata(model, name)
        archives[_archive_key(artifact, name)] = payload
        config, *_ = static_artifact._candidate_spec(name)
        row.update(
            artifact=artifact,
            reload_exact=parity["bit_exact"],
            reload_parity=parity,
            **payload,
            artifact_metadata=static_artifact._metadata(name, config),
        )
    else:
        converted = quantize_dynamic.quantize_dynamic_model(fp32, name)
        path = attempt / (name + ".pt")
        quantize_dynamic.save_dynamic_artifact(path, converted)
        data, artifact = _read_bytes(path)
        model = quantize_dynamic.load_dynamic_artifact(BytesIO(data), candidate=name)
        parity = _reload_parity(converted, model, validation.images)
        config, _ = quantize_dynamic._candidate_spec(name)
        row.update(
            artifact=artifact,
            reload_exact=parity["bit_exact"],
            reload_parity=parity,
            artifact_metadata=quantize_dynamic._metadata(name, config),
        )
    if name in REFERENCES:
        row["standalone_smoke"] = smoke(
            name, model, fit, converted=converted if "-DYN-" in name else None
        )
    if name != MIXED_CANDIDATE:
        if "-DYN-" in name:
            coverage = weight_coverage(fp32, model.model, model, validation.images[:1])
        else:
            coverage = _trace_coverage(
                fp32,
                model.model if static else fp32,
                name if static else None,
                validation.images[:1],
            )
        row["coverage"] = coverage
    row.update(_score_candidate(model, validation.labels, validation.images))
    for evidence in row["predictions"].values():
        evidence["ordered_predictions_sha256"] = record_sha256(evidence["predictions"])
    if name != baseline_name(name):
        row.update(paired(row, deps[baseline_name(name)]))
    return row


def verify_result(
    name,
    row,
    checkpoint,
    deps,
    attempt,
    labels,
    fitting_rows,
    calibration_digest,
    archives,
):
    """Reconstruct completion decisions without another model forward or calibration."""
    if name in REFERENCES:
        evidence = row.get("standalone_smoke", {})
        require(
            isinstance(evidence, dict)
            and "checks" in evidence
            and "failure" not in evidence,
            f"Missing or failed required standalone smoke for {name}",
        )
        _check_smoke(evidence, name, fitting_rows)
    if name == ADMISSION:
        refs = {n: deps[n]["artifact"] for n in REFERENCES}
        require(row["references"] == refs, "Admission references changed")
        evidence = row["smoke"]
        success = "failure" not in evidence
        if success:
            _check_smoke(evidence, MIXED_CANDIDATE, fitting_rows)
        gate = _gate(
            row["artifact"]["bytes"],
            refs,
            numerics=True,
            standalone=True,
            mixed=success,
        )
        require(
            same_record(row["gate"], gate)
            and row["status"]
            == ("admitted" if gate["admitted"] else "admission_rejected"),
            "Mixed admission decision differs",
        )
        path = attempt / (MIXED_CANDIDATE + ".pt")
    elif name == MIXED_CANDIDATE:
        admission = deps[ADMISSION]
        if admission["status"] == "admission_rejected":
            require(
                row == {"status": "admission_rejected"},
                "Rejected mixed archive has predictive evidence",
            )
            return
        require(
            all(
                same_record(row[k], admission[k])
                for k in (
                    "artifact",
                    "source_tensor_identity",
                    "calibration",
                    "activation_qparams",
                    "artifact_metadata",
                )
            )
            and row["coverage"] == _mixed_coverage(admission["smoke"], deps["L0-FP32"])
            and row["reload_exact"] is True,
            "Mixed evidence differs from admission",
        )
        path = Path(admission["artifact"]["path"])
    elif name == baseline_name(name):
        path = Path(checkpoint["path"])
        require(
            row["artifact"]["sha256"] == checkpoint["sha256"]
            and row["artifact"]["bytes"] == checkpoint["serialized_size_bytes"],
            "Baseline checkpoint differs",
        )
    else:
        path = attempt / (name + ".pt")
        parity = row["reload_parity"]
        require(
            row["reload_exact"] is True
            and parity["bit_exact"] is True
            and parity["weights_only"] is True
            and [(r["start_index"], r["batch_size"]) for r in parity["checks"]]
            == [(0, 1), (128, 7), (0, 8), (0, 26), (0, 32)]
            and all(sha256_digest(r["fp32_logits_sha256"]) for r in parity["checks"]),
            "Invalid restricted reload evidence",
        )
        for check in parity["checks"]:
            size = check["batch_size"]
            if size in (1, 7, 32):
                start = check["start_index"]
                schedule = "1" if size == 1 else "32"
                scores = row["predictions"][schedule]["logits"][start : start + size]
                require(
                    check["fp32_logits_sha256"]
                    == fp32_sha256(torch.tensor(scores, dtype=torch.float32)),
                    "Reload smoke differs from scored slice",
                )
    if name in (ADMISSION, MIXED_CANDIDATE) or name.endswith("-STATIC"):
        _verify_calibrated_archive(
            row,
            path,
            MIXED_CANDIDATE if name == ADMISSION else name,
            checkpoint,
            calibration_digest,
            archives,
        )
    else:
        _check_archive(row["artifact"], path)
    if name == ADMISSION:
        return
    if "-DYN-" in name:
        config, _ = quantize_dynamic._candidate_spec(name)
        require(
            row["artifact_metadata"] == quantize_dynamic._metadata(name, config),
            "Wrong dynamic archive schema",
        )
    if name != MIXED_CANDIDATE:
        require(
            operator_counts(row["coverage"]["traced_operators"])
            == _native_counts(name),
            f"Incorrect {name} native coverage",
        )
    require(
        row["status"] == "evaluated"
        and row["metrics"].keys() == row["predictions"].keys() == SCHEDULES.keys(),
        "Missing evaluation",
    )
    for size in SCHEDULES:
        evidence = row["predictions"][size]
        require(
            record_sha256(evidence["predictions"])
            == evidence["ordered_predictions_sha256"],
            "Prediction fingerprint differs",
        )
        replay_metrics(row["metrics"][size], labels, size, row["predictions"][size])
    require(
        same_record(
            row["singleton_minus_primary"],
            metric_deltas(row["metrics"]["1"], row["metrics"]["32"]),
        ),
        "Inconsistent singleton sensitivity",
    )
    if name != baseline_name(name):
        comparison = paired(row, deps[baseline_name(name)])
        require(
            all(same_record(row[k], v) for k, v in comparison.items()),
            "Inconsistent paired metrics or checks",
        )
