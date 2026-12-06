"""Prepare and verify the registered Windows L0-MIXED seed-57 admission."""

import argparse
import os
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from uuid import UUID, uuid4

import torch

from .._campaign_artifacts import record_sha256
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..final_fitting_completion import _publish_new_record
from ..training.checkpoint import new_directory
from ..training.checkpoint_resolution import verify_fitting_identity
from ..training.corrected_artifacts import (
    decode_record,
    read_record,
    require,
    required_file,
    same_record,
    sha256_digest,
)
from ..training.fixed_budget_artifacts import _label_digest
from ..training.runtime_records import match_fields
from .dynamic_benchmark import _python_sources
from .dynamic_pilot import (
    _PROTOCOL,
    _REGISTRY,
    _REPO,
    _SEED,
    _STUDY,
    _artifact_record,
    configure_cpu,
    registered_inputs,
    resolve_source,
)
from .mixed_admission_smoke import (
    MIXED_SLICES,
    STANDALONE_SLICES,
    WEIGHT_ELEMENTS,
    expected_counts,
    slice_record,
    smoke,
)
from .mixed_artifact import load_mixed_artifact, save_mixed_artifact
from .quantize_dynamic import load_dynamic_artifact, quantize_dynamic_model
from .quantize_mixed import (
    MIXED_CANDIDATE,
    quantize_mixed_model,
    require_mixed_numerics,
)
from .quantize_static import (
    StaticCalibration,
    _calibration_record,
    _state_sha256,
    ordered_calibration_sha256,
)
from .static_artifact import load_static_artifact
from .static_pilot import _PREPROCESSING, _require_runtime, _runtime_record, _schedule
from .static_pilot_inputs import resolve_fitting

_EXPERIMENT = "opensarship-strategy-a-seed-57-mixed-admission"
_CHECKPOINT = "a-l0/seed-0057/attempt-001/best_model.pt"
_CALIBRATION = "5281ecad3f82472a3238770ff9ef72c3ba1ef76b747c8755c96ee83f1bb557c1"
_REPORTS = {
    "dynamic": "94406b1f319e7aa32c2b47908a7b8f4952ae91da1f632d836aa1f43aed85289a",
    "static": "68703951630537470114009cbef2085d770de7df153f0780181a7e1dd148c477",
}
# The combined dynamic path is a smoke prerequisite. The size comparison uses
# the registered Linear-only and static reference archives.
_REFERENCES = {
    "L0-FP32": (
        24_679_064,
        "7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864",
    ),
    "L0-DYN-LIN": (
        18_387_061,
        "4a1349177c3d8aa89ae3f81a0f96c011c1ecee6b5031995abb853d2f5b10a630",
    ),
    "L0-DYN-BOTH": (
        18_184_393,
        "d812ddc5bd703069b7833dc9d95624ba8f7df26e4517406d3512bd361907344d",
    ),
    "L0-STATIC": (
        12_682_451,
        "0f10ae79af2d673599dbb6f340d6ff46ecd09fd726a45628cd21072a0fc9f6ec",
    ),
}
_NUMERICS = {"static_onednn": True, "dynamic_onednn": True}
_ARCHIVE = f"{MIXED_CANDIDATE}.pt"
_CPU_SETTINGS = {
    "device": "cpu",
    "dtype": "torch.float32",
    "quantization_backend": "onednn",
    "cpu_threads": 4,
    "interop_threads": 1,
    "deterministic_algorithms": True,
    "mkldnn_enabled": True,
    "cpu_autocast": False,
    "thread_environment": {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
}


def _read_bytes(path):
    data = required_file(path.parent, path.name).read_bytes()
    return data, {
        "path": str(path),
        "sha256": sha256(data).hexdigest(),
        "bytes": len(data),
    }


def _identity(record):
    return record["bytes"], record["sha256"]


def _check_checkpoint(snapshot, checkpoint):
    require(
        checkpoint.path == snapshot / _CHECKPOINT
        and checkpoint.role == "validation_selected_best"
        and checkpoint.epoch == 20
        and checkpoint.registered_sha256 == checkpoint.sha256
        and (checkpoint.serialized_size_bytes, checkpoint.sha256)
        == _REFERENCES["L0-FP32"]
        and checkpoint.config.model.in_channels == 1
        and checkpoint.config.protocol.partition == "train"
        and checkpoint.config.protocol.batch_size == 32
        and not checkpoint.config.protocol.shuffle,
        "Incorrect registered L0 seed-57 checkpoint or fitting configuration",
    )


def _matches_measurement(artifact, identity, filename):
    return (
        type(artifact["bytes"]) is int
        and _identity(artifact) == identity
        and PureWindowsPath(artifact["path"]).name == filename
    )


def _qparams(model):
    return {
        name: {"scale": scale, "zero_point": zero}
        for name, (scale, zero) in model.activation_qparams.items()
    }


def _calibration():
    return _calibration_record(StaticCalibration.strategy_a(_CALIBRATION), _CALIBRATION)


def _schedule_for(recipe):
    return _schedule(recipe.sample_count, recipe.batch_size)


def _reference_inputs(dynamic, static, checkpoint, source, seal):
    reports, archives, payloads, static_evidence = {}, {}, {}, {}
    source_identity = {key: value for key, value in source.items() if key != "path"}
    for kind, directory in (("dynamic", dynamic), ("static", static)):
        data, report = _read_bytes(directory / "pilot.json")
        require(
            report["sha256"] == _REPORTS[kind], f"Wrong preserved Windows {kind} report"
        )
        saved = decode_record(data.decode("utf-8"))
        require(
            saved["schema_version"] == 1
            and saved["status"] == "completed"
            and saved["seed"] == _SEED
            and saved["fitting_completion_manifest_sha256"] == seal,
            f"Wrong {kind} report seed or fitting completion seal",
        )
        reports[kind] = report
        candidates = (
            ("L0-FP32", "L0-DYN-LIN", "L0-DYN-BOTH")
            if kind == "dynamic"
            else ("L0-FP32", "L0-STATIC")
        )
        for candidate in candidates:
            (row,) = (
                row for row in saved["groups"]["L0"] if row["candidate"] == candidate
            )
            path = (
                checkpoint.path
                if candidate == "L0-FP32"
                else directory / f"{candidate}.pt"
            )
            require(
                same_record(
                    {
                        key: value
                        for key, value in row["source"].items()
                        if key != "path"
                    },
                    source_identity,
                )
                and PureWindowsPath(row["source"]["path"]).parts[-4:]
                == PureWindowsPath(_CHECKPOINT).parts
                and _matches_measurement(
                    row["artifact"], _REFERENCES[candidate], path.name
                ),
                f"Wrong {candidate} reference candidate, source or archive measurement",
            )
            if candidate == "L0-FP32":
                artifact = _artifact_record(path)
            else:
                data, artifact = _read_bytes(path)
                payloads[candidate] = data
            require(
                _identity(artifact) == _REFERENCES[candidate],
                f"Wrong {candidate} archive SHA-256 or byte size",
            )
            archives[candidate] = artifact
            if candidate == "L0-STATIC":
                static_evidence = {
                    "candidate": row,
                    "fitting": saved["input"]["calibration"],
                }
    return (
        {"reports": reports, "archives": archives},
        payloads,
        static_evidence["candidate"],
        static_evidence["fitting"],
    )


def _standalone_smoke(checkpoint, payloads, static_row, fitting, state_sha):
    source = checkpoint.model.eval()
    results = {"L0-FP32": smoke("L0-FP32", source, fitting)}
    for candidate in ("L0-DYN-LIN", "L0-DYN-BOTH"):
        deployed = load_dynamic_artifact(
            BytesIO(payloads[candidate]), candidate=candidate
        )
        converted = quantize_dynamic_model(source, candidate)
        results[candidate] = smoke(candidate, deployed, fitting, converted=converted)
    candidate = "L0-STATIC"
    deployed = load_static_artifact(BytesIO(payloads[candidate]), candidate=candidate)
    require(
        deployed.calibration == _calibration() == static_row["calibration"]
        and deployed.source == static_row["source_tensor_identity"]
        and deployed.source["state_sha256"] == state_sha
        and deployed.source["checkpoint_sha256"] == checkpoint.sha256
        and _qparams(deployed) == static_row["activation_qparams"],
        "Static archive differs from the verified checkpoint, calibration or report qparams",
    )
    results[candidate] = smoke(candidate, deployed, fitting)
    return results


def _sources():
    files = [
        *_python_sources(_REPO / "src/sar_classification"),
        _PROTOCOL,
        _STUDY,
        _REGISTRY / "records/fitting_completion_manifest.json",
        _REGISTRY / "publication_provenance.json",
        *(_REPO / "configs").glob("opensarship_final_fitting_a_l0*.json"),
    ]
    raw, lf = {}, {}
    for path in sorted(files):
        relative = path.relative_to(_REPO).as_posix()
        data = path.read_bytes()
        raw[relative] = sha256(data).hexdigest()
        # Same CRLF-to-LF rule as the dynamic benchmark.
        lf[relative] = sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    return {
        "raw": {"files_sha256": raw, "manifest_sha256": record_sha256(raw)},
        "lf_normalized": {
            "version": 1,
            "files_sha256": lf,
            "manifest_sha256": record_sha256(lf),
        },
    }


def _environment():
    return {
        **_runtime_record(),
        "isa_environment": {
            key: os.environ.get(key)
            for key in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
        },
    }


def _gate(size, archive_records, *, numerics, standalone, mixed):
    references = {key: record["bytes"] for key, record in archive_records.items()}
    ceiling = min(references["L0-DYN-LIN"], references["L0-STATIC"]) * 9 // 10
    within_ceiling = size <= ceiling
    return {
        "maximum_mixed_bytes": ceiling,
        "mixed_bytes": size,
        "margin_bytes": ceiling - size,
        "within_ceiling": within_ceiling,
        "admitted": numerics and standalone and mixed and within_ceiling,
        "size_comparisons": {
            key: {
                "reference_bytes": value,
                "reduction_bytes": value - size,
                "reduction_pct": 100 * (value - size) / value,
                "compression_ratio": value / size,
            }
            for key, value in references.items()
        },
    }


def _check_smoke(evidence, candidate, rows):
    mixed = candidate == MIXED_CANDIDATE
    slices = MIXED_SLICES if mixed else STANDALONE_SLICES
    checks = evidence["checks"]
    require(
        len(checks) == len(slices)
        and all(sha256_digest(check["fp32_logits_sha256"]) for check in checks),
        f"Invalid {candidate} smoke logits evidence",
    )
    expected = {
        "finite_fp32_logits": True,
        "weights_only": True,
        "converted_vs_reloaded_bit_exact": mixed or candidate.startswith("L0-DYN-"),
        "trace_batch_size": 1,
        "operator_counts": expected_counts(candidate),
        "int8_weight_elements": WEIGHT_ELEMENTS[candidate],
        "fp32_boundaries_and_sequence_axes": True,
        "fresh_zero_states": True,
        "checks": [
            {
                **slice_record(rows, start, size),
                "fp32_logits_sha256": check["fp32_logits_sha256"],
            }
            for (start, size), check in zip(slices, checks, strict=True)
        ],
        "repeated_first_fp32_logits_sha256": checks[0]["fp32_logits_sha256"],
    }
    require(same_record(evidence, expected), f"Inconsistent {candidate} smoke evidence")


def _bound_archive(model, mixed, checkpoint_state_sha):
    require(
        model.candidate == MIXED_CANDIDATE
        and same_record(model.calibration, mixed["calibration"])
        and same_record(model.source, mixed["source"])
        and same_record(_qparams(model), mixed["activation_qparams"])
        and same_record(model.calibration, _calibration())
        and model.source["checkpoint_sha256"] == _REFERENCES["L0-FP32"][1]
        and model.source["state_sha256"] == checkpoint_state_sha,
        "Mixed archive changed source tensors, calibration or frozen activation qparams",
    )


def _verify_record(record, seal, fitting, study):
    contents = {key: value for key, value in record.items() if key != "record_sha256"}
    require(
        record.get("record_sha256") == record_sha256(contents),
        "Admission record seal differs",
    )
    match_fields(
        record,
        {
            "schema_version": 1,
            "status": "completed",
            "experiment": _EXPERIMENT,
            "candidate": MIXED_CANDIDATE,
            "seed": _SEED,
            "fitting_completion_manifest_sha256": seal,
            "numerics": _NUMERICS,
        },
        "admission identity or numerical prerequisites",
    )
    require(str(UUID(record["run_id"])) == record["run_id"], "Invalid admission run ID")
    (campaign,) = (
        row
        for row in fitting["campaigns"]
        if (row["strategy"], row["candidate_id"]) == ("A", "L0")
    )
    (registered,) = (row for row in campaign["runs"] if row["seed"] == _SEED)
    checkpoint = record["checkpoint"]
    require(
        PureWindowsPath(checkpoint["path"]).parts[-4:]
        == PureWindowsPath(_CHECKPOINT).parts
        and same_record(
            checkpoint["fitting_artifact_sha256"], registered["artifact_sha256"]
        )
        and same_record(
            checkpoint["configuration_blobs"], campaign["configuration_blobs"]
        )
        and same_record(
            {key: checkpoint[key] for key in registered["checkpoint"]},
            registered["checkpoint"],
        )
        and checkpoint["fitting_revision"] == fitting["fitting_git"]["commit"]
        and checkpoint["fitting_attempt"] == registered["attempt"]
        and sha256_digest(checkpoint["fp32_state_sha256"]),
        "Admission checkpoint differs from the fitting registry",
    )
    inputs = record["fitting_input"]
    rows = inputs["rows"]
    identifiers = [row["identifier"] for row in rows]
    labels = [row["label"] for row in rows]
    registered_phase = study["phases"]["fitting"]
    files = inputs["input_files"]
    require(
        same_record({key: inputs[key] for key in registered_phase}, registered_phase)
        and inputs["bundle_inventory_sha256"] == fitting["bundle"]["inventory_sha256"]
        and inputs["manifest"] == study["manifests"]["train"]["path"]
        and same_record(
            {"path": inputs["manifest"], **files[inputs["manifest"]]},
            study["manifests"]["train"],
        )
        and record_sha256(files) == inputs["input_files_sha256"]
        and len(rows) == registered_phase["samples"]
        and record_sha256(rows) == inputs["ordered_rows_sha256"]
        and ordered_calibration_sha256(identifiers) == _CALIBRATION
        and all(
            type(label) is int and 0 <= label < len(OPENSARSHIP_CLASSES)
            for label in labels
        )
        and _label_digest(identifiers, labels)
        == inputs["ordered_identifier_labels_sha256"]
        and all(sha256_digest(row["preprocessed_fp32_sha256"]) for row in rows)
        and same_record(inputs["preprocessing"], _PREPROCESSING)
        and same_record(
            inputs["batch_schedule"],
            _schedule_for(StaticCalibration.strategy_a(_CALIBRATION)),
        )
        and same_record(inputs["passes"], 1)
        and inputs["shuffle"] is False,
        "Inconsistent admission fitting input or schedule",
    )
    fingerprints = record["source_fingerprints"]
    raw, lf = fingerprints["raw"], fingerprints["lf_normalized"]
    require(
        same_record(lf["version"], 1)
        and raw["files_sha256"].keys() == lf["files_sha256"].keys()
        and bool(raw["files_sha256"])
        and all(
            entry["manifest_sha256"] == record_sha256(entry["files_sha256"])
            and all(sha256_digest(digest) for digest in entry["files_sha256"].values())
            for entry in (raw, lf)
        ),
        "Inconsistent source fingerprints",
    )
    environment = record["environment"]
    match_fields(environment, _CPU_SETTINGS, "admission CPU settings")
    require(
        environment["os"].startswith("Windows")
        and type(environment["git"]["dirty"]) is bool
        and bool(environment["git"]["commit"]),
        "Inconsistent admission runtime",
    )
    references = record["references"]
    archives = references["archives"]
    require(
        archives.keys() == _REFERENCES.keys()
        and references["reports"].keys() == _REPORTS.keys()
        and all(
            references["reports"][key]["sha256"] == digest
            for key, digest in _REPORTS.items()
        ),
        "Inconsistent standalone reference reports",
    )
    require(
        record["standalone_smoke"].keys() == archives.keys(),
        "Missing standalone smoke prerequisite",
    )
    for candidate, identity in _REFERENCES.items():
        name = "best_model.pt" if candidate == "L0-FP32" else f"{candidate}.pt"
        require(
            _matches_measurement(archives[candidate], identity, name),
            f"Inconsistent {candidate} archive",
        )
        _check_smoke(record["standalone_smoke"][candidate], candidate, rows)
    mixed = record["mixed"]
    _check_smoke(mixed["smoke"], MIXED_CANDIDATE, rows)
    archive = mixed["artifact"]
    require(
        archive["path"] == _ARCHIVE
        and sha256_digest(archive["sha256"])
        and type(archive["bytes"]) is int
        and archive["bytes"] > 0,
        "Invalid mixed archive identity",
    )
    expected_gate = _gate(
        archive["bytes"], archives, numerics=True, standalone=True, mixed=True
    )
    require(
        same_record(record["gate"], expected_gate), "Inconsistent admission size gate"
    )


def verify_admission(output, *, expected_record_sha256=None):
    """Verify completed admission and reload the exact archive without calibration."""
    require_mixed_numerics()
    output = Path(output).resolve()
    record = read_record(output / "admission.json")
    if expected_record_sha256 is not None:
        require(
            record.get("record_sha256") == expected_record_sha256,
            "Admission differs from the reviewed seal",
        )
    try:
        _verify_record(record, *registered_inputs())
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Malformed admission evidence") from error
    require(record["gate"]["admitted"], "Mixed archive failed the admission size gate")
    mixed = record["mixed"]
    payload, archive = _read_bytes(output / _ARCHIVE)
    require(
        _identity(archive) == _identity(mixed["artifact"]),
        "Mixed archive differs from admission evidence",
    )
    model = load_mixed_artifact(BytesIO(payload))
    _bound_archive(model, mixed, record["checkpoint"]["fp32_state_sha256"])
    return record, model


def run_admission(snapshot, bundle, dynamic, static, output):
    """Run on a freshly configured Windows CPU process."""
    require_mixed_numerics()
    require(sys.platform == "win32", "The registered mixed admission runs on Windows")
    _require_runtime()
    snapshot, bundle, dynamic, static, output = (
        Path(path).resolve() for path in (snapshot, bundle, dynamic, static, output)
    )
    protected = (
        snapshot,
        bundle,
        dynamic,
        static,
        _REPO / "docs",
        _REPO / ".git",
        _REPO / "artifacts/opensarship-dynamic-int8",
        _REPO / "artifacts/opensarship-static-int8",
    )
    require(
        not any(output.is_relative_to(path) for path in protected),
        "Admission output overlaps protected inputs",
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite admission output: {output}")

    environment = _environment()
    require(environment["git"]["commit"], "Cannot determine source revision")
    sources = _sources()
    seal, fitting, study = registered_inputs()
    checkpoint, source = resolve_source(
        snapshot, fitting, "L0", verify_predictions=False
    )
    _check_checkpoint(snapshot, checkpoint)
    state_sha = _state_sha256(checkpoint.model.state_dict())
    references, payloads, static_row, static_input = _reference_inputs(
        dynamic, static, checkpoint, source, seal
    )
    partition, inventory, verify = resolve_fitting(bundle, fitting, study)
    digest = ordered_calibration_sha256(partition.identifiers)
    require(digest == _CALIBRATION, "Incorrect fitting calibration identifier digest")
    recipe = StaticCalibration.strategy_a(digest)
    fitting_rows = partition.materialize(verify)
    require(
        all(
            fitting_rows.record[key] == static_input[key]
            for key in ("input_files_sha256", "ordered_rows_sha256")
        )
        and fitting_rows.record["class_counts"] == [99, 335, 104],
        "Fitting inputs or preprocessed pixels differ from the registered Windows evidence",
    )
    rows = fitting_rows.record["rows"]
    standalone = _standalone_smoke(
        checkpoint, payloads, static_row, fitting_rows, state_sha
    )
    require(
        standalone.keys() == _REFERENCES.keys(), "Missing standalone smoke prerequisite"
    )
    for candidate, evidence in standalone.items():
        _check_smoke(evidence, candidate, rows)
    converted = quantize_mixed_model(
        checkpoint.model,
        fitting_rows.calibration_batches(recipe),
        calibration=recipe,
        source_checkpoint_sha256=checkpoint.sha256,
    )
    output = new_directory(output, *protected)
    archive_path = output / _ARCHIVE
    save_mixed_artifact(archive_path, converted)
    payload, artifact = _read_bytes(archive_path)
    reloaded = load_mixed_artifact(BytesIO(payload))
    mixed = {
        "artifact": {**artifact, "path": _ARCHIVE},
        "source": converted.source,
        "calibration": converted.calibration,
        "activation_qparams": _qparams(converted),
    }
    _bound_archive(reloaded, mixed, state_sha)
    mixed["smoke"] = smoke(MIXED_CANDIDATE, reloaded, fitting_rows, converted=converted)
    record = {
        "schema_version": 1,
        "status": "completed",
        "experiment": _EXPERIMENT,
        "candidate": MIXED_CANDIDATE,
        "seed": _SEED,
        "run_id": str(uuid4()),
        "environment": environment,
        "source_fingerprints": sources,
        "fitting_completion_manifest_sha256": seal,
        "checkpoint": {**source, "fp32_state_sha256": state_sha},
        "fitting_input": {
            **fitting_rows.record,
            "bundle_inventory_sha256": inventory,
            "preprocessing": _PREPROCESSING,
            "batch_schedule": _schedule_for(recipe),
            "passes": 1,
            "shuffle": False,
        },
        "references": references,
        "numerics": _NUMERICS,
        "standalone_smoke": standalone,
        "mixed": mixed,
        "gate": _gate(
            artifact["bytes"],
            references["archives"],
            numerics=True,
            standalone=True,
            mixed=True,
        ),
    }
    record["record_sha256"] = record_sha256(record)
    _verify_record(record, seal, fitting, study)

    def recheck():
        _require_runtime()
        current = _environment()
        current["git"]["dirty"] = environment["git"]["dirty"]
        require(
            current == environment and _sources() == sources,
            "Admission runtime or sources changed",
        )
        verify_fitting_identity(
            checkpoint.path.parent,
            checkpoint.fitting_artifact_sha256,
            verify_predictions=False,
        )
        for measured in (
            artifact,
            *references["reports"].values(),
            *references["archives"].values(),
        ):
            require(
                _artifact_record(Path(measured["path"])) == measured,
                "An archive or reference changed before publication",
            )

    _publish_new_record(output / "admission.json", record, recheck)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "bundle", "dynamic", "static", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    configure_cpu(4)
    with torch.device("cpu"), torch.autocast(device_type="cpu", enabled=False):
        record = run_admission(**vars(args))
    decision = "admitted" if record["gate"]["admitted"] else "rejected by size gate"
    print(f"{args.output / 'admission.json'} ({decision})", flush=True)
    return 0 if record["gate"]["admitted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
