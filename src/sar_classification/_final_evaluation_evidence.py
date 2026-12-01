"""Independent final-study input, source and authorization evidence."""

import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from ._campaign_artifacts import record_sha256
from ._campaign_inputs import input_files
from ._final_fitting_completion_schema import SOURCE_FILES, _revision, check_manifest
from .analysis._portable_campaign import local_directory, original_path
from .analysis.ablation_provenance import _git_blob
from .campaign import _probe_runtime
from .campaign_corrected import _PROBE
from .campaign_fixed_budget import _input_roots
from .data.manifests import opensarship_torch_manifest, parse_manifest, validate_unique
from .data.opensarship import match_label, parse_ship_xml, sample_reference
from .training.corrected_artifacts import (
    decode_record,
    require,
    required_file,
    sha256_digest,
)
from .training.runtime import _git_info, ordered_identifier_digest
from .training.runtime_records import match_fields, require_fields, validate_runtime

# Includes the data, model, scoring, platform and offline validation implementations.
EVALUATOR_SOURCES = tuple(
    sorted(
        {
            *(f"src/sar_classification/{name}" for name in SOURCE_FILES),
            *(
                f"src/sar_classification/{name}"
                for name in (
                    "_campaign_inputs.py",
                    "_campaign_lock.py",
                    "_final_evaluation_evidence.py",
                    "_final_evaluation_registry.py",
                    "final_fitting_evaluation.py",
                    "analysis/final_fitting.py",
                    "analysis/final_fitting_evaluation.py",
                    "data/dataset.py",
                    "data/manifests.py",
                    "data/opensarship.py",
                    "data/preprocessing.py",
                    "models/__init__.py",
                    "training/__init__.py",
                    "training/control.py",
                    "training/corrected_experiment.py",
                    "training/engine.py",
                    "training/evaluation_artifacts.py",
                    "training/fixed_budget_evaluation.py",
                    "training/losses.py",
                    "training/metrics.py",
                    "training/runtime.py",
                )
            ),
            "scripts/dgx_run.sh",
        }
    )
)
_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = opensarship_torch_manifest(Path("historical_archive"), "test").as_posix()
_INPUT_FIELDS = {
    "bundle_root",
    "dataset_root",
    "archive_root",
    "inventory_sha256",
    "manifest",
    "input_files",
    "input_files_sha256",
    "ordered_identifiers",
    "ordered_labels",
    "tiff_count",
    "xml_count",
    "class_order",
    "ordered_identifier_labels_sha256",
}
_AUTHORIZATION_FIELDS = {
    "schema_version",
    "record_type",
    "status",
    "protocol_id",
    "study",
    "preflight",
    "completion",
    "eligible_runs",
    "test_input",
    "policy",
    "evaluator",
    "published_at",
}


def record_file(path):
    raw = required_file(path.parent, path.name).read_bytes()
    return decode_record(raw.decode("utf-8")), sha256(raw).hexdigest()


def completion_file(path):
    record, digest = record_file(path)
    check_manifest(record)
    return record, digest


def utc_timestamp(value):
    require(isinstance(value, str), "Invalid evaluation timestamp")
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() == timedelta(0), "Expected a UTC evaluation timestamp")
    return parsed


def evaluation_policy(study):
    shared = study.record["shared"]
    return {
        "partition": study.test_partition["partition"],
        "scoring": study.record["final_evaluation_and_reporting"]["scoring"],
        "execution": shared["execution"],
        "phase_policy": shared["policies"]["test"],
        "loss": shared["loss"],
    }


def eligible_runs(fitting):
    return [
        {
            "strategy": campaign["strategy"],
            "candidate_id": campaign["candidate_id"],
            "seed": run["seed"],
            "fitting_attempt": run["attempt"],
            "run_dir": run["run_dir"],
            "original_output_dir": run["original_output_dir"],
            "checkpoint": run["checkpoint"],
            "fitting_artifacts_sha256": record_sha256(run["artifact_sha256"]),
        }
        for campaign in fitting["campaigns"]
        for run in campaign["runs"]
    ]


def _input_layout(identifiers):
    validate_unique(identifiers, partition="test")
    layout = {_MANIFEST: "manifest"}
    references = []
    for identifier in identifiers:
        image, xml, coordinates = sample_reference(identifier)
        image = f"OpenSARShip/{image.as_posix()}"
        xml = f"OpenSARShip/{xml.as_posix()}"
        layout.update({image: "tiff", xml: "xml"})
        references.append((image, xml, coordinates))
    require(
        len({name.casefold() for name in layout}) == len(layout),
        "Ambiguous test input paths",
    )
    return layout, references


def _partition_evidence(identifiers, labels):
    return {
        "partition": "test",
        "samples": len(identifiers),
        "class_counts": [labels.count(index) for index in range(3)],
        "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
        "ordered_identifier_labels_sha256": ordered_identifier_digest(
            f"{identifier}\t{label}"
            for identifier, label in zip(identifiers, labels, strict=True)
        ),
    }


def _bundle_identity(fitting):
    roots = fitting["preflight"]["original_input_roots"]
    return {
        **roots,
        "bundle_root": str(original_path(roots["dataset_root"]).parent),
        "inventory_sha256": fitting["bundle"]["inventory_sha256"],
        "class_order": fitting["bundle"]["class_order"],
    }


def check_test_input(record, study, fitting):
    require_fields(
        record, _INPUT_FIELDS | study.test_partition.keys(), "authorized test input"
    )
    match_fields(
        record, _bundle_identity(fitting) | study.test_partition, "frozen test input"
    )
    identifiers, labels = record["ordered_identifiers"], record["ordered_labels"]
    require(
        isinstance(identifiers, list)
        and isinstance(labels, list)
        and len(identifiers) == len(labels) == record["samples"]
        and all(type(label) is int and 0 <= label < 3 for label in labels),
        "Invalid ordered test identifiers or targets",
    )
    match_fields(
        record, _partition_evidence(identifiers, labels), "ordered test inputs"
    )
    layout, _ = _input_layout(identifiers)
    files = record["input_files"]
    require_fields(files, layout.keys(), "test input file inventory")
    for name, kind in layout.items():
        entry = files[name]
        require_fields(entry, {"kind", "bytes", "sha256"}, "test input file")
        require(
            entry["kind"] == kind
            and type(entry["bytes"]) is int
            and entry["bytes"] > 0
            and sha256_digest(entry["sha256"]),
            f"Invalid test input fingerprint: {name}",
        )
    counts = Counter(layout.values())
    match_fields(
        record,
        {
            "manifest": {"path": _MANIFEST, **files[_MANIFEST]},
            "input_files_sha256": record_sha256(files),
            "tiff_count": counts["tiff"],
            "xml_count": counts["xml"],
        },
        "test input fingerprints and counts",
    )
    require(
        counts["tiff"] == record["samples"]
        and (not study.production or counts["xml"] == 22),
        "Incorrect test TIFF or XML inventory",
    )


def verify_test_inputs(bundle, study, fitting):
    """Fingerprint only test files and parse the exact manifest/XML bytes hashed."""
    bundle = local_directory(bundle)
    dataset, archive = _input_roots(bundle)
    identity = _bundle_identity(fitting)
    require(
        (str(bundle), str(dataset), str(archive))
        == (
            identity["bundle_root"],
            identity["dataset_root"],
            identity["archive_root"],
        ),
        "Evaluation requires the original bundle roots",
    )
    _, files, verify = input_files(
        bundle, expected_inventory_sha256=identity["inventory_sha256"]
    )
    manifest = Path(_MANIFEST)
    identifiers = list(
        parse_manifest(
            verify(manifest, "manifest", read_bytes=True).decode("utf-8-sig")
        )
    )
    _, references = _input_layout(identifiers)
    scenes, labels = {}, []
    for image, xml, coordinates in references:
        verify(Path(image), "tiff")
        if xml not in scenes:
            scenes[xml] = parse_ship_xml(verify(Path(xml), "xml", read_bytes=True))
        labels.append(match_label(scenes[xml], coordinates))
    counts = Counter(entry["kind"] for entry in files.values())
    result = {
        **identity,
        **_partition_evidence(identifiers, labels),
        "manifest": {"path": _MANIFEST, **files[_MANIFEST]},
        "input_files": files,
        "input_files_sha256": record_sha256(files),
        "ordered_identifiers": identifiers,
        "ordered_labels": labels,
        "tiff_count": counts["tiff"],
        "xml_count": counts["xml"],
    }
    check_test_input(result, study, fitting)
    return result


def _lf_digest(raw):
    return sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def verify_committed_sources(repo, git, hashes, *, completion=False):
    require(
        _revision(git["commit"]) and git["dirty"] is False,
        "Production requires a clean committed evaluator and completion validator",
    )
    revision = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={repo.as_posix()}",
            "cat-file",
            "-t",
            git["commit"],
        ],
        cwd=repo,
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
    )
    require(
        revision.returncode == 0 and revision.stdout.strip() == b"commit",
        "Recorded evaluator or completion revision is not a local Git commit",
    )
    for name, digest in hashes.items():
        relative = f"src/sar_classification/{name}" if completion else name
        raw = _git_blob(repo, git["commit"], relative)
        require(raw is not None, f"Missing committed source: {relative}")
        if completion:
            lf = raw.replace(b"\r\n", b"\n")
            accepted = {
                sha256(content).hexdigest()
                for content in (raw, lf, lf.replace(b"\n", b"\r\n"))
            }
        else:
            accepted = {_lf_digest(raw)}
        require(
            digest in accepted, f"Source differs from recorded Git revision: {relative}"
        )


def verify_completion_sources(manifest, study, repo):
    if study.production:
        validator = manifest["validator"]
        verify_committed_sources(
            repo, validator["git"], validator["sha256"], completion=True
        )


def evaluator_git(study):
    git = _git_info()
    require(_revision(git["commit"]), "Evaluator requires an identifiable Git revision")
    if study.production:
        require(git["dirty"] is False, "Production evaluator checkout must be clean")
    return git


def evaluator_settings(study, seed):
    return replace(study.experiment(*study.matrix[0]).execution, seed=seed)


def check_runtime(runtime, study, fitting, git, seed):
    validate_runtime(runtime, evaluator_settings(study, seed))
    if study.production:
        expected = study.record["shared"]["confirmation_runtime_reference"]
    else:
        expected = {
            key: value
            for key, value in fitting["runtime"].items()
            if key not in {"git", "seed"}
        }
    match_fields(runtime, expected | {"git": git}, "authorized evaluation runtime")


def implementation_identity(study):
    git = evaluator_git(study)
    sources = {
        name: _lf_digest(required_file(_SOURCE_ROOT, name).read_bytes())
        for name in EVALUATOR_SOURCES
    }
    if study.production:
        verify_committed_sources(_SOURCE_ROOT, git, sources)
    return {
        "git": git,
        "source_lf_sha256": sources,
        "python_executable": str(Path(sys.executable).absolute()),
    }


def evaluator_identity(study, fitting):
    identity = implementation_identity(study)
    settings = evaluator_settings(study, study.seeds[0])
    runtime = _probe_runtime(settings, _PROBE)
    check_runtime(runtime, study, fitting, identity["git"], settings.seed)
    return {
        **identity,
        "runtime": {key: value for key, value in runtime.items() if key != "seed"},
    }


def authorization_binding(study, manifest, manifest_digest, preflight_digest):
    fitting = manifest["fitting_identity"]
    return {
        "schema_version": 1,
        "record_type": "final_fitting_evaluation_authorization",
        "status": "authorized",
        "protocol_id": fitting["protocol_id"],
        "study": fitting["study"],
        "preflight": {
            "canonical_sha256": fitting["preflight_sha256"],
            "file_sha256": preflight_digest,
        },
        "completion": {
            "manifest_sha256": manifest["manifest_sha256"],
            "file_sha256": manifest_digest,
        },
        "eligible_runs": eligible_runs(fitting),
        "policy": evaluation_policy(study),
    }


def check_authorization(record, binding, study, fitting, repo):
    require_fields(
        record,
        _AUTHORIZATION_FIELDS | {"authorization_sha256"},
        "evaluation authorization",
    )
    body = {
        key: value for key, value in record.items() if key != "authorization_sha256"
    }
    require(
        record["authorization_sha256"] == record_sha256(body),
        "Invalid evaluation authorization seal",
    )
    match_fields(record, binding, "immutable authorization binding")
    utc_timestamp(record["published_at"])
    check_test_input(record["test_input"], study, fitting)
    evaluator = record["evaluator"]
    require_fields(
        evaluator,
        {"git", "runtime", "source_lf_sha256", "python_executable"},
        "evaluator",
    )
    original_path(evaluator["python_executable"])
    require_fields(evaluator["git"], {"commit", "dirty"}, "evaluator Git")
    require(
        _revision(evaluator["git"]["commit"])
        and type(evaluator["git"]["dirty"]) is bool,
        "Invalid evaluator Git identity",
    )
    hashes = evaluator["source_lf_sha256"]
    require_fields(hashes, set(EVALUATOR_SOURCES), "evaluator source inventory")
    require(
        all(map(sha256_digest, hashes.values())),
        "Invalid evaluator source fingerprints",
    )
    runtime = evaluator["runtime"]
    require(
        isinstance(runtime, dict) and "seed" not in runtime, "Invalid evaluator runtime"
    )
    seed = study.seeds[0]
    check_runtime(runtime | {"seed": seed}, study, fitting, evaluator["git"], seed)
    if study.production:
        verify_committed_sources(repo, evaluator["git"], hashes)
