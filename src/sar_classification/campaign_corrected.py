"""Run a frozen, sequential campaign of corrected OpenSARShip fitting processes."""

import os
import re
import sys
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import ClassVar

from . import campaign as shared
from ._campaign_artifacts import fingerprint
from .data.manifests import (
    find_partition_overlaps,
    normalize_identifier,
    opensarship_torch_manifest,
)
from .data.opensarship import OPENSARSHIP_CLASSES, sample_reference
from .training.config import load_config, parse_config, require_corrected_config
from .training.corrected_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    read_record,
    require,
    required_file,
    same_record,
    sha256_digest,
)
from .training.corrected_experiment import _phase_input, _validate_fitting_policies
from .training.corrected_history import training_coverage
from .training.corrected_validation import validate_corrected_run
from .training.losses import fitting_class_counts
from .training.runtime import make_dataset

# Independent of the historical campaign, corrected run, and experiment versions.
CAMPAIGN_SCHEMA_VERSION = 3
_SWITCHES = {"sequential": True, "fresh_initialization": True, "training_only": True}
_PROBE = """
import json
import sys
from sar_classification.training.config import CorrectedExecution
from sar_classification.training.precision import resolve_dtype
from sar_classification.training.runtime import configure_execution, corrected_environment

settings = CorrectedExecution(**json.loads(sys.argv[1]))
device = configure_execution(settings)
print(json.dumps(corrected_environment(settings, device, resolve_dtype(settings.dtype)),
                 allow_nan=False))
"""
_RUNTIME_TEXT = {
    "python",
    "os",
    "torch",
    "torchvision",
    "numpy",
    "device_name",
    "imageio",
    "tifffile",
}


class CorrectedCampaign(shared.Campaign):
    schema_version: ClassVar[int] = CAMPAIGN_SCHEMA_VERSION
    trainer: ClassVar[str] = "sar_classification.train_corrected"

    def specification_fields(self, root):
        return {
            "experiment_schema_version": self.config.schema_version,
            "run_artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "campaign_directory": str(root),
        }

    def attempt_fields(self, seed, run):
        return {"effective_config": asdict(self.effective_config(seed, run))}


def load_campaign(path):
    path, training_path, seeds, values = shared._load_campaign_settings(
        path, CAMPAIGN_SCHEMA_VERSION
    )
    config = load_config(training_path)
    require_corrected_config(config)
    config = replace(
        config,
        execution=shared._execution_overrides(config, values),
        protocol=replace(config.protocol, max_epochs=values["max_epochs"]),
    )
    _validate_fitting_policies(config)
    return CorrectedCampaign(path, training_path, seeds, config)


def _input_files(bundle):
    inventory_path = bundle / "inventory.json"
    records = None
    inventory_hash = None
    if inventory_path.exists() or inventory_path.is_symlink():
        data = read_record(inventory_path)
        inventory_hash = fingerprint(inventory_path)
        require(
            data.keys() == {"files"} and isinstance(data["files"], list),
            "Invalid bundle inventory",
        )
        records = {}
        for entry in data["files"]:
            name = entry["path"]
            require(
                isinstance(name, str)
                and name not in records
                and name == normalize_identifier(name),
                f"Invalid or duplicate bundle inventory path: {name!r}",
            )
            records[name] = entry
    verified = {}

    def verify(relative, kind):
        name = relative.as_posix()
        if name in verified:
            require(verified[name]["kind"] == kind, f"Input kind conflicts for {name}")
            return
        path = required_file(bundle, relative)
        record = {
            "kind": kind,
            "bytes": path.stat().st_size,
            "sha256": fingerprint(path),
        }
        if records is not None:
            require(
                same_record(records.get(name), {"path": name, **record}),
                f"Used input differs from bundle inventory: {name}",
            )
        verified[name] = record

    return inventory_hash, verified, verify


def _verify_phase(bundle, config, dataset, archive, partition, verify):
    manifest = opensarship_torch_manifest(archive, partition)
    verify(manifest.relative_to(bundle), "manifest")
    inputs = make_dataset(config, dataset, archive, partition)
    for identifier in inputs.identifiers:
        image, xml, _ = sample_reference(identifier)
        verify((dataset / image).relative_to(bundle), "tiff")
        verify((dataset / xml).relative_to(bundle), "xml")
    record, labels = _phase_input(dataset, archive, inputs)
    record["class_counts"] = list(fitting_class_counts(labels))
    return record, inputs.identifiers


def _provenance(campaign, bundle):
    git = shared._git_record()
    require(
        isinstance(git["commit"], str)
        and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", git["commit"])
        and git["dirty"] is False,
        "Campaign execution requires a clean Git working tree and known revision",
    )
    image = os.environ.get("SAR_DGX_IMAGE_ID")
    require(
        image is None or re.fullmatch(r"sha256:[0-9a-f]{64}", image),
        "SAR_DGX_IMAGE_ID must contain the local Docker image ID",
    )
    require(
        not campaign.config.execution.device.startswith("cuda") or image is not None,
        "Launch a CUDA campaign through scripts/dgx_run.sh for image provenance",
    )
    configuration_sha256 = {
        "campaign": fingerprint(campaign.path),
        "single_run": fingerprint(campaign.training_path),
    }
    require(
        load_campaign(campaign.path) == campaign,
        "Campaign configuration changed after resolution",
    )
    dataset, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    for root in (dataset, archive):
        require(
            root.resolve() == root and root.is_dir(),
            f"Missing or relocated input directory: {root}",
        )
    inventory_hash, verified, verify = _input_files(bundle)
    config = campaign.config
    protocol = config.protocol
    fitting, train_ids = _verify_phase(
        bundle, config, dataset, archive, protocol.partition, verify
    )
    training_coverage(config, fitting["samples"])
    if config.loss.weighting != "none":
        require(
            all(fitting["class_counts"]),
            "Inverse-frequency weights require all fitting classes",
        )
    validation = None
    if protocol.validation_partition is not None:
        validation, validation_ids = _verify_phase(
            bundle, config, dataset, archive, protocol.validation_partition, verify
        )
        overlaps = find_partition_overlaps(
            {
                protocol.partition: train_ids,
                protocol.validation_partition: validation_ids,
            }
        )
        require(not overlaps, f"Fitting and validation identifiers overlap: {overlaps}")
    return {
        "git": git,
        "docker_image_id": image,
        "configuration_sha256": configuration_sha256,
        "dataset_inventory_sha256": inventory_hash,
        "dataset_root": str(dataset),
        "archive_root": str(archive),
        "class_order": list(OPENSARSHIP_CLASSES),
        "inputs": {"fitting": fitting, "validation": validation},
        "input_files": verified,
    }


def _check_runtime(config, provenance, record):
    execution = config.execution
    cuda = execution.device.startswith("cuda")
    expected = {
        "git": provenance["git"],
        "docker_image_id": provenance["docker_image_id"],
        "device": execution.device,
        "requested_device": execution.device,
        "dtype": f"torch.{execution.dtype}",
        "requested_dtype": execution.dtype,
        "actual_dtype": execution.dtype,
        "amp": False,
        "tf32": False,
        "compiled": False,
        "deterministic_algorithms": execution.deterministic,
        "requested_deterministic": execution.deterministic,
        "cudnn_benchmark": False,
        "cudnn_deterministic": execution.deterministic,
    }
    extras = {
        "cpu_threads",
        "cuda_available",
        "cuda_version",
        "cudnn_version",
        "cublas_workspace_config",
    }
    require(
        isinstance(record, dict)
        and record.keys() == expected.keys() | _RUNTIME_TEXT | extras
        and all(same_record(record[key], value) for key, value in expected.items())
        and all(
            isinstance(record[key], str) and record[key].strip()
            for key in _RUNTIME_TEXT
        )
        and type(record["cpu_threads"]) is int
        and record["cpu_threads"] > 0
        and type(record["cuda_available"]) is bool
        and (record["cuda_version"] is None or isinstance(record["cuda_version"], str))
        and (
            record["cudnn_version"] is None
            or (type(record["cudnn_version"]) is int and record["cudnn_version"] > 0)
        )
        and (
            record["cublas_workspace_config"] is None
            or isinstance(record["cublas_workspace_config"], str)
        )
        and (provenance["docker_image_id"] is None or record["cpu_threads"] == 2)
        and (not execution.deterministic or bool(record["cublas_workspace_config"]))
        and (
            not cuda
            or (
                record["cuda_available"]
                and record["cublas_workspace_config"] == ":4096:8"
                and provenance["docker_image_id"] is not None
            )
        ),
        "Runtime environment disagrees with the requested corrected execution settings",
    )


def _runtime(campaign, provenance):
    record = shared._probe_runtime(campaign.config.execution, _PROBE)
    seed = record.pop("seed", None)
    require(
        type(seed) is int and seed == campaign.config.execution.seed,
        "Invalid runtime probe seed",
    )
    _check_runtime(campaign.config, provenance, record)
    return record


def _absolute_path(value):
    return isinstance(value, str) and (
        PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()
    )


def _check_input_metadata(config, provenance):
    dataset, archive = (provenance[key] for key in ("dataset_root", "archive_root"))
    require(
        _absolute_path(dataset) and _absolute_path(archive),
        "Invalid frozen input roots",
    )
    require(
        provenance["class_order"] == list(OPENSARSHIP_CLASSES),
        "Invalid frozen class order",
    )
    inputs = provenance["inputs"]
    require(
        isinstance(inputs, dict) and inputs.keys() == {"fitting", "validation"},
        "Invalid frozen input phases",
    )
    manifests = set()
    for key, partition in (
        ("fitting", config.protocol.partition),
        ("validation", config.protocol.validation_partition),
    ):
        phase = inputs[key]
        if partition is None:
            require(phase is None, "Unexpected frozen validation input")
            continue
        common = {
            "dataset_root": dataset,
            "archive_root": archive,
            "partition": partition,
        }
        require(
            isinstance(phase, dict)
            and phase.keys()
            == common.keys()
            | {
                "samples",
                "ordered_identifiers_sha256",
                "ordered_identifier_labels_sha256",
                "class_counts",
            }
            and all(phase[field] == value for field, value in common.items())
            and all(
                sha256_digest(phase[field])
                for field in (
                    "ordered_identifiers_sha256",
                    "ordered_identifier_labels_sha256",
                )
            )
            and type(phase["samples"]) is int
            and phase["samples"] > 0,
            f"Invalid frozen {key} input record",
        )
        counts = phase["class_counts"]
        require(
            isinstance(counts, list)
            and len(counts) == len(OPENSARSHIP_CLASSES)
            and all(type(count) is int and count >= 0 for count in counts)
            and sum(counts) == phase["samples"],
            f"Invalid frozen {key} class counts",
        )
        manifests.add(
            opensarship_torch_manifest(Path("historical_archive"), partition).as_posix()
        )
    training_coverage(config, inputs["fitting"]["samples"])
    if config.loss.weighting != "none":
        require(
            all(inputs["fitting"]["class_counts"]),
            "Inverse-frequency weights require all fitting classes",
        )
    files = provenance["input_files"]
    require(isinstance(files, dict), "Invalid frozen input file fingerprints")
    checked_manifests = set()
    for name, record in files.items():
        require(
            name == normalize_identifier(name)
            and isinstance(record, dict)
            and record.keys() == {"kind", "bytes", "sha256"}
            and type(record["bytes"]) is int
            and record["bytes"] > 0
            and sha256_digest(record["sha256"]),
            f"Invalid frozen input file fingerprint: {name}",
        )
        kind = record["kind"]
        if kind == "manifest":
            checked_manifests.add(name)
        else:
            require(
                name.startswith("OpenSARShip/")
                and (
                    (kind == "tiff" and name.endswith(".tif"))
                    or (kind == "xml" and name.endswith("/Ship.xml"))
                ),
                f"Invalid frozen input file type: {name}",
            )
    require(
        checked_manifests == manifests,
        "Frozen manifests disagree with configured partitions",
    )


def read_specification(root):
    """Resolve the frozen schema without the original config or dataset files."""
    frozen = read_record(root / "campaign.json")
    require(
        frozen.keys()
        == _SWITCHES.keys()
        | {
            "schema_version",
            "experiment_schema_version",
            "run_artifact_schema_version",
            "campaign_directory",
            "effective_single_run",
            "seeds",
            "created_at",
            "provenance",
        }
        and same_record(frozen["schema_version"], CAMPAIGN_SCHEMA_VERSION)
        and same_record(frozen["run_artifact_schema_version"], ARTIFACT_SCHEMA_VERSION)
        and all(frozen[key] is value for key, value in _SWITCHES.items())
        and _absolute_path(frozen["campaign_directory"])
        and isinstance(frozen["created_at"], str)
        and bool(frozen["created_at"].strip()),
        "Invalid corrected campaign specification",
    )
    seeds = shared._validate_seeds(frozen["seeds"])
    effective = frozen["effective_single_run"]
    config = parse_config(
        {
            **effective,
            "execution": {
                **effective["execution"],
                "seed": seeds[0],
                "output_dir": frozen["campaign_directory"],
            },
        }
    )
    require_corrected_config(config)
    expected = asdict(config)
    del expected["execution"]["seed"], expected["execution"]["output_dir"]
    require(
        config.execution.device not in ("auto", "cuda")
        and same_record(frozen["experiment_schema_version"], config.schema_version)
        and same_record(effective, expected),
        "Invalid frozen effective experiment settings",
    )
    _validate_fitting_policies(config)
    provenance = frozen["provenance"]
    require(
        isinstance(provenance, dict)
        and provenance.keys()
        == {
            "git",
            "docker_image_id",
            "configuration_sha256",
            "dataset_inventory_sha256",
            "dataset_root",
            "archive_root",
            "class_order",
            "inputs",
            "input_files",
            "environment",
        },
        "Invalid frozen campaign provenance",
    )
    git, image, hashes, inventory = (
        provenance[key]
        for key in (
            "git",
            "docker_image_id",
            "configuration_sha256",
            "dataset_inventory_sha256",
        )
    )
    require(
        isinstance(git, dict)
        and git.keys() == {"dirty", "commit"}
        and git["dirty"] is False
        and isinstance(git["commit"], str)
        and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", git["commit"])
        and (
            image is None
            or (isinstance(image, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", image))
        )
        and isinstance(hashes, dict)
        and hashes.keys() == {"campaign", "single_run"}
        and all(sha256_digest(value) for value in hashes.values())
        and (inventory is None or sha256_digest(inventory)),
        "Invalid frozen Git, image, configuration or bundle provenance",
    )
    _check_runtime(config, provenance, provenance["environment"])
    _check_input_metadata(config, provenance)
    return frozen, config, seeds


def run_campaign(campaign, bundle, root, *, retry=None):
    require_corrected_config(campaign.config)
    return shared._run_campaign(
        campaign,
        bundle,
        root,
        retry,
        shared.CampaignOperations(
            _provenance,
            _runtime,
            validate_corrected_run,
            read_record=read_record,
            recheck_runtime=True,
        ),
    )


def main(argv=None):
    return shared._main(
        argv,
        load_campaign,
        run_campaign,
        __doc__,
        dry_run_note="Configuration checked. Dataset, Git and runtime provenance were not verified.",
    )


if __name__ == "__main__":
    sys.exit(main())
