"""Run a frozen, sequential campaign of fresh fixed-budget fitting processes."""

import re
import sys
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

from . import campaign as shared
from ._campaign_artifacts import fingerprint, record_sha256
from ._campaign_inputs import input_file_record, input_files, inventory_path
from .campaign_corrected import (
    _absolute_path,
    _check_runtime,
    _runtime,
    _source_identity,
)
from .data.manifests import opensarship_torch_manifest, parse_manifest, validate_unique
from .data.opensarship import (
    OPENSARSHIP_CLASSES,
    match_label,
    parse_ship_xml,
    sample_reference,
)
from .training.corrected_artifacts import (
    decode_record,
    read_record,
    require,
    required_file,
    same_record,
    sha256_digest,
)
from .training.fixed_budget_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    FITTING_MODE,
    TERMINAL_CHECKPOINT_NAME,
    _label_digest,
    _loader_settings,
    _validate_input,
    validate_fixed_budget_run,
)
from .training.fixed_budget_config import FixedBudgetConfig, parse_fixed_budget_config
from .training.losses import fitting_class_counts
from .training.runtime import ordered_identifier_digest

CAMPAIGN_SCHEMA_VERSION = 1
_SWITCHES = {"sequential": True, "fresh_initialization": True, "training_only": True}
_CONFIG_KEYS = _SWITCHES.keys() | {
    "schema_version",
    "fitting_mode",
    "training_config",
    "seeds",
    "device",
    "workers",
}


@dataclass(frozen=True)
class FixedBudgetCampaign(shared.Campaign):
    config: FixedBudgetConfig
    schema_version: ClassVar[int] = CAMPAIGN_SCHEMA_VERSION
    trainer: ClassVar[str] = "sar_classification.train_fixed_budget"
    checkpoint_name: ClassVar[str] = TERMINAL_CHECKPOINT_NAME

    def command(self, seed, bundle, run):
        return self.execution_command(seed, bundle, run)

    def specification_fields(self, root):
        return {
            "fitting_mode": FITTING_MODE,
            "experiment_schema_version": self.config.schema_version,
            "run_artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "checkpoint_role": self.config.protocol.checkpoint_role,
            "campaign_directory": str(root),
        }

    def attempt_fields(self, seed, run):
        return {"effective_config": asdict(self.effective_config(seed, run))}


def _configuration(path):
    contents = path.read_bytes()
    return decode_record(contents.decode("utf-8")), sha256(contents).hexdigest()


def _resolve_campaign(path):
    path = Path(path).resolve()
    data, raw_campaign = _configuration(path)
    training_path, seeds = shared._parse_campaign_settings(
        path, data, CAMPAIGN_SCHEMA_VERSION, _CONFIG_KEYS
    )
    require(data["fitting_mode"] == FITTING_MODE, "Expected fitting_mode fixed_budget")
    single, raw_single = _configuration(training_path)
    config = parse_fixed_budget_config(single)
    execution = replace(
        config.execution, device=data["device"], workers=data["workers"]
    )
    require(
        execution.device not in ("auto", "cuda"),
        "Campaign device must be cpu or an explicit cuda:N",
    )
    return FixedBudgetCampaign(
        path, training_path, seeds, replace(config, execution=execution)
    ), {
        "configuration_sha256": {"campaign": raw_campaign, "single_run": raw_single},
        "configuration_canonical_sha256": {
            "campaign": record_sha256(data),
            "single_run": record_sha256(single),
        },
    }


def load_campaign(path):
    """Load a fixed-budget campaign and its referenced single-run configuration."""
    return _resolve_campaign(path)[0]


def _source_provenance(campaign):
    source = _source_identity(campaign)
    current, hashes = _resolve_campaign(campaign.path)
    require(current == campaign, "Campaign configuration changed after resolution")
    return {**source, **hashes}


def _manifest_path(partition):
    return opensarship_torch_manifest(Path("historical_archive"), partition)


def _input_roots(bundle):
    dataset, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    for root in (dataset, archive):
        require(
            root.resolve() == root and root.is_dir(),
            f"Missing or relocated input directory: {root}",
        )
    return dataset, archive


def _provenance(campaign, bundle):
    source = _source_provenance(campaign)
    dataset, archive = _input_roots(bundle)
    inventory_hash, files, verify = input_files(bundle)
    protocol = campaign.config.protocol
    manifest = _manifest_path(protocol.partition)
    identifiers = parse_manifest(
        verify(manifest, "manifest", read_bytes=True).decode("utf-8-sig")
    )
    validate_unique(identifiers, partition=protocol.partition)
    require(
        len(identifiers) == protocol.fitting_samples,
        f"Fitting partition has {len(identifiers)} samples, expected {protocol.fitting_samples}",
    )
    labels, scenes = [], {}
    for identifier in identifiers:
        image, xml, coordinates = sample_reference(identifier)
        verify(Path("OpenSARShip") / image, "tiff")
        if xml not in scenes:
            contents = verify(Path("OpenSARShip") / xml, "xml", read_bytes=True)
            scenes[xml] = parse_ship_xml(contents)
        labels.append(match_label(scenes[xml], coordinates))
    fitting = {
        "dataset_root": str(dataset),
        "archive_root": str(archive),
        "partition": protocol.partition,
        "samples": len(identifiers),
        "ordered_identifiers": list(identifiers),
        "ordered_labels": labels,
        "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
        "ordered_identifier_labels_sha256": _label_digest(identifiers, labels),
        "class_order": list(OPENSARSHIP_CLASSES),
        "class_counts": list(fitting_class_counts(labels)),
    }
    _check_inputs(campaign.config, fitting, manifest.as_posix(), files)
    return {
        **source,
        "dataset_inventory_sha256": inventory_hash,
        "inputs": {"fitting": fitting},
        "fitting_manifest": manifest.as_posix(),
        "input_files": files,
        "input_files_sha256": record_sha256(files),
    }


def _refresh_provenance(campaign, bundle, frozen):
    source = _source_provenance(campaign)
    _input_roots(bundle)
    inventory = inventory_path(bundle)
    require(
        (fingerprint(inventory) if inventory is not None else None)
        == frozen["dataset_inventory_sha256"],
        "Bundle inventory has changed",
    )
    # Verify bytes at both attempt boundaries. Matching manifest and XML bytes
    # also bind the previously parsed order and class labels.
    for name, expected in frozen["input_files"].items():
        actual, _ = input_file_record(bundle, Path(name), expected["kind"])
        require(actual == expected, f"Fitting input has changed: {name}")
    return {
        **{key: value for key, value in frozen.items() if key != "environment"},
        **source,
    }


def _validate_attempt(run, config, seed, provenance, recorded_hashes=None):
    expected = replace(
        config, execution=replace(config.execution, seed=seed, output_dir=str(run))
    )
    checked = validate_fixed_budget_run(
        run,
        tensors=True,
        expected_config=expected,
        expected_input={
            **provenance["inputs"]["fitting"],
            **_loader_settings(expected),
        },
        expected_runtime={**provenance["environment"], "seed": seed},
        recorded_hashes=recorded_hashes,
    )
    return {
        key: checked[key]
        for key in (
            "effective_config",
            "environment",
            "artifact_sha256",
            "terminal_checkpoint",
            "completed_epochs",
            "observed_optimizer_updates",
            "observed_processed_observations",
            "completion_reason",
            "parameter_count",
            "training_seconds",
            "total_fitting_seconds",
        )
    }


def _check_inputs(config, fitting, manifest, files):
    require(isinstance(fitting, dict), "Invalid frozen fitting input")
    settings = _loader_settings(config)
    require(
        not fitting.keys() & settings.keys(),
        "Unexpected loader settings in frozen fitting input",
    )
    _validate_input({**fitting, **settings}, config)
    require(
        manifest == _manifest_path(config.protocol.partition).as_posix(),
        "Invalid frozen fitting manifest",
    )
    expected = {manifest: "manifest"}
    images = set()
    for identifier in fitting["ordered_identifiers"]:
        image, xml, _ = sample_reference(identifier)
        require(image not in images, f"Duplicate fitting TIFF path: {image}")
        images.add(image)
        expected[f"OpenSARShip/{image.as_posix()}"] = "tiff"
        expected[f"OpenSARShip/{xml.as_posix()}"] = "xml"
    require(
        isinstance(files, dict) and files.keys() == expected.keys(),
        "Invalid frozen fitting file mapping",
    )
    for name, kind in expected.items():
        record = files[name]
        require(
            isinstance(record, dict)
            and record.keys() == {"kind", "bytes", "sha256"}
            and record["kind"] == kind
            and type(record["bytes"]) is int
            and record["bytes"] > 0
            and sha256_digest(record["sha256"]),
            f"Invalid frozen fitting fingerprint: {name}",
        )


@dataclass(frozen=True)
class FixedBudgetCampaignMetadata:
    specification: dict
    specification_sha256: str
    config: FixedBudgetConfig
    seeds: tuple[int, ...]
    status: dict
    status_sha256: str


def read_campaign_metadata(root):
    """Read bound campaign metadata without reopening inputs or checkpoints."""
    root = Path(root).resolve()
    spec_path, status_path = (
        required_file(root, name) for name in ("campaign.json", "status.json")
    )
    spec_hash, status_hash = fingerprint(spec_path), fingerprint(status_path)
    frozen, status = read_record(spec_path), read_record(status_path)
    require(
        frozen.keys()
        == _SWITCHES.keys()
        | {
            "schema_version",
            "fitting_mode",
            "experiment_schema_version",
            "run_artifact_schema_version",
            "checkpoint_role",
            "campaign_directory",
            "effective_single_run",
            "seeds",
            "created_at",
            "provenance",
        }
        and same_record(frozen["schema_version"], CAMPAIGN_SCHEMA_VERSION)
        and same_record(frozen["run_artifact_schema_version"], ARTIFACT_SCHEMA_VERSION)
        and frozen["fitting_mode"] == FITTING_MODE
        and frozen["checkpoint_role"] == "terminal"
        and all(frozen[key] is value for key, value in _SWITCHES.items())
        and _absolute_path(frozen["campaign_directory"])
        and isinstance(frozen["created_at"], str)
        and bool(frozen["created_at"].strip()),
        "Invalid fixed-budget campaign specification",
    )
    seeds = shared._validate_seeds(frozen["seeds"])
    effective = frozen["effective_single_run"]
    require(
        isinstance(effective, dict) and isinstance(effective.get("execution"), dict),
        "Invalid frozen effective configuration",
    )
    config = parse_fixed_budget_config(
        {
            **effective,
            "execution": {
                **effective["execution"],
                "seed": seeds[0],
                "output_dir": frozen["campaign_directory"],
            },
        }
    )
    expected = asdict(config)
    del expected["execution"]["seed"], expected["execution"]["output_dir"]
    require(
        config.execution.device not in ("auto", "cuda")
        and same_record(frozen["experiment_schema_version"], config.schema_version)
        and same_record(effective, expected),
        "Invalid frozen effective configuration",
    )
    _check_frozen_provenance(config, frozen["provenance"])
    shared._validate_status(status, CAMPAIGN_SCHEMA_VERSION, spec_hash, seeds)
    require(
        fingerprint(spec_path) == spec_hash and fingerprint(status_path) == status_hash,
        "Campaign metadata changed during validation",
    )
    return FixedBudgetCampaignMetadata(
        frozen, spec_hash, config, seeds, status, status_hash
    )


def _check_frozen_provenance(config, provenance):
    require(
        isinstance(provenance, dict)
        and provenance.keys()
        == {
            "git",
            "docker_image_id",
            "configuration_sha256",
            "configuration_canonical_sha256",
            "dataset_inventory_sha256",
            "inputs",
            "fitting_manifest",
            "input_files",
            "input_files_sha256",
            "environment",
        },
        "Invalid frozen fixed-budget campaign provenance",
    )
    git, image = provenance["git"], provenance["docker_image_id"]
    inventory = provenance["dataset_inventory_sha256"]
    require(
        isinstance(git, dict)
        and git.keys() == {"commit", "dirty"}
        and git["dirty"] is False
        and isinstance(git["commit"], str)
        and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", git["commit"])
        and (
            image is None
            or (isinstance(image, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", image))
        )
        and (inventory is None or sha256_digest(inventory)),
        "Invalid frozen Git, image or bundle identity",
    )
    for key in ("configuration_sha256", "configuration_canonical_sha256"):
        hashes = provenance[key]
        require(
            isinstance(hashes, dict)
            and hashes.keys() == {"campaign", "single_run"}
            and all(sha256_digest(value) for value in hashes.values()),
            f"Invalid frozen {key}",
        )
    inputs, files = provenance["inputs"], provenance["input_files"]
    require(
        isinstance(inputs, dict) and inputs.keys() == {"fitting"},
        "Invalid frozen input phases",
    )
    _check_inputs(config, inputs["fitting"], provenance["fitting_manifest"], files)
    require(
        provenance["input_files_sha256"] == record_sha256(files),
        "Invalid frozen fitting file mapping fingerprint",
    )
    _check_runtime(config, provenance, provenance["environment"])


def run_campaign(campaign, bundle, root, *, retry=None):
    if not isinstance(campaign, FixedBudgetCampaign):
        raise TypeError("Fixed-budget campaign execution requires FixedBudgetCampaign")
    bundle, root = Path(bundle).resolve(), Path(root).resolve()
    require(
        not (root.is_relative_to(bundle) or bundle.is_relative_to(root)),
        "Campaign output must be outside the read-only bundle",
    )
    return shared._run_campaign(
        campaign,
        bundle,
        root,
        retry,
        shared.CampaignOperations(
            _provenance,
            _runtime,
            _validate_attempt,
            read_record=read_record,
            recheck_runtime=True,
            refresh_provenance=_refresh_provenance,
        ),
    )


def main(argv=None):
    return shared._main(
        argv,
        load_campaign,
        run_campaign,
        __doc__,
        dry_run_note="Configuration checked. Commands are shown for first attempts.",
    )


if __name__ == "__main__":
    sys.exit(main())
