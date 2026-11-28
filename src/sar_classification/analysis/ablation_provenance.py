"""Frozen study definition and provenance checks for the OpenSARShip ablation."""

import os
import subprocess
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath

from ..training.config import parse_config
from ..training.corrected_artifacts import decode_record, require, same_record

SEEDS = (42, 43, 44)
ARMS = {"CNN": ("H", "S", "V", "W"), "CNN-LSTM": ("H", "S", "I", "B", "V", "W")}
FITTING_REVISION = "ee0852c0bde98612a651e9b8d3d5ca7cc9538a69"
_PARTITION_COUNTS = {"fitting": [99, 335, 104], "validation": [25, 84, 26]}
_REPO = Path(__file__).resolve().parents[3]
_ARCHITECTURES = {
    "CNN": {
        "architecture": "TraditionalCNN",
        "conv_channels": [64, 128, 128],
        "kernel_sizes": [20, 20, 20],
        "hidden_dims": [256, 128],
    },
    "CNN-LSTM": {
        "architecture": "HybridCNNLSTM",
        "conv_channels": [64, 64, 128],
        "kernel_sizes": [18, 18, 18],
        "lstm_hidden_size": 128,
        "dense_hidden_size": 128,
        "dropout": 0.5,
    },
}
_PHASE_POLICY = {
    "recurrent_state": "independent_image",
    "batch_tail": "process",
    "loss_denominator": "processed_samples",
    "accuracy_arithmetic": "integer_counts",
}
_EXECUTION = {
    "device": "cuda:0",
    "workers": 0,
    "deterministic": True,
    "cache_samples": True,
}
_WEIGHTING = ("loss.exponent", "loss.normalization", "loss.weighting")
CONTRAST_FIELDS = {
    ("CNN", "H", "S"): ("protocol.checkpoint_comparison",),
    ("CNN", "S", "V"): ("policies.train.accuracy_arithmetic", "protocol.monitor"),
    ("CNN", "V", "W"): _WEIGHTING,
    ("CNN-LSTM", "H", "S"): ("protocol.checkpoint_comparison",),
    ("CNN-LSTM", "S", "I"): ("policies.train.recurrent_state",),
    ("CNN-LSTM", "I", "B"): (
        "policies.train.accuracy_arithmetic",
        "policies.train.batch_tail",
        "policies.train.loss_denominator",
    ),
    ("CNN-LSTM", "B", "V"): ("protocol.monitor",),
    ("CNN-LSTM", "V", "W"): _WEIGHTING,
}
_COMMON_PROVENANCE = (
    "git",
    "docker_image_id",
    "environment",
    "inputs",
    "dataset_inventory_sha256",
    "input_files",
    "class_order",
)


def campaign_name(architecture, arm):
    return f"opensarship-{architecture.lower()}-ablation-{arm.lower()}"


def expected_config(architecture, arm):
    """Resolve the protocol independently of Git availability and checkout filters."""
    train = dict(_PHASE_POLICY)
    if architecture == "CNN-LSTM" and arm in ("H", "S", "I"):
        train.update(batch_tail="skip", loss_denominator="partition_size")
        if arm != "I":
            train["recurrent_state"] = "batch_slot_carry"
    if arm in ("H", "S", "I"):
        train["accuracy_arithmetic"] = "historical_float32"
    loss = {"name": "cross_entropy", "weighting": "none"}
    if arm == "W":
        loss.update(
            weighting="inverse_frequency_power",
            exponent=0.4,
            normalization="training_sample_mean",
        )
    return {
        "schema_version": 2,
        "model": {**_ARCHITECTURES[architecture], "in_channels": 1, "num_classes": 3},
        "protocol": {
            "partition": "train",
            "validation_partition": "validation",
            "batch_size": 32,
            "max_epochs": 5000,
            "shuffle": False,
            "optimizer": "Adam",
            "learning_rate": 1e-4,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0,
            "amsgrad": False,
            "monitor": "validation_loss" if arm in ("V", "W") else "training_loss",
            "checkpoint_comparison": "non_strict" if arm == "H" else "strict",
            "min_delta": 0,
            "lr_factor": 0.2,
            "lr_patience": 10,
            "stop_patience": 15,
        },
        "policies": {
            "train": train,
            "validation": _PHASE_POLICY,
            "test": _PHASE_POLICY,
        },
        "execution": {
            **_EXECUTION,
            "seed": SEEDS[0],
            "dtype": "float32",
            "output_dir": f"runs/{campaign_name(architecture, arm)}",
        },
        "loss": loss,
    }


def _template(experiment):
    effective = asdict(parse_config(experiment))
    del effective["execution"]["seed"], effective["execution"]["output_dir"]
    return effective


def config_differences(earlier, later, prefix=""):
    changes = {}
    for key in sorted(earlier.keys() | later.keys()):
        left, right = earlier.get(key), later.get(key)
        field = f"{prefix}{key}"
        if isinstance(left, dict) and isinstance(right, dict):
            changes.update(config_differences(left, right, f"{field}."))
        elif (key in earlier) != (key in later) or not same_record(left, right):
            changes[field] = {"earlier": left, "later": right}
    return changes


def verify_campaign_definition(architecture, arm, frozen):
    name = campaign_name(architecture, arm)
    original = frozen["campaign_directory"]
    require(
        PurePosixPath(original).name == name or PureWindowsPath(original).name == name,
        f"{name}: incorrect original campaign directory or repeat run",
    )
    require(
        same_record(frozen["seeds"], list(SEEDS)), f"{name}: expected seeds {SEEDS}"
    )
    differences = config_differences(
        _template(expected_config(architecture, arm)), frozen["effective_single_run"]
    )
    require(
        not differences, f"{name}: unexpected frozen configuration fields {differences}"
    )
    provenance = frozen["provenance"]
    require(
        provenance["git"] == {"commit": FITTING_REVISION, "dirty": False},
        f"{name}: incorrect frozen fitting revision",
    )
    require(
        provenance["dataset_inventory_sha256"], f"{name}: missing dataset inventory"
    )
    for phase, counts in _PARTITION_COUNTS.items():
        require(
            same_record(provenance["inputs"][phase]["class_counts"], counts),
            f"{name}: incorrect {phase} class counts",
        )
    files = provenance["input_files"].values()
    require(
        sum(entry["kind"] == "tiff" for entry in files)
        == sum(map(sum, _PARTITION_COUNTS.values()))
        and any(entry["kind"] == "xml" for entry in files),
        f"{name}: incomplete frozen TIFF or XML fingerprints",
    )


def verify_common_provenance(reference, candidate, name):
    for field in _COMMON_PROVENANCE:
        require(
            same_record(reference[field], candidate[field]),
            f"{name}: cross-campaign provenance differs in {field}",
        )


def portable_provenance(provenance):
    result = {key: provenance[key] for key in _COMMON_PROVENANCE}
    result["inputs"] = {
        phase: {
            key: value
            for key, value in record.items()
            if key not in ("dataset_root", "archive_root")
        }
        for phase, record in provenance["inputs"].items()
    }
    return result


def verify_contrasts(specifications):
    records = []
    for (architecture, earlier, later), fields in CONTRAST_FIELDS.items():
        differences = config_differences(
            specifications[architecture, earlier]["effective_single_run"],
            specifications[architecture, later]["effective_single_run"],
        )
        require(
            tuple(differences) == fields,
            f"{architecture} {earlier} -> {later}: unexpected configuration differences",
        )
        records.append(
            {
                "architecture": architecture,
                "earlier": earlier,
                "later": later,
                "changed_fields": differences,
            }
        )
    return records


def _git_blob(repo, revision, path):
    # cat-file returns committed bytes, bypassing working-tree line ending filters.
    if not (repo / ".git").exists():
        return None
    try:
        result = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={repo.as_posix()}",
                "cat-file",
                "blob",
                f"{revision}:{path}",
            ],
            cwd=repo,
            env={
                **os.environ,
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_OPTIONAL_LOCKS": "0",
            },
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def verify_config_blobs(architecture, arm, frozen, *, repo=_REPO):
    name = campaign_name(architecture, arm).replace("-", "_")
    experiment = expected_config(architecture, arm)
    campaign = {
        "schema_version": 3,
        "training_config": f"{name}.json",
        "seeds": list(SEEDS),
        "max_epochs": 5000,
        **_EXECUTION,
        "sequential": True,
        "fresh_initialization": True,
        "training_only": True,
    }
    records = {}
    for key, filename in (
        ("campaign", f"{name}_campaign.json"),
        ("single_run", f"{name}.json"),
    ):
        path = f"configs/{filename}"
        recorded = frozen["provenance"]["configuration_sha256"][key]
        blob = _git_blob(repo, FITTING_REVISION, path)
        if blob is None:
            records[key] = {
                "path": path,
                "recorded_sha256": recorded,
                "status": "unavailable",
                "reason": "Frozen Git blob could not be read from the local source checkout",
            }
            continue
        digest = sha256(blob).hexdigest()
        require(digest == recorded, f"{path}: committed config SHA-256 mismatch")
        decoded = decode_record(blob.decode("utf-8"))
        matches = (
            same_record(decoded, campaign)
            if key == "campaign"
            else same_record(
                asdict(parse_config(decoded)), asdict(parse_config(experiment))
            )
        )
        require(matches, f"{path}: committed config disagrees with the frozen protocol")
        records[key] = {
            "path": path,
            "recorded_sha256": recorded,
            "verified_sha256": digest,
            "status": "verified",
        }
    return records
