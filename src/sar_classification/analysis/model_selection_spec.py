"""Versioned study specification and frozen protocol for staged model selection."""

import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath

from ..campaign import _validate_seeds
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..training.config import LossConfig, parse_config
from ..training.corrected_artifacts import (
    read_record,
    require,
    same_record,
    sha256_digest,
)
from .ablation_provenance import expected_config
from .model_complexity import inspect_model, relative_to_reference
from .model_selection_ranking import OBJECTIVES, RULE

SCHEMA_VERSION = 1
PRODUCTION = "opensarship-8.6.6-v1"
SYNTHETIC = "synthetic-v1"
STAGES = {"screening": OBJECTIVES[:1], "confirmation": OBJECTIVES}
FAMILIES = {"CNN": ("C", "TraditionalCNN"), "CNN-LSTM": ("L", "HybridCNNLSTM")}
PROMOTIONS_PER_FAMILY = 2


def record_sha256(record):
    """Fingerprint a JSON record independently of formatting and line endings."""
    return sha256(
        json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _keys(record, names, label):
    require(
        isinstance(record, dict) and set(record) == set(names.split()),
        f"{label} requires exactly these fields: {names}",
    )


def _stage(name, stage, production, candidate_count):
    _keys(stage, "seeds max_epochs objectives run_count", name)
    seeds = _validate_seeds(stage["seeds"])
    require(
        stage["objectives"] == list(STAGES[name]),
        f"{name}: unexpected fitting objectives",
    )
    cap = stage["max_epochs"]
    require(type(cap) is int and cap >= 1, f"{name}: invalid max_epochs")
    expected_runs = candidate_count * len(seeds) * len(STAGES[name])
    require(
        type(stage["run_count"]) is int and stage["run_count"] == expected_runs,
        f"{name}: expected run budget {expected_runs}",
    )
    if production:
        expected = (
            ((45, 46), 100, 32) if name == "screening" else ((47, 48, 49), 300, 36)
        )
        require(
            (seeds, cap, expected_runs) == expected,
            f"{name}: incorrect OpenSARShip stage budget",
        )
    return seeds


def _check_inputs(inputs, production):
    _keys(
        inputs,
        "class_order dataset_inventory_sha256 input_files_sha256 fitting validation",
        "inputs",
    )
    require(
        inputs["class_order"] == list(OPENSARSHIP_CLASSES), "Unexpected class order"
    )
    for field in ("dataset_inventory_sha256", "input_files_sha256"):
        require(sha256_digest(inputs[field]), f"Invalid {field}")
    for phase, partition, real_counts in (
        ("fitting", "train", [99, 335, 104]),
        ("validation", "validation", [25, 84, 26]),
    ):
        record = inputs[phase]
        _keys(
            record,
            "partition samples class_counts ordered_identifiers_sha256 ordered_identifier_labels_sha256",
            phase,
        )
        counts = record["class_counts"]
        require(
            record["partition"] == partition
            and isinstance(counts, list)
            and len(counts) == len(OPENSARSHIP_CLASSES)
            and all(
                type(count) is int and count >= (phase == "fitting") for count in counts
            )
            and type(record["samples"]) is int
            and record["samples"] == sum(counts)
            and record["samples"] > 0,
            f"{phase}: invalid partition, sample count or class counts",
        )
        require(
            not production or counts == real_counts,
            f"{phase}: unexpected OpenSARShip class counts",
        )
        for key in ("ordered_identifiers_sha256", "ordered_identifier_labels_sha256"):
            require(sha256_digest(record[key]), f"{phase}: invalid {key}")


def _experiment(model, common, loss, stage):
    return parse_config(
        {
            "schema_version": 2,
            "model": model,
            "protocol": {**common["protocol"], "max_epochs": stage["max_epochs"]},
            "policies": common["policies"],
            "execution": {
                **common["execution"],
                "seed": stage["seeds"][0],
                "output_dir": "runs",
            },
            "loss": loss,
        }
    )


def effective_template(config):
    template = asdict(config)
    del template["execution"]["seed"], template["execution"]["output_dir"]
    return template


def _check_common(common, objectives, stage, production):
    _keys(common, "protocol policies execution validation_objective", "common")
    _keys(objectives, "unweighted weighted", "fitting_objectives")
    reference = asdict(parse_config(expected_config("CNN", "V")))
    expected_protocol = reference["protocol"]
    del expected_protocol["max_epochs"]
    expected_execution = reference["execution"]
    del expected_execution["seed"], expected_execution["output_dir"]
    _keys(common["protocol"], " ".join(expected_protocol), "common.protocol")
    _keys(common["execution"], " ".join(expected_execution), "common.execution")
    baseline_model = reference["model"]
    effective = effective_template(
        _experiment(baseline_model, common, objectives["unweighted"], stage)
    )
    protocol = effective["protocol"]
    del protocol["max_epochs"]
    if not production:
        expected_protocol["batch_size"] = protocol["batch_size"]
        expected_execution["device"] = "cpu"
    require(
        same_record(protocol, expected_protocol)
        and same_record(effective["execution"], expected_execution)
        and same_record(effective["policies"], reference["policies"])
        and common["validation_objective"] == "unweighted",
        "Study settings must preserve the corrected V fitting protocol and unweighted validation CE",
    )
    for objective, arm in zip(OBJECTIVES, ("V", "W"), strict=True):
        loss = LossConfig(**objectives[objective])
        expected = parse_config(expected_config("CNN", arm)).loss
        require(
            same_record(asdict(loss), asdict(expected)),
            f"Unexpected {objective} fitting objective",
        )


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    family: str
    model: dict
    complexity: dict


@dataclass(frozen=True)
class Study:
    record: dict
    sha256: str
    candidates: dict[str, Candidate]

    def experiment(self, stage, candidate_id, objective):
        return _experiment(
            self.candidates[candidate_id].model,
            self.record["common"],
            self.record["fitting_objectives"][objective],
            self.record["stages"][stage],
        )

    def campaign_name(self, stage, candidate_id, objective):
        prefix = self.record["campaign_naming"]["prefix"]
        return f"{prefix}-{stage}-{candidate_id.lower()}-{objective}"

    def git_config_paths(self, name):
        stem = name.replace("-", "_")
        directory = PurePosixPath(
            self.record["campaign_naming"]["git_config_directory"]
        )
        return {
            "campaign": (directory / f"{stem}_campaign.json").as_posix(),
            "single_run": (directory / f"{stem}.json").as_posix(),
        }


def parse_study(record):
    _keys(
        record,
        "schema_version study_id protocol_id families candidates stages common fitting_objectives inputs selection campaign_naming",
        "study",
    )
    require(
        same_record(record["schema_version"], SCHEMA_VERSION),
        "Unsupported study schema_version",
    )
    require(
        record["protocol_id"] in (PRODUCTION, SYNTHETIC),
        "Unsupported study protocol_id",
    )
    production = record["protocol_id"] == PRODUCTION
    require(
        isinstance(record["study_id"], str)
        and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", record["study_id"]),
        "Invalid study_id",
    )
    require(
        same_record(record["selection"], RULE),
        "Unexpected selection rule or CE tolerances",
    )
    naming = record["campaign_naming"]
    _keys(naming, "prefix git_config_directory", "campaign_naming")
    require(
        isinstance(naming["prefix"], str)
        and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", naming["prefix"])
        and isinstance(naming["git_config_directory"], str)
        and re.fullmatch(
            r"[a-z0-9_][a-z0-9_-]*(?:/[a-z0-9_][a-z0-9_-]*)*",
            naming["git_config_directory"],
        ),
        "Campaign names and Git configuration directory must be portable",
    )
    _check_inputs(record["inputs"], production)
    _keys(record["families"], "CNN CNN-LSTM", "families")
    _keys(record["stages"], "screening confirmation", "stages")
    families = record["families"]
    for family in FAMILIES:
        _keys(families[family], "reference", family)

    records = record["candidates"]
    require(isinstance(records, list), "candidates must be a list")
    seeds = {
        name: _stage(
            name,
            record["stages"][name],
            production,
            len(records)
            if name == "screening"
            else len(FAMILIES) * (1 + PROMOTIONS_PER_FAMILY),
        )
        for name in STAGES
    }
    require(
        not set(seeds["screening"]).intersection(seeds["confirmation"]),
        "Stage seed sets overlap",
    )
    common = record["common"]
    objectives = record["fitting_objectives"]
    _check_common(common, objectives, record["stages"]["screening"], production)

    candidates = {}
    for entry in records:
        _keys(entry, "id family model", "candidate")
        candidate_id, family = entry["id"], entry["family"]
        require(
            isinstance(family, str) and family in FAMILIES,
            "Unknown candidate architecture family",
        )
        prefix, architecture = FAMILIES[family]
        require(
            isinstance(candidate_id, str)
            and re.fullmatch(rf"{prefix}(?:0|[1-9][0-9]*)", candidate_id),
            f"Invalid candidate ID for {family}: {candidate_id}",
        )
        require(
            candidate_id not in candidates, f"Duplicate candidate ID: {candidate_id}"
        )
        try:
            model = _experiment(
                entry["model"],
                common,
                objectives["unweighted"],
                record["stages"]["screening"],
            ).model
            require(
                model.architecture == architecture and model.in_channels == 1,
                "Wrong candidate architecture or input channels",
            )
            require(
                len(set(model.kernel_sizes)) == 1,
                "Candidate must use the same kernel in all convolution layers",
            )
            if family == "CNN-LSTM":
                require(model.dropout == 0.5, "CNN-LSTM requires dropout 0.5")
            complexity = inspect_model(model)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{candidate_id}: {exc}") from exc
        candidates[candidate_id] = Candidate(
            candidate_id, family, asdict(model), complexity
        )

    for family, (prefix, _) in FAMILIES.items():
        ids = {
            cid for cid, candidate in candidates.items() if candidate.family == family
        }
        reference = families[family]["reference"]
        require(
            isinstance(reference, str) and reference in ids,
            f"{family}: invalid reference candidate",
        )
        require(
            len(ids) >= 1 + PROMOTIONS_PER_FAMILY,
            f"{family}: insufficient non-reference candidates",
        )
        model_hashes = {record_sha256(candidates[cid].model) for cid in ids}
        require(
            len(model_hashes) == len(ids), f"{family}: duplicate model configurations"
        )
        if production:
            require(
                ids == {f"{prefix}{i}" for i in range(8)},
                f"{family}: unexpected OpenSARShip candidate IDs",
            )
            baseline = parse_config(expected_config(family, "V")).model
            require(
                reference == f"{prefix}0"
                and same_record(candidates[reference].model, asdict(baseline)),
                f"{family}: incorrect published reference model",
            )
        for cid in ids:
            candidate = candidates[cid]
            candidates[cid] = Candidate(
                cid,
                family,
                candidate.model,
                relative_to_reference(
                    candidate.complexity, candidates[reference].complexity
                ),
            )

    return Study(record, record_sha256(record), dict(sorted(candidates.items())))


def load_study(path):
    return parse_study(read_record(Path(path).resolve()))
