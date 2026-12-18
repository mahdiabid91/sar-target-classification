"""Approved numerical runtime and data-independent compact structural qualification."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import read_record, require, same_record
from . import benchmark_evidence
from .combined_artifact import CONFIG, round_trip
from .dynamic_numerics import require_dynamic_numerics
from .dynamic_pilot import configure_cpu
from .mixed_predictive import _require_uncapped_windows
from .predictive_campaign import _environment_identity
from .structured_pruning import state_digest


def reference_runtime(backup):
    path = backup / "plan.json"
    require(
        fingerprint(path) == benchmark_evidence.REPORT_SHA256["plan.json"],
        "Predictive plan file differs",
    )
    plan = read_record(path)
    require(
        record_sha256(plan) == benchmark_evidence.PLAN_SHA256,
        "Predictive plan digest differs",
    )
    return plan


def compare_runtime(reference, actual):
    return {
        k: {"historical": reference.get(k), "current": actual.get(k)}
        for k in sorted(reference.keys() | actual.keys())
        if k not in reference
        or k not in actual
        or not same_record(reference[k], actual[k])
    }


def qualify_runtime(backup):
    configure_cpu(4)
    _require_uncapped_windows()
    plan = reference_runtime(backup)
    current, revision = _environment_identity()
    differences = compare_runtime(plan["runtime"], current)
    require(not differences, f"Numerical runtime differs: {differences}")
    require(
        torch.get_default_device().type == "cpu"
        and not torch.is_autocast_enabled("cpu"),
        "Expected default CPU execution with autocast disabled",
    )
    require_dynamic_numerics()
    return {
        "current": current,
        "historical": plan["runtime"],
        "differences": differences,
        "implementation_revision": revision,
        "predictive_revision": plan["source_revision"],
        "default_device": "cpu",
        "deterministic_warn_only": False,
        "production_dynamic_oracle": "passed",
    }


def synthetic_structure():
    require_dynamic_numerics()
    from ..training.checkpoint import save_checkpoint

    with (
        TemporaryDirectory() as temp,
        torch.random.fork_rng(devices=[]),
        torch.device("cpu"),
    ):
        torch.manual_seed(413)
        model = CONFIG.build().eval()
        source, output = Path(temp) / "fixture.pt", Path(temp) / "compact.pt"
        save_checkpoint(source, model)
        config_file = Path(temp) / "config.json"
        from ..training.checkpoint import write_json

        write_json(config_file, asdict(CONFIG))
        parent = {
            "checkpoint_sha256": fingerprint(source),
            "tensor_state_sha256": state_digest(model.state_dict()),
            "config_canonical_sha256": record_sha256(asdict(CONFIG)),
            "config_file_sha256": fingerprint(config_file),
        }
        _, evidence = round_trip(model, parent, output)
        return evidence
