"""Exercise metadata-only verification with real evidence when explicitly supplied."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sar_classification.compression import combined_campaign as campaign
from sar_classification.compression import combined_sources as sources
from sar_classification.compression import pruning_plan
from sar_classification.compression.structured_pruning import arm_config
from sar_classification.training.checkpoint_resolution import resolve_checkpoint
from sar_classification.training.config import HybridModelConfig, ModelConfig
from sar_classification.training.corrected_validation import _check_checkpoint


def test_metadata_rejects_wrong_parameter_count():
    config = arm_config("C2-P25-W", 57, ".")
    with (
        patch.object(ModelConfig, "build", side_effect=AssertionError("construction")),
        pytest.raises(ValueError, match="parameter count"),
    ):
        _check_checkpoint(None, config, {"parameter_count": 2129650}, tensors=False)


def test_metadata_rejects_wrong_macs(monkeypatch):
    from sar_classification.compression import structured_pruning

    monkeypatch.setitem(
        structured_pruning.COUNTS, "C2-P25", ((48, 96, 96), 2129651, 945257599)
    )
    with pytest.raises(ValueError, match="complexity"):
        pruning_plan.analytical_complexity("C2-P25-W")


@pytest.mark.skipif(
    "SAR_COMBINED_SOURCE_PATHS" not in os.environ,
    reason="Registered Windows evidence roots required",
)
def test_registered_metadata_only_entrypoint(tmp_path):
    paths = json.loads(
        Path(os.environ["SAR_COMBINED_SOURCE_PATHS"]).read_text(encoding="utf-8-sig")
    )
    args = ["preflight"]
    for k, v in paths.items():
        args.extend(["--" + k.replace("_", "-"), v])
    with ExitStack() as stack:
        guards = {
            name: stack.enter_context(
                patch.object(owner, method, side_effect=AssertionError(name))
            )
            for name, owner, method in (
                ("cnn_constructor", ModelConfig, "build"),
                ("hybrid_constructor", HybridModelConfig, "build"),
                ("model_forward", torch.nn.Module, "_call_impl"),
                ("checkpoint_deserialization", torch, "load"),
                ("artifact_repacking", campaign, "round_trip"),
            )
        }
        selected = resolve_checkpoint(
            Path(paths["snapshot"]) / "a-c2/seed-0057/attempt-001", tensors=False
        )
        assert selected.model is None and selected.epoch == 13
        report = campaign.main([*args, "--report", str(tmp_path / "report.json")])
        assert [
            r[sources.ANCESTOR]["scoring_epoch"] for r in report["sources"].values()
        ] == [0] * 5
        assert (
            report["original_aggregate_sha256"]
            == "95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78"
        )
        assert (
            report["class_aware_aggregate_sha256"]
            == "935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb"
        )
        counts = {name: g.call_count for name, g in guards.items()}
        assert not any(counts.values())
        (tmp_path / "guard_calls.json").write_text(json.dumps(counts))


def test_registry_tamper_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "REPO", tmp_path)
    from sar_classification.compression.structured_pruning import REPO

    for name in (sources.PROTOCOL, sources.REGISTRY):
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO / name).read_bytes())
    registry = tmp_path / sources.REGISTRY
    registry.write_bytes(registry.read_bytes() + b" ")
    monkeypatch.setattr(
        sources,
        "git",
        lambda *args: __import__("subprocess").check_output(["git", *args], cwd=REPO),
    )
    with pytest.raises(ValueError, match="registry differs"):
        sources.frozen_registry()
