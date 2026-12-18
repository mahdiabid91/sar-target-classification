"""Metadata-only DGX registry: frozen protocol identity and, when the registered
evidence roots are supplied, resolution without construction, forward or
deserialization."""

import copy
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sar_classification.compression import efficiency_matrix as matrix
from sar_classification.compression import efficiency_sources as sources
from sar_classification.training.config import HybridModelConfig, ModelConfig


def test_frozen_protocol_revision_and_digest():
    sources.check_protocol()


def test_modified_protocol_is_rejected(monkeypatch):
    monkeypatch.setattr(matrix, "PROTOCOL_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="protocol differs"):
        sources.check_protocol()
    monkeypatch.undo()
    monkeypatch.setattr(matrix, "PROTOCOL_REVISION", 2)
    with pytest.raises(ValueError, match="revision"):
        sources.check_protocol()


def test_pinned_tables_cover_the_registered_matrix():
    assert set(sources.STRATEGY_A) == {"C2-FP32", "L0-FP32"}
    assert all(set(v) == set(matrix.SEEDS) for v in sources.STRATEGY_A.values())
    assert set(sources.COMPACT) == set(matrix.SEEDS)
    assert [sources.COMPACT[s][0] for s in matrix.SEEDS] == [1, 1, 2, 1, 2]
    assert set(sources.ARTIFACT_BYTES) == set(matrix.DGX_MODELS)


@pytest.mark.skipif(
    "SAR_EFFICIENCY_SOURCE_PATHS" not in os.environ,
    reason="Registered evidence roots required",
)
def test_registered_metadata_only_resolution(monkeypatch):
    paths = json.loads(
        Path(os.environ["SAR_EFFICIENCY_SOURCE_PATHS"]).read_text(encoding="utf-8-sig")
    )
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
            )
        }
        with sources.dgx_sources(
            paths["snapshot"], paths["class_aware"], paths["bundle"]
        ) as (report, staged, _):
            sources.check_report(report)
            entries = report["sources"]
            assert len(entries) == 15
            assert {e["model"] for e in entries.values()} == set(matrix.DGX_MODELS)
            for key, entry in entries.items():
                expected = (entry["model"] == "L0-FP32") == (
                    entry["tensor_state_sha256"] is None
                )
                assert expected, key
            assert (staged / "study" / "plan.json").is_file()
            workloads = report["workloads"]
            for mode, pinned in sources.WORKLOADS.items():
                assert (
                    workloads[mode]["ordered_rows_sha256"]
                    == pinned["ordered_rows_sha256"]
                )
            tampered = copy.deepcopy(report)
            tampered["sources"]["C2-P25-W/seed-0059"]["epoch"] = 3
            with pytest.raises(ValueError, match="Registry entry differs"):
                sources.check_report(tampered)
        counts = {name: guard.call_count for name, guard in guards.items()}
        assert counts == dict.fromkeys(guards, 0)
        monkeypatch.setitem(sources.STRATEGY_A["L0-FP32"], 60, (21, "0" * 64))
        with (
            pytest.raises(ValueError, match="identity differs"),
            sources.dgx_sources(paths["snapshot"], paths["class_aware"]),
        ):
            pass
        assert {name: g.call_count for name, g in guards.items()} == counts
