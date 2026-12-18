"""Synthetic end-to-end compact archive, scoring, ledger and offline replay."""

import copy
import os
import shutil
import subprocess
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification.compression import combined_artifact as artifact
from sar_classification.compression import combined_campaign as campaign
from sar_classification.compression import combined_ledger as ledger
from sar_classification.compression import combined_results as results
from sar_classification.compression import combined_runtime as runtime
from sar_classification.compression import quantize_dynamic as dynamic
from sar_classification.compression.combined_sources import ANCESTOR, PARENT
from sar_classification.compression.static_pilot import _score_with_logits
from sar_classification.compression.static_pilot_inputs import (
    MaterializedPartition,
    fp32_sha256,
)
from sar_classification.compression.structured_pruning import SEEDS, state_digest


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected model work or registered input access")


@pytest.fixture(scope="module")
def compact_fixture(tmp_path_factory):
    if "onednn" not in torch.backends.quantized.supported_engines:
        pytest.skip("oneDNN is unavailable")
    engine, threads = torch.backends.quantized.engine, torch.get_num_threads()
    torch.backends.quantized.engine = "onednn"
    torch.set_num_threads(4)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(413)
            source = artifact.CONFIG.build().eval()
            # Constant logits make the synthetic evidence independently reproducible.
            source.fc3.weight.zero_()
            source.fc3.bias.copy_(torch.tensor([0.0, 1.0, 0.0]))
            parent = {k: record_sha256(k) for k in artifact.BINDINGS}
            parent["tensor_state_sha256"] = state_digest(source.state_dict())
            path = tmp_path_factory.mktemp("compact") / "compact.pt"
            images = torch.randn(
                135, 1, 128, 128, generator=torch.Generator().manual_seed(91)
            )
            restored, structure = artifact.round_trip(source, parent, path, images)
        yield source, parent, path, images, restored, structure
    finally:
        torch.backends.quantized.engine = engine
        torch.set_num_threads(threads)


def test_compact_conversion_and_exact_replay(compact_fixture):
    source, parent, path, _, restored, structure = compact_fixture
    assert structure["tensor_schema"] == artifact.source_reference(source)
    assert state_digest(source.state_dict()) == parent["tensor_state_sha256"]
    assert (
        structure["logical_parameters"],
        structure["macs_per_image"],
        structure["int8_weights"],
    ) == (2129651, 945257600, 131456)
    assert structure["trace"]["quantized::linear_dynamic"] == 3
    for name, expected_shape in zip(
        artifact.TARGETS, [(256, 384), (128, 256), (3, 128)], strict=True
    ):
        assert type(getattr(restored.model, name)) is dynamic.DynamicLinear
        assert getattr(restored.model, name).weight().shape == expected_shape
    for calls in structure["replay"].values():
        assert [r["batch_size"] for r in calls] == [1, 7, 8, 26, 32, 1]
        assert calls[0] == calls[-1]
        assert all(r["converted_sha256"] == r["reloaded_sha256"] for r in calls)
    assert structure["replay"]["validation"][1]["offset"] == 128
    for images in (
        torch.empty(0, 1, 128, 128),
        torch.empty(1, 2, 128, 128),
        torch.empty(1, 1, 128, 128, dtype=torch.float64),
        torch.empty(1, 1, 128, 128, device="meta"),
    ):
        with pytest.raises(ValueError):
            restored(images)
    with pytest.raises(ValueError, match="schema 2"):
        dynamic.load_dynamic_artifact(path, candidate=artifact.CANDIDATE)
    with pytest.raises(ValueError):
        dynamic.load_dynamic_artifact(path, candidate="C2-DYN-LIN")
    with pytest.raises(ValueError):
        dynamic.quantize_dynamic_model(source, "C2-DYN-LIN")


@pytest.mark.parametrize(
    "change",
    [
        "extra",
        "schema",
        "engine",
        "parent",
        "scope",
        "dtype",
        "shape",
        "scale",
        "zero_point",
        "nonfinite",
        "identity",
    ],
)
def test_reject_malformed_archive(compact_fixture, change, tmp_path):
    _, parent, path, _, _, _ = compact_fixture
    payload = torch.load(path, map_location="cpu", weights_only=True)
    tensors = payload["tensors"]
    if change == "extra":
        payload["extra"] = True
    elif change == "schema":
        payload["schema_version"] = 2.0
    elif change == "engine":
        payload["engine"] = "fbgemm"
    elif change == "parent":
        payload["parent"]["config_file_sha256"] = "0" * 64
    elif change == "scope":
        payload["quantized_modules"].pop()
    elif change in ("dtype", "shape"):
        tensors["fc1.weight"] = (
            torch.ones(1) if change == "dtype" else tensors["fc2.weight"]
        )
    elif change in ("scale", "zero_point"):
        w = tensors["fc1.weight"]
        tensors["fc1.weight"] = torch._make_per_tensor_quantized_tensor(
            w.int_repr(),
            0.0 if change == "scale" else w.q_scale(),
            1 if change == "zero_point" else 0,
        )
    elif change == "nonfinite":
        tensors["conv1.bias"][0] = float("nan")
    new = tmp_path / "altered.pt"
    torch.save(payload, new)
    identity = {
        "sha256": fingerprint(new),
        "bytes": new.stat().st_size + (change == "identity"),
    }
    with pytest.raises(ValueError):
        artifact.inspect_archive(new, identity, parent)


def test_offline_tensor_inspection_requires_no_engine(compact_fixture, monkeypatch):
    _, parent, path, _, _, structure = compact_fixture
    monkeypatch.setattr(artifact, "require_dynamic_numerics", forbidden)
    monkeypatch.setattr(dynamic, "_require_backend", forbidden)
    monkeypatch.setattr(dynamic, "_restore_tensors", forbidden)
    monkeypatch.setattr(torch.nn.Module, "_call_impl", forbidden)
    assert (
        artifact.tensor_record(
            artifact.inspect_archive(path, structure["archive"], parent)
        )
        == structure["tensor_schema"]
    )


@pytest.mark.parametrize("metric", list(results.LIMITS))
def test_inclusive_exact_rate_boundaries(metric):
    values = [dict.fromkeys(results.LIMITS, Fraction(0)) for _ in SEEDS]
    tp = {name: [-1] * 5 for name in results.MINORITY}
    values[-1][metric] = 5 * Fraction(results.LIMITS[metric], 100)
    assert all(results.decision(values, tp, True)["checks"].values())
    values[-1][metric] -= Fraction(1, 10**20)
    assert not results.decision(values, tp, True)["checks"][metric]


def test_minority_and_size_boundaries():
    values = [dict.fromkeys(results.LIMITS, Fraction(0)) for _ in SEEDS]
    for name in results.MINORITY:
        tps = {k: [-1] * 5 for k in results.MINORITY}
        tps[name][2] = -2
        assert not results.decision(values, tps, True)["checks"][name + "_tp"]
    assert results.size_comparison(100, 99)["strictly_smaller"]
    assert not results.size_comparison(100, 100)["strictly_smaller"]
    with pytest.raises(ValueError):
        results.size_comparison(100, 99.0)


def test_runtime_drift_and_oracle_before_reservation(tmp_path, monkeypatch):
    assert runtime.compare_runtime({"cpu_threads": 4}, {"cpu_threads": 2}) == {
        "cpu_threads": {"historical": 4, "current": 2}
    }

    def reject(*_):
        raise RuntimeError("failed numerical oracle")

    monkeypatch.setattr(campaign, "qualify_runtime", reject)
    monkeypatch.setattr(campaign, "verified_sources", forbidden)
    root = tmp_path / "output"
    args = ["pilot", "--output", str(root)]
    for name in campaign.Sources.__annotations__:
        args.extend(["--" + name.replace("_", "-"), str(tmp_path / "input" / name)])
    with pytest.raises(RuntimeError, match="failed numerical oracle"):
        campaign.main(args)
    assert not root.exists()


def test_budget_and_duplicate_prevention(tmp_path):
    root = tmp_path / "study"
    plan = {"runtime": {}}
    campaign.publish_plan(root, plan)
    entry, run = ledger.reserve(root, plan, [], {}, {}, 57, "operator")
    with pytest.raises(ValueError):
        ledger.reserve(root, plan, [], {}, {}, 57, "operator")
    for step in (*ledger.STEPS[:4], "convert", *ledger.STEPS[4:]):
        ledger.charge(run, entry, step)
    with pytest.raises(ValueError):
        ledger.charge(run, entry, ledger.STEPS[-1])
    assert ledger.accounting(run, entry)[1]["passes_started"] == {"32": 3, "1": 3}
    with pytest.raises(ValueError):
        ledger.reserve(root, plan, [{"entry": entry}], {"57": {}}, {}, 58, "operator")
    prior = {"entry": {**entry, "retry": {"reason": "I/O"}}}
    for history in ([prior, prior], [prior] * 7):
        with pytest.raises(ValueError):
            ledger.reserve(
                root,
                plan,
                history,
                {},
                {"57": {"category": "recoverable_io"}},
                57,
                "operator",
                retry={"failure": {}},
            )


class ConstantLogits(torch.nn.Module):
    def forward(self, images):
        return images.new_tensor([0.0, 1.0, 0.0]).expand(len(images), 3).contiguous()


def test_synthetic_pilot_to_terminal_backup(compact_fixture, tmp_path, monkeypatch):
    source, parent, path, images, _, structure = compact_fixture
    labels = tuple([0] * 25 + [1] * 84 + [2] * 26)
    samples = tuple(
        SimpleNamespace(identifier=str(i), label=t) for i, t in enumerate(labels)
    )
    rows = [
        {
            "identifier": r.identifier,
            "label": r.label,
            "preprocessed_fp32_sha256": fp32_sha256(x),
        }
        for r, x in zip(samples, images, strict=True)
    ]
    digest = record_sha256(rows)
    monkeypatch.setattr(results, "ROWS_SHA", digest)
    materialized = MaterializedPartition(
        images, samples, {"rows": rows, "ordered_rows_sha256": digest}
    )
    part = SimpleNamespace(materialize=lambda _: materialized)
    p = {
        **parent,
        "serialized_size_bytes": path.stat().st_size,
    }  # A valid negative size result.
    a = {"serialized_size_bytes": 2 * path.stat().st_size, "sha256": "1" * 64}
    sources = {str(s): {PARENT: p, ANCESTOR: a} for s in SEEDS}
    fixture = {**structure, "replay": {"synthetic": structure["replay"]["synthetic"]}}
    plan = {
        "runtime": {"test": "synthetic"},
        "budget": ledger.BUDGET,
        "fixture": fixture,
        "evidence": {"sources": sources},
    }
    captures = {}
    for size in results.SCHEDULES:
        metrics, preds = _score_with_logits(
            ConstantLogits().eval(),
            TensorDataset(images, torch.tensor(labels)),
            labels,
            int(size),
        )
        captures[size] = {
            **preds,
            "metrics": metrics,
            "batch_sizes": preds["batch_schedule"],
            "identifiers": [s.identifier for s in samples],
            "targets": list(labels),
            "ordered_rows_sha256": digest,
        }
    hist = {s: {r: captures["32"] for r in results.REFERENCES} for s in sources}
    standalone = {
        s: {
            "metrics": {"32": captures["32"]["metrics"]},
            "artifact": {"bytes": 123, "sha256": "2" * 64},
        }
        for s in sources
    }
    directories = {
        s: {r: tmp_path / "synthetic" for r in results.REFERENCES} for s in sources
    }
    context = ({}, directories, hist, standalone, part, None, rows)
    root = tmp_path / "run"
    campaign.publish_plan(root, plan)

    def seal_fixture(entry, run, root, plan, context, inputs):
        for step in (*ledger.STEPS[:4], "convert", *ledger.STEPS[4:]):
            ledger.charge(run, entry, step)
        shutil.copyfile(path, run / "compact.pt")
        result = {
            "schema_version": 1,
            "reservation_sha256": record_sha256(entry),
            "sources": sources[str(entry["seed"])],
            "numerical_oracle": True,
            "runtime_sha256": record_sha256(plan["runtime"]),
            "structure": structure,
            "observations": dict.fromkeys(results.MODELS, captures),
            "compatibility": {
                r: results.compatibility(captures["32"], hist[str(entry["seed"])][r])
                for r in results.REFERENCES
            },
        }
        pointer = ledger.publish(run / "completion.json", result)
        ledger.publish(root / "ledger" / f"{entry['number']:03}.sealed", pointer)

    monkeypatch.setattr(
        campaign,
        "restore",
        lambda directory, record, name: (
            source if name == PARENT else ConstantLogits().eval()
        ),
    )
    args = SimpleNamespace(
        output=root,
        operator="operator",
        reviewer="reviewer",
        reason="Synthetic review",
        backup=tmp_path / "pilot-backup",
    )

    def operate(mode):
        args.mode = mode
        return campaign.operate(args, plan, context)

    assert operate("status")["pending"] == list(SEEDS)
    with pytest.raises(ValueError, match="Pilot"):
        operate("remaining")
    operate("pilot")
    monkeypatch.setattr(campaign, "execute", seal_fixture)
    monkeypatch.setattr(torch.nn.Module, "_call_impl", forbidden)
    monkeypatch.setattr(artifact, "require_dynamic_numerics", forbidden)
    with pytest.raises(ValueError):
        operate("remaining")
    (root / "ledger/001.sealed").unlink()
    assert operate("status")["failures"]["57"]["category"] == "awaiting_receipt"
    assert operate("recover")["pending"] == [58, 59, 60, 61]
    operate("authorize")
    with pytest.raises(ValueError):
        operate("remaining")
    operate("backup-pilot")
    # Reattach a completed pilot backup after interruption between copy and release.
    (root / "release.json").unlink()
    operate("backup-pilot")
    pilot_archive = args.backup / "study/attempts/001/compact.pt"
    pilot_archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Backup inventory"):
        operate("remaining")
    shutil.copyfile(path, pilot_archive)
    operate("remaining")
    terminal = operate("aggregate")
    assert terminal["status"] == "negative"
    assert operate("verify") == terminal
    report = ledger.read(Path(terminal["aggregate"]) / "results.json")
    assert report["selection"] == PARENT and report["charged_validation_images"] == 4050
    assert (
        report["charged_passes"] == {"32": 15, "1": 15}
        and report["charged_attempts"] == 5
    )
    assert all(all(v["checks"].values()) for v in report["predictive_gates"].values())
    assert report["statistics"][f"{PARENT}/32"]["Cargo_precision_pp"]["n"] == 0
    assert report["seeds"]["57"]["standalone"]["row_level_available"] is False
    done, attempts, _, _ = campaign.report_for(root, plan, context)
    positive = copy.deepcopy(done)
    for record in positive.values():
        record["sources"][PARENT]["serialized_size_bytes"] += 1
    assert (
        results.aggregate(plan, positive, attempts, {}, hist, standalone)["status"]
        == "qualified"
    )
    for reference in results.REFERENCES:
        altered = copy.deepcopy(positive)
        for record in altered.values():
            record["observations"][reference]["32"]["metrics"]["confusion_matrix"] = [
                [25, 0, 0],
                [0, 84, 0],
                [0, 0, 26],
            ]
        negative = results.aggregate(plan, altered, attempts, {}, hist, standalone)
        assert (
            negative["status"] == "negative"
            and not negative["predictive_gates"][reference]["checks"]["macro_f1"]
        )
        other = next(r for r in results.REFERENCES if r != reference)
        assert all(negative["predictive_gates"][other]["checks"].values())
    args.backup = tmp_path / "definitive"
    pointer = operate("backup-final")
    assert campaign.verify_backup(args.backup, plan, context, "final") == pointer
    (root / "attempts/005/compact.pt").write_bytes(b"damaged")
    assert operate("aggregate")["status"] == "invalid"


def test_retry_preserves_original_reservation_and_stops_after_one(tmp_path):
    root = tmp_path / "run"
    plan = {"runtime": {}}
    campaign.publish_plan(root, plan)
    entry, run = ledger.reserve(root, plan, [], {}, {}, 57, "operator")

    def fail(entry, run):
        ledger.publish(
            run / "failure.json",
            {
                "entry_sha256": record_sha256(entry),
                "category": "recoverable_io",
                "reason": "disk full",
            },
        )

    fail(entry, run)
    done, attempts, failures = ledger.scan(root, plan, {}, [])
    retry = ledger.approval(
        root,
        plan,
        "Capacity restored",
        "operator",
        "reviewer",
        {"failure": failures["57"]},
    )
    second, second_run = ledger.reserve(
        root, plan, attempts, done, failures, 57, "operator", retry=retry
    )
    assert (
        second["attempt"] == 2 and second_run != run and (run / "failure.json").exists()
    )
    fail(second, second_run)
    done, attempts, failures = ledger.scan(root, plan, {}, [])
    with pytest.raises(ValueError, match="Retry"):
        ledger.reserve(
            root, plan, attempts, done, failures, 57, "operator", retry=retry
        )


@pytest.mark.parametrize(
    "field", ["predictions", "confusion_matrix", "unweighted_cross_entropy"]
)
def test_cross_device_gate_rejects_mismatch(field):
    old = {
        "identifiers": ["a"],
        "targets": [1],
        "predictions": [1],
        "batch_sizes": [1],
        "logits": [[0.0, 1.0, 0.0]],
        "metrics": {
            "confusion_matrix": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
            "unweighted_cross_entropy": 0.5,
        },
    }
    new = copy.deepcopy(old)
    new["metrics"]["unweighted_cross_entropy"] += 0.0000009
    results.compatibility(new, old)
    if field == "predictions":
        new[field] = [2]
    elif field == "confusion_matrix":
        new["metrics"][field][1] = [0, 0, 1]
    else:
        new["metrics"][field] += 0.00001
    with pytest.raises(ValueError):
        results.compatibility(new, old)


@pytest.mark.parametrize("changed", ["epoch", "sha256", "config", "state", "role"])
def test_bound_receiver_rejects_wrong_source(compact_fixture, monkeypatch, changed):
    model, parent, _, _, _, _ = compact_fixture
    source = SimpleNamespace(
        dtype=torch.float32,
        epoch=1,
        role="validation_selected_best",
        sha256=parent["checkpoint_sha256"],
        serialized_size_bytes=100,
        config=SimpleNamespace(model=artifact.CONFIG),
        model=model,
    )
    record = {**parent, "epoch": 1, "serialized_size_bytes": 100, "artifact_sha256": {}}
    if changed == "epoch":
        source.epoch = 0
    elif changed == "config":
        source.config.model = dynamic._C2
    elif changed == "state":
        record["tensor_state_sha256"] = "0" * 64
    elif changed == "sha256":
        source.sha256 = "0" * 64
    else:
        source.role = "terminal"
    monkeypatch.setattr(campaign, "resolve_checkpoint", lambda *a, **k: source)
    with pytest.raises(ValueError, match="registered identity"):
        campaign.restore(None, record, PARENT)


def test_retry_global_limit_while_seed_still_has_one_slot(tmp_path):
    root = tmp_path / "bounded"
    plan = {"runtime": {}}
    campaign.publish_plan(root, plan)
    attempts = [
        {"entry": {"seed": s, "retry": retry}}
        for s, retry in (
            (57, None),
            (57, {"reason": "io"}),
            (58, None),
            (58, {"reason": "io"}),
            (59, None),
        )
    ]
    failed = {"category": "recoverable_io", "reason": "external volume unavailable"}
    with pytest.raises(ValueError, match="remaining budget"):
        ledger.reserve(
            root,
            plan,
            attempts,
            {"57": {}, "58": {}},
            {"59": failed},
            59,
            "operator",
            continuation={},
            retry={"failure": failed},
        )
    assert not list((root / "ledger").iterdir())


def _hide_is_junction(monkeypatch, path):
    # Emulate Python 3.10 and 3.11, where Path.is_junction does not exist.
    for cls in type(path).__mro__:
        if "is_junction" in vars(cls):
            monkeypatch.delattr(cls, "is_junction")


def _unsafe_variants(tmp_path):
    """Yield filesystem entries a campaign root must never contain."""
    target = tmp_path / "outside"
    target.mkdir()
    (target / "x.txt").write_text("x")
    variants = {}
    link = tmp_path / "symlink"
    try:
        link.symlink_to(target, target_is_directory=True)
        variants["symlink"] = link
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        junction = tmp_path / "junction"
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction), str(target)],
            check=True,
            capture_output=True,
        )
        variants["junction"] = junction
    return variants


def test_inventory_ordinary_tree_and_lock_exclusion(tmp_path):
    (tmp_path / "a/b").mkdir(parents=True)
    (tmp_path / "a/b/f.bin").write_bytes(b"abc")
    (tmp_path / "campaign.lock").write_bytes(b"lock")
    found = campaign.inventory(tmp_path)
    assert list(found) == ["a/b/f.bin"]
    assert found["a/b/f.bin"] == {"bytes": 3, "sha256": sha256(b"abc").hexdigest()}
    assert not campaign.unsafe_entry(tmp_path / "a") and not campaign.unsafe_entry(
        tmp_path / "a/b/f.bin"
    )


def test_inventory_without_path_is_junction(tmp_path, monkeypatch):
    # Python 3.10 and 3.11 lack Path.is_junction.
    _hide_is_junction(monkeypatch, tmp_path)
    assert not hasattr(tmp_path, "is_junction")
    (tmp_path / "ok.txt").write_text("ok")
    assert list(campaign.inventory(tmp_path)) == ["ok.txt"]
    for kind, entry in _unsafe_variants(tmp_path).items():
        assert campaign.unsafe_entry(entry), kind
        with pytest.raises(ValueError, match="Unsafe evidence path"):
            campaign.inventory(tmp_path)
        if kind == "symlink":
            entry.unlink()
        else:
            os.rmdir(entry)


def test_inventory_rejects_links_and_junctions_with_is_junction(tmp_path):
    for kind, entry in _unsafe_variants(tmp_path).items():
        assert campaign.unsafe_entry(entry), kind
        with pytest.raises(ValueError, match="Unsafe evidence path"):
            campaign.inventory(tmp_path)
        if kind == "symlink":
            entry.unlink()
        else:
            os.rmdir(entry)


def test_inventory_rejects_reparse_attribute_without_other_signals(
    tmp_path, monkeypatch
):
    odd = tmp_path / "odd.txt"
    odd.write_text("odd")
    _hide_is_junction(monkeypatch, tmp_path)
    real = Path.lstat

    def lstat(self, *args, **kwargs):
        value = real(self, *args, **kwargs)
        if self.name != "odd.txt":
            return value
        return SimpleNamespace(st_file_attributes=0x400, st_mode=value.st_mode)

    monkeypatch.setattr(Path, "lstat", lstat)
    assert campaign.unsafe_entry(odd)
    with pytest.raises(ValueError, match="Unsafe evidence path"):
        campaign.inventory(tmp_path)


def test_verify_backup_rejects_unsafe_entry(tmp_path):
    destination = tmp_path / "backup"
    (destination / "study").mkdir(parents=True)
    ledger.publish(
        destination / "inventory.json",
        {"kind": "final", "files": {}, "aggregate_sha256": "0" * 64},
    )
    assert campaign.inventory(destination / "study") == {}
    for kind, entry in _unsafe_variants(destination / "study").items():
        with pytest.raises(ValueError, match="Unsafe evidence path"):
            campaign.verify_backup(destination, {}, None)
        if kind == "symlink":
            entry.unlink()
        else:
            os.rmdir(entry)
