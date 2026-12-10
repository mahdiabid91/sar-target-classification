"""Synthetic-only pruning, fitting, interruption and candidate qualification."""

from dataclasses import replace
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import pytest
import test_static_pilot
import torch

from sar_classification._campaign_artifacts import record_sha256
from sar_classification.analysis.model_selection_spec import effective_template
from sar_classification.compression import pruning_campaign as campaign
from sar_classification.compression import pruning_plan, pruning_results
from sar_classification.compression.pruning_fit import PruningWarmStart
from sar_classification.compression.pruning_structure import verify
from sar_classification.compression.structured_pruning import (
    COUNTS,
    SEEDS,
    arm_config,
    rankings,
    state_digest,
)
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training import corrected_experiment as trainer
from sar_classification.training.corrected_artifacts import read_record
from sar_classification.training.metrics import classification_metrics
from sar_classification.training.runtime import (
    configure_execution,
    corrected_environment,
)

development_bundle = test_static_pilot.development_bundle


@pytest.fixture(scope="module")
def structure():
    return verify("cpu")


def test_all_structural_references_and_reloads(structure):
    report = structure
    pruning_plan.check_structure(report, report["runtime"])
    assert sorted(report["arms"]) == ["C2-P25", "C2-P50", "L0-P25", "L0-P50"]


def test_plan_and_compact_initializers(
    structure, development_bundle, tmp_path, monkeypatch
):
    bundle, fitting, study = development_bundle
    sources, models, campaigns = {}, {}, []
    for family in ("C2", "L0"):
        model = arm_config(f"{family}-Control", 57, ".").build_model()
        runs = []
        for seed in SEEDS:
            identity = record_sha256([family, seed])
            checkpoint = {"sha256": identity, "epoch": seed - 40}
            hashes = {"best_model.pt": identity}
            sources[pruning_plan.key(family, seed)] = {
                **checkpoint,
                "fitting_artifact_sha256": hashes,
            }
            models[identity] = SimpleNamespace(model=model, **checkpoint)
            runs.append(
                {"seed": seed, "checkpoint": checkpoint, "artifact_sha256": hashes}
            )
        campaigns.append({"strategy": "A", "candidate_id": family, "runs": runs})
    fitting = {**fitting, "campaigns": campaigns}
    monkeypatch.setattr(pruning_plan, "preflight", lambda _: (sources, fitting, study))
    monkeypatch.setattr(
        pruning_plan, "registered_inputs", lambda: (pruning_plan.SEAL, fitting, study)
    )
    monkeypatch.setattr(pruning_plan, "_restore", lambda s: models[s["sha256"]])
    monkeypatch.setattr(pruning_plan, "gpu_runtime", lambda: structure["runtime"])
    monkeypatch.setattr(pruning_plan, "check_gpu_runtime", lambda _: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (100, 200))
    plan = pruning_plan.build_plan(tmp_path, bundle, structure, tmp_path)
    pruning_plan.validate_plan(plan)
    assert len(plan["runs"]) == 30
    root = tmp_path / "offline"
    (root / "ledger").mkdir(parents=True)
    campaign._publish(root / "plan.json", {"plan": plan, "sha256": record_sha256(plan)})
    offline = SimpleNamespace(mode="aggregate", output=root)
    result = campaign.run(offline)
    assert result["verified_runs"] == 0 and result["selection"]["C2"] == "C2-FP32"
    offline.mode = "verify"
    with pytest.raises(ValueError, match="Study incomplete"):
        campaign.run(offline)
    for arm in ("C2-P25", "C2-P50", "L0-P25", "L0-P50"):
        spec = plan["runs"][pruning_plan.key(arm, 57)]
        control = plan["runs"][pruning_plan.key(arm.split("-")[0] + "-Control", 57)]
        warm = PruningWarmStart(
            models[spec["source_sha256"]],
            spec,
            control,
            plan["inputs"]["phases"],
            record_sha256(plan),
            tmp_path / "original.json",
        )
        cfg = arm_config(arm, 57, tmp_path / "attempt")
        model = cfg.build_model()
        warm.initialize(model, cfg)
        assert state_digest(model.state_dict()) == spec["initial_state_sha256"]
        warm.spec = {**spec, "source_epoch": 0}
        with pytest.raises(ValueError, match="provenance"):
            warm.initialize(model, cfg)
        warm.spec = {**spec, "initial_state_sha256": "0" * 64}
        with pytest.raises(ValueError, match="Initial state differs"):
            warm.initialize(model, cfg)


def test_fp64_full_filter_score_and_nonfinite():
    # The smaller index loses despite a float32-sum tie.
    w = torch.tensor([[[[2**24, 0]]], [[[2**24, -1]]]], dtype=torch.float32)
    state = {f"conv{i}.weight": w for i in (1, 2, 3)}
    assert rankings(state) == [[1, 0]] * 3
    w[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        rankings(state)


def test_control_fit_recovery_and_evidence_replay(
    development_bundle, tmp_path, monkeypatch
):
    torch.set_num_threads(2)
    opened = Path.open
    bundle, _, _ = development_bundle

    def scoped(path, *args, **kwargs):
        if path.is_relative_to(bundle) and path.name.endswith("_split.txt"):
            assert path.name in ("train_split.txt", "valid_split.txt")
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", scoped)
    inputs = pruning_plan.development(*development_bundle)
    root = tmp_path / "campaign"
    for name in ("originals", "ledger"):
        (root / name).mkdir(parents=True)
    config = arm_config("C2-Control", 57, ".")
    config = replace(
        config,
        model=replace(
            config.model,
            conv_channels=(1, 1, 2),
            kernel_sizes=(1, 1, 1),
            hidden_dims=(3, 3),
        ),
        execution=replace(config.execution, device="cpu"),
    )
    device = configure_execution(config.execution)
    runtime = corrected_environment(config.execution, device, torch.float32)
    model = config.build_model()
    state = state_digest(model.state_dict())
    source = SimpleNamespace(sha256="b" * 64, epoch=13, model=model)
    spec = {
        "arm": "C2-Control",
        "seed": 57,
        "source_sha256": source.sha256,
        "source_epoch": 13,
        "initial_state_sha256": state,
        "config": effective_template(config),
        "config_sha256": record_sha256(effective_template(config)),
    }
    k = pruning_plan.key("C2-Control", 57)
    plan = {"runs": {k: spec}, "inputs": inputs, "runtime": runtime}
    entry = campaign.reserve(root, plan, [], "C2-Control", 57, None)
    run = campaign.directory(root, entry)
    config = replace(config, execution=replace(config.execution, output_dir=str(run)))
    warm = PruningWarmStart(
        source,
        spec,
        spec,
        inputs["phases"],
        record_sha256(plan),
        campaign.original_path(root, "C2", 57),
    )
    # Construction and epoch-zero passes must precede the common RNG reset and Adam.
    real_optimizer = trainer.make_optimizer
    expected_rng = torch.Generator().manual_seed(57).get_state()

    def observe(model, protocol):
        assert state_digest(model.state_dict()) == state
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert (run / "epoch_zero.json").is_file()
        opt = real_optimizer(model, protocol)
        assert not opt.state
        return opt

    monkeypatch.setattr(trainer, "make_optimizer", observe)
    summary = trainer.train_corrected_experiment(
        config, bundle / "OpenSARShip", bundle / "historical_archive", warm_start=warm
    )
    assert summary["completed_epochs"] == 8
    entries = campaign.ledger(root, plan)
    assert campaign.scan(root, plan, entries)[2][k]["status"] == "incomplete"
    originals, done, failed, _ = campaign.scan(root, plan, entries, recover=True)
    assert not failed and len(done) == len(originals) == 1
    marker = read_record(run / "completion.json")
    assert (
        marker["successful_updates"] == 136
        and marker["checkpoint"]["epoch"] == summary["selected_checkpoint"]["epoch"]
    )
    assert campaign.scan(root, plan, entries)[1].keys() == {k}
    # A crash can leave only the first of the two publications. It must still
    # be checked before either reporting an interruption or repairing a receipt.
    receipt = campaign.receipt_path(root, entry)
    completion = run / "completion.json"
    original_receipt, original_marker = receipt.read_bytes(), completion.read_bytes()
    receipt.unlink()
    completion.write_text("{}", encoding="utf-8")
    for recover in (False, True):
        assert (
            campaign.scan(root, plan, entries, recover=recover)[2][k]["status"]
            == "invalid"
        )
    assert not receipt.exists()
    completion.write_bytes(original_marker)
    assert campaign.scan(root, plan, entries, recover=True)[1].keys() == {k}
    assert receipt.read_bytes() == original_receipt
    receipt.write_text("{}", encoding="utf-8")
    assert campaign.scan(root, plan, entries, recover=True)[2][k]["status"] == "invalid"
    receipt.write_bytes(original_receipt)
    completion.unlink()
    assert campaign.scan(root, plan, entries, recover=True)[2][k]["status"] == "invalid"
    assert not completion.exists()
    completion.write_bytes(original_marker)
    with (run / "selected.json").open("a") as out:
        out.write(" ")
    _, done, failed, _ = campaign.scan(root, plan, entries, recover=True)
    assert not done and failed[k]["status"] == "invalid"
    with pytest.raises(ValueError, match="Retry requires"):
        campaign.schedule(
            root, plan, "retry", entries, bundle, "C2-Control", 57, "rerun"
        )
    run.rename(run.with_name("damaged-directory"))
    assert campaign.scan(root, plan, entries)[2][k]["status"] == "invalid"


def test_pilot_carryover_and_bounded_technical_retries(tmp_path, monkeypatch):
    (tmp_path / "ledger").mkdir()
    plan = {"runs": {pruning_plan.key(a, s): {} for a in COUNTS for s in SEEDS}}
    entries, successes = [], {}

    def fake_train(root, plan, entry, bundle):
        successes[pruning_plan.key(entry["arm"], entry["seed"])] = True

    monkeypatch.setattr(campaign, "train", fake_train)
    monkeypatch.setattr(campaign, "scan", lambda *a, **kw: ({}, successes, {}, []))

    def schedule(mode):
        return campaign.schedule(
            tmp_path, plan, mode, entries, tmp_path, None, None, None
        )["new_attempts"]

    with pytest.raises(ValueError, match="pilots required"):
        schedule("remaining")
    assert schedule("pilot") == 6 and schedule("pilot") == 0
    assert schedule("resume") == 0
    assert schedule("remaining") == 24 and schedule("resume") == 0
    assert [e["seed"] for e in entries] == [s for s in SEEDS for _ in COUNTS]
    # Losing a process immediately after reservation still charges all 8 epochs.
    retry = {"category": "interrupted", "reason": "host reboot"}
    with pytest.raises(ValueError, match="technical retry"):
        campaign.reserve(tmp_path, plan, entries, "C2-P25", 57, None)
    for seed in (57, 58):
        campaign.reserve(tmp_path, plan, entries, "C2-P25", seed, retry)
    assert len(campaign.ledger(tmp_path, plan)) == 32
    with pytest.raises(ValueError, match="budget"):
        campaign.reserve(tmp_path, plan, entries, "C2-P25", 59, retry)


def test_interrupted_reservation_needs_reason_and_fresh_attempt(tmp_path, monkeypatch):
    (tmp_path / "ledger").mkdir()
    k = pruning_plan.key("C2-Control", 57)
    plan = {"runs": {k: {}}}
    entries = []
    first = campaign.reserve(tmp_path, plan, entries, "C2-Control", 57, None)
    assert campaign.scan(tmp_path, plan, entries)[2][k]["category"] == "interrupted"
    monkeypatch.setattr(campaign, "train", lambda *a: None)
    campaign.schedule(
        tmp_path,
        plan,
        "retry",
        entries,
        tmp_path,
        "C2-Control",
        57,
        "Power interruption documented",
    )
    assert entries[-1]["attempt"] == 2
    assert campaign.directory(tmp_path, first) != campaign.directory(
        tmp_path, entries[-1]
    )
    campaign.reserve(tmp_path, plan, entries, "C2-Control", 57, entries[-1]["retry"])
    with pytest.raises(ValueError, match="budget"):
        campaign.reserve(
            tmp_path, plan, entries, "C2-Control", 57, entries[-1]["retry"]
        )


def observation(pred):
    targets = [0] * 25 + [1] * 84 + [2] * 26
    metrics = classification_metrics(targets, pred, OPENSARSHIP_CLASSES)
    classes = list(metrics["per_class"].values())
    metrics.update(
        accuracy_pct=100 * sum(c["correct"] for c in classes) / 135,
        macro_f1=mean(c["f1"] for c in classes),
        balanced_accuracy=mean(c["recall"] for c in classes),
        unweighted_cross_entropy=0.1,
    )
    return {
        "metrics": metrics,
        "identifiers": list(map(str, range(135))),
        "targets": targets,
        "predictions": pred,
    }


def test_five_seed_means_individual_tp_missing_control_and_fallback():
    truth = [0] * 25 + [1] * 84 + [2] * 26
    base = observation(truth)
    orig = {pruning_plan.key(f, s): base for f in ("C2", "L0") for s in SEEDS}
    done = {
        pruning_plan.key(a, s): {
            "raw": base,
            "tuned": base,
            "checkpoint": {"arm": a, "seed": s},
            "training_seconds": 1,
        }
        for a in COUNTS
        for s in SEEDS
    }
    plan = {
        "runs": dict.fromkeys(done),
        "sources": {k: {} for k in orig},
        "structural_verification": {"arms": dict.fromkeys(COUNTS)},
    }
    item = done["C2-P50/seed-0057"]
    pred = truth.copy()
    pred[0] = 1
    item["tuned"] = observation(pred)
    del done["C2-Control/seed-0057"]

    def report(failures=None):
        return pruning_results.aggregate(plan, orig, done, failures or {}, [])

    r = report()
    row = r["candidates"]["C2-P50"]
    assert (
        r["selection"]["C2"]["candidate"] == "C2-P50"
        and len(r["selection"]["C2"]["checkpoints"]) == 5
    )
    assert row["paired"]["57"]["tuned_minus_control"] is None
    assert row["paired"]["57"]["tuned_minus_original"]["delta"]["Cargo_f1_pp"] < -2
    assert row["paired"]["57"]["tuned_minus_original"]["correct_transitions"]["Cargo"][
        "lost"
    ] == ["0"]
    assert row["statistics"]["tuned_minus_original"]["macro_f1_pp"]["n"] == 5
    pred[1] = 1
    item["tuned"] = observation(pred)
    assert report()["selection"]["C2"]["candidate"] == "C2-P25"
    assert report()["candidates"]["C2-P50"]["status"] == "negative"
    del done["C2-P25/seed-0058"]
    assert report()["candidates"]["C2-P25"]["status"] == "incomplete"
    r = report({"C2-P25/seed-0058": {"status": "invalid"}})
    assert (
        r["candidates"]["C2-P25"]["status"] == "invalid"
        and r["selection"]["C2"]["candidate"] == "C2-FP32"
    )
