"""Synthetic corrected campaign coverage, including real CPU child processes."""

import csv
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_corrected_experiment import (
    CARRY,
    COMPLETE,
    CONFIGS,
    SKIP,
    WEIGHTED,
    _manifest,
    read_csv,
    read_json,
    tiny_config,
    write_partition,
)

from sar_classification import campaign as shared
from sar_classification import campaign_corrected as corrected
from sar_classification._campaign_artifacts import fingerprint
from sar_classification._campaign_lock import campaign_lock
from sar_classification.analysis import corrected_campaign as analysis
from sar_classification.training.checkpoint import write_json
from sar_classification.training.corrected_artifacts import HISTORY_FIELDS
from sar_classification.training.corrected_history import validate_history
from sar_classification.training.corrected_validation import (
    _validate_loss,
    validate_corrected_run,
)

GIT = {"commit": "a" * 40, "dirty": False}


def unexpected(*args, **kwargs):
    raise AssertionError(f"Unexpected access: {args}")


def configure(
    path,
    arch,
    *,
    seeds=(42,),
    epochs=2,
    validation=True,
    weighted=False,
    monitor=None,
    policy=COMPLETE,
    dtype="float32",
    comparison="strict",
):
    path.mkdir()
    config = asdict(
        tiny_config(
            path,
            arch,
            validation=validation,
            weighted=weighted,
            policy=policy,
            dtype=dtype,
        )
    )
    config["protocol"].update(checkpoint_comparison=comparison, batch_size=4)
    if monitor is not None:
        config["protocol"]["monitor"] = monitor
    if not validation:
        config["protocol"]["partition"] = "entire_train"
    write_json(path / "config.json", config)
    data = read_json(CONFIGS / f"opensarship_{arch}_corrected_campaign_example.json")
    data.update(
        training_config="config.json", seeds=list(seeds), max_epochs=epochs, workers=0
    )
    plan = path / "campaign-config.json"
    write_json(plan, data)
    return plan


@pytest.fixture
def plan(tmp_path):
    return configure(tmp_path / "config", "cnn", seeds=(44, 42, 43))


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"schema_version": 1}, "schema_version"),
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": True}, "schema_version"),
        ({"seeds": [42, 42]}, "unique"),
        ({"seeds": []}, "nonempty"),
        ({"seeds": [False]}, "integers"),
        ({"seeds": [-1]}, "integers"),
        ({"seeds": [2**32]}, "integers"),
        ({"test": True}, "requires exactly"),
        ({"sequential": False}, "must be true"),
        ({"training_only": False}, "must be true"),
        ({"fresh_initialization": 1}, "must be true"),
        ({"training_config": "../config.json"}, "within"),
        ({"device": "auto"}, "explicit"),
        ({"device": "cuda"}, "explicit"),
        ({"device": "cuda:-1"}, "cuda:N"),
        ({"workers": True}, "integer"),
        ({"deterministic": 1}, "boolean"),
        ({"cache_samples": "yes"}, "boolean"),
        ({"max_epochs": 0}, "integer"),
        ({"max_epochs": False}, "integer"),
    ],
)
def test_reject_invalid_campaign(plan, changes, match):
    write_json(plan, {**read_json(plan), **changes})
    with pytest.raises(ValueError, match=match):
        corrected.load_campaign(plan)


def test_config_separation_and_duplicate_keys(plan):
    with pytest.raises(ValueError, match="schema_version"):
        shared.load_campaign(plan)
    campaign = read_json(plan)
    write_json(plan, {**campaign, "schema_version": 1, "max_epochs": 1})
    with pytest.raises(TypeError, match="Corrected configuration"):
        shared.load_campaign(plan)
    write_json(plan, campaign)
    training = plan.with_name("config.json")
    training.write_bytes((CONFIGS / "opensarship_cnn.json").read_bytes())
    with pytest.raises(TypeError, match="require configuration schema version 2"):
        corrected.load_campaign(plan)
    plan.write_text(
        plan.read_text(encoding="utf-8").replace(
            '"workers": 0', '"workers": 0, "workers": 1'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        corrected.load_campaign(plan)


def test_effective_override_and_config_only_dry_run(
    plan, tmp_path, monkeypatch, capsys
):
    bundle, output = tmp_path / "missing", tmp_path / "also-missing"
    write_json(
        plan,
        {
            **read_json(plan),
            "max_epochs": 3,
            "device": "cuda:2",
            "workers": 2,
            "deterministic": False,
            "cache_samples": False,
        },
    )
    monkeypatch.setattr(shared.subprocess, "run", unexpected)
    monkeypatch.setattr(corrected, "make_dataset", unexpected)
    campaign = corrected.load_campaign(plan)
    config = read_json(plan.with_name("config.json"))
    assert campaign.seeds == (44, 42, 43)
    for seed in campaign.seeds:
        run = output / shared._attempt_paths(seed, 1)
        expected = {
            **config,
            "protocol": {**config["protocol"], "max_epochs": 3},
            "execution": {
                **config["execution"],
                "seed": seed,
                "output_dir": str(run),
                "device": "cuda:2",
                "workers": 2,
                "deterministic": False,
                "cache_samples": False,
            },
        }
        assert json.dumps(
            asdict(campaign.effective_config(seed, run)), sort_keys=True
        ) == json.dumps(expected, sort_keys=True)
    assert (
        corrected.main(
            [
                "--config",
                str(plan),
                "--bundle-root",
                str(bundle),
                "--output-dir",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    note, *commands = capsys.readouterr().out.splitlines()
    assert "provenance were not verified" in note
    assert [line.split("--seed ")[1].split()[0] for line in commands] == [
        "44",
        "42",
        "43",
    ]
    assert all(
        "sar_classification.train_corrected" in line
        and "attempt-001" in line
        and "--no-deterministic --no-cache-samples" in line
        for line in commands
    )
    assert not bundle.exists() and not output.exists()


@pytest.mark.parametrize(
    "arch,policy,comparison,monitor,weighted",
    [
        ("cnn", COMPLETE, "non_strict", "training_loss", False),
        ("cnn", COMPLETE, "strict", "training_loss", False),
        ("cnn", COMPLETE, "strict", "validation_loss", False),
        ("cnn", COMPLETE, "strict", "validation_loss", True),
        ("cnn_lstm", CARRY, "non_strict", "training_loss", False),
        ("cnn_lstm", CARRY, "strict", "training_loss", False),
        ("cnn_lstm", SKIP, "strict", "training_loss", False),
        ("cnn_lstm", COMPLETE, "strict", "training_loss", False),
        ("cnn_lstm", COMPLETE, "strict", "validation_loss", False),
        ("cnn_lstm", COMPLETE, "strict", "validation_loss", True),
    ],
)
def test_ablation_arm_settings_are_representable(
    tmp_path, arch, policy, comparison, monitor, weighted
):
    plan = configure(
        tmp_path / "plan",
        arch,
        policy=policy,
        comparison=comparison,
        monitor=monitor,
        weighted=weighted,
        seeds=(42, 43, 44),
    )
    path = plan.with_name("config.json")
    data = read_json(path)
    published = read_json(CONFIGS / f"opensarship_{arch}_corrected_example.json")
    if arch == "cnn" and monitor == "training_loss":
        data["policies"]["train"]["accuracy_arithmetic"] = "historical_float32"
    write_json(path, {**data, "model": published["model"]})
    config = corrected.load_campaign(plan).config
    assert config.protocol.partition == "train"
    assert config.protocol.validation_partition == "validation"
    assert config.protocol.monitor == monitor
    assert config.protocol.checkpoint_comparison == comparison
    assert config.protocol.min_delta == 0
    assert config.execution.dtype == "float32"
    assert config.execution_policy("validation") == COMPLETE
    assert (config.loss.exponent == 0.4) is weighted


@pytest.mark.parametrize(
    "field",
    [
        "weighted_skip",
        "validation_carry",
        "entire_train_overlap",
        "validation_without_partition",
        "shuffle_carry",
    ],
)
def test_reject_invalid_fitting_policies(tmp_path, field):
    plan = configure(tmp_path / "plan", "cnn_lstm")
    path = plan.with_name("config.json")
    config = read_json(path)
    if field == "weighted_skip":
        config["policies"]["train"] = asdict(SKIP)
        config["loss"] = asdict(WEIGHTED)
    elif field == "validation_carry":
        config["policies"]["validation"] = {
            **asdict(CARRY),
            "batch_tail": "pad_then_slice",
        }
    elif field == "entire_train_overlap":
        config["protocol"]["partition"] = "entire_train"
    elif field == "validation_without_partition":
        config["protocol"]["validation_partition"] = None
    else:
        config["policies"]["train"] = asdict(CARRY)
        config["protocol"]["shuffle"] = True
    write_json(path, config)
    with pytest.raises(ValueError):
        corrected.load_campaign(plan)


def make_inputs(root, *, inventory=True):
    bundle = root / "bundle"
    dataset, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    train, _ = write_partition(dataset, archive, "train", (2, 3, 4), pixels=True)
    validation, _ = write_partition(
        dataset, archive, "validation", (1, 2, 2), pixels=True
    )
    _manifest(archive, "entire_train").write_text(
        ",".join(train + validation), encoding="utf-8"
    )
    if inventory:
        entries = [
            {
                "path": path.relative_to(bundle).as_posix(),
                "kind": {".txt": "manifest", ".xml": "xml", ".tif": "tiff"}[
                    path.suffix
                ],
                "bytes": path.stat().st_size,
                "sha256": fingerprint(path),
            }
            for path in sorted(bundle.rglob("*"))
            if path.is_file()
        ]
        # The unused inventory entry deliberately has no corresponding file.
        entries.append(
            {
                "path": _manifest(archive, "test").relative_to(bundle).as_posix(),
                "kind": "manifest",
                "bytes": 1,
                "sha256": "0" * 64,
            }
        )
        write_json(bundle / "inventory.json", {"files": entries})
    return bundle


def synthetic_environment(monkeypatch, root):
    hook = root / "hook"
    hook.mkdir()
    # Fitting uses the real child module. Only Git discovery and forbidden path
    # access are intercepted in the isolated Python process.
    (hook / "sitecustomize.py").write_text(
        """
import os
import subprocess
import sys

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0]).replace(chr(92), '/').lower()
        if path.endswith('/test_split.txt') or '/test-only/' in path:
            raise AssertionError(f'Forbidden test input: {path}')

def run(command, *args, **kwargs):
    if isinstance(command, list) and command and command[0] == 'git':
        if command[3] == 'rev-parse':
            return subprocess.CompletedProcess(command, 0, 'a' * 40 + '\\n', '')
        if command[3] == 'status':
            return subprocess.CompletedProcess(command, 0, '', '')
    return original_run(command, *args, **kwargs)

original_run = subprocess.run
subprocess.run = run
sys.addaudithook(guard)
""",
        encoding="utf-8",
    )
    src = str(CONFIGS.parent / "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(hook), src]))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    monkeypatch.delenv("SAR_DGX_IMAGE_ID", raising=False)
    monkeypatch.setattr(shared, "_git_record", lambda: GIT.copy())
    monkeypatch.setattr(shared, "_check_locations", lambda *_: None)
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name.lower() != "test_split.txt" and "test-only" not in path.parts
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp("corrected")
    with pytest.MonkeyPatch.context() as mp:
        synthetic_environment(mp, root)
        bundle = make_inputs(root)
        trials = {}
        for name, arch, options in (
            ("unweighted", "cnn", {"seeds": (42, 43)}),
            ("weighted", "cnn_lstm", {"weighted": True, "dtype": "float64"}),
            (
                "carry",
                "cnn_lstm",
                {
                    "monitor": "training_loss",
                    "policy": CARRY,
                    "comparison": "non_strict",
                },
            ),
            ("training-only", "cnn", {"validation": False}),
        ):
            plan = configure(root / f"{name}-plan", arch, **options)
            output = root / name
            campaign = corrected.load_campaign(plan)
            assert corrected.run_campaign(campaign, bundle, output) == 0
            trials[name] = SimpleNamespace(
                root=output, bundle=bundle, campaign=campaign
            )
        trial = trials["unweighted"]
        status_before = read_json(trial.root / "status.json")
        mp.setattr(shared, "_run_training", unexpected)
        assert corrected.run_campaign(trial.campaign, bundle, trial.root) == 0
        assert read_json(trial.root / "status.json")["runs"] == status_before["runs"]
    return trials


def fingerprints(root):
    return {
        path.relative_to(root).as_posix(): fingerprint(path)
        for path in root.rglob("*")
        if path.is_file()
    }


def test_actual_multiseed_campaign_and_offline_aggregate(
    completed, tmp_path, monkeypatch
):
    trial = completed["unweighted"]
    frozen = read_json(trial.root / "campaign.json")
    status = read_json(trial.root / "status.json")
    assert [
        frozen[key]
        for key in (
            "schema_version",
            "experiment_schema_version",
            "run_artifact_schema_version",
        )
    ] == [3, 2, 1]
    assert frozen["seeds"] == status["completed_seeds"] == [42, 43]
    assert frozen["provenance"]["git"] == GIT
    assert frozen["provenance"]["inputs"]["fitting"]["class_counts"] == [2, 3, 4]
    assert frozen["provenance"]["inputs"]["validation"]["class_counts"] == [1, 2, 2]
    assert frozen["provenance"]["dataset_inventory_sha256"] == fingerprint(
        trial.bundle / "inventory.json"
    )
    assert all(
        "test" not in name and "entire_train" not in name
        for name in frozen["provenance"]["input_files"]
    )

    attempts = [status["runs"][str(seed)][0] for seed in frozen["seeds"]]
    assert (
        attempts[0]["artifact_sha256"]["best_model.pt"]
        != attempts[1]["artifact_sha256"]["best_model.pt"]
    )
    for seed, attempt in zip(frozen["seeds"], attempts, strict=True):
        assert attempt["returncode"] == 0 and attempt["attempt"] == 1
        assert attempt["effective_config"]["execution"]["seed"] == seed
        assert attempt["selected_checkpoint"]["monitor"] == "validation_loss"
        assert attempt["completed_epochs"] == 2
        assert attempt["selected_validation"]["processed_samples"] == 5
        assert attempt["environment"]["inputs"]["validation"]["loader_seed"] == seed + 1
        run = trial.root / attempt["run_dir"]
        assert read_json(run / "resolved_loss.json")["execution_weights"] == [1.0] * 3
        state = torch.random.get_rng_state()
        validate_corrected_run(run, trial.campaign.config, seed, frozen["provenance"])
        assert torch.equal(torch.random.get_rng_state(), state)

    # Analyze a detached copy with the frozen original output paths preserved.
    detached = tmp_path / "copied-campaign"
    shutil.copytree(trial.root, detached)
    before = fingerprints(detached)
    original_open = Path.open

    def forbid_data(path, *args, **kwargs):
        assert not path.is_relative_to(trial.bundle)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", forbid_data)
    monkeypatch.setattr(torch, "load", unexpected)
    monkeypatch.setattr(corrected, "make_dataset", unexpected)
    monkeypatch.setattr(torch.cuda, "is_available", unexpected)
    output = tmp_path / "analysis"
    stats = analysis.analyze(detached, output)
    assert fingerprints(detached) == before
    rows = read_json(output / "per_run.json")["runs"]
    assert [row["seed"] for row in rows] == [42, 43]
    a, b = (row["validation_unweighted_cross_entropy"] for row in rows)
    metric = stats["run_metrics"]["validation_unweighted_cross_entropy"]
    assert metric["n"] == 2
    assert metric["mean"] == (a + b) / 2
    assert metric["sample_sd"] == pytest.approx(abs(a - b) / 2**0.5)
    provenance = read_json(output / "provenance.json")
    assert provenance["checkpoint_validation"] == "metadata_and_sha256"
    assert provenance["campaign_specification_sha256"] == fingerprint(
        trial.root / "campaign.json"
    )
    assert (
        provenance["completed_attempts"][1]["artifact_sha256"]
        == attempts[1]["artifact_sha256"]
    )
    with pytest.raises(FileExistsError):
        analysis.analyze(detached, output)
    with pytest.raises(ValueError, match="read-only"):
        analysis.analyze(detached, detached / "analysis")


def test_weighted_carry_and_training_only_synthetic_campaigns(completed, tmp_path):
    def attempt(name):
        trial = completed[name]
        record = read_json(trial.root / "status.json")["runs"]["42"][0]
        return trial.root / record["run_dir"], record

    run, record = attempt("weighted")
    loss = read_json(run / "resolved_loss.json")
    raw = [2**0.4, (4 / 3) ** 0.4, 1]
    norm = (2 * raw[0] + 3 * raw[1] + 4) / 9
    assert loss["raw_weights"] == pytest.approx(raw)
    assert loss["execution_weights"] == pytest.approx(
        [w / norm for w in raw], rel=1e-15
    )
    assert loss["criterion"] == "sample_mean_weighted_cross_entropy"
    assert loss["execution_dtype"] == "float64"
    assert record["selected_validation"]["processed_samples"] == 5

    run, record = attempt("carry")
    for row in read_csv(run / "history.csv"):
        assert (row["expected_samples"], row["processed_samples"]) == ("9", "8")
        assert (row["objective_denominator"], row["unweighted_ce_denominator"]) == (
            "9",
            "8",
        )
        assert (
            float(row["train_accuracy_pct"])
            == 100 * int(row["correct_predictions"]) / 8
        )
    assert record["selected_checkpoint"]["monitor"] == "training_loss"
    assert record["selected_validation"]["processed_samples"] == 5

    for name in ("weighted", "training-only"):
        stats = analysis.analyze(completed[name].root, tmp_path / name)
        metric = stats["run_metrics"]["validation_accuracy_pct"]
        assert metric["n"] == (1 if name == "weighted" else 0)
        assert metric["sample_sd"] is None
    row = read_json(tmp_path / "training-only" / "per_run.json")["runs"][0]
    assert row["validation_per_class"] is row["validation_seconds"] is None
    run, record = attempt("training-only")
    assert not (run / "validation").exists()
    assert record["environment"]["inputs"]["fitting"]["partition"] == "entire_train"
    assert record["environment"]["inputs"]["validation"] is None


@pytest.mark.parametrize(
    "case", ["nonzero", "no-artifacts", "exception", "interrupted", "abrupt"]
)
def test_incomplete_failure_and_retry(tmp_path, case, monkeypatch, completed):
    synthetic_environment(monkeypatch, tmp_path)
    observed_runtime = read_json(completed["unweighted"].root / "campaign.json")[
        "provenance"
    ]["environment"]
    monkeypatch.setattr(corrected, "_runtime", lambda *_: observed_runtime)
    bundle = make_inputs(tmp_path, inventory=False)
    config = corrected.load_campaign(configure(tmp_path / "plan", "cnn", epochs=1))
    root = tmp_path / "campaign"
    real_training = shared._run_training

    def fail(command, stdout, stderr, lock):
        run = Path(command[command.index("--output-dir") + 1])
        run.mkdir(parents=True)
        (run / "evidence.txt").write_text(case, encoding="utf-8")
        stdout.write(case.encode())
        if case == "exception":
            raise OSError("child could not be started")
        if case == "interrupted":
            raise KeyboardInterrupt("interrupted")
        return 23 if case == "nonzero" else 0

    monkeypatch.setattr(shared, "_run_training", fail)
    expected = {"nonzero": 23, "interrupted": 130}.get(case, 1)
    assert corrected.run_campaign(config, bundle, root) == expected
    status_path = root / "status.json"
    status = read_json(status_path)
    record = status["runs"]["42"][0]
    assert record["status"] == ("interrupted" if case == "interrupted" else "failed")
    run, stdout = root / record["run_dir"], root / record["stdout"]
    old_run = fingerprints(run)
    if case == "abrupt":
        record["status"] = "running"
        write_json(status_path, status)
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.analyze(root, tmp_path / "not-written")
    with pytest.raises(ValueError, match="--retry-incomplete 42"):
        corrected.run_campaign(config, bundle, root)
    if case == "nonzero":
        monkeypatch.setattr(shared, "_run_training", real_training)
        assert corrected.run_campaign(config, bundle, root, retry=42) == 0
    elif case == "abrupt":
        assert corrected.run_campaign(config, bundle, root, retry=42) == 1
    else:
        return
    attempts = read_json(status_path)["runs"]["42"]
    assert [record["attempt"] for record in attempts] == [1, 2]
    if case == "abrupt":
        assert attempts[0]["status"] == "interrupted"
        assert "recovery_detected_at" in attempts[0]
    else:
        assert (
            read_json(root / "campaign.json")["provenance"]["dataset_inventory_sha256"]
            is None
        )
        assert attempts[1]["status"] == "completed"
    assert fingerprints(run) == old_run and stdout.read_bytes() == case.encode()


@pytest.mark.parametrize(
    "change",
    ["revision", "config", "image", "runtime", "manifest", "xml", "tiff", "inventory"],
)
def test_frozen_provenance_rejects_changes(completed, tmp_path, monkeypatch, change):
    trial = completed["unweighted"]
    root, bundle = tmp_path / "campaign", tmp_path / "bundle"
    shutil.copytree(trial.root, root)
    shutil.copytree(trial.bundle, bundle)
    campaign = trial.campaign
    frozen = read_json(root / "campaign.json")
    # A fingerprinted fixture copy retains its original identity unless adjusted to
    # the synthetic test roots. The adjustment is made once before the mutation.
    synthetic_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(
        corrected, "_runtime", lambda *_: frozen["provenance"]["environment"]
    )
    frozen["campaign_directory"] = str(root)
    original = corrected._provenance(campaign, bundle)
    frozen["provenance"] = {
        **original,
        "environment": frozen["provenance"]["environment"],
    }
    write_json(root / "campaign.json", frozen)
    before = fingerprint(root / "campaign.json")
    if change == "revision":
        monkeypatch.setattr(shared, "_git_record", lambda: {**GIT, "commit": "b" * 40})
    elif change == "config":
        copied = tmp_path / "plan"
        shutil.copytree(campaign.path.parent, copied)
        path = copied / campaign.path.name
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        campaign = corrected.load_campaign(path)
    elif change == "image":
        monkeypatch.setenv("SAR_DGX_IMAGE_ID", "sha256:" + "b" * 64)
    elif change == "runtime":
        first = frozen["provenance"]["environment"]
        monkeypatch.setattr(
            corrected, "_runtime", lambda *_: {**first, "cpu_threads": 7}
        )
    else:
        path = {
            "inventory": bundle / "inventory.json",
            "manifest": _manifest(bundle / "historical_archive", "train"),
            "xml": bundle / "OpenSARShip/train/Ship.xml",
            "tiff": bundle / "OpenSARShip/train/Patch_Cal/ship_x0_y0.tif",
        }[change]
        path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(shared, "_run_training", unexpected)
    with pytest.raises(ValueError, match="(?:Frozen campaign|bundle inventory)"):
        corrected.run_campaign(campaign, bundle, root)
    assert fingerprint(root / "campaign.json") == before


def test_lock_output_protection_and_normalized_overlap(tmp_path, monkeypatch):
    bundle = make_inputs(tmp_path, inventory=False)
    plan = configure(tmp_path / "plan", "cnn")
    campaign = corrected.load_campaign(plan)
    with pytest.raises(ValueError, match="outside the read-only"):
        corrected.run_campaign(campaign, bundle, bundle / "output")
    with pytest.raises(ValueError, match="Git-tracked"):
        corrected.run_campaign(campaign, bundle, tmp_path / "untracked")
    synthetic_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(corrected, "_runtime", lambda *_: {})
    root = tmp_path / "campaign"
    root.mkdir()
    with (
        campaign_lock(root / ".campaign.lock"),
        pytest.raises(ValueError, match="already active"),
    ):
        corrected.run_campaign(campaign, bundle, root)
    assert not (root / "campaign.json").exists()
    (root / "foreign.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="no specification"):
        corrected.run_campaign(campaign, bundle, root)
    assert (root / "foreign.txt").read_text(encoding="utf-8") == "keep"
    archive = bundle / "historical_archive"
    manifest = _manifest(archive, "validation")
    manifest.write_text(
        "train/./Patch_Cal/ship_x0_y0.tif," + manifest.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        corrected.run_campaign(campaign, bundle, tmp_path / "overlap")


def rewrite_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerows(rows)


def csv_data(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


def rebind_summary(run, *names):
    path = run / "summary.json"
    summary = read_json(path)
    for name in names:
        summary["artifact_sha256"][name] = fingerprint(run / name)
    write_json(path, summary)


@pytest.mark.parametrize(
    "filename,field,value,match",
    [
        ("resolved_loss.json", "class_counts", [3, 2, 4], "frozen fitting"),
        (
            "resolved_loss.json",
            "class_order",
            ["Bulk Carrier", "Cargo", "Container Ship"],
            "frozen fitting",
        ),
        ("resolved_loss.json", "raw_weights", [1.1, 1.2, 0.9], "raw_weights"),
        (
            "resolved_loss.json",
            "normalized_weights",
            [1.1, 1.2, 0.9],
            "normalized_weights",
        ),
        ("resolved_loss.json", "execution_weights", [1.1, 1.2, 0.9], "execution-dtype"),
        ("resolved_loss.json", "criterion", "unweighted_cross_entropy", "criterion"),
        ("resolved_loss.json", "execution_dtype", "float32", "frozen fitting"),
        ("environment.json", "cpu_threads", True, "environment or input"),
        ("summary.json", "parameter_count", True, "parameter count"),
        ("summary.json", "total_fitting_seconds", 0, "wall time"),
        ("validation/evaluation.json", "phase", "test", "validation metadata"),
        (
            "validation/evaluation.json",
            "artifact_schema_version",
            True,
            "validation metadata",
        ),
    ],
)
def test_semantic_json_tampering(completed, tmp_path, filename, field, value, match):
    trial = completed["weighted"]
    source = trial.root / shared._attempt_paths(42, 1)
    run = tmp_path / "run"
    shutil.copytree(source, run)
    path = run / filename
    write_json(path, {**read_json(path), field: value})
    if filename != "summary.json":
        rebind_summary(run, filename)
    frozen = read_json(trial.root / "campaign.json")
    with pytest.raises(ValueError, match=match):
        validate_corrected_run(
            run,
            trial.campaign.config,
            42,
            frozen["provenance"],
            tensors=False,
            expected_output=source,
        )


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("epoch", "3", "replay mismatch for epoch"),
        ("expected_samples", "8", "expected_samples"),
        ("processed_samples", "9", "processed_samples"),
        ("objective_denominator", "8", "objective_denominator"),
        ("unweighted_ce_denominator", "9", "unweighted_ce_denominator"),
        ("objective_numerator", "1234", "optimization objective"),
        ("unweighted_ce_numerator", "1234", "unweighted training CE"),
        ("correct_predictions", "9", "correct count"),
        ("train_accuracy_pct", "5.123", "training accuracy"),
        ("learning_rate", "0.2", "learning rate"),
        ("lr_reduced", "True", "lr_reduced"),
        ("checkpoint_updated", "False", "checkpoint_updated"),
        ("patience_reference_loss", "0", "patience_reference"),
        ("stale_after", "2", "stale_after"),
        ("run_stop_reason", "early_stopping", "stopping reason"),
        ("training_seconds", "nan", "CSV number"),
        ("epoch_seconds", "-1", "CSV number"),
        ("validation_ce", "", "could not convert"),
    ],
)
def test_semantic_history_tampering(completed, tmp_path, field, value, match):
    trial = completed["carry"]
    source = trial.root / shared._attempt_paths(42, 1)
    run = tmp_path / "run"
    shutil.copytree(source, run)
    path = run / "history.csv"
    header, *rows = csv_data(path)
    rows[0][header.index(field)] = value
    rewrite_csv(path, [header, *rows])
    rebind_summary(run, "history.csv")
    with pytest.raises(ValueError, match=match):
        validate_corrected_run(
            run,
            trial.campaign.config,
            42,
            read_json(trial.root / "campaign.json")["provenance"],
            tensors=False,
            expected_output=source,
        )


@pytest.mark.parametrize(
    "change,match",
    [
        ("missing", "Missing validation history"),
        ("extra", "Invalid validation history epoch"),
        ("matrix", "Invalid validation confusion matrix"),
        ("counts", "Incorrect validation class supports"),
        ("recall", "Inconsistent Cargo recall"),
        ("zero-instead-of-null", "must be null"),
        ("ce", "Selected-checkpoint validation CE"),
        ("selected-epoch-matrix", "selected|epoch"),
        ("order", "identifiers, labels or order"),
        ("identifier", "identifiers, labels or order"),
        ("label", "identifiers, labels or order"),
        ("class-index", "class index"),
    ],
)
def test_semantic_validation_tampering(completed, tmp_path, change, match):
    trial = completed["unweighted"]
    source = trial.root / shared._attempt_paths(42, 1)
    run = tmp_path / "run"
    shutil.copytree(source, run)
    history = run / "validation_history.jsonl"
    scoring = run / "validation/evaluation.json"
    slices = [
        json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()
    ]
    report = read_json(scoring)
    if change in {
        "missing",
        "extra",
        "matrix",
        "counts",
        "recall",
        "zero-instead-of-null",
    }:
        if change == "missing":
            slices.pop()
        elif change == "extra":
            slices.append({**slices[-1], "epoch": len(slices) + 1})
        elif change == "matrix":
            slices[0]["confusion_matrix"][0][0] = True
        elif change == "counts":
            slices[0]["confusion_matrix"][0][0] += 1
        elif change == "recall":
            row = slices[0]["per_class"]["Cargo"]
            row["recall"] = 0.5
        else:
            row = next(
                row
                for row in slices[0]["per_class"].values()
                if row["precision"] is None
            )
            row["precision"] = 0.0
        history.write_text(
            "".join(json.dumps(row) + "\n" for row in slices), encoding="utf-8"
        )
        rebind_summary(run, "validation_history.jsonl")
    elif change == "ce":
        report["cross_entropy_numerator"] += report["cross_entropy_denominator"]
        report["unweighted_cross_entropy"] = (
            report["cross_entropy_numerator"] / report["cross_entropy_denominator"]
        )
        write_json(scoring, report)
        rebind_summary(run, "validation/evaluation.json")
    else:
        path = run / "validation/predictions.csv"
        header, *rows = csv_data(path)
        if change == "order":
            rows.reverse()
        elif change == "identifier":
            rows[0][0] = "validation/Patch_Cal/ship_x456_y0.tif"
        elif change == "label":
            rows[0][1] = str((int(rows[0][1]) + 1) % 3)
        elif change == "selected-epoch-matrix":
            # Replace the selected results with internally consistent, perfect
            # predictions. Only the comparison against the selected epoch fails.
            for row in rows:
                row[2] = row[1]
            supports = [1, 2, 2]
            report["confusion_matrix"] = [
                [n if i == j else 0 for j in range(3)] for i, n in enumerate(supports)
            ]
            report.update(
                correct_predictions=5,
                accuracy_pct=100.0,
                macro_f1=1.0,
                balanced_accuracy=1.0,
            )
            for row in report["per_class"].values():
                row.update(correct=row["support"], precision=1.0, recall=1.0, f1=1.0)
        else:
            rows[0][2] = "3"
        rewrite_csv(path, [header, *rows])
        report["predictions_sha256"] = fingerprint(path)
        write_json(scoring, report)
        rebind_summary(run, "validation/evaluation.json", "validation/predictions.csv")
    with pytest.raises(ValueError, match=match):
        validate_corrected_run(
            run,
            trial.campaign.config,
            42,
            read_json(trial.root / "campaign.json")["provenance"],
            tensors=False,
            expected_output=source,
        )


@pytest.mark.parametrize("change", ["missing-key", "dtype", "shape", "nonfinite"])
def test_checkpoint_tensors_rejected_even_with_rebound_hash(
    completed, tmp_path, change
):
    trial = completed["weighted"]
    source = trial.root / shared._attempt_paths(42, 1)
    run = tmp_path / "run"
    shutil.copytree(source, run)
    path = run / "best_model.pt"
    state = torch.load(path, weights_only=True)
    key = next(iter(state))
    if change == "missing-key":
        del state[key]
    elif change == "dtype":
        state[key] = state[key].float()
    elif change == "shape":
        state[key] = state[key].flatten()
    else:
        state[key].fill_(float("inf"))
    torch.save(state, path)
    summary_path = run / "summary.json"
    summary = read_json(summary_path)
    summary["selected_checkpoint"]["sha256"] = fingerprint(path)
    report_path = run / "validation/evaluation.json"
    write_json(
        report_path,
        {
            **read_json(report_path),
            "selected_checkpoint": summary["selected_checkpoint"],
        },
    )
    write_json(summary_path, summary)
    rebind_summary(run, "best_model.pt", "validation/evaluation.json")
    provenance = read_json(trial.root / "campaign.json")["provenance"]
    validate_corrected_run(
        run,
        trial.campaign.config,
        42,
        provenance,
        tensors=False,
        expected_output=source,
    )
    with pytest.raises(ValueError, match="[Cc]heckpoint"):
        validate_corrected_run(
            run, trial.campaign.config, 42, provenance, expected_output=source
        )


def test_cannot_skip_or_retry_completed_corruption(completed, tmp_path, monkeypatch):
    trial = completed["unweighted"]
    synthetic_environment(monkeypatch, tmp_path)
    frozen = read_json(trial.root / "campaign.json")
    monkeypatch.setattr(
        corrected, "_runtime", lambda *_: frozen["provenance"]["environment"]
    )
    monkeypatch.setattr(shared, "_run_training", unexpected)
    path = trial.root / shared._attempt_paths(42, 1) / "best_model.pt"
    status = trial.root / "status.json"
    original, original_status = path.read_bytes(), status.read_bytes()
    try:
        path.write_bytes(original + b"corruption")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            analysis.analyze(trial.root, tmp_path / "analysis")
        with pytest.raises(ValueError, match="completed-run validation failed"):
            corrected.run_campaign(trial.campaign, trial.bundle, trial.root, retry=42)
        blocked = read_json(status)
        assert blocked["status"] == "blocked" and blocked["invalid_seed"] == 42
        assert len(blocked["runs"]["42"]) == 1
        assert blocked["runs"]["42"][0]["status"] == "completed"
        assert path.read_bytes() == original + b"corruption"
    finally:
        path.write_bytes(original)
        status.write_bytes(original_status)


@pytest.mark.parametrize(
    "comparison,delta,losses,decisions",
    [
        (
            "non_strict",
            0,
            [1.0, 1.0, 1.0],
            [
                (1, 1.0, 1.0, 0, 0, True, True, False, False),
                (2, 1.0, 1.0, 0, 0, True, True, False, False),
                (3, 1.0, 1.0, 0, 0, True, True, False, False),
            ],
        ),
        (
            "strict",
            0,
            [1.0, 1.0, 1.0],
            [
                (1, 1.0, 1.0, 0, 0, True, True, False, False),
                (1, 1.0, 1.0, 0, 1, False, False, False, False),
                (1, 1.0, 1.0, 1, 2, False, False, True, True),
            ],
        ),
        (
            "strict",
            0.25,
            [1.0, 0.875, 0.75],
            [
                (1, 1.0, 1.0, 0, 0, True, True, False, False),
                (2, 0.875, 1.0, 0, 1, True, False, False, False),
                (3, 0.75, 1.0, 1, 2, True, False, True, True),
            ],
        ),
        (
            "strict",
            0.25,
            [1.0, 0.875, 0.625, 0.625],
            [
                (1, 1.0, 1.0, 0, 0, True, True, False, False),
                (2, 0.875, 1.0, 0, 1, True, False, False, False),
                (3, 0.625, 0.625, 1, 0, True, True, True, False),
                (3, 0.625, 0.625, 0, 1, False, False, False, False),
            ],
        ),
    ],
)
def test_controller_replay_independent_history_and_float32_accuracy(
    tmp_path, comparison, delta, losses, decisions
):
    plan = configure(
        tmp_path / "plan",
        "cnn_lstm",
        policy=CARRY,
        monitor="training_loss",
        comparison=comparison,
        validation=False,
        epochs=len(losses),
    )
    path = plan.with_name("config.json")
    model = read_json(path)
    model["protocol"].update(
        min_delta=delta,
        lr_patience=1,
        stop_patience=2,
        learning_rate=0.125,
        lr_factor=0.5,
        batch_size=7,
    )
    write_json(path, model)
    config = corrected.load_campaign(plan).config
    tail = decisions[-1]
    reason = "early_stopping" if tail[-1] else "max_epochs"
    rows = [HISTORY_FIELDS]
    lr = 0.125
    for epoch, (loss, decision) in enumerate(zip(losses, decisions, strict=True), 1):
        (
            best,
            best_loss,
            patience,
            stale_before,
            stale_after,
            update,
            reset,
            reduced,
            stop,
        ) = decision
        if reduced:
            lr = 0.0625
        # These binary fractions and the binary32 value of 300/7 are known exactly.
        row = {
            "epoch": epoch,
            "optimization_objective": loss,
            "objective_numerator": loss * 9,
            "objective_denominator": 9,
            "unweighted_training_ce": loss * 9 / 7,
            "unweighted_ce_numerator": loss * 9,
            "unweighted_ce_denominator": 7,
            "processed_samples": 7,
            "expected_samples": 9,
            "correct_predictions": 3,
            "train_accuracy_pct": 42.85714340209961,
            "monitor": "training_loss",
            "monitored_loss": loss,
            "learning_rate": lr,
            "best_epoch": best,
            "best_loss": best_loss,
            "patience_reference_loss": patience,
            "stale_before": stale_before,
            "stale_after": stale_after,
            "checkpoint_updated": update,
            "patience_reset": reset,
            "lr_reduced": reduced,
            "should_stop": stop,
            "run_stop_reason": reason if epoch == len(losses) else "",
            "training_seconds": 0.125,
            "epoch_seconds": 0.25,
        }
        rows.append([row.get(field, "") for field in HISTORY_FIELDS])
    history = tmp_path / "history.csv"
    rewrite_csv(history, rows)
    summary = {
        "completed_epochs": len(losses),
        "stopping_reason": reason,
        "selected_checkpoint": {"epoch": tail[0], "monitor_value": tail[1]},
        "training_seconds": len(losses) * 0.125,
        "epoch_validation_seconds": None,
    }
    assert validate_history(
        tmp_path, config, summary, {"samples": 9}, None, [1, 1, 1]
    ) == (None, len(losses) * 0.25)
    rewrite_csv(history, [*rows, rows[-1]])
    with pytest.raises(ValueError, match="Extra history"):
        validate_history(tmp_path, config, summary, {"samples": 9}, None, [1, 1, 1])


def test_weighted_unit_path_and_float32_representation(completed):
    import struct
    from dataclasses import replace

    trial = completed["weighted"]
    run = trial.root / shared._attempt_paths(42, 1)
    specification = read_json(trial.root / "campaign.json")
    fitting = specification["provenance"]["inputs"]["fitting"]
    weight_record = read_json(run / "resolved_loss.json")
    inputs = weight_record["fitting_input"]
    config = trial.campaign.config
    config = replace(config, execution=replace(config.execution, dtype="float32"))
    canonical = weight_record["normalized_weights"]
    expected = [struct.unpack("f", struct.pack("f", weight))[0] for weight in canonical]
    record = {
        **weight_record,
        "execution_dtype": "float32",
        "execution_weights": expected,
    }
    assert _validate_loss(record, config, fitting, inputs) == expected
    with pytest.raises(ValueError, match="execution-dtype"):
        _validate_loss(
            {**record, "execution_weights": canonical}, config, fitting, inputs
        )
    config = replace(config, loss=replace(config.loss, exponent=0.0))
    units = [1.0] * 3
    record.update(
        exponent=0.0,
        raw_weights=units,
        normalized_weights=units,
        execution_weights=units,
        criterion="unweighted_cross_entropy",
    )
    assert _validate_loss(record, config, fitting, inputs) == units
