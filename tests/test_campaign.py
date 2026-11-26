"""Exercise campaign planning and artifact validation with stub trainers."""

import csv
import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sar_classification import campaign
from sar_classification._campaign_lock import campaign_lock
from sar_classification.data.manifests import HistoricalSplit
from sar_classification.training.checkpoint import save_checkpoint, write_json
from sar_classification.training.config import load_config
from sar_classification.training.control import LossControl

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def plan(tmp_path, request):
    path = tmp_path / "campaign config.json"
    training = tmp_path / "tiny model.json"
    name = getattr(request, "param", "opensarship_cnn")
    source = campaign.json_record(CONFIGS / f"{name}.json")
    source["model"].update(conv_channels=[2, 2, 2], kernel_sizes=[3, 3, 3])
    if source["model"]["architecture"] == "HybridCNNLSTM":
        source["model"].update(lstm_hidden_size=5, dense_hidden_size=8)
    else:
        source["model"]["hidden_dims"] = [4, 3]
    source["protocol"].update(max_epochs=2, lr_patience=1, stop_patience=2)
    write_json(training, source)
    data = campaign.json_record(CONFIGS / f"{name}_campaign.json")
    data.update(
        training_config=training.name, seeds=[42, 43, 44], device="cpu", max_epochs=2
    )
    write_json(path, data)
    return path, data


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seeds", [42, 42]),
        ("seeds", []),
        ("seeds", [False]),
        ("seeds", [1.0]),
        ("seeds", [-1]),
        ("seeds", [2**32]),
        ("max_epochs", 3),
        ("max_epochs", 2.0),
        ("workers", False),
        ("workers", -1),
        ("device", "gpu"),
        ("device", "auto"),
        ("device", "cuda"),
        ("deterministic", 1),
        ("cache_samples", "yes"),
        ("training_only", False),
        ("fresh_initialization", False),
        ("sequential", False),
        ("training_config", "../other.json"),
        ("schema_version", True),
    ],
)
def test_strict_configuration(plan, field, value):
    path, data = plan
    write_json(path, {**data, field: value})
    with pytest.raises(ValueError):
        campaign.load_campaign(path)


def test_unknown_and_duplicate_configuration_keys(plan):
    path, data = plan
    write_json(path, {**data, "test_evaluation": False})
    with pytest.raises(ValueError, match="requires exactly"):
        campaign.load_campaign(path)
    path.write_text(json.dumps(data).replace('"seeds":', '"seeds": [], "seeds":'))
    with pytest.raises(ValueError, match="Duplicate"):
        campaign.load_campaign(path)


@pytest.mark.parametrize("name", ["opensarship_cnn", "opensarship_cnn_lstm"])
def test_frozen_dry_run_prints_exact_training_commands(
    name, tmp_path, capsys, monkeypatch
):
    bundle, root = tmp_path / "missing bundle", tmp_path / "missing output"
    path = CONFIGS / f"{name}_campaign.json"
    training = CONFIGS / f"{name}.json"
    plan = campaign.load_campaign(path)
    single = load_config(training)
    assert plan.training_path == training
    assert plan.seeds == tuple(range(42, 57))
    assert plan.config == replace(
        single,
        execution=replace(
            single.execution,
            device="cuda:0",
            workers=0,
            deterministic=True,
            cache_samples=True,
        ),
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Dry run attempted to access inputs or launch a process")

    monkeypatch.setattr(campaign, "run_campaign", unexpected)
    monkeypatch.setattr(campaign, "read_opensarship_torch_partition", unexpected)
    monkeypatch.setattr(campaign.subprocess, "run", unexpected)
    assert (
        campaign.main(
            [
                "--config",
                str(path),
                "--bundle-root",
                str(bundle),
                "--output-dir",
                str(root),
                "--dry-run",
            ]
        )
        == 0
    )
    commands = [
        [
            sys.executable,
            "-m",
            "sar_classification.train",
            "--config",
            str(training),
            "--dataset-root",
            str(bundle / "OpenSARShip"),
            "--archive-root",
            str(bundle / "historical_archive"),
            "--output-dir",
            str(root / f"seed-{seed:04d}" / "attempt-001"),
            "--seed",
            str(seed),
            "--device",
            "cuda:0",
            "--workers",
            "0",
            "--max-epochs",
            "5000",
            "--deterministic",
            "--cache-samples",
        ]
        for seed in range(42, 57)
    ]
    quote = subprocess.list2cmdline if os.name == "nt" else shlex.join
    assert capsys.readouterr().out.splitlines() == [quote(args) for args in commands]
    assert not bundle.exists() and not root.exists()


@pytest.fixture
def trial(plan, tmp_path, monkeypatch):
    path, _ = plan
    bundle, root = tmp_path / "fake bundle", tmp_path / "results"
    archive = bundle / "historical_archive"
    split = (
        archive
        / "data"
        / HistoricalSplit.OPENSARSHIP_TORCH.value
        / "entire_train_split.txt"
    )
    split.parent.mkdir(parents=True)
    split.write_text(
        ",".join(f"scene/patch{i}.tif" for i in range(673)), encoding="utf-8"
    )
    (bundle / "OpenSARShip").mkdir()
    inventory = bundle / "inventory.json"
    write_json(inventory, {"synthetic": True})
    git = {"commit": "a" * 40, "dirty": False}
    runtime = {"device": "cpu", "dtype": "torch.float32"}
    monkeypatch.setattr(campaign, "_git_record", lambda: git.copy())
    monkeypatch.setattr(campaign, "_check_locations", lambda *args: None)
    monkeypatch.setattr(
        campaign,
        "_runtime",
        lambda cfg, provenance: {**runtime, "git": provenance["git"]},
    )
    monkeypatch.delenv("SAR_DGX_IMAGE_ID", raising=False)
    test = SimpleNamespace(
        bundle=bundle,
        root=root,
        path=path,
        git=git,
        runtime=runtime,
        inventory=inventory,
        split=split,
        calls=[],
        outcomes={},
    )

    def run():
        return campaign.load_campaign(path)

    def fake_training(command, stdout, stderr, lock):
        args = dict(zip(command[3:-2:2], command[4:-2:2], strict=True))
        seed = int(args["--seed"])
        output = Path(args["--output-dir"])
        assert command[1:3] == ["-m", "sar_classification.train"]
        assert command[-2:] == ["--deterministic", "--cache-samples"]
        assert not output.exists()
        assert campaign.json_record(root / "status.json")["status"] == "running"
        test.calls.append((seed, output))
        output.mkdir(parents=True, exist_ok=False)
        stdout.write(f"stdout {seed}".encode())
        stderr.write(f"stderr {seed}".encode())
        outcome = test.outcomes.get(seed)
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, int):
            return outcome
        config = run().config
        config = replace(
            config,
            execution=replace(config.execution, seed=seed, output_dir=str(output)),
        )
        _write_run(
            output, config, campaign.json_record(root / "campaign.json")["provenance"]
        )
        if outcome:
            outcome(output)
        return 0

    monkeypatch.setattr(campaign, "_run_training", fake_training)
    test.execute = lambda **kwargs: campaign.run_campaign(run(), bundle, root, **kwargs)
    test.status = lambda: campaign.json_record(root / "status.json")
    return test


def _write_run(path, config, provenance):
    write_json(path / "config.json", asdict(config))
    write_json(
        path / "environment.json",
        {**provenance["environment"], "input": provenance["input"]},
    )
    control = LossControl(
        config.protocol.lr_patience,
        config.protocol.lr_factor,
        config.protocol.stop_patience,
    )
    optimizer = SimpleNamespace(param_groups=[{"lr": config.protocol.learning_rate}])
    processed = 672 if config.model.architecture == "HybridCNNLSTM" else 673
    # Include a tied best loss to check the later epoch wins.
    rows = []
    for epoch in (1, 2):
        stale = control.stale_epochs
        reduced = control.begin_epoch(optimizer)
        updated = control.record(epoch, 1.0)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": 1.0,
                "train_accuracy_pct": 100,
                "processed_samples": processed,
                "correct": processed,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": 1,
                "training_seconds": epoch,
                "stale_before": stale,
                "lr_reduced": reduced,
                "checkpoint_updated": updated,
                "stale_after": control.stale_epochs,
                "best_epoch": control.best_epoch,
                "best_loss": control.best_loss,
            }
        )
    with (path / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    model = config.model.build()
    save_checkpoint(path / "best_model.pt", model)
    write_json(
        path / "summary.json",
        {
            "status": "completed",
            "seed": config.execution.seed,
            "completed_epochs": 2,
            "best_epoch": 2,
            "best_loss": 1.0,
            "final_train_loss": 1.0,
            "training_seconds": 2,
            "stopping_reason": "max_epochs",
            "parameter_count": sum(p.numel() for p in model.parameters()),
        },
    )


def test_training_completion_and_validated_skip(trial):
    assert trial.execute() == 0
    assert [seed for seed, _ in trial.calls] == [42, 43, 44]
    status = trial.status()
    assert status["status"] == "training_complete"
    assert status["completed_seeds"] == [42, 43, 44]
    spec_path = trial.root / "campaign.json"
    spec = spec_path.read_bytes()
    assert status["specification_sha256"] == campaign.fingerprint(spec_path)
    for seed, path in trial.calls:
        (record,) = status["runs"][str(seed)]
        assert record["attempt"] == 1 and record["returncode"] == 0
        assert record["run_dir"] == path.relative_to(trial.root).as_posix()
        assert record["best_epoch"] == 2 and record["stopping_reason"] == "max_epochs"
        assert record["environment"]["input"]["samples"] == 673
        assert len(record["artifact_sha256"]) == 5
        assert (trial.root / record["stdout"]).read_text() == f"stdout {seed}"
        assert (trial.root / record["stderr"]).read_text() == f"stderr {seed}"
    assert trial.execute() == 0 and len(trial.calls) == 3
    assert spec_path.read_bytes() == spec
    with pytest.raises(ValueError, match="existing failed or interrupted seed"):
        trial.execute(retry=42)


@pytest.mark.parametrize(
    "plan", ["opensarship_cnn", "opensarship_cnn_lstm"], indirect=True
)
def test_failure_requires_explicit_retry_and_preserves_logs(trial):
    trial.outcomes[43] = 17
    assert trial.execute() == 17
    assert [seed for seed, _ in trial.calls] == [42, 43]
    status = trial.status()
    (failed,) = status["runs"]["43"]
    assert status["status"] == failed["status"] == "failed"
    assert status["completed_seeds"] == [42]
    assert (
        failed["returncode"] == 17
        and failed["ended_at"]
        and failed["duration_seconds"] >= 0
    )
    assert (trial.root / failed["stderr"]).read_text() == "stderr 43"
    with pytest.raises(ValueError, match="retry-incomplete 43"):
        trial.execute()
    with pytest.raises(ValueError, match="existing failed or interrupted seed"):
        trial.execute(retry=44)
    del trial.outcomes[43]
    assert trial.execute(retry=43) == 0
    first, second = trial.status()["runs"]["43"]
    assert first == failed and second["attempt"] == 2
    assert (trial.root / first["run_dir"]).is_dir()
    assert (trial.root / first["stdout"]).read_text() == "stdout 43"
    assert (
        load_config(trial.root / second["run_dir"] / "config.json").execution.seed == 43
    )
    assert [seed for seed, _ in trial.calls] == [42, 43, 43, 44]


def test_interruption_records_exit_code_and_stops(trial):
    interrupted = KeyboardInterrupt()
    interrupted.returncode = -2
    trial.outcomes[42] = interrupted
    assert trial.execute() == 130
    status = trial.status()
    assert status["status"] == "interrupted"
    (attempt,) = status["runs"]["42"]
    assert attempt["returncode"] == -2
    assert not status["runs"]["43"]


@pytest.mark.parametrize(
    "plan", ["opensarship_cnn", "opensarship_cnn_lstm"], indirect=True
)
def test_abrupt_exit_requires_retry_for_stale_running_attempt(trial):
    trial.outcomes[42] = SystemExit(7)
    with pytest.raises(SystemExit):
        trial.execute()
    assert trial.status()["status"] == "running"
    with pytest.raises(ValueError, match="retry-incomplete 42"):
        trial.execute()
    (attempt,) = trial.status()["runs"]["42"]
    assert attempt["status"] == "interrupted" and attempt["recovery_detected_at"]
    assert attempt["returncode"] is None and attempt["ended_at"] is None
    del trial.outcomes[42]
    assert trial.execute(retry=42) == 0
    assert trial.status()["runs"]["42"][0] == attempt


@pytest.mark.parametrize(
    "artifact",
    ["config.json", "environment.json", "history.csv", "summary.json", "best_model.pt"],
)
def test_missing_artifacts_fail_even_when_trainer_exits_zero(trial, artifact):
    trial.outcomes[42] = lambda run: (run / artifact).unlink()
    assert trial.execute() == 1
    (attempt,) = trial.status()["runs"]["42"]
    assert attempt["status"] == "failed" and attempt["returncode"] == 0
    assert artifact in attempt["error"]


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        ("summary.json", "seed", 44),
        ("summary.json", "best_epoch", 1),
        ("environment.json", "git", {"commit": "b" * 40, "dirty": False}),
        ("environment.json", "device", "cuda:0"),
        ("environment.json", "input", {"ordered_identifiers_sha256": "wrong"}),
        ("config.json", "execution", {"seed": 0}),
    ],
)
def test_inconsistent_artifacts_are_rejected(trial, file, field, value):
    def corrupt(run):
        artifact = run / file
        write_json(artifact, {**campaign.json_record(artifact), field: value})

    trial.outcomes[42] = corrupt
    assert trial.execute() == 1
    assert not trial.status()["completed_seeds"]


def test_corrupt_checkpoint_is_rejected(trial):
    trial.outcomes[42] = lambda run: (run / "best_model.pt").write_bytes(
        b"bad checkpoint"
    )
    assert trial.execute() == 1
    assert trial.status()["runs"]["42"][0]["status"] == "failed"


@pytest.mark.parametrize(
    "plan", ["opensarship_cnn", "opensarship_cnn_lstm"], indirect=True
)
def test_changed_completed_artifacts_block_without_retraining(trial):
    assert trial.execute() == 0
    selected = trial.root / "seed-0042/attempt-001/best_model.pt"
    with selected.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="completed-run validation failed"):
        trial.execute()
    status = trial.status()
    assert status["status"] == "blocked" and status["completed_seeds"] == [43, 44]
    assert len(trial.calls) == 3


@pytest.mark.parametrize("plan", ["opensarship_cnn_lstm"], indirect=True)
@pytest.mark.parametrize(
    ("field", "value"),
    [("processed_samples", 673), ("train_accuracy_pct", 100 * 672 / 673)],
)
def test_hybrid_history_rejection_blocks_campaign(trial, field, value):
    def corrupt(run):
        path = run / "history.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames, rows = reader.fieldnames, list(reader)
        rows[0][field] = value
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    trial.outcomes[42] = corrupt
    assert trial.execute() == 1
    status = trial.status()
    (attempt,) = status["runs"]["42"]
    assert status["status"] == attempt["status"] == "failed"
    assert attempt["returncode"] == 0
    assert "Inconsistent training history at epoch 1" in attempt["error"]
    assert not status["completed_seeds"] and len(trial.calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        "config",
        "single_run",
        "inventory",
        "manifest",
        "image",
        "revision",
        "runtime",
        "dirty",
    ],
)
def test_frozen_provenance_cannot_change(trial, change, monkeypatch):
    trial.outcomes[42] = 1
    assert trial.execute() == 1
    context = campaign.load_campaign(trial.path)
    if change in ("config", "single_run", "inventory"):
        target = {
            "config": trial.path,
            "single_run": context.training_path,
            "inventory": trial.inventory,
        }[change]
        with target.open("ab") as handle:
            handle.write(b"\n")
    elif change == "manifest":
        trial.split.write_text(
            trial.split.read_text().replace("patch0.tif", "changed.tif")
        )
    elif change == "image":
        monkeypatch.setenv("SAR_DGX_IMAGE_ID", f"sha256:{'b' * 64}")
    elif change == "revision":
        trial.git["commit"] = "b" * 40
    elif change == "dirty":
        trial.git["dirty"] = True
    else:
        trial.runtime["dtype"] = "changed"
    with pytest.raises(ValueError, match="provenance has changed|clean Git"):
        trial.execute(retry=42)
    assert len(trial.calls) == 1


def test_existing_attempt_artifacts_are_never_overwritten(trial):
    with pytest.raises(ValueError, match="no specification"):
        existing = trial.root / "seed-0042/attempt-001"
        existing.mkdir(parents=True)
        sentinel = existing / "summary.json"
        sentinel.write_text("preserve")
        trial.execute()
    assert sentinel.read_text() == "preserve" and not trial.calls


def test_retry_refuses_an_occupied_attempt_directory(trial):
    trial.outcomes[42] = 1
    assert trial.execute() == 1
    occupied = trial.root / "seed-0042/attempt-002"
    occupied.mkdir()
    sentinel = occupied / "summary.json"
    sentinel.write_text("preserve")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        trial.execute(retry=42)
    assert sentinel.read_text() == "preserve"
    assert len(trial.status()["runs"]["42"]) == len(trial.calls) == 1


def test_existing_runs_with_missing_status_fail_closed(trial):
    trial.outcomes[42] = 1
    assert trial.execute() == 1
    (trial.root / "status.json").unlink()
    with pytest.raises(ValueError, match="no status file"):
        trial.execute()
    assert len(trial.calls) == 1


def test_concurrent_campaign_is_rejected(trial):
    trial.root.mkdir()
    with campaign_lock(trial.root / ".campaign.lock"):
        with pytest.raises(ValueError, match="already active"):
            trial.execute()
        assert not (trial.root / "campaign.json").exists()


def test_real_subprocess_keeps_lock_until_exit(tmp_path):
    # This is a tiny clock-only process. It never invokes the training CLI.
    path = tmp_path / ".campaign.lock"
    executable = getattr(sys, "_base_executable", sys.executable)
    with (
        (tmp_path / "stdout.log").open("xb") as stdout,
        (tmp_path / "stderr.log").open("xb") as stderr,
    ):
        with campaign_lock(path) as lock:
            child = campaign.start_trainer(
                [executable, "-c", "import time\ntime.sleep(30)"], stdout, stderr, lock
            )
        try:
            with pytest.raises(ValueError, match="already active"), campaign_lock(path):
                pytest.fail("An orphaned trainer must continue to hold the lock")
        finally:
            child.terminate()
            child.wait(timeout=10)
    with campaign_lock(path):
        pass


def test_subprocess_retains_actual_exit_code_and_streams(tmp_path):
    executable = getattr(sys, "_base_executable", sys.executable)
    path = tmp_path / ".campaign.lock"
    stdout_path, stderr_path = tmp_path / "stdout.log", tmp_path / "stderr.log"
    command = [
        executable,
        "-c",
        "import sys\nprint('output')\nprint('error', file=sys.stderr)\nsys.exit(23)",
    ]
    with (
        campaign_lock(path) as lock,
        stdout_path.open("xb") as stdout,
        stderr_path.open("xb") as stderr,
    ):
        assert campaign._run_training(command, stdout, stderr, lock) == 23
    assert stdout_path.read_text().strip() == "output"
    assert stderr_path.read_text().strip() == "error"
