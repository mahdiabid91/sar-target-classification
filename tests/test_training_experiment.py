"""Disk-to-report experiment using generated TIFF, XML and ordered manifests."""

import csv
import hashlib
import io
import json
import os
import tempfile
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from torch import nn

from sar_classification import campaign, evaluate, train
from sar_classification._campaign_artifacts import (
    _validate_history,
    fingerprint,
    validate_artifacts,
)
from sar_classification.data.dataset import OpenSARShipDataset
from sar_classification.data.manifests import HistoricalSplit
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.models import HybridCNNLSTM
from sar_classification.training import experiment
from sar_classification.training.checkpoint import restore_checkpoint, write_json
from sar_classification.training.config import load_config
from sar_classification.training.engine import EpochMetrics
from sar_classification.training.runtime import _git_info, materialize

CONFIG = Path(__file__).resolve().parents[1] / "configs/opensarship_cnn.json"


@pytest.fixture
def workspace():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
        yield Path(directory)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def create_partition(dataset_root, archive_root, partition, size, *, labels=None):
    patches = dataset_root / partition / "Patch_Cal"
    patches.mkdir(parents=True)
    archives = archive_root / "data" / HistoricalSplit.OPENSARSHIP_TORCH.value
    archives.mkdir(parents=True, exist_ok=True)
    templates = []
    for i in range(3):
        stream = io.BytesIO()
        tifffile.imwrite(
            stream,
            np.full((9, 9, 2), i + 0.25, dtype=np.float32),
            photometric="minisblack",
            planarconfig="contig",
        )
        templates.append(stream.getvalue())
    identifiers, records = [], []
    for i in reversed(range(size)):
        label = i % 3 if labels is None else labels[i]
        name = f"Cargo_x{i}_y0.tif"
        identifiers.append(f"{partition}\\Patch_Cal\\{name}")
        (patches / name).write_bytes(templates[label])
        records.append(
            f"<ship><SARShipInformation><Center_x>{i}</Center_x><Center_y>0</Center_y></SARShipInformation>"
            f"<MarineTrafficInformation><Elaborated_type>{OPENSARSHIP_CLASSES[label]}</Elaborated_type>"
            "</MarineTrafficInformation></ship>"
        )
    (patches.parent / "Ship.xml").write_text(
        "<ShipList>" + "".join(records) + "</ShipList>"
    )
    (archives / f"{partition}_split.txt").write_text(",".join(identifiers) + ",")
    return identifiers


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_file(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def tiny_config(workspace):
    data = json_file(CONFIG)
    data["model"].update(
        conv_channels=[2, 2, 2], kernel_sizes=[3, 3, 3], hidden_dims=[4, 3]
    )
    config_path = workspace / "tiny.json"
    config_path.write_text(json.dumps(data))
    return config_path


def tiny_hybrid_config():
    data = json_file(CONFIG.with_name("opensarship_cnn_lstm.json"))
    data["model"].update(
        conv_channels=[2, 2, 3],
        kernel_sizes=[3, 3, 3],
        lstm_hidden_size=5,
        dense_hidden_size=8,
    )
    return data


def test_synthetic_training_and_evaluation(workspace):
    config_path = tiny_config(workspace)
    images_root, archive_root = workspace / "images", workspace / "archive"
    roots = ["--dataset-root", str(images_root), "--archive-root", str(archive_root)]
    run = workspace / "run"
    create_partition(images_root, archive_root, "entire_train", 673)
    # The archive has no test manifest or test images during training.
    args = [
        "--config",
        str(config_path),
        *roots,
        "--output-dir",
        str(run),
        "--seed",
        "73",
        "--max-epochs",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--deterministic",
        "--cache-samples",
    ]
    train.main(args)
    summary = json_file(run / "summary.json")
    assert summary["status"] == "completed" and summary["completed_epochs"] == 2
    assert summary["seed"] == 73 and summary["stopping_reason"] == "max_epochs"
    assert summary["parameter_count"] == 159
    rows = csv_file(run / "history.csv")
    assert [int(r["epoch"]) for r in rows] == [1, 2]
    assert all(int(r["processed_samples"]) == 673 for r in rows)
    assert all(
        float(r["train_accuracy_pct"]) == pytest.approx(100 * int(r["correct"]) / 673)
        for r in rows
    )
    losses = [float(r["train_loss"]) for r in rows]
    assert (
        summary["best_loss"] == min(losses)
        and summary["final_train_loss"] == losses[-1]
    )
    assert summary["best_epoch"] == max(
        i for i, loss in enumerate(losses, 1) if loss == min(losses)
    )
    assert summary["training_seconds"] == float(rows[-1]["training_seconds"]) > 0
    assert sum(float(r["epoch_seconds"]) for r in rows) == pytest.approx(
        summary["training_seconds"]
    )
    config = load_config(run / "config.json")
    assert config.protocol.max_epochs == 2 and config.execution.output_dir == str(run)
    assert config.execution.deterministic and config.execution.seed == 73
    env = json_file(run / "environment.json")
    assert env["input"]["partition"] == "entire_train" and env["device"] == "cpu"
    assert env["deterministic_algorithms"] and not env["tf32"]
    assert {"commit", "dirty"} == env["git"].keys()
    selected = (run / "best_model.pt").read_bytes()
    with pytest.raises(FileExistsError):
        train.main(args)
    assert selected == (run / "best_model.pt").read_bytes()
    identifiers = create_partition(images_root, archive_root, "test", 169)
    evaluate.main(["--run-dir", str(run), *roots, "--device", "cpu", "--workers", "0"])
    report = json_file(run / "evaluation/evaluation.json")
    predictions = csv_file(run / "evaluation/predictions.csv")
    assert report["status"] == "completed" and report["class_order"] == list(
        OPENSARSHIP_CLASSES
    )
    assert report["best_epoch"] == summary["best_epoch"] and report["samples"] == 169
    assert [r["identifier"] for r in predictions] == identifiers
    assert [int(r["target"]) for r in predictions] == [
        i % 3 for i in reversed(range(169))
    ]
    assert report["correct"] == sum(r["target"] == r["prediction"] for r in predictions)
    assert sum(map(sum, report["confusion_matrix"])) == 169
    dataset = OpenSARShipDataset(
        workspace / "images",
        workspace / "archive",
        partition="test",
        validate_all_splits=False,
    )
    model = config.model.build().eval()
    restore_checkpoint(run / "best_model.pt", model)
    cached = materialize(dataset)
    for i in (0, len(dataset) - 1):
        image, label = dataset[i]
        x, y = cached[i]
        assert torch.equal(image, x) and label == y.item()
    images, targets = cached.tensors
    with torch.inference_mode():
        logits = model(images)
    assert logits.argmax(1).tolist() == [int(r["prediction"]) for r in predictions]
    assert report["test_cross_entropy"] == pytest.approx(
        nn.functional.cross_entropy(logits, targets).item(), rel=1e-6
    )
    assert report["accuracy_pct"] == 100 * report["correct"] / 169
    with pytest.raises(FileExistsError):
        evaluate.main(["--run-dir", str(run), *roots])
    print(
        f"Synthetic losses {losses}, best epoch {summary['best_epoch']}, test CE {report['test_cross_entropy']}, "
        f"correct {report['correct']}/169"
    )


def test_synthetic_hybrid_training_and_evaluation(workspace, monkeypatch):
    dataset_size, batch_size, processed = 673, 32, 672
    config_path = workspace / "hybrid.json"
    write_json(config_path, tiny_hybrid_config())
    images_root, archive_root = workspace / "images", workspace / "archive"
    identifiers = create_partition(
        images_root, archive_root, "entire_train", dataset_size
    )
    roots = ["--dataset-root", str(images_root), "--archive-root", str(archive_root)]
    run = workspace / "hybrid"
    dataset = OpenSARShipDataset(
        images_root, archive_root, partition="entire_train", validate_all_splits=False
    )
    images, labels = materialize(dataset).tensors
    assert list(dataset.identifiers) == identifiers

    observed = []
    initial_parameters = {}
    monitored = []
    recurrent_epoch = experiment.train_recurrent_epoch

    class ObservedControl(experiment.LossControl):
        def record(self, epoch, loss):
            monitored.append((epoch, loss))
            return super().record(epoch, loss)

    def observe_epoch(model, loader, criterion, optimizer, device):
        assert isinstance(model, HybridCNNLSTM)
        if not observed:
            initial_parameters.update(
                {name: t.clone() for name, t in model.state_dict().items()}
            )
        forwards, losses = [], []

        def capture_forward(_model, inputs, output):
            batch, incoming = inputs
            logits, outgoing = output
            offset = batch_size * len(forwards)
            assert torch.equal(batch, images[offset : offset + batch_size])
            assert all(not t.requires_grad and t.grad_fn is None for t in incoming)
            forwards.append(
                (
                    logits.detach().argmax(1),
                    incoming,
                    tuple(t.detach() for t in outgoing),
                )
            )

        def capture_loss(_criterion, inputs, loss):
            offset = batch_size * len(losses)
            assert torch.equal(inputs[1], labels[offset : offset + batch_size])
            losses.append(loss.item())

        with (
            model.register_forward_hook(capture_forward),
            criterion.register_forward_hook(capture_loss),
        ):
            metrics = recurrent_epoch(model, loader, criterion, optimizer, device)
        parameters = {name: t.clone() for name, t in model.state_dict().items()}
        observed.append((forwards, losses, parameters))
        return metrics

    monkeypatch.setattr(experiment, "train_recurrent_epoch", observe_epoch)
    monkeypatch.setattr(experiment, "LossControl", ObservedControl)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train.main(
        [
            "--config",
            str(config_path),
            *roots,
            "--output-dir",
            str(run),
            "--seed",
            "73",
            "--max-epochs",
            "2",
            "--device",
            "auto",
            "--workers",
            "0",
            "--deterministic",
            "--cache-samples",
        ]
    )

    config = load_config(run / "config.json")
    assert config.model.architecture == "HybridCNNLSTM"
    assert config.protocol.max_epochs == 2 and config.protocol.batch_size == batch_size
    assert config.execution.seed == 73 and config.execution.deterministic
    assert config.execution.device == "auto"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        fresh = config.model.build()
    torch.testing.assert_close(fresh.state_dict(), initial_parameters, rtol=0, atol=0)

    rows = csv_file(run / "history.csv")
    assert len(observed) == len(rows) == 2
    for (forwards, losses, _parameters), row in zip(observed, rows, strict=True):
        assert len(forwards) == len(losses) == processed // batch_size == 21
        assert all(
            t.shape == (1, batch_size, 5) and torch.count_nonzero(t) == 0
            for t in forwards[0][1]
        )
        for previous, current in pairwise(forwards):
            torch.testing.assert_close(current[1], previous[2], rtol=0, atol=0)
        expected_loss = sum(loss * batch_size for loss in losses) / dataset_size
        predicted = torch.cat([f[0] for f in forwards])
        correct = (predicted == labels[:processed]).sum()
        assert int(row["processed_samples"]) == processed
        assert int(row["correct"]) == correct.item()
        assert (
            float(row["train_accuracy_pct"])
            == (100 * correct.float() / processed).item()
        )
        assert float(row["train_loss"]) == expected_loss
    losses = [float(row["train_loss"]) for row in rows]
    assert monitored == list(enumerate(losses, 1))
    best_epoch = max(i for i, loss in enumerate(losses, 1) if loss == min(losses))
    summary = json_file(run / "summary.json")
    assert (
        summary["status"],
        summary["completed_epochs"],
        summary["stopping_reason"],
    ) == ("completed", 2, "max_epochs")
    assert summary["best_epoch"] == best_epoch
    assert summary["best_loss"] == min(losses)
    assert summary["final_train_loss"] == losses[-1]
    assert summary["parameter_count"] == sum(t.numel() for t in fresh.parameters())

    env = json_file(run / "environment.json")
    input_record = env.pop("input")
    assert env["device"] == "cpu" and env["deterministic_algorithms"]
    assert input_record == {
        "dataset_root": str(images_root.resolve()),
        "archive_root": str(archive_root.resolve()),
        "partition": "entire_train",
        "samples": dataset_size,
        "ordered_identifiers_sha256": hashlib.sha256(
            "\n".join(identifiers).encode()
        ).hexdigest(),
    }
    validated = validate_artifacts(
        run, config, 73, {"environment": env, "input": input_record}
    )
    assert (
        validated["best_epoch"] == best_epoch and len(validated["artifact_sha256"]) == 5
    )
    path = run / "best_model.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved.keys() == dict(fresh.named_parameters()).keys()
    restore_checkpoint(path, fresh)
    torch.testing.assert_close(
        fresh.state_dict(), observed[best_epoch - 1][2], rtol=0, atol=0
    )

    row = next(row for row in rows if int(row["correct"]) > 0)
    bad_history = workspace / "bad-history.csv"
    for key, value in (
        ("processed_samples", str(dataset_size)),
        ("train_accuracy_pct", str(100 * int(row["correct"]) / dataset_size)),
    ):
        with bad_history.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({**r, key: value} if r is row else r for r in rows)
        with pytest.raises(ValueError, match="Inconsistent training history"):
            _validate_history(
                bad_history,
                summary,
                config.protocol,
                architecture=config.model.architecture,
                dataset_size=dataset_size,
            )

    assert not (run / "evaluation").exists()
    _check_hybrid_evaluation(
        workspace, monkeypatch, run, roots, fresh, summary, validated
    )


def _check_hybrid_evaluation(
    workspace, monkeypatch, run, roots, restored, summary, validated
):
    labels_by_index = [0] * 31 + [1] * 105 + [2] * 33
    identifiers = create_partition(
        workspace / "images", workspace / "archive", "test", 169, labels=labels_by_index
    )
    targets = labels_by_index[::-1]
    dataset = OpenSARShipDataset(
        workspace / "images",
        workspace / "archive",
        partition="test",
        validate_all_splits=False,
    )
    images, _ = materialize(dataset).tensors
    real_sizes = [32] * 5 + [9]
    observed = []
    recurrent = experiment.evaluate_recurrent

    def observe(model, loader, criterion, device):
        assert device == torch.device("cpu")
        torch.testing.assert_close(
            model.state_dict(), restored.state_dict(), rtol=0, atol=0
        )

        def capture(_model, inputs, outputs):
            batch, incoming = inputs
            logits, outgoing = outputs
            assert torch.is_inference_mode_enabled()
            i = len(observed)
            n = real_sizes[i]
            assert batch.shape == (32, 1, 128, 128) and batch.dtype == torch.float32
            assert torch.equal(batch[:n], images[i * 32 : i * 32 + n])
            assert torch.count_nonzero(batch[n:]) == 0
            if i == 0:
                assert all(
                    t.shape == (1, 32, 5) and torch.count_nonzero(t) == 0
                    for t in incoming
                )
            else:
                torch.testing.assert_close(incoming, observed[-1][1], rtol=0, atol=0)
            observed.append((logits[:n], outgoing))

        with model.register_forward_hook(capture):
            return recurrent(model, loader, criterion, device)

    monkeypatch.setattr(experiment, "evaluate_recurrent", observe)
    args = ["--run-dir", str(run), *roots, "--workers", "0"]
    evaluate.main(args)
    assert len(observed) == 6
    out = run / "evaluation"
    predictions = csv_file(out / "predictions.csv")
    report = json_file(out / "evaluation.json")
    assert list(predictions[0]) == ["identifier", "target", "prediction"]
    assert [row["identifier"] for row in predictions] == identifiers
    assert [int(row["target"]) for row in predictions] == targets
    predicted = torch.cat([logits.argmax(1) for logits, _ in observed]).tolist()
    assert [int(row["prediction"]) for row in predictions] == predicted

    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (targets, predicted), 1)
    correct = int(np.trace(confusion))
    assert report["samples"] == len(predictions) == 169 and report["correct"] == correct
    assert report["accuracy_pct"] == 100 * correct / 169
    assert report["class_order"] == list(OPENSARSHIP_CLASSES)
    assert report["confusion_matrix"] == confusion.tolist()
    for i, label in enumerate(OPENSARSHIP_CLASSES):
        tp, actual, called = (
            int(confusion[i, i]),
            int(confusion[i].sum()),
            int(confusion[:, i].sum()),
        )
        assert actual == (31, 105, 33)[i]
        assert report["per_class"][label] == {
            "support": actual,
            "correct": tp,
            "recall": tp / actual,
            "precision": tp / called if called else None,
            "f1": 2 * tp / (actual + called),
        }
    weighted_loss = sum(
        nn.functional.cross_entropy(
            logits, torch.tensor(targets[i * 32 : i * 32 + n])
        ).item()
        * n
        for i, ((logits, _), n) in enumerate(zip(observed, real_sizes, strict=True))
    )
    assert report["test_cross_entropy"] == weighted_loss / 169
    assert report["status"] == "completed" and report["checkpoint"] == "best_model.pt"
    assert report["best_epoch"] == summary["best_epoch"]
    assert report["best_training_loss"] == summary["best_loss"]
    assert report["execution"] == {
        **json_file(run / "config.json")["execution"],
        "device": "cpu",
    }
    assert (
        report["environment"]["device"] == "cpu"
        and report["environment"]["dtype"] == "torch.float32"
    )
    assert report["input"] == {
        "dataset_root": str((workspace / "images").resolve()),
        "archive_root": str((workspace / "archive").resolve()),
        "partition": "test",
        "samples": 169,
        "ordered_identifiers_sha256": hashlib.sha256(
            "\n".join(identifiers).encode()
        ).hexdigest(),
    }

    hashes = validated["artifact_sha256"]
    assert len(hashes) == 5 and hashes == {
        name: fingerprint(run / name) for name in hashes
    }
    eval_hashes = {path.name: fingerprint(path) for path in out.iterdir()}
    assert set(eval_hashes) == {"evaluation.json", "predictions.csv"}
    with pytest.raises(FileExistsError, match="Evaluation directory already exists"):
        evaluate.main(args)
    assert eval_hashes == {path.name: fingerprint(path) for path in out.iterdir()}
    assert hashes == {name: fingerprint(run / name) for name in hashes}
    assert len(observed) == 6


def test_synthetic_hybrid_campaign_uses_fresh_training_subprocesses(
    tmp_path, monkeypatch
):
    bundle, root = tmp_path / "bundle", tmp_path / "campaign"
    images_root, archive_root = bundle / "OpenSARShip", bundle / "historical_archive"
    identifiers = create_partition(images_root, archive_root, "entire_train", 673)
    write_json(bundle / "inventory.json", {"synthetic": True})
    training, plan = tmp_path / "hybrid.json", tmp_path / "plan.json"
    single = tiny_hybrid_config()
    single["protocol"]["max_epochs"] = 2
    write_json(training, single)
    settings = json_file(CONFIG.with_name("opensarship_cnn_lstm_campaign.json"))
    settings.update(
        training_config=training.name, seeds=[42, 43], device="cpu", max_epochs=2
    )
    write_json(plan, settings)

    # Generated configs are untracked. Supply clean campaign Git metadata while
    # retaining the actual checkout metadata in the probe and training processes.
    probe = campaign._runtime
    monkeypatch.setattr(campaign, "_check_locations", lambda *args: None)
    monkeypatch.setattr(
        campaign, "_git_record", lambda: {"commit": "a" * 40, "dirty": False}
    )
    monkeypatch.setattr(
        campaign,
        "_runtime",
        lambda cfg, provenance: probe(cfg, {**provenance, "git": _git_info()}),
    )
    monkeypatch.setenv("PYTHONPATH", str(CONFIG.parents[1] / "src"), prepend=os.pathsep)
    # Initialize the real probe and trainers before PyTorch starts parallel work.
    (tmp_path / "sitecustomize.py").write_text(
        "import torch\ntorch.set_num_threads(2)\n", encoding="utf-8"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    image_id = f"sha256:{'b' * 64}"
    monkeypatch.setenv("SAR_DGX_IMAGE_ID", image_id)
    start_trainer = campaign.start_trainer
    trainers = []

    def observe_start(command, stdout, stderr, lock):
        assert command[1:5] == [
            "-m",
            "sar_classification.train",
            "--config",
            str(training),
        ]
        assert all(process.poll() == 0 for process in trainers)
        process = start_trainer(command, stdout, stderr, lock)
        trainers.append(process)
        return process

    monkeypatch.setattr(campaign, "start_trainer", observe_start)
    args = [
        "--config",
        str(plan),
        "--bundle-root",
        str(bundle),
        "--output-dir",
        str(root),
    ]
    assert campaign.main(args) == 0
    spec, status = json_file(root / "campaign.json"), json_file(root / "status.json")
    assert spec["effective_single_run"]["model"] == single["model"]
    provenance = spec["provenance"]
    assert provenance["docker_image_id"] == image_id
    assert provenance["environment"]["cpu_threads"] == 2
    assert provenance["input"]["samples"] == 673
    assert (
        provenance["input"]["ordered_identifiers_sha256"]
        == hashlib.sha256("\n".join(identifiers).encode()).hexdigest()
    )
    assert status["status"] == "training_complete"
    assert status["completed_seeds"] == [42, 43]
    assert len(trainers) == 2 and all(process.returncode == 0 for process in trainers)

    for seed in status["completed_seeds"]:
        (attempt,) = status["runs"][str(seed)]
        run = root / f"seed-{seed:04d}" / "attempt-001"
        assert root / attempt["run_dir"] == run
        config = load_config(run / "config.json")
        assert config.model.architecture == "HybridCNNLSTM"
        assert config.execution.seed == seed
        assert attempt["environment"] == json_file(run / "environment.json")
        assert attempt["environment"]["cpu_threads"] == 2
        assert len(attempt["artifact_sha256"]) == 5
        assert json_file(root / attempt["stdout"]) == json_file(run / "summary.json")
        assert (root / attempt["stderr"]).is_file()
        rows = csv_file(run / "history.csv")
        assert len(rows) == 2
        for row in rows:
            assert int(row["processed_samples"]) == 672
            assert float(row["train_accuracy_pct"]) == pytest.approx(
                100 * int(row["correct"]) / 672
            )
        path = run / "best_model.pt"
        model = config.model.build()
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert (
            len(state) == 14 and state.keys() == dict(model.named_parameters()).keys()
        )
        restore_checkpoint(path, model)
        torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        assert not (run / "evaluation").exists()

    assert campaign.main(args) == 0 and len(trainers) == 2


@pytest.mark.parametrize(
    "config_name,overrides,expected_device,expected_workers",
    [
        ("opensarship_cnn_lstm.json", [], "cpu", 2),
        (
            "opensarship_cnn_lstm.json",
            ["--device", "cuda:1", "--workers", "0"],
            "cuda:1",
            0,
        ),
        ("opensarship_cnn.json", [], "cuda:0", 2),
        ("opensarship_cnn.json", ["--device", "cpu", "--workers", "1"], "cpu", 1),
    ],
)
def test_evaluation_device_and_worker_requests(
    workspace, monkeypatch, config_name, overrides, expected_device, expected_workers
):
    config = json_file(CONFIG.with_name(config_name))
    config["execution"].update(device="cuda:0", workers=2)
    run = workspace / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "summary.json").write_text('{"status": "completed"}', encoding="utf-8")

    def check_settings(settings):
        assert (
            settings.device == expected_device and settings.workers == expected_workers
        )
        raise RuntimeError("Captured evaluation settings before device resolution")

    monkeypatch.setattr(experiment, "configure_execution", check_settings)
    with pytest.raises(RuntimeError, match="Captured evaluation settings"):
        evaluate.main(
            [
                "--run-dir",
                str(run),
                "--dataset-root",
                str(workspace / "images"),
                "--archive-root",
                str(workspace / "archive"),
                *overrides,
            ]
        )


def test_failure_status_and_input_protection(workspace):
    config = load_config(tiny_config(workspace))
    images, archive = workspace / "images", workspace / "archive"
    run = workspace / "failed"
    config = replace(
        config, execution=replace(config.execution, output_dir=str(run), device="cpu")
    )
    with pytest.raises(FileNotFoundError):
        experiment.train_experiment(config, images, archive)
    summary = json_file(run / "summary.json")
    assert summary["status"] == "failed" and summary["completed_epochs"] == 0
    assert "FileNotFoundError" in summary["error"]
    with pytest.raises(ValueError, match="completed"):
        experiment.evaluate_experiment(run, images, archive)
    with pytest.raises(ValueError, match="read-only"):
        experiment.train_experiment(
            replace(
                config,
                execution=replace(config.execution, output_dir=str(archive / "bad")),
            ),
            images,
            archive,
        )
    assert not archive.exists()


def test_interrupt_after_checkpoint_preserves_incomplete_run(workspace, monkeypatch):
    config = load_config(tiny_config(workspace))
    run = workspace / "interrupted"
    config = replace(
        config, execution=replace(config.execution, output_dir=str(run), device="cpu")
    )

    class Rows(list):
        identifiers = ("sample",)
        partition = "entire_train"

    monkeypatch.setattr(
        experiment, "_dataset", lambda *args: Rows([(torch.ones(1, 128, 128), 0)])
    )
    actual_epoch = experiment.train_epoch

    def interrupt_second_epoch(*args):
        if (run / "best_model.pt").exists():
            raise KeyboardInterrupt
        return actual_epoch(*args)

    monkeypatch.setattr(experiment, "train_epoch", interrupt_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        experiment.train_experiment(config, workspace / "img", workspace / "archive")
    record = json_file(run / "summary.json")
    assert (record["status"], record["completed_epochs"], record["best_epoch"]) == (
        "failed",
        1,
        1,
    )
    with pytest.raises(ValueError, match="completed"):
        experiment.evaluate_experiment(run, workspace / "img", workspace / "archive")


def test_selected_checkpoint_and_final_metrics_are_distinct(workspace, monkeypatch):
    config = load_config(tiny_config(workspace))
    run = workspace / "controlled"
    config = replace(
        config,
        protocol=replace(config.protocol, lr_patience=1, stop_patience=2),
        execution=replace(
            config.execution, output_dir=str(run), device="cpu", cache_samples=False
        ),
    )

    class Rows(list):
        identifiers = ("sample",)
        partition = "entire_train"

    monkeypatch.setattr(
        experiment, "_dataset", lambda *args: Rows([(torch.zeros(1, 128, 128), 0)])
    )
    losses = iter(enumerate([1.0, 1.0, 2.0, 3.0], 1))

    def prescribed_epoch(model, *args):
        epoch, loss = next(losses)
        with torch.no_grad():
            model.fc3.bias.fill_(epoch)
        return EpochMetrics(loss, 100.0, 1, 1)

    monkeypatch.setattr(experiment, "train_epoch", prescribed_epoch)
    summary = experiment.train_experiment(
        config, workspace / "img", workspace / "archive"
    )
    assert (
        summary["stopping_reason"] == "early_stopping"
        and summary["completed_epochs"] == 4
    )
    assert (
        summary["best_epoch"],
        summary["best_loss"],
        summary["final_train_loss"],
    ) == (2, 1.0, 3.0)
    model = config.model.build()
    restore_checkpoint(run / "best_model.pt", model)
    assert torch.equal(model.fc3.bias, torch.full((3,), 2.0))
    rows = csv_file(run / "history.csv")
    assert [r["lr_reduced"] for r in rows] == ["False", "False", "False", "True"]


@pytest.mark.parametrize("entry", [train.main, evaluate.main])
def test_cli_rejects_missing_roots(entry):
    with pytest.raises(SystemExit) as exc:
        entry([])
    assert exc.value.code == 2
