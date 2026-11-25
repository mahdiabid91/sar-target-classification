"""Disk-to-report experiment using generated TIFF, XML and ordered manifests."""

import csv
import io
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from torch import nn

from sar_classification import evaluate, train
from sar_classification.data.dataset import OpenSARShipDataset
from sar_classification.data.manifests import HistoricalSplit
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training import experiment
from sar_classification.training.checkpoint import restore_checkpoint
from sar_classification.training.config import load_config
from sar_classification.training.engine import EpochMetrics
from sar_classification.training.runtime import materialize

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


def create_partition(workspace, partition, size):
    root = workspace / "images"
    patches = root / partition / "Patch_Cal"
    patches.mkdir(parents=True)
    archives = workspace / "archive/data" / HistoricalSplit.OPENSARSHIP_TORCH.value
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
        label = i % 3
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


def test_synthetic_training_and_evaluation(workspace):
    config_path = tiny_config(workspace)
    roots = [
        "--dataset-root",
        str(workspace / "images"),
        "--archive-root",
        str(workspace / "archive"),
    ]
    run = workspace / "run"
    create_partition(workspace, "entire_train", 673)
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
    identifiers = create_partition(workspace, "test", 169)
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
