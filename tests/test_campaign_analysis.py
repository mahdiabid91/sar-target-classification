"""Offline analysis with synthetic records and deliberately opaque checkpoint bytes."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sar_classification._campaign_artifacts import _ARTIFACTS, fingerprint
from sar_classification.analysis.artifacts import load_campaign
from sar_classification.analysis.campaign import analyze, main
from sar_classification.analysis.reference import load_reference
from sar_classification.analysis.statistics import (
    describe,
    historical_observations,
    select_representative,
)
from sar_classification.training.checkpoint import write_json
from sar_classification.training.metrics import classification_metrics
from sar_classification.training.runtime import ordered_identifier_digest

_CLASSES = ["A", "B", "C"]
_ROWS = ["scene\\a.tif", "scene\\b.tif", "scene/c.tif", "scene/d.tif"]
_TARGETS = [0, 1, 1, 2]
_SEEDS = [10, 11, 12]
_PREDICTIONS = ([0, 2, 1, 0], [1, 1, 1, 0], [0, 1, 1, 1])


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _history(path):
    path.write_text(
        "epoch,train_loss,train_accuracy_pct,processed_samples,correct,learning_rate,"
        "epoch_seconds,training_seconds,stale_before,lr_reduced,checkpoint_updated,"
        "stale_after,best_epoch,best_loss\n"
        "1,1.0,50,4,2,0.001,2,2,0,False,True,0,1,1.0\n"
        "2,0.0,100,4,4,0.001,2,4,0,False,True,0,2,0.0\n"
        "3,0.25,75,4,3,0.001,2,6,0,False,False,1,2,0.0\n",
        encoding="utf-8",
    )


def _write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["identifier", "target", "prediction"])
        writer.writerows(rows)


@pytest.fixture
def records(tmp_path, request):
    root = tmp_path / "campaign"
    root.mkdir()
    reference = tmp_path / "reference.json"
    architecture = getattr(request, "param", "ExampleModel")
    hybrid = architecture == "HybridCNNLSTM"
    parameter_count = 6_168_579 if hybrid else 42
    git = {"commit": "b" * 40, "dirty": False}
    write_json(
        reference,
        {
            "schema_version": 1,
            "dataset": "Synthetic",
            "architecture": architecture,
            "provenance": "Synthetic reference observations",
            "class_order": _CLASSES,
            "test_class_support": dict(zip(_CLASSES, (1, 2, 1), strict=True)),
            "runs": [{"run": i, "stopping_epoch": i, "correct": i} for i in (1, 2, 3)],
            "representative": {
                "run": 2,
                "best_epoch": 1,
                "trainable_parameters": parameter_count,
                "training_seconds": 10,
                "test_cross_entropy": 1.5,
            },
            "campaign": {
                "experiment_revision": git["commit"],
                "seeds": _SEEDS,
                "numpy_selection_observation": None,
            },
        },
    )
    environment = {"git": git, "device": "cuda:0" if hybrid else "cpu"}
    training_input = {
        "partition": "entire_train",
        "samples": 5 if hybrid else 4,
        "dataset_root": "/dataset",
        "archive_root": "/archive",
        "ordered_identifiers_sha256": "f" * 64,
    }
    parameters = {
        "model": {"architecture": "ExampleModel", "num_classes": len(_CLASSES)},
        "protocol": {
            "partition": "entire_train",
            "checkpoint_policy": "training_loss_less_or_equal",
            "max_epochs": 3,
            "learning_rate": 0.001,
            "lr_patience": 1,
            "lr_factor": 0.2,
            "stop_patience": 2,
        },
        "execution": {
            "device": environment["device"],
            "workers": 0,
            "cache_samples": True,
            "deterministic": True,
        },
    }
    if hybrid:
        config = _read(
            Path(__file__).resolve().parents[1] / "configs/opensarship_cnn_lstm.json"
        )
        parameters["model"] = config["model"]
        parameters["protocol"] = {
            **config["protocol"],
            **parameters["protocol"],
            "batch_size": 4,
        }
    write_json(
        root / "campaign.json",
        {
            "schema_version": 1,
            "seeds": _SEEDS,
            "effective_single_run": parameters,
            "sequential": True,
            "fresh_initialization": True,
            "training_only": True,
            "provenance": {
                "git": git,
                "environment": environment,
                "input": training_input,
            },
        },
    )
    status = {
        "schema_version": 1,
        "status": "training_complete",
        "completed_seeds": _SEEDS,
        "specification_sha256": fingerprint(root / "campaign.json"),
        "runs": {},
    }
    for seed, predictions in zip(_SEEDS, _PREDICTIONS, strict=True):
        relative = f"seed-{seed:04d}/attempt-001"
        run = root / relative
        (run / "evaluation").mkdir(parents=True)
        execution = {
            **parameters["execution"],
            "seed": seed,
            "output_dir": f"/original/{relative}",
        }
        write_json(run / "config.json", {**parameters, "execution": execution})
        run_environment = {**environment, "input": training_input}
        write_json(run / "environment.json", run_environment)
        summary = {
            "status": "completed",
            "seed": seed,
            "parameter_count": parameter_count,
            "completed_epochs": 3,
            "best_epoch": 2,
            "best_loss": 0.0,
            "final_train_loss": 0.25,
            "training_seconds": 6.0,
            "stopping_reason": "max_epochs",
        }
        write_json(run / "summary.json", summary)
        _history(run / "history.csv")
        (run / "best_model.pt").write_bytes(b"opaque checkpoint bytes")
        status["runs"][str(seed)] = [
            {
                **summary,
                "environment": run_environment,
                "attempt": 1,
                "returncode": 0,
                "run_dir": relative,
                "checkpoint": f"{relative}/best_model.pt",
                "stdout": f"logs/{relative}/stdout.log",
                "stderr": f"logs/{relative}/stderr.log",
                "artifact_sha256": {
                    name: fingerprint(run / name) for name in _ARTIFACTS
                },
            }
        ]
        correct = sum(a == b for a, b in zip(_TARGETS, predictions, strict=True))
        write_json(
            run / "evaluation/evaluation.json",
            {
                "status": "completed",
                "checkpoint": "best_model.pt",
                "best_epoch": 2,
                "best_training_loss": 0.0,
                "test_cross_entropy": float(seed - 9),
                "correct": correct,
                "samples": 4,
                "accuracy_pct": 25 * correct,
                **classification_metrics(_TARGETS, predictions, _CLASSES),
                "input": {
                    **training_input,
                    "partition": "test",
                    "samples": len(_TARGETS),
                    "ordered_identifiers_sha256": ordered_identifier_digest(_ROWS),
                },
                "execution": {**execution, "device": "cpu"},
                "environment": {**environment, "device": "cpu"},
            },
        )
        _write_predictions(
            run / "evaluation/predictions.csv",
            zip(_ROWS, _TARGETS, predictions, strict=True),
        )
    write_json(root / "status.json", status)
    return SimpleNamespace(
        root=root,
        reference=reference,
        output=tmp_path / "analysis",
        attempt=root / "seed-0011/attempt-001",
    )


def test_summary_statistics_and_units():
    result = describe([60, 70, 80], "percent")
    assert result == {
        "unit": "percent",
        "n": 3,
        "mean": 70,
        "sample_sd": 10,
        "sample_sd_unit": "percentage_points",
        "median": 70,
        "minimum": 60,
        "maximum": 80,
    }
    result = describe([0.6, 0.7, 0.8], "proportion")
    assert result["sample_sd"] == pytest.approx(0.1)
    assert result["sample_sd_unit"] == "proportion"
    assert describe([0.6, None], "proportion")["sample_sd"] is None
    assert describe([None], "proportion")["mean"] is None


def test_representative_uses_stable_seed_order_for_accuracy_ties():
    runs = [
        SimpleNamespace(seed=seed, correct=correct, test_cross_entropy=loss)
        for seed, correct, loss in [(56, 20, 4), (43, 20, 1), (42, 19, 2), (45, 21, 3)]
    ]
    assert select_representative(runs).seed == 56
    assert select_representative(list(reversed(runs))).seed == 56


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("schema_version", True, "schema_version"),
        ("class_order", ["A", "A", "B"], "unique class order"),
        ("runs", [{"run": 1, "correct": 5, "stopping_epoch": 3}], "correct count"),
        ("runs", [{"run": 2, "correct": 3, "stopping_epoch": 3}], "run order"),
    ],
)
def test_invalid_reference(records, field, value, message):
    assert load_reference(records.reference)["runs"][1]["correct"] == 2
    write_json(records.reference, {**_read(records.reference), field: value})
    with pytest.raises(ValueError, match=message):
        load_reference(records.reference)


@pytest.mark.parametrize(
    ("filename", "architecture", "representative_run", "correct", "epochs"),
    [
        ("opensarship_cnn.json", "TraditionalCNN", 11, 118, 1642),
        ("opensarship_cnn_lstm.json", "HybridCNNLSTM", 6, 119, 166),
    ],
)
def test_load_opensarship_reference(
    filename, architecture, representative_run, correct, epochs
):
    reference_dir = Path(__file__).resolve().parents[1] / "docs/reference"
    reference = load_reference(reference_dir / filename)
    observations = historical_observations(reference)
    representative = observations[representative_run - 1]
    correct_counts = sorted(run["correct"] for run in observations)

    assert reference["architecture"] == architecture
    assert sum(reference["test_class_support"].values()) == 169
    assert len(observations) == 15
    assert reference["representative"]["run"] == representative_run
    assert (
        representative["correct"] == correct_counts[len(correct_counts) // 2] == correct
    )
    assert representative["stopping_epoch"] == epochs
    assert representative["accuracy_pct"] == pytest.approx(100 * correct / 169)


@pytest.mark.parametrize("records", ["ExampleModel", "HybridCNNLSTM"], indirect=True)
def test_analysis_reconstructs_metrics_and_writes_ordered_outputs(records, monkeypatch):
    def forbid_torch_load(*args, **kwargs):
        pytest.fail("Offline analysis must not deserialize checkpoint weights")

    monkeypatch.setattr("torch.load", forbid_torch_load)
    monkeypatch.setattr(
        "sar_classification.models.HybridCNNLSTM.forward",
        lambda *_: pytest.fail("Offline analysis must not run model inference"),
    )
    validation, selected = analyze(records.root, records.reference, records.output)
    assert selected == 11
    assert validation["matched_training_artifact_hashes"] == 15
    assert validation["validated_evaluations"] == 3
    summary = _read(records.output / "aggregate_statistics.json")
    assert summary["architecture"] == _read(records.reference)["architecture"]
    assert summary["total_epochs"] == 9
    assert summary["pooled_seconds_per_epoch"] == 2.0
    assert summary["run_metrics"]["accuracy_pct"]["mean"] == pytest.approx(175 / 3)
    assert summary["per_class"]["C"]["precision"]["n"] == 1
    report = _read(records.output / "representative_experiment.json")
    assert report["selection"]["seeds_tied_at_selected_accuracy"] == [10, 11]
    result = report["reproduced"]
    assert result["confusion_matrix"] == [[0, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert result["per_class"]["B"] == pytest.approx(
        {"precision": 2 / 3, "recall": 1, "f1": 0.8, "support": 2, "correct": 2}
    )
    assert result["per_class"]["C"]["precision"] is None
    assert result["macro_precision"] == pytest.approx(2 / 9)
    assert result["macro_f1"] == pytest.approx(0.8 / 3)
    assert result["balanced_accuracy"] == pytest.approx(1 / 3)
    comparison = _read(records.output / "historical_comparison.json")
    assert comparison["historical_total_epochs"] == 6
    assert comparison["historical_accuracy_pct"]["median"] == 50
    assert comparison["accuracy_difference_percentage_points"]["median"] == 0
    provenance = _read(records.output / "provenance.json")
    assert provenance["experiment_revision"] == "b" * 40
    assert provenance["analysis_code"]["analysis_source_file_sha256"]
    with (records.output / "per_run_results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["seed"]) for row in rows] == _SEEDS
    assert rows[1]["class_2_precision"] == ""
    assert "/original" not in (records.output / "provenance.json").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("records", ["HybridCNNLSTM"], indirect=True)
def test_offline_hybrid_history_requires_complete_batch_count(records):
    path = records.attempt / "history.csv"
    history = path.read_text(encoding="utf-8")
    path.write_text(history.replace("1,1.0,50,4,2,", "1,1.0,40,5,2,"), encoding="utf-8")
    status_path = records.root / "status.json"
    status = _read(status_path)
    status["runs"]["11"][0]["artifact_sha256"]["history.csv"] = fingerprint(path)
    write_json(status_path, status)
    with pytest.raises(
        ValueError, match="Seed 11: Inconsistent training history at epoch 1"
    ):
        analyze(records.root, records.reference, records.output)


@pytest.mark.parametrize("records", ["HybridCNNLSTM"], indirect=True)
@pytest.mark.parametrize(
    "field,match",
    [
        ("architecture", "Campaign architecture"),
        ("count", "Unexpected trainable parameter count"),
    ],
)
def test_offline_hybrid_reference_must_match_model(records, field, match):
    reference = _read(records.reference)
    if field == "architecture":
        reference["architecture"] = "TraditionalCNN"
    else:
        reference["representative"]["trainable_parameters"] -= 1
    write_json(records.reference, reference)
    with pytest.raises(ValueError, match=match):
        analyze(records.root, records.reference, records.output)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("status", "pending", "not training_complete"),
        ("specification_sha256", "bad", "specification SHA-256 mismatch"),
        ("completed_seeds", [10, 11], "completed seeds"),
        ("runs", {"10": [], "11": [], "12": []}, "Missing attempt records"),
    ],
)
def test_invalid_campaign_leaves_no_output(records, field, value, message):
    path = records.root / "status.json"
    write_json(path, {**_read(path), field: value})
    with pytest.raises(ValueError, match=message):
        analyze(records.root, records.reference, records.output)
    assert not records.output.exists()


def test_checkpoint_corruption_is_detected_by_hash(records):
    (records.attempt / "best_model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Seed 11: SHA-256 mismatch for best_model.pt"):
        analyze(records.root, records.reference, records.output)


@pytest.mark.parametrize(
    "change,message",
    [
        ("ordering", "Ordered test identifiers or targets differ"),
        ("targets", "Ordered test identifiers or targets differ"),
        ("duplicate", "Duplicate test identifiers"),
        ("count", "Expected exactly 4 predictions"),
        ("index", "Invalid class index"),
        ("digest", "ordered identifier digest disagrees"),
    ],
)
@pytest.mark.parametrize("records", ["ExampleModel", "HybridCNNLSTM"], indirect=True)
def test_inconsistent_predictions(records, change, message):
    directory = records.attempt / "evaluation"
    path = directory / "evaluation.json"
    report = _read(path)
    rows = list(zip(_ROWS, _TARGETS, _PREDICTIONS[1], strict=True))
    if change in ("ordering", "digest"):
        rows.reverse()
        if change == "ordering":
            report["input"]["ordered_identifiers_sha256"] = ordered_identifier_digest(
                reversed(_ROWS)
            )
    elif change == "targets":
        # Exchange targets where the predicted class is equal, preserving the matrix and counts.
        rows[0], rows[1] = (rows[0][0], 1, 1), (rows[1][0], 0, 1)
    elif change == "duplicate":
        rows[0] = (rows[1][0], 0, 1)
    elif change == "count":
        rows.pop()
    else:
        rows[0] = (rows[0][0], 10, 1)
    write_json(path, report)
    _write_predictions(directory / "predictions.csv", rows)
    with pytest.raises(ValueError, match=message):
        analyze(records.root, records.reference, records.output)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("accuracy_pct", 50.001, "accuracy disagree"),
        ("best_epoch", 1, "checkpoint metadata"),
        (
            "environment",
            {"git": {"commit": "c" * 40, "dirty": False}},
            "experiment revision",
        ),
        ("confusion_matrix", [[0, 1, 0], [0, 2, 0], [0, 1, 0]], "Confusion matrix"),
    ],
)
def test_inconsistent_evaluation(records, field, value, message):
    path = records.attempt / "evaluation/evaluation.json"
    write_json(path, {**_read(path), field: value})
    with pytest.raises(ValueError, match=message):
        analyze(records.root, records.reference, records.output)


def test_evaluation_provenance_must_match_across_runs(records):
    path = records.attempt / "evaluation/evaluation.json"
    report = _read(path)
    report["environment"]["numpy"] = "different environment"
    write_json(path, report)
    with pytest.raises(ValueError, match="Evaluation provenance differs across seeds"):
        analyze(records.root, records.reference, records.output)


def test_expected_test_support_is_checked(records):
    reference = _read(records.reference)
    reference["test_class_support"] = {"A": 2, "B": 1, "C": 1}
    write_json(records.reference, reference)
    with pytest.raises(ValueError, match="Unexpected test support for A"):
        analyze(records.root, records.reference, records.output)


def test_evaluation_metric_rounding(records):
    path = records.attempt / "evaluation/evaluation.json"
    report = _read(path)
    report["accuracy_pct"] += 1e-6
    report["per_class"]["B"]["precision"] = 0.666666667
    write_json(path, report)
    runs, _ = load_campaign(records.root.resolve(), load_reference(records.reference))
    assert runs[1].accuracy_pct == 50
    assert runs[1].per_class["B"]["precision"] == 2 / 3
    report["per_class"]["B"]["precision"] = 0.66666
    write_json(path, report)
    with pytest.raises(ValueError, match="precision disagrees"):
        analyze(records.root, records.reference, records.output)


def test_cli_refuses_existing_output_and_read_only_campaign(records, capsys):
    records.output.mkdir()
    sentinel = records.output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    assert (
        main(
            [
                "--campaign-dir",
                str(records.root),
                "--historical-reference",
                str(records.reference),
                "--output-dir",
                str(records.output),
            ]
        )
        == 1
    )
    assert "already exists" in capsys.readouterr().err
    assert sentinel.read_text(encoding="utf-8") == "keep"
    with pytest.raises(ValueError, match="outside the read-only campaign"):
        analyze(records.root, records.reference, records.root / "new")


def test_headless_figures_include_unmodified_zero_losses(records, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "TkAgg")
    pytest.importorskip("matplotlib")
    from sar_classification.analysis.figures import _training_loss

    runs, _ = load_campaign(records.root.resolve(), load_reference(records.reference))
    figure = _training_loss(runs)
    axis = figure.axes[0]
    figure.canvas.draw()
    assert axis.lines[0].get_ydata().tolist() == [1.0, 0.0, 0.25]
    assert axis.get_ylim()[0] == 0.0
    assert axis.transData.transform((2, 0))[1] < axis.transData.transform((2, 1e-10))[1]
    figure.clear()

    analyze(records.root, records.reference, records.output, figures=True)
    figure_dir = records.output / "figures"
    pngs, svgs = sorted(figure_dir.glob("*.png")), sorted(figure_dir.glob("*.svg"))
    assert len(pngs) == len(svgs) == 8
    for png, svg in zip(pngs, svgs, strict=True):
        assert png.stem == svg.stem
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert "<svg" in svg.read_text(encoding="utf-8")
