"""Exercise the comparison with synthetic, portable campaign records."""

import csv
import json
from types import SimpleNamespace

import pytest

from sar_classification._campaign_artifacts import _ARTIFACTS, fingerprint
from sar_classification.analysis.compare import analyze, main
from sar_classification.analysis.comparison_statistics import (
    _checkpoint_replay,
    _spearman,
)
from sar_classification.training.checkpoint import write_json
from sar_classification.training.metrics import classification_metrics
from sar_classification.training.runtime import ordered_identifier_digest

CLASSES = ["Cargo", "Bulk Carrier", "Container Ship"]
SUPPORT = dict(zip(CLASSES, (31, 105, 33), strict=True))
TARGETS = [0] * 31 + [1] * 105 + [2] * 33
IDENTIFIERS = [f"synthetic/{index}.tif" for index in range(len(TARGETS))]
SEEDS = list(range(42, 57))
CNN = "TraditionalCNN"
HYBRID = "HybridCNNLSTM"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _write_reference(path, architecture, revision, parameters, hybrid):
    representative = 6 if hybrid else 11
    source = "models/Test models/" + ("hybrid_CNN_LSTM" if hybrid else "trad_CNN")
    rows = [
        {
            "run": run,
            "correct": 105 + (run != representative),
            "stopping_epoch": 300 if not hybrid and run == 1 else 4,
            "best_epoch": 3,
            "best_training_loss": 0.01 if hybrid else 0,
            "training_seconds": 8 if hybrid else 12,
            "best_train_accuracy_pct": 100,
            "final_train_accuracy_pct": 99,
        }
        for run in range(1, 16)
    ]
    write_json(
        path,
        {
            "schema_version": 2,
            "dataset": "OpenSARShip",
            "architecture": architecture,
            "provenance": "Synthetic historical observations",
            "class_order": CLASSES,
            "test_class_support": SUPPORT,
            "runs": rows,
            "representative": {
                "run": representative,
                "best_epoch": 3,
                "trainable_parameters": parameters,
                "training_seconds": rows[representative - 1]["training_seconds"],
                "test_cross_entropy": 0.66,
                "confusion_matrix": [[0, 31, 0], [0, 105, 0], [0, 33, 0]],
            },
            "campaign": {
                "experiment_revision": revision,
                "seeds": SEEDS,
                "numpy_selection_observation": None,
            },
            "training_accuracy_samples": 672 if hybrid else 673,
            "source_csv_sha256": {
                f"{source}/perf_distribution.csv": "a" * 64,
                **{
                    f"{source}/{stem}_{run}.csv": "b" * 64
                    for run in range(1, 16)
                    for stem in ("loss", "acc", "time")
                },
            },
        },
    )


def _write_history(path, samples, epoch_seconds):
    _write_csv(
        path,
        [
            "epoch",
            "train_loss",
            "train_accuracy_pct",
            "processed_samples",
            "correct",
            "learning_rate",
            "epoch_seconds",
            "training_seconds",
            "stale_before",
            "lr_reduced",
            "checkpoint_updated",
            "stale_after",
            "best_epoch",
            "best_loss",
        ],
        (
            (
                epoch,
                loss,
                100 * correct / samples,
                samples,
                correct,
                0.001,
                epoch_seconds,
                epoch * epoch_seconds,
                0,
                False,
                epoch != 4,
                int(epoch == 4),
                min(epoch, 3),
                1 if epoch == 1 else 0,
            )
            for epoch, (loss, correct) in enumerate(
                (
                    (1, samples - 2),
                    (0, samples - 1),
                    (0, samples),
                    (1e-15, samples - 1),
                ),
                1,
            )
        ),
    )


def _write_evaluation(run, report, identifiers, targets, predictions):
    correct = sum(
        target == prediction
        for target, prediction in zip(targets, predictions, strict=True)
    )
    report.update(
        correct=correct,
        accuracy_pct=100 * correct / len(targets),
        **classification_metrics(targets, predictions, CLASSES),
    )
    report["input"]["ordered_identifiers_sha256"] = ordered_identifier_digest(
        identifiers
    )
    write_json(run / "evaluation/evaluation.json", report)
    _write_csv(
        run / "evaluation/predictions.csv",
        ("identifier", "target", "prediction"),
        zip(identifiers, targets, predictions, strict=True),
    )


def _campaign(root, reference, architecture, revision, *, hybrid):
    root.mkdir()
    parameters = 21 if hybrid else 42
    epoch_seconds = 2 if hybrid else 3
    _write_reference(reference, architecture, revision, parameters, hybrid)
    git = {"commit": revision, "dirty": False}
    training_env = {"device": "cuda:0", "git": git}
    eval_device = "cpu" if hybrid else "cuda:0"
    training_input = {
        "dataset_root": "/synthetic/data",
        "archive_root": "/synthetic/archive",
        "partition": "entire_train",
        "samples": 673,
        "ordered_identifiers_sha256": "c" * 64,
    }
    training = {
        "model": {"architecture": architecture, "num_classes": len(CLASSES)},
        "protocol": {
            "partition": "entire_train",
            "checkpoint_policy": "training_loss_less_or_equal",
            "max_epochs": 4,
            "batch_size": 32,
            "learning_rate": 0.001,
            "lr_patience": 1,
            "lr_factor": 0.2,
            "stop_patience": 2,
        },
        "execution": {
            "device": "cuda:0",
            "workers": 0,
            "cache_samples": True,
            "deterministic": True,
        },
    }
    write_json(
        root / "campaign.json",
        {
            "schema_version": 1,
            "seeds": SEEDS,
            "effective_single_run": training,
            "sequential": True,
            "fresh_initialization": True,
            "training_only": True,
            "provenance": {
                "git": git,
                "environment": training_env,
                "input": training_input,
                "dataset_inventory_sha256": "d" * 64,
            },
        },
    )
    status = {
        "schema_version": 1,
        "status": "training_complete",
        "completed_seeds": SEEDS,
        "specification_sha256": fingerprint(root / "campaign.json"),
        "runs": {},
    }
    for seed in SEEDS:
        relative = f"seed-{seed:04d}/attempt-001"
        run = root / relative
        (run / "evaluation").mkdir(parents=True)
        execution = {
            **training["execution"],
            "seed": seed,
            "output_dir": f"/original/{relative}",
        }
        environment = {**training_env, "input": training_input}
        summary = {
            "status": "completed",
            "seed": seed,
            "parameter_count": parameters,
            "completed_epochs": 4,
            "best_epoch": 3,
            "best_loss": 0.0,
            "final_train_loss": 1e-15,
            "training_seconds": 4 * epoch_seconds,
            "stopping_reason": "max_epochs",
        }
        write_json(run / "config.json", {**training, "execution": execution})
        write_json(run / "environment.json", environment)
        write_json(run / "summary.json", summary)
        _write_history(run / "history.csv", 672 if hybrid else 673, epoch_seconds)
        (run / "best_model.pt").write_bytes(b"opaque synthetic checkpoint")
        status["runs"][str(seed)] = [
            {
                **summary,
                "environment": environment,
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
        predictions = [1] * len(TARGETS)
        predictions[: int(hybrid) + int(seed > 52)] = [0] * (
            int(hybrid) + int(seed > 52)
        )
        _write_evaluation(
            run,
            {
                "status": "completed",
                "checkpoint": "best_model.pt",
                "best_epoch": 3,
                "best_training_loss": 0.0,
                "test_cross_entropy": (seed - 40) / 10,
                "samples": len(TARGETS),
                "input": {
                    **training_input,
                    "partition": "test",
                    "samples": len(TARGETS),
                },
                "execution": {**execution, "device": eval_device},
                "environment": {**training_env, "device": eval_device},
            },
            IDENTIFIERS,
            TARGETS,
            predictions,
        )
    write_json(root / "status.json", status)


@pytest.fixture
def inputs(tmp_path):
    cnn, hybrid = tmp_path / "cnn", tmp_path / "hybrid"
    refs = tmp_path / "refs"
    refs.mkdir()
    cnn_reference, hybrid_reference = refs / "cnn.json", refs / "hybrid.json"
    _campaign(
        cnn,
        cnn_reference,
        CNN,
        "dfbae12f3a3df3017214ada9c6cdcecd21563ecd",
        hybrid=False,
    )
    _campaign(
        hybrid,
        hybrid_reference,
        HYBRID,
        "e5a26be88dab87c091cff8ed9657f4c29cbda6ca",
        hybrid=True,
    )
    output = tmp_path / "output"
    return SimpleNamespace(
        cnn=cnn,
        hybrid=hybrid,
        cnn_reference=cnn_reference,
        hybrid_reference=hybrid_reference,
        output=output,
        args=(cnn, hybrid, cnn_reference, hybrid_reference, output),
    )


def test_four_way_analysis(inputs, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("Comparative analysis attempted to deserialize weights")

    monkeypatch.setattr("torch.load", unexpected_load)
    provenance = analyze(*inputs.args)
    assert provenance["shared_reproduced_test_partition"][
        "ordered_identifiers_sha256"
    ] == ordered_identifier_digest(IDENTIFIERS)
    assert provenance["shared_reproduced_test_partition"][
        "ordered_targets_sha256"
    ] == ordered_identifier_digest(map(str, TARGETS))
    for architecture, device in ((CNN, "cuda:0"), (HYBRID, "cpu")):
        recorded = provenance["sources"][architecture]
        assert recorded["evaluation_environment"]["device"] == device
        assert recorded["training_environment"]["device"] == "cuda:0"
        assert recorded["validation"]["matched_training_artifact_hashes"] == 75
        assert recorded["validation"]["validated_evaluations"] == 15

    with (inputs.output / "comparative_per_run.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 60
    assert {row["group"] for row in rows} == {
        f"{source}_{model}"
        for source in ("historical", "reproduced")
        for model in (CNN, HYBRID)
    }
    for row in rows:
        if row["provenance_category"] == "historical":
            assert row["run_identifier_type"] == "historical_run_number"
            assert 1 <= int(row["run_identifier"]) <= 15
            assert row["test_cross_entropy"] == row["class_1_f1"] == ""
        else:
            assert row["run_identifier_type"] == "reproduction_seed"
            assert int(row["run_identifier"]) in SEEDS
            assert float(row["best_training_loss"]) == 0
            assert float(row["best_train_accuracy_pct"]) == 100
            assert float(row["final_train_accuracy_pct"]) < 100

    stats = _read(inputs.output / "comparative_statistics.json")
    for group in stats["groups"].values():
        assert group["experiments"] == 15
        assert (
            group["run_metrics"]["accuracy_pct"]["sample_sd_unit"]
            == "percentage_points"
        )
    historical = stats["groups"][f"historical_{CNN}"]
    assert historical["run_metrics"]["test_cross_entropy"]["n"] == 0
    assert historical["run_metrics"]["test_cross_entropy"]["median"] is None
    assert historical["per_class"]["Bulk Carrier"]["recall"]["maximum"] is None
    assert (
        stats["groups"][f"reproduced_{CNN}"]["run_metrics"]["best_training_loss"][
            "minimum"
        ]
        == 0
    )
    for result in stats["architecture_efficiency"].values():
        assert result["cnn_to_hybrid_total_duration_ratio"] == pytest.approx(
            result["cnn_to_hybrid_epoch_count_ratio"]
            * result["cnn_to_hybrid_pooled_seconds_per_epoch_ratio"]
        )
        assert result["parameter_reduction_pct"] == 50
    assert (
        stats["architecture_efficiency"]["reproduced"][
            "cnn_to_hybrid_total_duration_ratio"
        ]
        == 1.5
    )
    macro = stats["reproduced_class_comparison"]["macro_mean_difference_contributions"]
    assert macro["balanced_accuracy"]["largest_absolute_contributors"][0] == "Cargo"

    reps = _read(inputs.output / "representative_comparison.json")["groups"]
    assert [row["run_identifier"] for row in reps.values()] == [11, 49, 6, 49]
    assert reps[f"reproduced_{CNN}"]["selection"][
        "seeds_tied_at_selected_accuracy"
    ] == list(range(42, 53))
    old = reps[f"historical_{CNN}"]
    assert old["test_cross_entropy"] == 0.66
    assert old["confusion_row_normalized"] == [[0, 1, 0]] * 3
    assert old["per_class"]["Cargo"]["precision"] is None
    assert old["per_class"]["Bulk Carrier"]["recall"] == 1
    assert old["macro_f1"] == pytest.approx(210 / 274 / 3)
    assert old["balanced_accuracy"] == pytest.approx(1 / 3)

    dynamics = _read(inputs.output / "training_dynamics.json")
    assert dynamics["regimes"][f"historical_{CNN}"]["long"]["run_identifiers"] == [1]
    empty = dynamics["regimes"][f"reproduced_{HYBRID}"]["long"]
    assert empty["available"] is False and empty["n"] == 0
    assert empty["run_metrics"]["accuracy_pct"]["mean"] is None
    replay = dynamics["reproduced_checkpoint_replay"][f"reproduced_{CNN}"]
    assert replay["totals"] == {
        "strict_improvements": 30,
        "equal_minimum_loss_replacements": 15,
        "zero_loss_epochs": 30,
    }
    assert replay["runs"][0]["first_zero_loss_epoch"] == 2
    assert replay["runs"][0]["replayed_best_epoch"] == 3
    assert dynamics["historical_checkpoint_audit"]["source"].startswith("docs/")
    assert "Unavailable" in (inputs.output / "comparative_report.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "case,message",
    [
        ("dataset", "Expected OpenSARShip"),
        ("architecture", "Expected TraditionalCNN"),
        ("campaign_architecture", "Campaign architecture"),
        ("class_order", "class order"),
        ("supports", "class supports"),
        ("legacy", "schema version 2"),
        ("missing", "Missing or relocated JSON"),
        ("malformed", "Invalid JSON"),
        ("representative", "historical representative"),
        ("revision", "frozen revision"),
        ("campaign_revision", "Campaign experiment revision"),
        ("seeds", "reproduction seeds"),
        ("training_hash", "SHA-256 mismatch"),
        ("missing_evaluation", "Missing or relocated JSON"),
    ],
)
def test_invalid_comparison_inputs(inputs, case, message):
    args = list(inputs.args)
    ref = inputs.cnn_reference
    data = _read(ref)
    if case == "architecture":
        args[2] = inputs.hybrid_reference
    elif case == "missing":
        args[2] = ref.with_name("missing.json")
    elif case == "malformed":
        ref.write_text("{", encoding="utf-8")
    elif case in ("campaign_architecture", "campaign_revision"):
        spec_path = inputs.cnn / "campaign.json"
        spec = _read(spec_path)
        if case == "campaign_architecture":
            spec["effective_single_run"]["model"]["architecture"] = HYBRID
        else:
            spec["provenance"]["git"]["commit"] = "e" * 40
        write_json(spec_path, spec)
        status = _read(inputs.cnn / "status.json")
        status["specification_sha256"] = fingerprint(spec_path)
        write_json(inputs.cnn / "status.json", status)
    elif case == "training_hash":
        (inputs.cnn / "seed-0042/attempt-001/best_model.pt").write_bytes(b"changed")
    elif case == "missing_evaluation":
        (inputs.cnn / "seed-0042/attempt-001/evaluation/evaluation.json").unlink()
    else:
        if case == "dataset":
            data["dataset"] = "Synthetic"
        elif case == "class_order":
            data["class_order"] = CLASSES[::-1]
            matrix = data["representative"]["confusion_matrix"]
            data["representative"]["confusion_matrix"] = [
                row[::-1] for row in matrix[::-1]
            ]
        elif case == "supports":
            data["test_class_support"]["Cargo"] += 1
            data["test_class_support"]["Container Ship"] -= 1
            data["representative"]["confusion_matrix"][0][1] += 1
            data["representative"]["confusion_matrix"][2][1] -= 1
        elif case == "legacy":
            data["schema_version"] = 1
            del data["training_accuracy_samples"], data["source_csv_sha256"]
            del data["representative"]["confusion_matrix"]
            data["runs"] = [
                {key: row[key] for key in ("run", "correct", "stopping_epoch")}
                for row in data["runs"]
            ]
        elif case == "representative":
            del data["representative"]["confusion_matrix"]
        elif case == "revision":
            data["campaign"]["experiment_revision"] = "e" * 40
        elif case == "seeds":
            data["campaign"]["seeds"] = SEEDS[:-1]
        write_json(ref, data)
    with pytest.raises(ValueError, match=message):
        analyze(*args)
    assert not inputs.output.exists()


@pytest.mark.parametrize("field", ["identifiers", "targets"])
def test_campaign_test_sets_must_match(inputs, field):
    identifiers, targets = IDENTIFIERS.copy(), TARGETS.copy()
    if field == "identifiers":
        identifiers[0], identifiers[1] = identifiers[1], identifiers[0]
    else:
        targets[30], targets[31] = targets[31], targets[30]
    for seed in SEEDS:
        run = inputs.hybrid / f"seed-{seed:04d}/attempt-001"
        with (run / "evaluation/predictions.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            predictions = [int(row["prediction"]) for row in csv.DictReader(handle)]
        _write_evaluation(
            run,
            _read(run / "evaluation/evaluation.json"),
            identifiers,
            targets,
            predictions,
        )
    with pytest.raises(
        ValueError, match=f"Ordered test {field} differ between campaigns"
    ):
        analyze(*inputs.args)
    assert not inputs.output.exists()


def test_unsafe_output_directories(inputs):
    for path in (
        inputs.cnn / "new",
        inputs.hybrid / "new",
        inputs.cnn_reference,
        inputs.cnn.parent,
    ):
        with pytest.raises(ValueError, match="overlaps"):
            analyze(*inputs.args[:-1], path)
    inputs.output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        analyze(*inputs.args)


def test_rank_associations_with_ties_and_missing_observations():
    rows = [
        {"x": x, "y": y}
        for x, y in zip([0, 0, 1, 2, 3], [3, 2, 2, 1, None], strict=True)
    ]
    assert _spearman(rows, "x", "y") == {
        "n": 4,
        "spearman_rho": pytest.approx(-5 / 6),
        "unavailable_reason": None,
    }
    assert _spearman(rows[:2], "x", "y")["unavailable_reason"] == "constant variable"
    result = _spearman(rows[3:], "x", "y")
    assert result["n"] == 1 and result["spearman_rho"] is None
    assert result["unavailable_reason"] == "insufficient paired observations"


def test_checkpoint_replay_uses_exact_equality():
    run = SimpleNamespace(
        seed=42,
        history=((0.125, 75), (0.12500000000000003, 75), (0.125, 75), (0.1, 75)),
        best_epoch=4,
        best_training_loss=0.1,
    )
    assert _checkpoint_replay(run) == {
        "run_identifier": 42,
        "strict_improvements": 2,
        "equal_minimum_loss_replacements": 1,
        "zero_loss_epochs": 0,
        "first_zero_loss_epoch": None,
        "replayed_best_epoch": 4,
    }
    run.best_epoch = 3
    with pytest.raises(ValueError, match="disagrees"):
        _checkpoint_replay(run)


def test_comparative_cli_figures(inputs, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    options = (
        "--cnn-campaign-dir",
        "--cnn-lstm-campaign-dir",
        "--cnn-reference",
        "--cnn-lstm-reference",
        "--output-dir",
    )
    arguments = [
        value
        for pair in zip(options, map(str, inputs.args), strict=True)
        for value in pair
    ]
    assert main([*arguments, "--figures"]) == 0
    generated = inputs.output / "figures"
    names = {
        "accuracy_distribution",
        "stopping_epochs",
        "computational_efficiency",
        "representative_confusion",
        "reproduced_class_f1_recall",
        "training_loss_vs_test_accuracy",
        "test_cross_entropy_vs_stopping_epoch",
    }
    assert {path.name for path in generated.iterdir()} == {
        f"{name}.{extension}" for name in names for extension in ("png", "svg")
    }
    for name in names:
        assert (generated / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert "<svg" in (generated / f"{name}.svg").read_text(encoding="utf-8")
