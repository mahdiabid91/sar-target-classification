"""End-to-end offline analysis of synthetic, fully registered ablation artifacts."""

import csv
import json
import math
import shutil
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import pytest
import torch
from test_corrected_campaign import unexpected
from test_corrected_experiment import read_json

from sar_classification import campaign as shared
from sar_classification._campaign_artifacts import fingerprint
from sar_classification.analysis import ablation, ablation_provenance, ablation_results
from sar_classification.analysis.ablation_provenance import (
    ARMS,
    FITTING_REVISION,
    SEEDS,
    campaign_name,
    expected_config,
)
from sar_classification.data.manifests import opensarship_torch_manifest
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training.checkpoint import write_json
from sar_classification.training.config import parse_config
from sar_classification.training.corrected_artifacts import (
    CHECKPOINT_NAME,
    HISTORY_FIELDS,
    MONITOR_SOURCES,
    fitting_fingerprints,
    write_predictions,
)
from sar_classification.training.corrected_history import float32, training_coverage
from sar_classification.training.corrected_validation import validate_corrected_run
from sar_classification.training.losses import resolve_fitting_loss
from sar_classification.training.metrics import classification_metrics
from sar_classification.training.runtime import ordered_identifier_digest

_DIGEST = "1" * 64
_STAMP = "2026-01-01T00:00:00+00:00"
_COUNTS = {"train": [99, 335, 104], "validation": [25, 84, 26]}


def _fixture_inputs(counts_by_partition=_COUNTS):
    inputs, files, partitions = {}, {}, {}
    for phase, (partition, counts) in zip(
        ("fitting", "validation"), counts_by_partition.items(), strict=True
    ):
        targets = [label for label, count in enumerate(counts) for _ in range(count)]
        ids = [f"{partition}/Patch_Cal/ship_x{i}_y0.tif" for i in range(len(targets))]
        manifests = opensarship_torch_manifest(
            "historical_archive", partition
        ).as_posix()
        for kind, names in (
            ("manifest", [manifests]),
            ("tiff", [f"OpenSARShip/{identifier}" for identifier in ids]),
            ("xml", [f"OpenSARShip/{partition}/Ship.xml"]),
        ):
            files.update(
                {name: {"kind": kind, "bytes": 10, "sha256": _DIGEST} for name in names}
            )
        inputs[phase] = {
            "dataset_root": "/synthetic/OpenSARShip",
            "archive_root": "/synthetic/historical_archive",
            "partition": partition,
            "samples": len(targets),
            "class_counts": counts,
            "ordered_identifiers_sha256": ordered_identifier_digest(ids),
            "ordered_identifier_labels_sha256": ordered_identifier_digest(
                f"{identifier}\t{label}"
                for identifier, label in zip(ids, targets, strict=True)
            ),
        }
        partitions[phase] = ids, targets
    return inputs, files, partitions


def _specification(architecture, arm, *, windows):
    name = campaign_name(architecture, arm)
    original = rf"X:\campaigns\{name}" if windows else f"/campaigns/{name}"
    config = asdict(parse_config(expected_config(architecture, arm)))
    del config["execution"]["seed"], config["execution"]["output_dir"]
    git = {"commit": FITTING_REVISION, "dirty": False}
    image = f"sha256:{_DIGEST}"
    registration = {}
    stem = name.replace("-", "_")
    for key, suffix in (("campaign", "_campaign.json"), ("single_run", ".json")):
        blob = ablation_provenance._git_blob(
            ablation_provenance._REPO, FITTING_REVISION, f"configs/{stem}{suffix}"
        )
        registration[key] = sha256(blob).hexdigest() if blob else _DIGEST
    inputs, files, partitions = _fixture_inputs()
    return {
        "schema_version": 3,
        "experiment_schema_version": 2,
        "run_artifact_schema_version": 1,
        "seeds": list(SEEDS),
        "effective_single_run": config,
        "campaign_directory": original,
        "created_at": _STAMP,
        "sequential": True,
        "fresh_initialization": True,
        "training_only": True,
        "provenance": {
            "git": git,
            "docker_image_id": image,
            "configuration_sha256": registration,
            "dataset_inventory_sha256": _DIGEST,
            "dataset_root": "/synthetic/OpenSARShip",
            "archive_root": "/synthetic/historical_archive",
            "class_order": list(OPENSARSHIP_CLASSES),
            "inputs": inputs,
            "input_files": files,
            "environment": {
                **{
                    key: "synthetic"
                    for key in (
                        "python",
                        "os",
                        "torch",
                        "torchvision",
                        "numpy",
                        "device_name",
                        "imageio",
                        "tifffile",
                    )
                },
                "git": git,
                "docker_image_id": image,
                "device": "cuda:0",
                "requested_device": "cuda:0",
                "dtype": "torch.float32",
                "requested_dtype": "float32",
                "actual_dtype": "float32",
                "amp": False,
                "tf32": False,
                "compiled": False,
                "deterministic_algorithms": True,
                "requested_deterministic": True,
                "cudnn_benchmark": False,
                "cudnn_deterministic": True,
                "cpu_threads": 2,
                "cuda_available": True,
                "cuda_version": "12.8",
                "cudnn_version": 90700,
                "cublas_workspace_config": ":4096:8",
            },
        },
    }, partitions


def _scoring(targets, epoch, seed, *, predictions=None, loss_sum=None):
    if predictions is None:
        predictions = targets if epoch >= 3 else [1] * len(targets)
    scores = classification_metrics(targets, predictions, OPENSARSHIP_CLASSES)
    per_class = scores["per_class"].values()
    correct = sum(
        target == prediction
        for target, prediction in zip(targets, predictions, strict=True)
    )
    n = len(targets)
    if loss_sum is None:
        loss_sum = n * (0.25 if epoch == 3 else 0.75) + (seed - 42)
    return {
        "epoch": epoch,
        "unweighted_cross_entropy": loss_sum / n,
        "cross_entropy_numerator": loss_sum,
        "cross_entropy_denominator": n,
        "expected_samples": n,
        "processed_samples": n,
        "correct_predictions": correct,
        "accuracy_pct": 100 * correct / n,
        "macro_f1": mean(score["f1"] for score in per_class),
        "balanced_accuracy": mean(score["recall"] for score in per_class),
        **scores,
    }, predictions


def _histories(config, seed, validation_targets, fitting_samples, score_fn):
    control = config.make_control()
    scheduler = SimpleNamespace(param_groups=[{"lr": config.protocol.learning_rate}])
    processed, denominator = training_coverage(config, fitting_samples)
    correct = min(177, processed)
    policy = config.policies.train
    accuracy = (
        float32(float32(100 * correct) / float32(processed))
        if policy.accuracy_arithmetic == "historical_float32"
        else 100 * correct / processed
    )
    history, validation, predictions = [], [], []
    for epoch in range(1, min(29, config.protocol.max_epochs) + 1):
        control.begin_epoch(scheduler)
        score, predicted = score_fn(validation_targets, epoch, seed)
        validation.append(score)
        predictions.append(predicted)
        ce_sum = processed * (0.5 if epoch == 2 else 0.625)
        objective_sum = ce_sum * 0.95 if config.loss.weighting != "none" else ce_sum
        objective = objective_sum / denominator
        monitor = config.protocol.monitor
        monitored = (
            objective
            if monitor == "training_loss"
            else score["unweighted_cross_entropy"]
        )
        control.record(epoch, monitored)
        history.append(
            {
                "optimization_objective": objective,
                "objective_numerator": objective_sum,
                "objective_denominator": denominator,
                "unweighted_training_ce": ce_sum / processed,
                "unweighted_ce_numerator": ce_sum,
                "unweighted_ce_denominator": processed,
                "processed_samples": processed,
                "expected_samples": fitting_samples,
                "correct_predictions": correct,
                "train_accuracy_pct": accuracy,
                "validation_ce": score["unweighted_cross_entropy"],
                "validation_accuracy_pct": score["accuracy_pct"],
                "validation_macro_f1": score["macro_f1"],
                "validation_balanced_accuracy": score["balanced_accuracy"],
                "monitor": monitor,
                "monitored_loss": monitored,
                "learning_rate": scheduler.param_groups[0]["lr"],
                **asdict(control.last_decision),
                "run_stop_reason": "early_stopping"
                if control.should_stop
                else "max_epochs"
                if epoch == config.protocol.max_epochs
                else "",
                "training_seconds": 0.5,
                "validation_seconds": 0.125,
                "epoch_seconds": 0.75,
            }
        )
        if control.should_stop:
            break
    return history, validation, predictions, control


def _write_attempt(
    root,
    config,
    provenance,
    partitions,
    seed,
    number,
    *,
    score_fn=_scoring,
    parameter_count=None,
):
    relative = shared._attempt_paths(seed, number)
    locations = shared._artifact_locations(relative)
    for key in ("stdout", "stderr"):
        path = root / locations[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    run = root / relative
    (run / "validation").mkdir(parents=True)
    write_json(run / "config.json", asdict(config))
    inputs = {
        phase: {key: value for key, value in record.items() if key != "class_counts"}
        | {"loader_seed": seed + (phase == "validation")}
        for phase, record in provenance["inputs"].items()
    }
    write_json(
        run / "environment.json",
        {**provenance["environment"], "seed": seed, "inputs": inputs},
    )
    fitting_samples = provenance["inputs"]["fitting"]["samples"]
    loss = resolve_fitting_loss(
        config.loss, partitions["fitting"][1], fitting_samples, torch.float32
    )
    write_json(
        run / "resolved_loss.json",
        {
            "artifact_schema_version": 1,
            "fitting_input": inputs["fitting"],
            **asdict(loss),
        },
    )
    validation_ids, targets = partitions["validation"]
    history, scoring, predictions, controller = _histories(
        config, seed, targets, fitting_samples, score_fn
    )
    with (run / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)
    (run / "validation_history.jsonl").write_text(
        "".join(json.dumps(score) + "\n" for score in scoring),
        encoding="utf-8",
        newline="\n",
    )
    (run / CHECKPOINT_NAME).write_bytes(b"deliberately not a tensor file")
    selected = {
        "file": CHECKPOINT_NAME,
        "epoch": controller.best_epoch,
        "monitor": config.protocol.monitor,
        "monitor_value": controller.best_loss,
        "monitor_source": MONITOR_SOURCES[config.protocol.monitor],
        "sha256": fingerprint(run / CHECKPOINT_NAME),
    }
    index = controller.best_epoch - 1
    prediction_hash = write_predictions(
        run / "validation/predictions.csv",
        validation_ids,
        SimpleNamespace(targets=targets, predictions=predictions[index]),
    )
    write_json(
        run / "validation/evaluation.json",
        {
            **{key: value for key, value in scoring[index].items() if key != "epoch"},
            "artifact_schema_version": 1,
            "status": "completed",
            "phase": "validation",
            "selected_checkpoint": selected,
            "policy": asdict(config.policies.validation),
            "input": inputs["validation"],
            "scoring_seconds": 0.125,
            "predictions_sha256": prediction_hash,
        },
    )
    epochs = len(history)
    write_json(
        run / "summary.json",
        {
            "artifact_schema_version": 1,
            "config_schema_version": 2,
            "status": "completed",
            "completed_epochs": epochs,
            "seed": seed,
            "parameter_count": parameter_count
            if parameter_count is not None
            else (
                10_020_931
                if config.model.architecture == "TraditionalCNN"
                else 6_168_579
            ),
            "stopping_reason": "early_stopping"
            if controller.should_stop
            else "max_epochs",
            "training_seconds": 0.5 * epochs,
            "epoch_validation_seconds": 0.125 * epochs,
            "selected_checkpoint": selected,
            "selected_validation_seconds": 0.125,
            "artifact_sha256": fitting_fingerprints(run, config),
            "total_fitting_seconds": 0.75 * epochs + 0.25,
        },
    )
    checked = validate_corrected_run(
        run,
        config,
        seed,
        provenance,
        tensors=False,
        expected_output=config.execution.output_dir,
    )
    return {
        "seed": seed,
        "attempt": number,
        **locations,
        **checked,
        "status": "completed",
        "returncode": 0,
        "error": None,
        "started_at": _STAMP,
        "ended_at": _STAMP,
        "duration_seconds": 0.75 * epochs + 1,
    }


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study").resolve()
    for architecture, arms in ARMS.items():
        for arm in arms:
            folder = root / campaign_name(architecture, arm)
            folder.mkdir()
            windows = architecture == "CNN-LSTM"
            frozen, partitions = _specification(architecture, arm, windows=windows)
            write_json(folder / "campaign.json", frozen)
            attempts = {}
            for seed in SEEDS:
                audit = (
                    [{"seed": seed, "attempt": 1, "status": "interrupted"}]
                    if seed == 42
                    else []
                )
                number = len(audit) + 1
                relative = shared._attempt_paths(seed, number)
                separator = "\\" if windows else "/"
                original = separator.join(
                    (frozen["campaign_directory"], *relative.parts)
                )
                template = frozen["effective_single_run"]
                config = parse_config(
                    {
                        **template,
                        "execution": {
                            **template["execution"],
                            "seed": seed,
                            "output_dir": original,
                        },
                    }
                )
                attempts[str(seed)] = [
                    *audit,
                    _write_attempt(
                        folder, config, frozen["provenance"], partitions, seed, number
                    ),
                ]
            write_json(
                folder / "status.json",
                {
                    "schema_version": 3,
                    "specification_sha256": fingerprint(folder / "campaign.json"),
                    "runs": attempts,
                    "status": "training_complete",
                    "completed_seeds": list(SEEDS),
                    "invalid_seed": None,
                    "error": None,
                    "updated_at": _STAMP,
                },
            )
    (root / "opensarship-cnn-pilot-v").mkdir()
    (root / "opensarship-cnn-ablation-v-repeat").mkdir()
    return root


def test_offline_study_and_figures(study, tmp_path, monkeypatch):
    for object_, key in ((torch, "load"), (torch.cuda, "_lazy_init")):
        monkeypatch.setattr(object_, key, unexpected)
    with_figures = True
    try:
        __import__("matplotlib")
    except ImportError:
        with_figures = False
    out = tmp_path / "analysis with spaces"
    args = ["--study-dir", str(study), "--output-dir", str(out)]
    assert ablation.main([*args, "--figures"] if with_figures else args) == 0
    with (out / "ablation_per_run.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["architecture"], r["arm"], int(r["seed"])) for r in rows] == [
        (architecture, arm, seed)
        for architecture, arms in ARMS.items()
        for arm in arms
        for seed in SEEDS
    ]
    assert rows[0]["validation_cargo_precision_proportion"] == ""
    assert rows[0]["selected_epoch"] == "2"
    assert rows[0]["diagnostic_minimum_epoch"] == "3"
    assert rows[0]["stopping_epoch"] == "17"
    assert rows[0]["optimizer_updates"] == str(17 * 17)
    assert rows[12]["optimizer_updates"] == str(17 * 16)
    assert rows[12]["processed_fitting_observations"] == str(17 * 512)
    assert len((out / "training_artifact_sha256.csv").read_text().splitlines()) == 271
    stats = read_json(out / "ablation_statistics.json")
    ce = stats["arms"]["CNN"]["H"]["validation_ce"]
    values = [(0.75 * 135 + i) / 135 for i in range(3)]
    assert list(ce["values_by_seed"].values()) == values
    assert (ce["mean"], ce["sample_sd"], ce["median"]) == (
        mean(values),
        stdev(values),
        values[1],
    )
    contrasts = read_json(out / "paired_contrasts.json")["adjacent"]
    assert len(contrasts) == 8
    change = contrasts[1]["differences"]
    assert change["validation_ce"]["mean"] == pytest.approx(-0.5)
    assert change["validation_cargo_precision_proportion"]["n"] == 0
    assert change["validation_cargo_precision_proportion"]["mean"] is None
    assert (
        change["validation_balanced_accuracy_proportion"]["unit"] == "percentage_points"
    )
    assert change["validation_balanced_accuracy_proportion"]["mean"] == pytest.approx(
        200 / 3
    )
    matched = read_json(out / "trajectory_comparisons.json")
    assert matched["strictness"]["CNN"]["pairs"]["42"][
        "exact_scientific_history_agreement"
    ]
    pair = matched["monitor"]["CNN"]["pairs"]["42"]
    assert pair["common_lr_prefix_epochs"] == 12
    assert pair["first_effective_learning_rate_divergence"]["epoch"] == 13
    assert not pair["unexpected_prefix_differences"]
    assert pair["reporting_only_fitting_accuracy"][
        "historical_float32_vs_integer_counts_epochs"
    ] == list(range(1, 13))
    provenance = read_json(out / "provenance.json")
    assert len(provenance["campaigns"]) == 10
    assert provenance["campaigns"][0]["excluded_attempts"][0]["status"] == "interrupted"
    assert not provenance["explicit_test_evaluation_artifacts"]["present"]
    assert "/synthetic/OpenSARShip" not in (out / "provenance.json").read_text()
    if with_figures:
        for name in ablation.FIGURES:
            assert (out / f"figures/{name}.png").read_bytes().startswith(b"\x89PNG")
            assert "<svg" in (out / f"figures/{name}.svg").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing", "Missing or relocated campaign"),
        ("incomplete", "Missing completed seeds"),
        ("duplicate_seed", "unique"),
        ("mismatched_seed", "expected seeds"),
        ("duplicate_attempt", "Invalid attempt records"),
        ("wrong_arm", "incorrect original campaign directory"),
        ("wrong_architecture", "incorrect original campaign directory"),
        ("inventory", "provenance differs in dataset_inventory_sha256"),
        ("tamper", "SHA-256 mismatch"),
    ],
)
def test_reject_invalid_study(study, tmp_path, case, error):
    root = shutil.copytree(study, tmp_path / "copy")
    folder = root / campaign_name("CNN", "S")
    spec_path, status_path = folder / "campaign.json", folder / "status.json"
    spec, status = read_json(spec_path), read_json(status_path)
    if case == "missing":
        folder.rename(folder.with_name("moved"))
    elif case == "incomplete":
        status["runs"]["43"] = []
        write_json(status_path, status)
    elif case == "duplicate_seed":
        spec["seeds"] = [42, 42, 44]
        write_json(spec_path, spec)
    elif case == "mismatched_seed":
        spec["seeds"] = [42, 44, 43]
        write_json(spec_path, spec)
        status["specification_sha256"] = fingerprint(spec_path)
        status["runs"] = {
            str(seed): status["runs"][str(seed)] for seed in spec["seeds"]
        }
        status["completed_seeds"] = spec["seeds"]
        write_json(status_path, status)
    elif case == "duplicate_attempt":
        status["runs"]["43"].append({**status["runs"]["43"][0], "attempt": 2})
        write_json(status_path, status)
    elif case in ("wrong_arm", "wrong_architecture"):
        original = root / campaign_name(
            "CNN" if case == "wrong_arm" else "CNN-LSTM", "H"
        )
        temporary = folder.rename(root / "swap")
        original.rename(folder)
        temporary.rename(original)
    elif case == "inventory":
        spec["provenance"]["dataset_inventory_sha256"] = "2" * 64
        write_json(spec_path, spec)
        status["specification_sha256"] = fingerprint(spec_path)
        write_json(status_path, status)
    elif case == "tamper":
        (folder / "seed-0042/attempt-002" / CHECKPOINT_NAME).write_bytes(b"changed")
    out = tmp_path / "output"
    with pytest.raises(ValueError, match=error):
        ablation.analyze(root, out)
    assert not out.exists()


def test_protocol_rejects_additional_changes(study):
    spec = read_json(study / campaign_name("CNN-LSTM", "B") / "campaign.json")
    spec["effective_single_run"]["protocol"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match=r"protocol.learning_rate"):
        ablation_provenance.verify_campaign_definition("CNN-LSTM", "B", spec)


def test_output_protection(study, tmp_path):
    with pytest.raises(ValueError, match="read-only"):
        ablation.analyze(study, study / "analysis")
    with pytest.raises(FileExistsError, match="overwrite"):
        ablation.analyze(study, tmp_path)
    link = tmp_path / "shortcut"
    try:
        link.symlink_to(study, target_is_directory=True)
    except OSError:
        return
    with pytest.raises(ValueError, match="read-only"):
        ablation.analyze(study, link / "new")


def test_explicit_test_scoring_path_inventory(tmp_path):
    (tmp_path / "seed-0042/attempt-001/evaluation").mkdir(parents=True)
    (tmp_path / "seed-0042/attempt-001/validation").mkdir()
    (tmp_path / "seed-0042/attempt-001/validation/evaluation.json").touch()
    assert ablation._explicit_test_paths(tmp_path) == [
        "seed-0042/attempt-001/evaluation"
    ]


def test_config_blobs_use_raw_committed_bytes(study, tmp_path):
    spec = read_json(study / campaign_name("CNN", "H") / "campaign.json")
    repo = ablation_provenance._REPO
    outputs = ablation_provenance.verify_config_blobs("CNN", "H", spec, repo=tmp_path)
    assert all(record["status"] == "unavailable" for record in outputs.values())
    outputs = ablation_provenance.verify_config_blobs("CNN", "H", spec, repo=repo)
    if any(record["status"] == "unavailable" for record in outputs.values()):
        pytest.skip("Frozen Git blobs are unavailable")
    for record in outputs.values():
        committed = ablation_provenance._git_blob(
            repo, FITTING_REVISION, record["path"]
        )
        crlf = committed.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        checkout = tmp_path / Path(record["path"]).name
        checkout.write_bytes(crlf)
        assert json.loads(checkout.read_bytes()) == json.loads(committed)
        assert fingerprint(checkout) != record["verified_sha256"]
    spec["provenance"]["configuration_sha256"]["campaign"] = "3" * 64
    with pytest.raises(ValueError, match="committed config SHA-256 mismatch"):
        ablation_provenance.verify_config_blobs("CNN", "H", spec, repo=repo)


def test_dynamics_ties_and_prefix_discrepancies(study):
    groups, _, _ = ablation._read_study(study)
    earlier, later = groups["CNN", "S"][42], groups["CNN", "V"][42]
    history = [dict(row) for row in earlier.history]
    history[2].update(monitored_loss=history[1]["best_loss"], checkpoint_updated=True)
    result = ablation_results.dynamics(
        history,
        earlier.validation_history,
        2,
        earlier.checked["selected_validation"],
        32,
    )
    assert result["equal_best_loss_epochs"] == [3]
    assert result["equal_loss_checkpoint_replacement_epochs"] == [3]
    assert result["epoch_distance_from_diagnostic_minimum"] == 1
    assert math.isclose(result["selected_minus_diagnostic_validation_ce"], 0.5)
    later.history[1]["objective_numerator"] += 0.00000001
    pair = ablation_results._monitor_pair(earlier, later, cnn=True)
    assert (
        pair["unexpected_prefix_differences"]["history.objective_numerator"]["epoch"]
        == 2
    )


def test_cost_ratio_and_relative_ce_denominators():
    def group(costs, losses):
        return {
            seed: SimpleNamespace(
                row=dict.fromkeys(ablation_results.METRIC_UNITS, 0)
                | {"total_fitting_seconds": cost, "validation_ce": loss}
            )
            for seed, cost, loss in zip(SEEDS, costs, losses, strict=True)
        }

    record = ablation_results.paired(
        group((10, 20, 70), (0, None, 2)), group((0, 10, 70), (3, 4, 3))
    )
    reduction = record["aggregate_costs"]["total_fitting_seconds"]
    assert reduction["reduction_from_aggregate_costs_pct"] == pytest.approx(20)
    change = record["relative_ce_changes_pct"]["validation_ce"]
    assert change["values_by_seed"] == {42: None, 43: None, 44: 50}
    assert change["n"] == 1
    assert change["sample_sd"] is None
