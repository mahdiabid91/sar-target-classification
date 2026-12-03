"""Exercise portable validation and analysis with a genuine synthetic CPU matrix."""

import csv
import hashlib
import os
import shutil
import statistics
import subprocess
import sys
import time
import weakref
from collections import Counter
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_corrected_experiment import _manifest, read_json, tiny_config, write_partition

from sar_classification import _final_evaluation_evidence as evaluation_evidence
from sar_classification import (
    campaign,
    campaign_corrected,
    campaign_fixed_budget,
)
from sar_classification import (
    final_fitting_completion as completion,
)
from sar_classification import final_fitting_evaluation as authorized
from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification._campaign_lock import campaign_lock
from sar_classification.analysis import final_fitting, fixed_budget_campaign
from sar_classification.analysis._portable_campaign import original_path
from sar_classification.analysis.final_fitting_spec import (
    STUDY_CANONICAL,
    SYNTHETIC,
    load_study,
)
from sar_classification.data import dataset, manifests
from sar_classification.data.opensarship import (
    OPENSARSHIP_CLASSES,
    opensarship_class_label,
)
from sar_classification.models.cnn import TraditionalCNN
from sar_classification.models.cnn_lstm import HybridCNNLSTM
from sar_classification.training import (
    checkpoint_resolution,
    corrected_experiment,
    fixed_budget_evaluation,
    fixed_budget_experiment,
    runtime,
)
from sar_classification.training.checkpoint import write_json
from sar_classification.training.fixed_budget_artifacts import parameter_count

SEEDS = (59, 57)
ARMS = (("A", "C2"), ("A", "L0"), ("B", "C2"), ("B", "L0"))
EVALUATION_FILES = ("evaluation/evaluation.json", "evaluation/predictions.csv")
REPO = Path(__file__).resolve().parents[1]


def digest(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def partition(name, ids, labels):
    return {
        "partition": name,
        "samples": len(ids),
        "class_counts": [labels.count(i) for i in range(3)],
        "ordered_identifiers_sha256": digest(ids),
        "ordered_identifier_labels_sha256": digest(
            f"{i}\t{y}" for i, y in zip(ids, labels, strict=True)
        ),
    }


def synthetic_bundle(root):
    bundle = root / "bundle"
    images, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    train, labels = write_partition(images, archive, "train", (1, 7, 1), pixels=True)
    valid, valid_labels = write_partition(
        images, archive, "validation", (5, 0, 0), pixels=True
    )
    test, test_labels = write_partition(
        images, archive, "test", (31, 105, 33), pixels=True
    )
    combined = train[::2] + valid + train[1::2]
    combined_labels = labels[::2] + valid_labels + labels[1::2]
    _manifest(archive, "entire_train").write_text(",".join(combined), encoding="utf-8")
    files = {
        path.relative_to(bundle).as_posix(): {
            "kind": {".txt": "manifest", ".tif": "tiff", ".xml": "xml"}[path.suffix],
            "bytes": path.stat().st_size,
            "sha256": fingerprint(path),
        }
        for path in bundle.rglob("*")
        if path.is_file()
    }
    write_json(
        bundle / "inventory.json",
        {"files": [{"path": name, **detail} for name, detail in sorted(files.items())]},
    )
    manifests = {
        name: {"path": _manifest(archive, name).relative_to(bundle).as_posix()}
        for name in ("train", "validation", "entire_train")
    }
    for record in manifests.values():
        record.update(files[record["path"]])
    common = {
        name: entry
        for name, entry in files.items()
        if entry["kind"] != "manifest" and not name.startswith("OpenSARShip/test/")
    }

    def mapping(*names):
        selected = common | {
            manifests[name]["path"]: files[manifests[name]["path"]] for name in names
        }
        counts = Counter(entry["kind"] for entry in selected.values())
        return {
            "input_files_sha256": record_sha256(selected),
            **{f"{kind}_count": count for kind, count in counts.items()},
        }

    fitting = {
        "phases": {
            "fitting": partition("train", train, labels),
            "validation": partition("validation", valid, valid_labels),
            "entire_train": partition("entire_train", combined, combined_labels),
        },
        "class_order": list(OPENSARSHIP_CLASSES),
        "dataset_inventory_sha256": fingerprint(bundle / "inventory.json"),
        "manifests": manifests,
        "input_file_fingerprints": {
            "strategy_a": mapping("train", "validation"),
            "strategy_b_expected": mapping("entire_train"),
            "tiff_and_xml_input_files_sha256": record_sha256(common),
        },
    }
    scoring = partition("test", test, test_labels)
    del scoring["ordered_identifier_labels_sha256"]
    return bundle, (images, archive), fitting, scoring


def synthetic_spec(root, fitting, scoring):
    models = {}
    for family, candidate, name in (
        ("CNN", "C2", "cnn"),
        ("CNN-LSTM", "L0", "cnn_lstm"),
    ):
        config = tiny_config(root, name)
        with torch.device("meta"):
            size = parameter_count(config.model.build())
        models[candidate] = {
            "family": family,
            "objective": "unweighted",
            "trainable_parameters": size,
            "model": asdict(config.model),
        }
    return {
        "schema_version": 1,
        "study_id": "synthetic-final-fitting",
        "protocol_id": SYNTHETIC,
        "record_type": "scientific_study_specification",
        "models": models,
        "shared": {
            "seeds": list(SEEDS),
            "execution": {
                "device": "cpu",
                "workers": 0,
                "dtype": "float32",
                "cache_samples": True,
                "deterministic": True,
            },
            "protocol": {
                "batch_size": 4,
                "shuffle": False,
                "optimizer": "Adam",
                "learning_rate": 0.001,
                "betas": [0.9, 0.999],
                "epsilon": 1e-8,
                "weight_decay": 0,
                "amsgrad": False,
            },
            "loss": asdict(config.loss),
            "policies": asdict(config.policies),
            "optimizer_runtime": {"foreach": False, "fused": False},
            "campaign": {
                "sequential": True,
                "fresh_initialization": True,
                "training_only": True,
            },
        },
        "inputs": fitting,
        "strategies": {
            "A": {
                "corrected_single_run_schema_version": 2,
                "protocol": {
                    "partition": "train",
                    "validation_partition": "validation",
                    "max_epochs": 3,
                    "monitor": "validation_loss",
                    "lr_factor": 0.2,
                    "lr_patience": 10,
                    "stop_patience": 15,
                    "checkpoint_comparison": "strict",
                    "min_delta": 0,
                },
            },
            "B": {
                "protocol": {"partition": "entire_train", "validation_partition": None},
                "fitting_samples": 14,
                "complete_epochs": 3,
                "batches_per_epoch": 4,
                "optimizer_updates": 12,
                "processed_observations": 42,
            },
        },
        "experiment_matrix": {
            "campaigns": [
                {"strategy": arm, "candidate_id": candidate, "seeds": list(SEEDS)}
                for arm, candidate in ARMS
            ],
            "campaign_count": 4,
            "fitting_run_count": 4 * len(SEEDS),
            "checkpoint_warm_start": False,
            "seed_replacement": False,
            "test_informed_model_or_protocol_selection": False,
        },
        "final_evaluation_and_reporting": {
            "test_input": scoring,
            "test_partition": "test",
            "scoring": {
                "batch_size": 4,
                "shuffle": False,
                "objective": "unweighted",
                "phase_policy": "shared.policies.test",
                "execution": "shared.execution",
                "model_mode": "eval",
                "gradients_enabled": False,
                "loader_seed": "(fitting seed + 2) modulo 2**32",
            },
        },
    }


def synthetic_git(repo, paths):
    def git(*args, stdin=None):
        return (
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Synthetic",
                    "-c",
                    "user.email=synthetic@example.invalid",
                    *args,
                ],
                cwd=repo,
                check=True,
                input=stdin,
                capture_output=True,
            )
            .stdout.decode()
            .strip()
        )

    git("init", "--quiet")
    entries = []
    for path in paths:
        stored = git(
            "hash-object",
            "-w",
            "--stdin",
            stdin=path.read_bytes().replace(b"\r\n", b"\n"),
        )
        entries.append(f"100644 blob {stored}\t{path.name}\n")
    tree = git("mktree", stdin="".join(entries).encode())
    return git("commit-tree", tree, "-m", "Synthetic configuration blobs")


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    root = tmp_path_factory.mktemp("final_fitting")
    bundle, roots, fitting, scoring = synthetic_bundle(root)
    config_repo = root / "blob-repo"
    config_repo.mkdir()
    study_path = root / "study.json"
    write_json(study_path, synthetic_spec(root, fitting, scoring))
    study = load_study(study_path, git_root=config_repo, allow_synthetic=True)
    paths = {}
    for arm, candidate in ARMS:
        single = config_repo / f"{arm}-{candidate}.json"
        plan = config_repo / f"{arm}-{candidate}-campaign.json"
        config = study.experiment(arm, candidate)
        write_json(single, asdict(config))
        write_json(
            plan,
            {
                "schema_version": 3 if arm == "A" else 1,
                "training_config": single.name,
                "device": "cpu",
                "workers": 0,
                "seeds": list(SEEDS),
                "sequential": True,
                "fresh_initialization": True,
                "training_only": True,
                **(
                    {"max_epochs": 3, "deterministic": True, "cache_samples": True}
                    if arm == "A"
                    else {"fitting_mode": "fixed_budget"}
                ),
            },
        )
        paths[f"{arm}:{candidate}"] = {"campaign": plan.name, "single_run": single.name}
    revision = synthetic_git(config_repo, list(config_repo.glob("*.json")))
    preflight_path = root / "preflight.json"
    write_json(
        preflight_path,
        {
            "schema_version": 1,
            "study_canonical_sha256": study.canonical_sha256,
            "fitting_revision": revision,
            "original_input_roots": dict(
                zip(("dataset_root", "archive_root"), map(str, roots), strict=True)
            ),
            "entire_train_ordered_identifier_labels_sha256": (
                fitting["phases"]["entire_train"]["ordered_identifier_labels_sha256"]
            ),
            "configuration_paths": paths,
        },
    )
    original, scored = {}, {}
    failed = iter((1, -2))

    def train(command, stdout, stderr, lock):
        options = dict(zip(command[3::2], command[4::2], strict=False))
        run_path = Path(options["--output-dir"])
        if run_path.parents[1].name == "B-C2" and options["--seed"] == str(SEEDS[0]):
            code = next(failed, 0)
            if code:
                return code
        arm = "A" if command[2].endswith("corrected") else "B"
        _, candidate = Path(options["--config"]).stem.split("-")
        base = study.experiment(arm, candidate)
        config = replace(
            base,
            execution=replace(
                base.execution, seed=int(options["--seed"]), output_dir=str(run_path)
            ),
        )
        trainer = (
            corrected_experiment.train_corrected_experiment
            if arm == "A"
            else fixed_budget_experiment.train_fixed_budget_experiment
        )
        trainer(config, *roots)
        return 0

    threads = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(
            campaign, "_git_record", lambda: {"commit": revision, "dirty": False}
        )
        mp.setattr(runtime, "_git_info", lambda: {"commit": revision, "dirty": False})
        mp.setattr(campaign, "_check_locations", lambda *_: None)
        mp.setattr(campaign, "_run_training", train)

        def probe(execution, source):
            device = runtime.configure_execution(execution)
            return runtime.corrected_environment(execution, device, torch.float32)

        mp.setattr(campaign, "_probe_runtime", probe)
        mp.delenv("SAR_DGX_IMAGE_ID", raising=False)
        mp.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        mp.setenv("OMP_NUM_THREADS", "2")
        # Match the runtime observed by fresh evaluator processes.
        evaluator = evaluation_evidence._probe_runtime(
            evaluation_evidence.evaluator_settings(study, study.seeds[0]),
            evaluation_evidence._PROBE,
        )
        torch.set_num_threads(evaluator["cpu_threads"])
        try:
            for arm, candidate in ARMS:
                module = campaign_corrected if arm == "A" else campaign_fixed_budget
                plan = module.load_campaign(
                    config_repo / paths[f"{arm}:{candidate}"]["campaign"]
                )
                output = root / "original" / f"{arm}-{candidate}"
                original[arm, candidate] = output
                if (arm, candidate) == ("B", "C2"):
                    assert module.run_campaign(plan, bundle, output) == 1
                    assert (
                        module.run_campaign(plan, bundle, output, retry=SEEDS[0]) == 130
                    )
                    assert (
                        module.run_campaign(plan, bundle, output, retry=SEEDS[0]) == 0
                    )
                else:
                    assert module.run_campaign(plan, bundle, output) == 0
                copy = shutil.copytree(output, root / "scored" / output.name)
                scored[arm, candidate] = copy
                for entries in read_json(copy / "status.json")["runs"].values():
                    run = copy / entries[-1]["run_dir"]
                    scorer = (
                        corrected_experiment.evaluate_corrected_experiment
                        if arm == "A"
                        else fixed_budget_evaluation.evaluate_fixed_budget_experiment
                    )
                    scorer(run, *roots, **({} if arm == "A" else {"batch_size": 4}))
        finally:
            torch.set_num_threads(threads)
    # A changed working-tree file must never be used in place of its Git blob.
    (config_repo / paths["B:C2"]["single_run"]).write_text("null", encoding="utf-8")
    return SimpleNamespace(
        study=study_path,
        preflight=preflight_path,
        repo=config_repo,
        fitting=original,
        scored=scored,
        bundle=bundle,
    )


def kwargs(matrix, scope):
    return {
        "preflight_path": matrix.preflight,
        "scope": scope,
        "git_root": matrix.repo,
        "allow_synthetic": True,
    }


def snapshot(paths):
    return {
        str(path): fingerprint(path)
        for root in paths
        for path in root.rglob("*")
        if path.is_file()
    }


def load(matrix, paths, scope):
    return final_fitting.validate_study(matrix.study, paths, **kwargs(matrix, scope))


def test_fitting_and_post_evaluation_replay(matrix, tmp_path, monkeypatch):
    def forbidden(*args, **kw):
        pytest.fail(
            f"Unexpected training, evaluation, input access or tensor load: {args}"
        )

    input_root = matrix.bundle
    original_open = Path.open

    def open_path(path, *args, **kw):
        if path.is_relative_to(input_root):
            forbidden(path)
        return original_open(path, *args, **kw)

    monkeypatch.setattr(Path, "open", open_path)
    for obj, name in (
        (torch, "load"),
        (torch.cuda, "_lazy_init"),
        (dataset, "OpenSARShipDataset"),
        (corrected_experiment, "train_corrected_experiment"),
        (corrected_experiment, "_score_test"),
        (fixed_budget_experiment, "train_fixed_budget_experiment"),
        (fixed_budget_evaluation, "evaluate_fixed_budget_experiment"),
    ):
        monkeypatch.setattr(obj, name, forbidden)

    for scope, source, expected_artifacts, figure_count in (
        ("fitting_only", matrix.fitting, 60, 2),
        ("post_evaluation", matrix.scored, 76, 5),
    ):
        before = snapshot(source.values())
        output = tmp_path / scope
        result = final_fitting.analyze(
            matrix.study, source, output, figures=True, **kwargs(matrix, scope)
        )
        relocated = {
            key: shutil.copytree(path, tmp_path / f"copy-{scope}-{i}")
            for i, (key, path) in enumerate(source.items())
        }
        replay = tmp_path / f"replay-{scope}"
        final_fitting.analyze(matrix.study, relocated, replay, **kwargs(matrix, scope))
        for filename in (
            "per_run.json",
            "per_run.csv",
            "group_statistics.json",
            "paired_differences.csv",
            "paired_statistics.json",
            "artifact_sha256.csv",
        ):
            assert (output / filename).read_bytes() == (replay / filename).read_bytes()
        assert len(list((output / "figures").glob("*.svg"))) == figure_count
        assert len(list((output / "figures").glob("*.png"))) == figure_count
        assert len(result.artifacts) == expected_artifacts
        assert snapshot(source.values()) == before
        for row in result.artifacts:
            run = source[
                row["strategy"], row["candidate_id"]
            ] / campaign._attempt_paths(row["seed"], row["attempt"])
            assert row["sha256"] == fingerprint(run / row["artifact"])
        a, b = (result.groups[arm, "C2"] for arm in ("A", "B"))
        assert tuple(a) == tuple(b) == SEEDS
        assert b[59]["attempt"] == 3
        assert b[59]["optimizer_updates"] == b[59]["checkpoint_optimizer_updates"] == 12
        assert b[59]["processed_observations"] == 42
        assert (
            b[59]["validation_samples"] is None and b[59]["selected_validation"] is None
        )
        assert (
            b[59]["epoch_validation_seconds"] is None
            and b[59]["selected_validation_seconds"] is None
        )
        assert all(
            run["optimizer_updates"] == 9 and run["processed_observations"] == 27
            for run in a.values()
        )
        assert any(
            run["checkpoint_optimizer_updates"] < run["optimizer_updates"]
            for run in a.values()
        )
        assert all(
            run["checkpoint_optimizer_updates"] == 3 * run["checkpoint_epoch"]
            and run["checkpoint_processed_observations"] == 9 * run["checkpoint_epoch"]
            for run in a.values()
        )
        assert (a[59]["test"] is None) is (scope == "fitting_only")
        stats = read_json(output / "paired_statistics.json")["groups"][0]["metrics"]
        assert stats["optimizer_updates"]["mean"] == 3
        assert stats["optimizer_updates"]["sample_sd"] == 0
        values = [
            b[seed]["checkpoint_optimizer_updates"]
            - a[seed]["checkpoint_optimizer_updates"]
            for seed in SEEDS
        ]
        expected = stats["checkpoint_optimizer_updates"]
        assert [
            expected[key]
            for key in ("mean", "sample_sd", "median", "minimum", "maximum")
        ] == [
            statistics.mean(values),
            statistics.stdev(values),
            statistics.median(values),
            min(values),
            max(values),
        ]
        if scope == "post_evaluation":
            values = [
                b[seed]["test"]["accuracy_pct"] - a[seed]["test"]["accuracy_pct"]
                for seed in SEEDS
            ]
            assert stats["test.accuracy_pct"]["mean"] == statistics.mean(values)
            assert stats["test.accuracy_pct"]["sample_sd"] == statistics.stdev(values)
            stats_file = read_json(output / "group_statistics.json")
            precision = stats_file["groups"][0]["metrics"][
                "test.per_class.Cargo.precision"
            ]
            observed = [
                a[seed]["test"]["per_class"]["Cargo"]["precision"] for seed in SEEDS
            ]
            assert precision["undefined"] == observed.count(None)
            assert any(
                row["undefined"] > 0
                for group in stats_file["groups"]
                for metric, row in group["metrics"].items()
                if metric.startswith("test.per_class") and metric.endswith("precision")
            )
        audit = result.provenance["campaigns"][2]["registered_attempts"]["59"]
        assert [entry["status"] for entry in audit] == [
            "failed",
            "interrupted",
            "completed",
        ]


@pytest.mark.parametrize(
    "fault",
    [
        "wrong-seeds",
        "duplicate-completed",
        "bad-code",
        "file",
        "rehashed-summary",
        "checkpoint",
        "path",
        "blob",
        "runtime",
        "configuration",
        "inputs",
        "wrong-strategy",
        "wrong-model",
    ],
)
def test_fixed_budget_campaign_rejects_tampering(matrix, tmp_path, fault):
    path = shutil.copytree(matrix.fitting["B", "C2"], tmp_path / "campaign")
    spec_path, status_path = path / "campaign.json", path / "status.json"
    spec, status = read_json(spec_path), read_json(status_path)
    attempt = status["runs"]["59"][-1]
    run = path / attempt["run_dir"]
    paths = read_json(matrix.preflight)["configuration_paths"]["B:C2"]
    if fault == "wrong-seeds":
        status["runs"]["58"] = status["runs"].pop("57")
    elif fault == "duplicate-completed":
        status["runs"]["59"][0]["status"] = "completed"
    elif fault == "bad-code":
        attempt["returncode"] = 1
    elif fault == "file":
        (run / "history.csv").unlink()
    elif fault == "rehashed-summary":
        summary = read_json(run / "summary.json")
        summary["terminal_checkpoint"]["terminal_epoch"] = 2
        write_json(run / "summary.json", summary)
        attempt["artifact_sha256"]["summary.json"] = fingerprint(run / "summary.json")
        attempt["terminal_checkpoint"]["terminal_epoch"] = 2
    elif fault == "checkpoint":
        shutil.copyfile(
            path / status["runs"]["57"][-1]["checkpoint"], path / attempt["checkpoint"]
        )
    elif fault == "path":
        attempt["checkpoint"] = "../terminal_model.pt"
    elif fault == "blob":
        paths["single_run"] = "missing.json"
    elif fault == "runtime":
        spec["provenance"]["environment"]["amp"] = True
    elif fault == "configuration":
        spec["effective_single_run"]["loss"]["name"] = "different"
    elif fault == "inputs":
        spec["provenance"]["inputs"]["fitting"]["ordered_labels"].reverse()
    elif fault == "wrong-strategy":
        path = matrix.fitting["A", "C2"]
    elif fault == "wrong-model":
        paths = read_json(matrix.preflight)["configuration_paths"]["B:L0"]
    write_json(spec_path, spec)
    status["specification_sha256"] = fingerprint(spec_path)
    write_json(status_path, status)
    with pytest.raises(ValueError):
        fixed_budget_campaign.load_completed_campaign(
            path, configuration_paths=paths, git_root=matrix.repo
        )


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "partial",
        "role",
        "epoch",
        "metrics",
        "order",
        "labels",
        "extra",
        "failed",
        "runtime",
    ],
)
@pytest.mark.parametrize("arm", ["A", "B"])
def test_post_evaluation_rejects_tampering(matrix, tmp_path, arm, fault):
    paths = matrix.scored.copy()
    path = paths[arm, "C2"] = shutil.copytree(paths[arm, "C2"], tmp_path / "campaign")
    status = read_json(path / "status.json")
    out = path / status["runs"]["59"][-1]["run_dir"] / "evaluation"
    report_path, csv_path = (out / Path(name).name for name in EVALUATION_FILES)
    report = read_json(report_path)
    if fault == "missing":
        shutil.rmtree(out)
    elif fault == "partial":
        csv_path.unlink()
    elif fault == "role":
        report["selected_checkpoint"]["role"] = "training_selected_best"
    elif fault == "epoch":
        report["selected_checkpoint"]["epoch" if arm == "A" else "terminal_epoch"] = (
            1
            + (
                report["selected_checkpoint"][
                    "epoch" if arm == "A" else "terminal_epoch"
                ]
            )
        )
    elif fault == "metrics":
        report["macro_f1"] = 1.0
    elif fault == "failed":
        report["status"] = "failed"
    elif fault == "runtime":
        report["environment"]["tf32"] = True
    elif fault == "extra":
        (out / "unregistered.csv").write_text("extra", encoding="utf-8")
    else:
        with csv_path.open(newline="", encoding="utf-8") as file:
            header, *rows = csv.reader(file)
        if fault == "order":
            rows[0], rows[1] = rows[1], rows[0]
        else:
            rows[0][1] = str((int(rows[0][1]) + 1) % 3)
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([header, *rows])
        report["predictions_sha256"] = fingerprint(csv_path)
    if out.exists():
        write_json(report_path, report)
    with pytest.raises(ValueError):
        load(matrix, paths, "post_evaluation")


def test_study_scope_output_and_production_boundaries(matrix, tmp_path):
    with pytest.raises(ValueError, match="unexpected test evaluation paths"):
        load(matrix, matrix.scored, "fitting_only")
    with pytest.raises(ValueError, match="test evaluation paths"):
        load(matrix, matrix.fitting, "post_evaluation")
    for paths in ({}, matrix.fitting | {("B", "L1"): tmp_path}):
        with pytest.raises(ValueError, match="campaign keys"):
            load(matrix, paths, "fitting_only")
    for left, right in ((("A", "C2"), ("A", "L0")), (("A", "C2"), ("B", "C2"))):
        wrong = matrix.fitting | {
            left: matrix.fitting[right],
            right: matrix.fitting[left],
        }
        with pytest.raises(ValueError):
            load(matrix, wrong, "fitting_only")
    with pytest.raises(ValueError, match="read-only"):
        final_fitting.analyze(
            matrix.study,
            matrix.fitting,
            matrix.fitting["A", "C2"] / "analysis",
            **kwargs(matrix, "fitting_only"),
        )
    with pytest.raises(FileExistsError, match="overwrite"):
        final_fitting.analyze(
            matrix.study, matrix.fitting, tmp_path, **kwargs(matrix, "fitting_only")
        )
    empty = tmp_path / "failed"
    with pytest.raises(ValueError):
        final_fitting.analyze(
            matrix.study, matrix.fitting, empty, **kwargs(matrix, "post_evaluation")
        )
    assert not empty.exists()

    path = REPO / "configs/opensarship_final_fitting_study.json"
    study = load_study(path, git_root=REPO)
    assert study.canonical_sha256 == STUDY_CANONICAL
    assert (
        study.record["inputs"]["phases"]["entire_train"][
            "ordered_identifier_labels_sha256"
        ]
        is None
    )
    with pytest.raises(ValueError, match="Independent fitting preflight"):
        final_fitting.validate_study(
            path, matrix.fitting, preflight_path=None, scope="fitting_only"
        )
    with pytest.raises(ValueError, match="preflight study binding"):
        final_fitting.validate_study(
            path, matrix.fitting, preflight_path=matrix.preflight, scope="fitting_only"
        )
    with pytest.raises(ValueError, match="Unsupported"):
        load_study(matrix.study, git_root=REPO)
    invalid = tmp_path / "modified.json"
    write_json(invalid, study.record | {"study_id": "different"})
    with pytest.raises(ValueError, match="frozen"):
        load_study(invalid, git_root=REPO)


def test_portable_original_path_semantics():
    assert (
        str(original_path("/output/study") / "seed-0059") == "/output/study/seed-0059"
    )
    assert (
        str(original_path(r"C:\output\study") / "seed-0059")
        == r"C:\output\study\seed-0059"
    )
    for path in ("relative/study", "/output/../study", r"C:\output\..\study"):
        with pytest.raises(ValueError):
            original_path(path)


def _replace_original_paths(record, paths):
    if isinstance(record, dict):
        return {
            key: _replace_original_paths(value, paths) for key, value in record.items()
        }
    if isinstance(record, list):
        return [_replace_original_paths(value, paths) for value in record]
    return paths.get(record, record)


def posix_execution_copy(matrix, tmp_path, *, scored):
    # Take genuine CPU artifacts and model the path fields emitted on POSIX.
    # All scientifically meaningful fields and all prediction/checkpoint bytes are identical.
    paths = {}
    preflight = read_json(matrix.preflight)
    roots = preflight["original_input_roots"]
    replacements = {value: f"/bundle/{Path(value).name}" for value in roots.values()}
    preflight_path = tmp_path / "preflight.json"
    write_json(preflight_path, _replace_original_paths(preflight, replacements))
    for key, source in (matrix.scored if scored else matrix.fitting).items():
        local = paths[key] = shutil.copytree(source, tmp_path / f"backup-{source.name}")
        posix_campaign = f"/output/{source.name}"
        spec_path, status_path = local / "campaign.json", local / "status.json"
        spec, status = read_json(spec_path), read_json(status_path)
        original_dir = spec["campaign_directory"]
        replacements[original_dir] = posix_campaign
        for attempts in status["runs"].values():
            for attempt in attempts:
                execution = attempt["effective_config"]["execution"]
                replacements[execution["output_dir"]] = (
                    f"{posix_campaign}/{attempt['run_dir']}"
                )
        write_json(spec_path, _replace_original_paths(spec, replacements))
        status = _replace_original_paths(status, replacements)
        status["specification_sha256"] = fingerprint(spec_path)
        for history in status["runs"].values():
            attempt = history[-1]
            run = local / attempt["run_dir"]
            hashes = attempt["artifact_sha256"]
            summary_path = run / "summary.json"
            summary = read_json(summary_path)
            for artifact in hashes:
                if artifact.endswith(".json") and artifact != "summary.json":
                    path = run / artifact
                    write_json(
                        path, _replace_original_paths(read_json(path), replacements)
                    )
                    hashes[artifact] = fingerprint(path)
            summary["artifact_sha256"] = {
                k: v for k, v in hashes.items() if k != "summary.json"
            }
            write_json(summary_path, summary)
            hashes["summary.json"] = fingerprint(summary_path)
            if scored:
                evaluation = run / EVALUATION_FILES[0]
                report = _replace_original_paths(read_json(evaluation), replacements)
                if key[0] == "B":
                    report["fitting_artifact_sha256"] = hashes
                write_json(evaluation, report)
        write_json(status_path, status)
    return paths, preflight_path


def test_posix_execution_records_in_a_relocated_copy(matrix, tmp_path):
    paths, preflight_path = posix_execution_copy(matrix, tmp_path, scored=True)
    original = load(matrix, matrix.scored, "post_evaluation")
    relocated = final_fitting.validate_study(
        matrix.study,
        paths,
        **(kwargs(matrix, "post_evaluation") | {"preflight_path": preflight_path}),
    )
    for key, runs in relocated.groups.items():
        for seed, row in runs.items():
            assert (
                row["original_output_dir"]
                == f"/output/{row['campaign']}/{row['run_dir']}"
            )
            expected = original.groups[key][seed] | {
                "original_output_dir": row["original_output_dir"]
            }
            assert row == expected
            assert (
                relocated.evaluations[key][seed].test_input["dataset_root"]
                == "/bundle/OpenSARShip"
            )


def completion_options(matrix, **options):
    return {
        "preflight_path": matrix.preflight,
        "git_root": matrix.repo,
        "allow_synthetic": True,
    } | options


@pytest.fixture(scope="module")
def completed_manifest(matrix, tmp_path_factory):
    path = tmp_path_factory.mktemp("fitting-completion") / "manifest.json"
    record = completion.publish_completion_manifest(
        matrix.study, matrix.fitting, path, **completion_options(matrix)
    )
    return path, record


def _seal_completion(record):
    record["manifest_sha256"] = record_sha256(
        {key: value for key, value in record.items() if key != "manifest_sha256"}
    )


def test_completion_publication_cpu_isolation_and_immutable_record(
    matrix, tmp_path, monkeypatch, capsys
):
    def forbidden(*args, **kw):
        pytest.fail(
            f"Unexpected data access, fitting, optimizer, scoring or CUDA: {args}"
        )

    original_open = Path.open

    def open_path(path, *args, **kw):
        if path.is_relative_to(matrix.bundle) or path.name == "test_split.txt":
            forbidden(path)
        return original_open(path, *args, **kw)

    monkeypatch.setattr(Path, "open", open_path)
    for obj, name in (
        (torch.cuda, "_lazy_init"),
        (torch.cuda, "is_available"),
        (torch.optim.Optimizer, "__init__"),
        (TraditionalCNN, "forward"),
        (HybridCNNLSTM, "forward"),
        (dataset, "OpenSARShipDataset"),
        (manifests, "read_manifest"),
        (runtime, "make_dataset"),
        (corrected_experiment, "make_dataset"),
        (fixed_budget_experiment, "make_dataset"),
        (fixed_budget_evaluation, "_score_test"),
        (runtime, "OpenSARShipDataset"),
        (corrected_experiment, "train_corrected_experiment"),
        (corrected_experiment, "evaluate_corrected_experiment"),
        (corrected_experiment, "_score_test"),
        (fixed_budget_experiment, "train_fixed_budget_experiment"),
        (fixed_budget_evaluation, "evaluate_fixed_budget_experiment"),
    ):
        monkeypatch.setattr(obj, name, forbidden)

    loaded, models = [], []
    real_load = torch.load

    def restricted_load(source, *args, **kw):
        assert isinstance(source, BytesIO)
        assert kw == {"map_location": "cpu", "weights_only": True}
        loaded.append(hashlib.sha256(source.getvalue()).hexdigest())
        return real_load(source, *args, **kw)

    real_restore = checkpoint_resolution._restore

    def restored_model(*args):
        assert all(ref() is None for ref in models)
        model = real_restore(*args)
        assert all(t.device.type == "cpu" for t in model.state_dict().values())
        models.append(weakref.ref(model))
        return model

    monkeypatch.setattr(torch, "load", restricted_load)
    monkeypatch.setattr(checkpoint_resolution, "_restore", restored_model)
    rng = torch.get_rng_state().clone()
    before = snapshot(matrix.fitting.values())
    directory = tmp_path / "manifest-output"
    directory.mkdir()
    path = directory / "fitting_completion_manifest.json"
    args = [
        "--manifest",
        str(path),
        "--study",
        str(matrix.study),
        "--preflight",
        str(matrix.preflight),
        "--git-root",
        str(matrix.repo),
        "--synthetic",
    ]
    for (arm, candidate), root in reversed(list(matrix.fitting.items())):
        args += ["--campaign", f"{arm}:{candidate}={root}"]
    assert completion.main(["publish", *args]) == 0
    assert "full restricted CPU tensor validation for 8 runs" in capsys.readouterr().out
    record = completion.read_completion_manifest(path)
    before_seal = record["manifest_sha256"]
    _seal_completion(record)
    assert record["manifest_sha256"] == before_seal
    fitting = record["fitting_identity"]
    assert record["status"] == "fitting_complete"
    assert fitting["counts"] == {"campaigns": 4, "runs": 8, "artifacts": 60}
    assert fitting["matrix"] == [
        {"strategy": arm, "candidate_id": candidate, "seeds": list(SEEDS)}
        for arm, candidate in ARMS
    ]
    registered_checkpoints = []
    assert all(ref() is None for ref in models)
    for (arm, candidate), entry in zip(ARMS, fitting["campaigns"], strict=True):
        root = matrix.fitting[arm, candidate]
        assert entry["original_directory"] == str(root)
        assert entry["status_sha256"] == fingerprint(root / "status.json")
        for seed, run in zip(SEEDS, entry["runs"], strict=True):
            assert run["seed"] == seed
            checkpoint = run["checkpoint"]
            status = read_json(root / "status.json")["runs"][str(seed)]
            hashes = status[-1]["artifact_sha256"]
            assert run["artifact_sha256"] == hashes
            assert run["attempt"] == status[-1]["attempt"]
            for name, digest in hashes.items():
                assert digest == fingerprint(root / run["run_dir"] / name)
            if arm == "A":
                assert len(hashes) == 9
                assert checkpoint["role"] == "validation_selected_best"
                assert checkpoint["filename"] == "best_model.pt"
                assert run["optimization"]["accounting"].startswith("derived")
            else:
                assert len(hashes) == 6
                assert checkpoint["role"] == "terminal"
                assert checkpoint["filename"] == "terminal_model.pt"
                assert run["completed_epochs"] == checkpoint["epoch"] == 3
                assert run["optimization"]["optimizer_updates"] == 12
                assert run["optimization"]["processed_observations"] == 42
                assert run["optimization"]["accounting"].startswith("recorded")
            assert checkpoint["dtype"] == "float32"
            assert (
                checkpoint["serialized_size_bytes"]
                == (root / run["run_dir"] / checkpoint["filename"]).stat().st_size
            )
            registered_checkpoints.append(checkpoint["sha256"])
    assert loaded == registered_checkpoints
    retry = fitting["campaigns"][2]["runs"][0]
    assert retry["attempt"] == 3
    assert [entry["status"] for entry in retry["attempt_history"]] == [
        "failed",
        "interrupted",
        "completed",
    ]
    assert completion.main(["verify", *args, "--metadata-only"]) == 0
    assert "metadata and hashes for 8 runs" in capsys.readouterr().out
    assert loaded == registered_checkpoints
    assert completion.main(["verify", *args]) == 0
    assert loaded == registered_checkpoints * 2
    assert torch.equal(torch.get_rng_state(), rng)
    assert list(directory.iterdir()) == [path]
    assert snapshot(matrix.fitting.values()) == before


def test_completion_relocation_and_future_fitting_comparison(
    matrix, completed_manifest, tmp_path
):
    path, record = completed_manifest
    relocated = {
        key: shutil.copytree(root, tmp_path / f"relocated-{root.name}")
        for key, root in matrix.fitting.items()
    }
    assert (
        completion.verify_completion_manifest(
            path, matrix.study, relocated, **completion_options(matrix)
        )
        == record
    )
    independently_validated = load(matrix, matrix.scored, "post_evaluation")
    completion.compare_fitting_identity(record, independently_validated)
    with pytest.raises(ValueError, match="unexpected test evaluation paths"):
        completion.verify_completion_manifest(
            path, matrix.study, matrix.scored, **completion_options(matrix)
        )


def test_completion_posix_original_identities(matrix, tmp_path):
    fitting, evidence = posix_execution_copy(matrix, tmp_path, scored=False)
    options = completion_options(matrix, preflight_path=evidence)
    path = tmp_path / "posix.json"
    record = completion.publish_completion_manifest(
        matrix.study, fitting, path, **options
    )
    final = record["fitting_identity"]
    assert final["preflight"]["original_input_roots"] == {
        "dataset_root": "/bundle/OpenSARShip",
        "archive_root": "/bundle/historical_archive",
    }
    relocated = {
        key: shutil.copytree(root, tmp_path / f"portable-{root.name}")
        for key, root in fitting.items()
    }
    assert (
        completion.verify_completion_manifest(path, matrix.study, relocated, **options)
        == record
    )
    for campaign_record in final["campaigns"]:
        original = f"/output/{campaign_record['name']}"
        assert campaign_record["original_directory"] == original
        for run in campaign_record["runs"]:
            assert run["original_output_dir"] == f"{original}/{run['run_dir']}"


def test_completion_create_and_production_boundaries(matrix, tmp_path, monkeypatch):
    options = completion_options(matrix)
    record = completion.create_completion_payload(
        matrix.study, matrix.fitting, **options
    )
    assert record["fitting_identity"]["counts"]["runs"] == 8
    assert not list(tmp_path.iterdir())

    def forbidden(*args, **kw):
        pytest.fail("Invalid study or preflight reached checkpoint restoration")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(ValueError, match="Unsupported"):
        completion.create_completion_payload(
            matrix.study, matrix.fitting, **(options | {"allow_synthetic": False})
        )
    with pytest.raises(ValueError, match="Independent fitting preflight"):
        completion.create_completion_payload(
            matrix.study, matrix.fitting, **(options | {"preflight_path": None})
        )
    production = REPO / "configs/opensarship_final_fitting_study.json"
    production_options = options | {"git_root": REPO, "allow_synthetic": False}
    with pytest.raises(ValueError, match="preflight study binding"):
        completion.create_completion_payload(
            production, matrix.fitting, **production_options
        )
    evidence = read_json(matrix.preflight)
    evidence["study_canonical_sha256"] = STUDY_CANONICAL
    evidence_path = tmp_path / "preflight.json"
    evidence["entire_train_ordered_identifier_labels_sha256"] = None
    write_json(evidence_path, evidence)
    production_options["preflight_path"] = evidence_path
    with pytest.raises(ValueError, match="Independent entire_train ordered label"):
        completion.create_completion_payload(
            production, matrix.fitting, **production_options
        )
    evidence["entire_train_ordered_identifier_labels_sha256"] = read_json(
        matrix.preflight
    )["entire_train_ordered_identifier_labels_sha256"]
    write_json(evidence_path, evidence)
    with pytest.raises(ValueError):
        completion.create_completion_payload(
            production, matrix.fitting, **production_options
        )


def _terminal_attempt(root):
    status = read_json(root / "status.json")
    attempt = status["runs"]["57"][-1]
    run = root / attempt["run_dir"]
    return status, attempt, run, read_json(run / "summary.json")


def _save_terminal_evidence(root, status, attempt, run, summary):
    attempt["terminal_checkpoint"] = summary["terminal_checkpoint"]
    write_json(run / "summary.json", summary)
    attempt["artifact_sha256"]["summary.json"] = fingerprint(run / "summary.json")
    write_json(root / "status.json", status)


@pytest.mark.parametrize(
    "fault",
    [
        "missing-campaign",
        "extra-campaign",
        "missing-seed",
        "extra-seed",
        "duplicate-seed",
        "incomplete",
        "subprocess",
        "runtime",
        "config",
        "input",
        "preflight-labels",
        "corrupt",
        "role",
        "filename",
        "epoch",
        "size",
        "unregistered-checkpoint",
        "test-artifacts",
    ],
)
def test_completion_rejects_bad_fitting_metadata(matrix, tmp_path, monkeypatch, fault):
    paths = dict(matrix.fitting)
    key = ("B", "C2")
    evidence = matrix.preflight
    root = paths[key] = shutil.copytree(paths[key], tmp_path / "campaign")
    status, attempt, run, summary = _terminal_attempt(root)
    if fault == "missing-campaign":
        del paths[key]
    elif fault == "extra-campaign":
        paths["A", "other"] = tmp_path
    elif fault in ("missing-seed", "extra-seed"):
        if fault == "missing-seed":
            del status["runs"]["57"]
        else:
            status["runs"]["60"] = []
        write_json(root / "status.json", status)
    elif fault in ("duplicate-seed", "runtime", "config", "input"):
        spec_path = root / "campaign.json"
        spec = read_json(spec_path)
        if fault == "duplicate-seed":
            spec["seeds"][1] = spec["seeds"][0]
        elif fault == "runtime":
            spec["provenance"]["environment"]["amp"] = True
        elif fault == "config":
            spec["effective_single_run"]["protocol"]["learning_rate"] = 0.02
        else:
            spec["provenance"]["inputs"]["fitting"]["ordered_labels"].reverse()
        write_json(spec_path, spec)
        status["specification_sha256"] = fingerprint(spec_path)
        write_json(root / "status.json", status)
    elif fault in ("incomplete", "subprocess"):
        if fault == "subprocess":
            attempt["returncode"] = 1
        else:
            attempt["status"] = "interrupted"
        write_json(root / "status.json", status)
    elif fault == "preflight-labels":
        changed = read_json(evidence)
        changed["entire_train_ordered_identifier_labels_sha256"] = "0" * 64
        evidence = tmp_path / "independent-preflight.json"
        write_json(evidence, changed)
    elif fault == "corrupt":
        (run / "history.csv").write_bytes(b"corrupt")
    elif fault in ("role", "filename", "epoch", "size"):
        field, value = {
            "role": ("role", "validation_selected_best"),
            "filename": ("filename", "best_model.pt"),
            "epoch": ("terminal_epoch", 2),
            "size": ("serialized_size_bytes", 1),
        }[fault]
        summary["terminal_checkpoint"][field] = value
        _save_terminal_evidence(root, status, attempt, run, summary)
    elif fault == "unregistered-checkpoint":
        unregistered = root / status["runs"]["59"][0]["run_dir"] / "terminal_model.pt"
        unregistered.parent.mkdir(parents=True, exist_ok=True)
        (run / "terminal_model.pt").rename(unregistered)
    else:
        failed = root / status["runs"]["59"][0]["run_dir"] / "evaluation"
        failed.mkdir(parents=True, exist_ok=True)
        write_json(failed / "evaluation.json", {"test": "unexpected"})

    def forbidden(*args, **kw):
        pytest.fail("Invalid fitting metadata reached checkpoint restoration")

    monkeypatch.setattr(torch, "load", forbidden)
    path = tmp_path / "manifest.json"
    with pytest.raises(ValueError):
        completion.publish_completion_manifest(
            matrix.study,
            paths,
            path,
            **completion_options(matrix, preflight_path=evidence),
        )
    assert not path.exists()


class _UnsupportedCheckpoint:
    pass


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("keys", "Checkpoint keys"),
        ("shape", "Incompatible checkpoint tensor"),
        ("dtype", "Incompatible checkpoint tensor"),
        ("nonfinite", "Nonfinite checkpoint tensor"),
        ("object", "Weights only load failed"),
    ],
)
def test_completion_rehashed_tensors_require_full_validation(
    matrix, completed_manifest, tmp_path, monkeypatch, fault, error
):
    paths = dict(matrix.fitting)
    key = ("B", "L0")
    root = paths[key] = shutil.copytree(paths[key], tmp_path / "final-campaign")
    status, attempt, run, summary = _terminal_attempt(root)
    checkpoint = run / "terminal_model.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    first = next(iter(state))
    if fault == "keys":
        del state[first]
    elif fault == "shape":
        state[first] = state[first].reshape(-1)
    elif fault == "dtype":
        state[first] = state[first].to(torch.float64)
    elif fault == "nonfinite":
        state[first].flatten()[0] = float("nan")
    else:
        state = _UnsupportedCheckpoint()
    torch.save(state, checkpoint)
    digest, size = fingerprint(checkpoint), checkpoint.stat().st_size
    summary["terminal_checkpoint"].update(sha256=digest, serialized_size_bytes=size)
    summary["artifact_sha256"][checkpoint.name] = digest
    attempt["artifact_sha256"][checkpoint.name] = digest
    _save_terminal_evidence(root, status, attempt, run, summary)
    options = completion_options(matrix)
    path = tmp_path / "completion.json"
    real_load = torch.load
    loaded = []

    def restricted_load(source, *args, **kw):
        assert isinstance(source, BytesIO)
        assert kw == {"map_location": "cpu", "weights_only": True}
        loaded.append(hashlib.sha256(source.getvalue()).hexdigest())
        return real_load(source, *args, **kw)

    monkeypatch.setattr(torch, "load", restricted_load)
    validated = load(matrix, paths, "fitting_only")
    assert validated.groups[key][57]["checkpoint_sha256"] == digest
    assert loaded == []
    with pytest.raises(ValueError, match=f"B:L0 seed 57 attempt 1: .*{error}"):
        completion.publish_completion_manifest(matrix.study, paths, path, **options)
    assert loaded[-1] == digest and len(loaded) == 8
    assert not path.exists()
    assert set(tmp_path.iterdir()) == {root}

    changed = read_json(completed_manifest[0])
    campaign_record = changed["fitting_identity"]["campaigns"][-1]
    campaign_record["status_sha256"] = fingerprint(root / "status.json")
    manifest_run = campaign_record["runs"][-1]
    manifest_run["artifact_sha256"] = attempt["artifact_sha256"]
    manifest_run["checkpoint"].update(sha256=digest, serialized_size_bytes=size)
    _seal_completion(changed)
    write_json(path, changed)
    assert (
        completion.verify_completion_manifest(
            path, matrix.study, paths, tensors=False, **options
        )
        == changed
    )
    assert len(loaded) == 8
    with pytest.raises(ValueError, match=error):
        completion.verify_completion_manifest(path, matrix.study, paths, **options)
    assert len(loaded) == 16


def test_completion_resolver_binds_registry_and_exact_bytes(
    matrix, tmp_path, monkeypatch
):
    root = shutil.copytree(matrix.fitting["B", "C2"], tmp_path / "campaign")
    _, attempt, run, _ = _terminal_attempt(root)

    def forbidden(*args, **kw):
        pytest.fail("Unverified checkpoint bytes reached torch.load")

    monkeypatch.setattr(torch, "load", forbidden)
    hashes = attempt["artifact_sha256"]
    with pytest.raises(ValueError, match="independent registry"):
        checkpoint_resolution.resolve_checkpoint(
            run, recorded_hashes=hashes | {"terminal_model.pt": "0" * 64}
        )
    real_restore = checkpoint_resolution._restore

    def replace_before_read(path, *args):
        path.write_bytes(b"unverified checkpoint")
        return real_restore(path, *args)

    monkeypatch.setattr(checkpoint_resolution, "_restore", replace_before_read)
    with pytest.raises(ValueError, match="Checkpoint bytes changed"):
        checkpoint_resolution.resolve_checkpoint(run, recorded_hashes=hashes)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("seal", "seal mismatch"),
        ("unsupported", "completion schema"),
        ("missing-proof", "completion manifest fields"),
        ("extra-seed", "campaign run count"),
        ("duplicate-seed", "unique"),
        ("role", "checkpoint and artifact identity"),
        ("wrong-artifacts", "artifact inventory"),
        ("wrong-count", "completion counts"),
        ("wrong-order", "ordered campaign matrix"),
        ("duplicate-campaign-path", "Duplicate original"),
        ("resealed-reorder", "independently validated evidence"),
        ("resealed-checkpoint", "independently validated evidence"),
        ("resealed-campaign", "independently validated evidence"),
    ],
)
def test_completion_rejects_malformed_and_resealed_records(
    matrix, completed_manifest, tmp_path, fault, error
):
    record = read_json(completed_manifest[0])
    fitting = record["fitting_identity"]
    groups, runs = fitting["campaigns"], fitting["campaigns"][0]["runs"]
    if fault == "seal":
        record["manifest_sha256"] = "0" * 64
    elif fault == "unsupported":
        record["schema_version"] = 2
    elif fault == "missing-proof":
        del record["tensor_validation"]
    elif fault == "extra-seed":
        fitting["matrix"][0]["seeds"].append(60)
    elif fault == "duplicate-seed":
        fitting["matrix"][0]["seeds"][1] = 59
    elif fault == "role":
        runs[0]["checkpoint"]["role"] = "terminal"
    elif fault == "wrong-artifacts":
        del runs[0]["artifact_sha256"]["validation/predictions.csv"]
    elif fault == "wrong-count":
        fitting["counts"]["artifacts"] += 1
    elif fault in ("wrong-order", "resealed-reorder"):
        groups[0], groups[1] = groups[1], groups[0]
        if fault == "resealed-reorder":
            fitting["matrix"][0], fitting["matrix"][1] = (
                fitting["matrix"][1],
                fitting["matrix"][0],
            )
    elif fault == "duplicate-campaign-path":
        old, replacement = (
            groups[1]["original_directory"],
            groups[0]["original_directory"],
        )
        groups[1]["original_directory"] = replacement
        groups[1]["name"] = groups[0]["name"]
        for run in groups[1]["runs"]:
            run["original_output_dir"] = run["original_output_dir"].replace(
                old, replacement
            )
    elif fault == "resealed-checkpoint":
        checkpoint = runs[0]["checkpoint"]
        checkpoint["sha256"] = runs[0]["artifact_sha256"][checkpoint["filename"]] = (
            "0" * 64
        )
    else:
        groups[0]["status_sha256"] = "0" * 64
    if fault != "seal":
        _seal_completion(record)
    path = tmp_path / "tampered.json"
    write_json(path, record)
    if fault.startswith("resealed"):
        assert completion.read_completion_manifest(path) == record
        with pytest.raises(ValueError, match=error):
            completion.verify_completion_manifest(
                path,
                matrix.study,
                matrix.fitting,
                tensors=False,
                **completion_options(matrix),
            )
    else:
        with pytest.raises(ValueError, match=error):
            completion.read_completion_manifest(path)


@pytest.mark.parametrize(
    "filename", ["campaign.json", "status.json", "history.csv", "best_model.pt"]
)
def test_completion_detects_final_snapshot_mutation(
    matrix, tmp_path, monkeypatch, filename
):
    paths = dict(matrix.fitting)
    key = ("A", "C2")
    root = paths[key] = shutil.copytree(paths[key], tmp_path / "campaign")
    run = root / read_json(root / "status.json")["runs"]["59"][-1]["run_dir"]
    changed = (root if filename in ("campaign.json", "status.json") else run) / filename

    def stage_and_mutate(staged, record):
        write_json(staged, record)
        with changed.open("ab") as stream:
            stream.write(b"changed while staging")

    monkeypatch.setattr(completion, "write_json", stage_and_mutate)
    path = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="changed"):
        completion.publish_completion_manifest(
            matrix.study, paths, path, **completion_options(matrix)
        )
    assert set(tmp_path.iterdir()) == {root}


def test_completion_does_not_overwrite_existing_record(
    matrix, completed_manifest, tmp_path
):
    path = tmp_path / "manifest.json"
    shutil.copyfile(completed_manifest[0], path)
    initial = path.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        completion.publish_completion_manifest(
            matrix.study, matrix.fitting, path, **completion_options(matrix)
        )
    assert path.read_bytes() == initial
    assert list(tmp_path.iterdir()) == [path]


def test_completion_competing_writer_wins_without_replacement(
    matrix, completed_manifest, tmp_path, monkeypatch
):
    winner = completed_manifest[0]
    path = tmp_path / "manifest.json"
    real_link = os.link
    attempts = []

    def publish_competitor(staged, destination):
        attempts.append(destination)
        assert not destination.exists()
        assert (
            completion.read_completion_manifest(staged)["status"] == "fitting_complete"
        )
        real_link(winner, destination)
        real_link(staged, destination)

    monkeypatch.setattr(completion.os, "link", publish_competitor)
    with pytest.raises(FileExistsError):
        completion.publish_completion_manifest(
            matrix.study, matrix.fitting, path, **completion_options(matrix)
        )
    assert attempts == [path]
    assert path.read_bytes() == winner.read_bytes()
    assert completion.read_completion_manifest(path) == completed_manifest[1]
    assert list(tmp_path.iterdir()) == [path]


def _directory_alias(alias, target):
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(target)],
            capture_output=True,
            check=True,
        )
    else:
        alias.symlink_to(target, target_is_directory=True)


def test_completion_rejects_unsafe_paths(matrix, tmp_path, monkeypatch):
    def forbidden(*args, **kw):
        pytest.fail("Unsafe output or artifact path reached checkpoint restoration")

    monkeypatch.setattr(torch, "load", forbidden)
    paths = dict(matrix.fitting)
    parent = tmp_path / "physical"
    parent.mkdir()
    alias = tmp_path / "alias"
    _directory_alias(alias, parent)
    options = completion_options(matrix)
    for path in (
        paths["A", "C2"] / "manifest.json",
        matrix.bundle / "manifest.json",
        matrix.bundle / "OpenSARShip" / "manifest.json",
        alias / "manifest.json",
        parent / ".." / "manifest.json",
        tmp_path / "nonexistent" / "manifest.json",
    ):
        with pytest.raises(ValueError, match="protected|Unsafe"):
            completion.publish_completion_manifest(matrix.study, paths, path, **options)
    assert not list(parent.iterdir())
    if os.name == "nt":
        with pytest.raises(ValueError, match="Unsafe"):
            completion.publish_completion_manifest(
                matrix.study, paths, tmp_path / "NUL.json", **options
            )

    key = ("A", "C2")
    safe = paths[key] = shutil.copytree(paths[key], tmp_path / "unsafe-campaign")
    run = safe / read_json(safe / "status.json")["runs"]["59"][-1]["run_dir"]
    validation = run / "validation"
    moved = validation.rename(tmp_path / "selected-validation")
    _directory_alias(validation, moved)
    path = tmp_path / "unsafe.json"
    with pytest.raises(ValueError, match="Unsafe artifact|relocated"):
        completion.publish_completion_manifest(matrix.study, paths, path, **options)
    assert not path.exists()


def _rebuild_classification(rows, report):
    classes = report["class_order"]
    matrix = [[0 for _ in classes] for _ in classes]
    for _, target, prediction in rows:
        matrix[int(target)][int(prediction)] += 1
    counts = {}
    for i, label in enumerate(classes):
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        correct = matrix[i][i]
        counts[label] = {
            "support": support,
            "correct": correct,
            "precision": correct / predicted if predicted else None,
            "recall": correct / support if support else None,
            "f1": 2 * correct / (support + predicted) if support + predicted else None,
        }
    correct = sum(row[i] for i, row in enumerate(matrix))
    report.update(
        confusion_matrix=matrix,
        per_class=counts,
        correct_predictions=correct,
        accuracy_pct=100 * correct / len(rows),
    )
    for name, output in (("recall", "balanced_accuracy"), ("f1", "macro_f1")):
        report[output] = statistics.mean(
            row[name] for row in counts.values() if row[name] is not None
        )


def test_consistent_local_score_with_different_labels_fails_cross_campaign_check(
    matrix, tmp_path
):
    paths = matrix.scored.copy()
    root = paths["B", "L0"] = shutil.copytree(paths["B", "L0"], tmp_path / "copy")
    entry = read_json(root / "status.json")["runs"]["59"][-1]
    report_path, csv_path = (
        root / entry["run_dir"] / name for name in EVALUATION_FILES
    )
    with csv_path.open(newline="", encoding="utf-8") as file:
        header, *rows = csv.reader(file)
    other = next(row for row in rows if row[1] != rows[0][1])
    rows[0][1], other[1] = other[1], rows[0][1]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([header, *rows])
    report = read_json(report_path)
    report["input"]["ordered_identifier_labels_sha256"] = digest(
        f"{identifier}\t{label}" for identifier, label, _ in rows
    )
    report["predictions_sha256"] = fingerprint(csv_path)
    _rebuild_classification(rows, report)
    write_json(report_path, report)
    # Both hashes and reconstructed metrics validate locally.
    fixed_budget_campaign.load_completed_campaign(
        root,
        configuration_paths=read_json(matrix.preflight)["configuration_paths"]["B:L0"],
        git_root=matrix.repo,
        scope="post_evaluation",
    )
    with pytest.raises(
        ValueError, match="Ordered test identifiers and true labels differ"
    ):
        load(matrix, paths, "post_evaluation")


@pytest.fixture
def evaluation_spec(matrix, completed_manifest, tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.delenv("SAR_DGX_IMAGE_ID", raising=False)
    return authorized.EvaluationStudy(
        matrix.study,
        matrix.fitting,
        matrix.preflight,
        completed_manifest[0],
        tmp_path / "evaluation_authorization.json",
        matrix.repo,
        True,
    )


def probe_with_mismatched_cpu_threads(monkeypatch, expected_threads):
    probe = evaluation_evidence._probe_runtime
    requested_threads = 2 if expected_threads == 1 else 1

    def different_threads(execution, source):
        record = probe(
            execution,
            f"import torch\ntorch.set_num_threads({requested_threads})\n{source}",
        )
        assert record["cpu_threads"] == requested_threads
        return record

    monkeypatch.setattr(evaluation_evidence, "_probe_runtime", different_threads)


@pytest.mark.parametrize(
    "fault",
    [
        "preflight",
        "manifest",
        "checkpoint",
        "failed_test",
        "runtime",
        "revision",
        "production",
        "campaign",
    ],
)
def test_authorization_closes_before_test_access(
    matrix, evaluation_spec, tmp_path, monkeypatch, fault
):
    spec = evaluation_spec

    def forbidden(*args, **kwargs):
        pytest.fail("Test input accessed before eligibility checks completed")

    monkeypatch.setattr(authorized, "verify_test_inputs", forbidden)
    if fault == "preflight":
        spec = replace(spec, preflight_path=None)
    elif fault == "manifest":
        record = read_json(spec.manifest_path)
        record["tensor_validation"]["status"] = "unverified"
        manifest = tmp_path / "unsealed.json"
        write_json(manifest, record)
        spec = replace(spec, manifest_path=manifest)
    elif fault in {"checkpoint", "failed_test", "campaign"}:
        roots = dict(spec.campaign_dirs)
        roots["B", "C2"] = shutil.copytree(roots["B", "C2"], tmp_path / "altered")
        root = roots["B", "C2"]
        spec = replace(spec, campaign_dirs=roots)
        if fault == "checkpoint":
            _, attempt, _, _ = _terminal_attempt(root)
            (root / attempt["checkpoint"]).unlink()
        elif fault == "failed_test":
            failed = read_json(root / "status.json")["runs"]["59"][0]
            paths = root / failed["run_dir"] / "evaluation"
            paths.mkdir(parents=True)
            (paths / "evaluation.json").write_text("{}", encoding="utf-8")
        else:
            (root / "status.json").unlink()
    elif fault == "runtime":
        fitting = read_json(spec.manifest_path)["fitting_identity"]
        probe_with_mismatched_cpu_threads(
            monkeypatch, fitting["runtime"]["cpu_threads"]
        )
    elif fault == "revision":
        monkeypatch.setattr(
            evaluation_evidence, "_git_info", lambda: {"commit": None, "dirty": None}
        )
    else:
        spec = replace(spec, allow_synthetic=False)
    with pytest.raises((ValueError, FileNotFoundError)):
        authorized.authorize(spec, matrix.bundle)
    assert not spec.authorization_path.exists()


def test_authorization_replays_tensor_validation(
    matrix, evaluation_spec, tmp_path, monkeypatch
):
    roots = dict(evaluation_spec.campaign_dirs)
    roots["B", "C2"] = shutil.copytree(roots["B", "C2"], tmp_path / "bad-tensors")
    root = roots["B", "C2"]
    status, attempt, run, summary = _terminal_attempt(root)
    checkpoint = run / "terminal_model.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    name = next(iter(state))
    state[name] = state[name].to(torch.float64)
    torch.save(state, checkpoint)
    checkpoint_hash = fingerprint(checkpoint)
    summary["terminal_checkpoint"].update(
        sha256=checkpoint_hash, serialized_size_bytes=checkpoint.stat().st_size
    )
    summary["artifact_sha256"][checkpoint.name] = checkpoint_hash
    attempt["artifact_sha256"][checkpoint.name] = checkpoint_hash
    _save_terminal_evidence(root, status, attempt, run, summary)

    # Re-seal the new fitting identity without running its restricted tensor check.
    record = read_json(evaluation_spec.manifest_path)
    validated = final_fitting.validate_study(
        matrix.study, roots, **kwargs(matrix, "fitting_only")
    )
    record["fitting_identity"] = completion._fitting_identity(validated)
    _seal_completion(record)
    manifest_path = tmp_path / "resealed.json"
    write_json(manifest_path, record)
    spec = replace(evaluation_spec, campaign_dirs=roots, manifest_path=manifest_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Test input accessed with ineligible checkpoint tensors")

    monkeypatch.setattr(authorized, "verify_test_inputs", forbidden)
    with pytest.raises(ValueError, match="Incompatible checkpoint tensor"):
        authorized.authorize(spec, matrix.bundle)
    assert not spec.authorization_path.exists()


def test_authorization_fingerprints_and_mutations(
    matrix, evaluation_spec, tmp_path, monkeypatch
):
    record = authorized.authorize(evaluation_spec, matrix.bundle)
    data = record["test_input"]
    assert data["inventory_sha256"] == fingerprint(matrix.bundle / "inventory.json")
    assert data["samples"] == data["tiff_count"] == 169
    assert data["xml_count"] == 1
    assert data["class_counts"] == [31, 105, 33]
    expected_ids, expected_labels = [], []
    manifest = matrix.bundle / data["manifest"]["path"]
    for identifier in manifest.read_text(encoding="utf-8").split(","):
        identifier = identifier.strip()
        if identifier:
            expected_ids.append(identifier)
            expected_labels.append(
                opensarship_class_label(identifier, matrix.bundle / "OpenSARShip")
            )
    assert data["ordered_identifiers"] == expected_ids
    assert data["ordered_labels"] == expected_labels
    assert expected_labels == [2] * 33 + [1] * 105 + [0] * 31
    assert data["ordered_identifiers_sha256"] == digest(expected_ids)
    assert data["ordered_identifier_labels_sha256"] == digest(
        f"{identifier}\t{label}"
        for identifier, label in zip(expected_ids, expected_labels, strict=True)
    )
    assert data["input_files_sha256"] == record_sha256(data["input_files"])
    for name, entry in data["input_files"].items():
        path = matrix.bundle / name
        assert entry["bytes"] == len(path.read_bytes())
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    prior = evaluation_spec.authorization_path.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        authorized.authorize(evaluation_spec, matrix.bundle)
    assert evaluation_spec.authorization_path.read_bytes() == prior
    assert all(
        not row["attempts"]
        for row in authorized.status(evaluation_spec, tmp_path / "status.json")["runs"]
    )
    assert not (tmp_path / "status.json").exists()
    assert not any(
        path.name == "evaluation"
        for root in matrix.fitting.values()
        for path in root.rglob("*")
    )

    context = authorized._Evidence(evaluation_spec)
    paths = [
        next(
            matrix.bundle / name
            for name, entry in data["input_files"].items()
            if entry["kind"] == kind
        )
        for kind in ("manifest", "tiff", "xml")
    ] + [matrix.bundle / "inventory.json"]
    for path in paths:
        original = path.read_bytes()
        times = path.stat()
        try:
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
            assert path.stat().st_size == times.st_size
            assert path.stat().st_mtime_ns == times.st_mtime_ns
            with pytest.raises(ValueError, match="inventory|Invalid record|JSON"):
                context.verify_inputs(matrix.bundle)
        finally:
            path.write_bytes(original)
            os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
    alternate = shutil.copytree(matrix.bundle, tmp_path / "substitute")
    with pytest.raises(ValueError, match="original bundle"):
        context.verify_inputs(alternate)

    with monkeypatch.context() as mp:
        probe_with_mismatched_cpu_threads(
            mp, record["evaluator"]["runtime"]["cpu_threads"]
        )
        with pytest.raises(
            ValueError, match="Inconsistent authorized evaluation runtime"
        ):
            authorized.run(
                evaluation_spec,
                matrix.bundle,
                tmp_path / "status.json",
                tmp_path / "attempts",
            )
    with monkeypatch.context() as mp:
        mp.setattr(
            evaluation_evidence,
            "_git_info",
            lambda: {"commit": "f" * 40, "dirty": False},
        )
        with pytest.raises(ValueError, match="runtime|revision"):
            authorized.run(
                evaluation_spec,
                matrix.bundle,
                tmp_path / "status.json",
                tmp_path / "attempts",
            )

    forged = read_json(evaluation_spec.authorization_path)
    forged["eligible_runs"].reverse()
    del forged["authorization_sha256"]
    forged["authorization_sha256"] = record_sha256(forged)
    path = tmp_path / "resealed-authorization.json"
    write_json(path, forged)
    with pytest.raises(ValueError, match="binding"):
        authorized.status(
            replace(evaluation_spec, authorization_path=path), tmp_path / "status.json"
        )


@pytest.fixture(scope="module")
def evaluated_study(matrix, completed_manifest, tmp_path_factory):
    root = tmp_path_factory.mktemp("authorized-final-evaluation")
    campaigns = {
        key: shutil.copytree(path, root / "campaigns" / path.name)
        for key, path in matrix.fitting.items()
    }
    spec = authorized.EvaluationStudy(
        matrix.study,
        campaigns,
        matrix.preflight,
        completed_manifest[0],
        root / "evaluation_authorization.json",
        matrix.repo,
        True,
    )
    status_path, attempts = root / "evaluation_status.json", root / "attempts"
    before = snapshot(campaigns.values())
    manifest_bytes = spec.manifest_path.read_bytes()
    first = "A:C2:59"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMP_NUM_THREADS", "2")
        mp.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        mp.delenv("SAR_DGX_IMAGE_ID", raising=False)
        auth = authorized.authorize(spec, matrix.bundle)
        authorization_bytes = spec.authorization_path.read_bytes()
        assert not status_path.exists()
        assert snapshot(campaigns.values()) == before
        with pytest.raises(ValueError):
            authorized.verify(spec, status_path)

        def invoke(**kwargs):
            return authorized.run(spec, matrix.bundle, status_path, attempts, **kwargs)

        starter = authorized.start_trainer
        with pytest.MonkeyPatch.context() as patch:

            def failed_child(command, stdout, stderr, lock):
                return starter(
                    [
                        sys.executable,
                        "-c",
                        "import sys; print('started'); sys.exit(23)",
                    ],
                    stdout,
                    stderr,
                    lock,
                )

            patch.setattr(authorized, "start_trainer", failed_child)
            with pytest.raises(ValueError, match="subprocess returned 23"):
                invoke()
        failure = read_json(status_path)["runs"][0]["attempts"][0]
        assert failure["status"] == "failed" and failure["returncode"] == 23
        assert (attempts / failure["stdout"]).read_text().strip() == "started"
        assert (attempts / failure["stderr"]).is_file()
        with pytest.raises(ValueError, match="explicit retry"):
            invoke()

        # A supervisor interruption after genuine subprocess staging leaves the prior bytes intact.
        output_validator = authorized._validate_output
        with pytest.MonkeyPatch.context() as patch:

            def stop_after_stage(evidence, row, stage, expected_hashes=None):
                if stage.is_relative_to(attempts):
                    assert {file.name for file in stage.iterdir()} == {
                        "evaluation.json",
                        "predictions.csv",
                    }
                    raise KeyboardInterrupt
                return output_validator(evidence, row, stage, expected_hashes)

            patch.setattr(authorized, "_validate_output", stop_after_stage)
            with pytest.raises(KeyboardInterrupt):
                invoke(retry=first)
        second = read_json(status_path)["runs"][0]["attempts"][1]
        staged = snapshot([attempts / second["stage"]])
        assert len(staged) == 2 and second["status"] == "running"
        with pytest.raises(ValueError, match="explicit retry"):
            invoke()
        assert (
            read_json(status_path)["runs"][0]["attempts"][1]["status"] == "interrupted"
        )

        with pytest.MonkeyPatch.context() as patch:

            def stop_before_publish(*args):
                raise KeyboardInterrupt

            patch.setattr(authorized, "publish_directory", stop_before_publish)
            with pytest.raises(KeyboardInterrupt):
                invoke(retry=first)
        intent_attempt = read_json(status_path)["runs"][0]["attempts"][2]
        intent = intent_attempt["publication_intent"]
        assert intent_attempt["status"] == "running"
        assert len(intent["artifact_sha256"]) == 2
        with pytest.raises(ValueError, match="explicit recovery"):
            invoke(retry=first)

        # Publish successfully and simulate termination before recording it complete.
        with pytest.MonkeyPatch.context() as patch:

            def stop_after_publish(*args):
                raise KeyboardInterrupt

            patch.setattr(authorized, "complete_attempt", stop_after_publish)
            with pytest.raises(KeyboardInterrupt):
                invoke(recover=first)
        row = read_json(status_path)["runs"][0]
        canonical = campaigns["A", "C2"] / row["run_dir"]
        assert all(
            fingerprint(canonical / name) == digest
            for name, digest in intent["artifact_sha256"].items()
        )
        with pytest.raises(ValueError, match="explicit recovery"):
            invoke()
        with pytest.raises(ValueError, match="incomplete"):
            authorized.verify(spec, status_path)

        registry = invoke(recover=first)
        assert registry == read_json(status_path)
        assert registry["runs"][0]["attempts"][-1]["recovery"]
        assert (
            registry["runs"][0]["attempts"][-1]["artifact_sha256"]
            == intent["artifact_sha256"]
        )
        prior = status_path.read_bytes()
        assert invoke() == registry
        assert status_path.read_bytes() == prior
        with pytest.raises(ValueError, match="first incomplete"):
            invoke(retry=first)

    assert snapshot([attempts / second["stage"]]) == staged
    assert all(fingerprint(Path(path)) == digest for path, digest in before.items())
    assert spec.authorization_path.read_bytes() == authorization_bytes
    assert spec.manifest_path.read_bytes() == manifest_bytes
    return SimpleNamespace(
        root=root,
        spec=spec,
        authorization=auth,
        registry=registry,
        status=status_path,
        attempts=attempts,
        bundle=matrix.bundle,
    )


def test_authorized_execution_and_portable_offline_analysis(
    evaluated_study, matrix, tmp_path, monkeypatch
):
    evaluated = evaluated_study
    rows = evaluated.registry["runs"]
    assert [(row["strategy"], row["candidate_id"], row["seed"]) for row in rows] == [
        (*key, seed) for key in ARMS for seed in SEEDS
    ]
    assert [row["fitting_attempt"] for row in rows] == [1, 1, 1, 1, 3, 1, 1, 1]
    portable = {}
    for key, path in evaluated.spec.campaign_dirs.items():
        portable[key] = shutil.copytree(path, tmp_path / "portable" / path.name)
    spec = replace(evaluated.spec, campaign_dirs=portable)

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Offline verification accessed original input, a checkpoint tensor or CUDA"
        )

    with monkeypatch.context() as patch:
        patch.setattr(authorized, "verify_test_inputs", forbidden)
        patch.setattr(authorized, "evaluator_identity", forbidden)
        patch.setattr(authorized, "_verify_tensors", forbidden)
        patch.setattr(authorized, "evaluate_corrected_experiment", forbidden)
        patch.setattr(authorized, "evaluate_fixed_budget_experiment", forbidden)
        patch.setattr(torch, "load", forbidden)
        patch.setattr(torch.cuda, "is_available", forbidden)
        patch.setattr(manifests, "read_manifest", forbidden)
        patch.setattr(dataset.OpenSARShipDataset, "__getitem__", forbidden)
        assert authorized.status(spec, evaluated.status) == evaluated.registry
        verified = final_fitting.analyze(
            spec.study_path,
            portable,
            tmp_path / "report",
            scope="authorized",
            preflight_path=spec.preflight_path,
            git_root=spec.git_root,
            allow_synthetic=True,
            manifest_path=spec.manifest_path,
            authorization_path=spec.authorization_path,
            status_path=evaluated.status,
        )
    evidence = verified.provenance
    assert evidence["verified_fitting_artifacts"] == 60
    assert evidence["verified_evaluation_artifacts"] == 16
    assert evidence["evaluation_registry"]["file_sha256"] == fingerprint(
        evaluated.status
    )
    assert evidence["evaluation_authorization"]["file_sha256"] == fingerprint(
        spec.authorization_path
    )
    reference = load(matrix, matrix.scored, "post_evaluation")
    for key, scores in verified.evaluations.items():
        for seed, score in scores.items():
            earlier = reference.evaluations[key][seed]
            assert score.ordered_predictions == earlier.ordered_predictions
            assert score.metrics["unweighted_cross_entropy"] == pytest.approx(
                earlier.metrics["unweighted_cross_entropy"]
            )
    all_scores = [
        score for group in verified.evaluations.values() for score in group.values()
    ]
    assert len(all_scores) == 8
    assert sum(len(score.ordered_predictions) for score in all_scores) == 1352
    assert {score.artifact_schema_version for score in all_scores} == {1, 2}
    for score, row, entry in zip(
        all_scores,
        rows,
        evidence["evaluation_registry"]["registered_evaluations"],
        strict=True,
    ):
        checkpoint = row["checkpoint"]
        run = portable[row["strategy"], row["candidate_id"]] / row["run_dir"]
        file = run / checkpoint["filename"]
        assert file.stat().st_size == checkpoint["serialized_size_bytes"]
        assert fingerprint(file) == checkpoint["sha256"]
        assert (
            fingerprint(run / "evaluation" / "predictions.csv")
            == score.artifact_sha256[EVALUATION_FILES[1]]
        )
        assert (
            row["attempts"][-1]["artifact_sha256"]
            == entry["artifact_sha256"]
            == score.artifact_sha256
        )
        assert score.test_input["class_counts"] == [31, 105, 33]
        assert score.runtime["device"] == "cpu"
        assert score.runtime["git"] == evaluated.authorization["evaluator"]["git"]
        assert score.metrics["processed_samples"] == 169
        assert score.metrics["cross_entropy_denominator"] == 169


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "binding", "history", "partial"]
)
def test_authorized_registry_rejects_invalid_histories(
    evaluated_study, tmp_path, fault
):
    record = read_json(evaluated_study.status)
    if fault == "missing":
        record["runs"].pop()
    elif fault == "duplicate":
        record["runs"][1] = record["runs"][0]
    elif fault == "binding":
        record["authorization"]["file_sha256"] = "0" * 64
    elif fault == "history":
        record["runs"][0]["attempts"][1]["attempt"] = 1
    else:
        record["runs"][-1]["attempts"] = []
    path = tmp_path / "status.json"
    write_json(path, record)
    with pytest.raises(ValueError, match="registry|attempt identity|incomplete"):
        authorized.verify(evaluated_study.spec, path)


@pytest.mark.parametrize(
    "tamper", ["orphan", "predictions", "labels", "checkpoint", "extra"]
)
def test_authorized_resume_rejects_altered_campaigns(evaluated_study, tmp_path, tamper):
    evaluated = evaluated_study
    roots = dict(evaluated.spec.campaign_dirs)
    key = ("A", "C2")
    roots[key] = shutil.copytree(roots[key], tmp_path / "altered-a")
    spec = replace(evaluated.spec, campaign_dirs=roots)
    row = evaluated.registry["runs"][0]
    run = roots[key] / row["run_dir"]
    out = run / "evaluation"
    status_path = evaluated.status
    if tamper == "orphan":
        status_path = tmp_path / "absent-registry.json"
    elif tamper == "checkpoint":
        checkpoint = run / row["checkpoint"]["filename"]
        checkpoint.write_bytes(checkpoint.read_bytes() + b"x")
    elif tamper == "extra":
        (run / "unregistered-extra.json").write_text("{}", encoding="utf-8")
    else:
        path = out / "predictions.csv"
        report = read_json(out / "evaluation.json")
        with path.open(newline="", encoding="utf-8") as file:
            csv_rows = list(csv.DictReader(file))
        if tamper == "labels":
            first = csv_rows[0]
            other = next(row for row in csv_rows if row["target"] != first["target"])
            first["target"], other["target"] = other["target"], first["target"]
        else:
            csv_rows[0]["prediction"] = str((int(csv_rows[0]["prediction"]) + 1) % 3)
        _rebuild_classification(
            [(row["identifier"], row["target"], row["prediction"]) for row in csv_rows],
            report,
        )
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=("identifier", "target", "prediction")
            )
            writer.writeheader()
            writer.writerows(csv_rows)
        report["predictions_sha256"] = fingerprint(path)
        report["input"]["ordered_identifier_labels_sha256"] = digest(
            f"{row['identifier']}\t{row['target']}" for row in csv_rows
        )
        write_json(out / "evaluation.json", report)

    with pytest.raises(
        ValueError,
        match="inventory|artifact|evaluation|fingerprint|targets|checkpoint|test split",
    ):
        authorized.run(spec, evaluated.bundle, status_path, evaluated.attempts)
    with pytest.raises(ValueError):
        authorized.verify(spec, status_path)


def test_inherited_evaluation_lock_survives_supervisor_exit(
    evaluation_spec, matrix, tmp_path
):
    authorized.authorize(evaluation_spec, matrix.bundle)
    lock = authorized._Evidence(evaluation_spec).lock_path()
    signal, release = tmp_path / "child-started", tmp_path / "release"
    child_code = (
        "import pathlib, sys, time\n"
        "started, release = map(pathlib.Path, sys.argv[1:])\n"
        "started.touch()\n"
        "for _ in range(150):\n"
        "    if release.exists(): break\n"
        "    time.sleep(0.1)\n"
    )
    supervisor_code = (
        "import pathlib, sys\n"
        "from sar_classification._campaign_lock import campaign_lock, start_trainer\n"
        "with campaign_lock(pathlib.Path(sys.argv[1])) as lock:\n"
        "    child = start_trainer([sys.executable, '-c', sys.argv[2], *sys.argv[3:]], "
        "sys.stdout, sys.stderr, lock)\n"
        "    child.wait()\n"
    )
    supervisor = subprocess.Popen(
        [
            sys.executable,
            "-c",
            supervisor_code,
            str(lock),
            child_code,
            str(signal),
            str(release),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        until = time.monotonic() + 10
        while (
            not signal.exists()
            and supervisor.poll() is None
            and time.monotonic() < until
        ):
            time.sleep(0.05)
        assert signal.exists()
        supervisor.kill()
        supervisor.wait(timeout=10)
        copied_campaigns = dict(evaluation_spec.campaign_dirs)
        copied_campaigns["A", "C2"] = shutil.copytree(
            copied_campaigns["A", "C2"], tmp_path / "another-campaign-copy"
        )
        copied_authorization = tmp_path / "another-authorization.json"
        shutil.copyfile(evaluation_spec.authorization_path, copied_authorization)
        copy = replace(
            evaluation_spec,
            campaign_dirs=copied_campaigns,
            authorization_path=copied_authorization,
        )
        with pytest.raises(ValueError, match="already active"):
            authorized.run(
                copy,
                matrix.bundle,
                tmp_path / "status.json",
                tmp_path / "attempts",
            )
        assert not (tmp_path / "status.json").exists()
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(timeout=10)
        release.touch()
        until = time.monotonic() + 10
        while True:
            try:
                with campaign_lock(lock):
                    break
            except ValueError:
                if time.monotonic() >= until:
                    raise
                time.sleep(0.05)


def test_authorized_staging_rechecks_test_bytes_after_scoring(
    matrix, evaluation_spec, evaluated_study, tmp_path, monkeypatch
):
    spec = evaluation_spec
    record = authorized.authorize(spec, matrix.bundle)
    status_path, attempts = tmp_path / "status.json", tmp_path / "attempts"
    job = "A:C2:59"

    def run(**kwargs):
        return authorized.run(spec, matrix.bundle, status_path, attempts, **kwargs)

    def stop_before_scoring(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(authorized, "start_trainer", stop_before_scoring)
        with pytest.raises(KeyboardInterrupt):
            run()
    first = read_json(status_path)["runs"][0]["attempts"][0]
    assert first["status"] == "running" and not (attempts / first["stage"]).exists()
    with pytest.raises(ValueError, match="explicit retry"):
        run()

    eligible = record["eligible_runs"][0]
    good = (
        evaluated_study.spec.campaign_dirs["A", "C2"]
        / eligible["run_dir"]
        / "evaluation"
    )
    test = record["test_input"]
    image = matrix.bundle / next(
        name for name, entry in test["input_files"].items() if entry["kind"] == "tiff"
    )
    original = image.read_bytes()
    times = image.stat()

    def simulate_success(command, stdout, stderr, lock):
        attempt = read_json(status_path)["runs"][0]["attempts"][1]
        stage = attempts / attempt["stage"]
        shutil.copytree(good, stage)
        # Leave a persistent mutation after synthetic scoring and before publication.
        image.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        os.utime(image, ns=(times.st_atime_ns, times.st_mtime_ns))
        assert image.stat().st_size == times.st_size
        assert image.stat().st_mtime_ns == times.st_mtime_ns
        return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)

    try:
        monkeypatch.setattr(authorized, "start_trainer", simulate_success)
        with pytest.raises(ValueError, match="differs from bundle inventory"):
            run(retry=job)
    finally:
        image.write_bytes(original)
        os.utime(image, ns=(times.st_atime_ns, times.st_mtime_ns))
    row = authorized.status(spec, status_path)["runs"][0]
    failed = row["attempts"][1]
    assert failed["status"] == "failed" and failed["returncode"] == 0
    assert failed["publication_intent"] is None
    assert (attempts / failed["stage"] / "predictions.csv").is_file()
    assert not (spec.campaign_dirs["A", "C2"] / row["run_dir"] / "evaluation").exists()


def test_evaluator_publication_cannot_replace_directory(tmp_path):
    stage, destination = tmp_path / "stage", tmp_path / "evaluation"
    stage.mkdir()
    destination.mkdir()
    (stage / "evaluation.json").write_text("staged", encoding="utf-8")
    with pytest.raises(OSError):
        authorized.publish_directory(stage, destination)
    assert destination.is_dir() and not list(destination.iterdir())
    assert (stage / "evaluation.json").read_text(encoding="utf-8") == "staged"


def test_completion_validator_provenance_matches_committed_blob_representation():
    revision = "ef871bf221915b55b68758119c11ef33d7b15122"
    source = "training/runtime_records.py"
    raw = subprocess.check_output(
        ["git", "cat-file", "blob", f"{revision}:src/sar_classification/{source}"],
        cwd=REPO,
    )
    git = {"commit": revision, "dirty": False}
    for contents in (raw, raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
        evaluation_evidence.verify_committed_sources(
            REPO, git, {source: hashlib.sha256(contents).hexdigest()}, completion=True
        )
    with pytest.raises(ValueError, match="Source differs"):
        evaluation_evidence.verify_committed_sources(
            REPO, git, {source: "a" * 64}, completion=True
        )


def test_authorized_offline_replay_with_posix_original_paths(
    matrix, evaluated_study, tmp_path, monkeypatch
):
    # Model the original POSIX path fields while preserving real checkpoint and prediction bytes.
    fixture = SimpleNamespace(
        **(vars(matrix) | {"scored": evaluated_study.spec.campaign_dirs})
    )
    campaigns, preflight = posix_execution_copy(fixture, tmp_path, scored=True)
    spec = replace(
        evaluated_study.spec,
        campaign_dirs=campaigns,
        preflight_path=preflight,
        manifest_path=tmp_path / "manifest.json",
        authorization_path=tmp_path / "authorization.json",
    )
    auth = read_json(evaluated_study.spec.authorization_path)
    validated = authorized.validate_study(
        spec.study_path,
        campaigns,
        scope="post_evaluation",
        preflight_path=preflight,
        git_root=spec.git_root,
        allow_synthetic=True,
        _evaluator_runtime=auth["evaluator"]["runtime"],
    )
    manifest = read_json(evaluated_study.spec.manifest_path)
    fitting = manifest["fitting_identity"] = completion._fitting_identity(validated)
    _seal_completion(manifest)
    write_json(spec.manifest_path, manifest)
    auth.update(
        evaluation_evidence.authorization_binding(
            validated.study,
            manifest,
            fingerprint(spec.manifest_path),
            fingerprint(preflight),
        )
    )
    auth["test_input"].update(
        fitting["preflight"]["original_input_roots"], bundle_root="/bundle"
    )
    auth["evaluator"]["python_executable"] = "/usr/local/bin/python"
    del auth["authorization_sha256"]
    auth["authorization_sha256"] = record_sha256(auth)
    write_json(spec.authorization_path, auth)
    progress = read_json(evaluated_study.status)
    progress["authorization"].update(
        file_sha256=fingerprint(spec.authorization_path),
        authorization_sha256=auth["authorization_sha256"],
    )
    progress["original_attempts_directory"] = "/output/final/attempts"
    for row, expected in zip(progress["runs"], auth["eligible_runs"], strict=True):
        row.update(expected)
        attempt = row["attempts"][-1]
        base = campaigns[row["strategy"], row["candidate_id"]] / row["run_dir"]
        hashes = {name: fingerprint(base / name) for name in EVALUATION_FILES}
        attempt["publication_intent"]["artifact_sha256"] = hashes
        attempt["artifact_sha256"] = hashes
    path = tmp_path / "evaluation_status.json"
    write_json(path, progress)

    def forbidden(*args, **kwargs):
        pytest.fail("Portable authorized verification used original execution data")

    monkeypatch.setattr(authorized, "verify_test_inputs", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    verified = authorized.verify(spec, path)
    assert verified.provenance["test"]["input"]["dataset_root"] == "/bundle/OpenSARShip"
    assert (
        verified.provenance["evaluation_authorization"]["evaluator"][
            "python_executable"
        ]
        == "/usr/local/bin/python"
    )
    assert verified.groups["B", "L0"][59]["original_output_dir"].startswith("/output/")
    assert verified.provenance["verified_evaluation_artifacts"] == 16
