"""Exercise portable validation and analysis with a genuine synthetic CPU matrix."""

import csv
import hashlib
import shutil
import statistics
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_corrected_experiment import _manifest, read_json, tiny_config, write_partition

from sar_classification import campaign, campaign_corrected, campaign_fixed_budget
from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification.analysis import final_fitting, fixed_budget_campaign
from sar_classification.analysis._portable_campaign import original_path
from sar_classification.analysis.final_fitting_spec import (
    STUDY_CANONICAL,
    SYNTHETIC,
    load_study,
)
from sar_classification.data import dataset
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training import (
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
        torch.set_num_threads(2)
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


def test_posix_execution_records_in_a_relocated_copy(matrix, tmp_path):
    # Take genuine CPU artifacts and model the path fields emitted on POSIX.
    # All scientifically meaningful fields and all prediction/checkpoint bytes are identical.
    paths = {}
    preflight = read_json(matrix.preflight)
    roots = preflight["original_input_roots"]
    replacements = {value: f"/bundle/{Path(value).name}" for value in roots.values()}
    preflight_path = tmp_path / "preflight.json"
    write_json(preflight_path, _replace_original_paths(preflight, replacements))
    for key, source in matrix.scored.items():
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
            evaluation = run / EVALUATION_FILES[0]
            report = _replace_original_paths(read_json(evaluation), replacements)
            if key[0] == "B":
                report["fitting_artifact_sha256"] = hashes
            write_json(evaluation, report)
        write_json(status_path, status)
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
