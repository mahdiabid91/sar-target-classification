"""Verify production settings and publish independent evidence on synthetic inputs."""

import os
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from math import ceil
from pathlib import Path

import pytest
import torch
from test_corrected_experiment import _manifest, read_json, write_partition
from test_final_fitting_analysis import digest, partition, synthetic_spec

from sar_classification import campaign_corrected, campaign_fixed_budget
from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification.analysis.final_fitting_spec import load_study, read_preflight
from sar_classification.analysis.model_selection_spec import effective_template
from sar_classification.data import dataset
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES, sample_reference
from sar_classification.final_fitting_preflight import (
    STUDY_PATH,
    _verify_fitting_inputs,
    publish_fitting_preflight,
    verify_fitting_configurations,
)
from sar_classification.training.checkpoint import write_json
from sar_classification.training.config import load_config
from sar_classification.training.engine import ExecutionPolicy
from sar_classification.training.fixed_budget_config import load_fixed_budget_config
from sar_classification.training.precision import resolve_dtype
from sar_classification.training.runtime import make_optimizer

REPO = Path(__file__).resolve().parents[1]
ARMS = (("A", "C2"), ("A", "L0"), ("B", "C2"), ("B", "L0"))
SEEDS = (57, 58, 59, 60, 61)


def expected_paths(case):
    folder = f"configs/opensarship_final_fitting_{case.lower().replace(':', '_')}"
    return {"campaign": f"{folder}_campaign.json", "single_run": f"{folder}.json"}


@pytest.fixture(scope="module")
def production():
    return load_study(REPO / STUDY_PATH, git_root=REPO)


def test_production_configuration_paths(production):
    assert production.matrix == ARMS
    expected = {
        f"{arm}:{candidate}": expected_paths(f"{arm}:{candidate}")
        for arm, candidate in ARMS
    }
    actual = verify_fitting_configurations(production, REPO)
    assert list(actual.items()) == list(expected.items())


@pytest.mark.parametrize(("strategy", "candidate"), ARMS)
def test_production_effective_configurations_and_models(
    production, strategy, candidate
):
    paths = expected_paths(f"{strategy}:{candidate}")
    path = REPO / paths["single_run"]
    loader = load_config if strategy == "A" else load_fixed_budget_config
    module = campaign_corrected if strategy == "A" else campaign_fixed_budget
    config = loader(path)
    campaign = module.load_campaign(REPO / paths["campaign"])
    expected = effective_template(production.experiment(strategy, candidate))
    assert effective_template(config) == effective_template(campaign.config) == expected
    assert config.execution.seed == 57
    assert campaign.seeds == SEEDS
    assert campaign.training_path == path
    switches = read_json(campaign.path)
    assert all(
        switches[name] is True
        for name in ("sequential", "fresh_initialization", "training_only")
    )
    assert switches["training_config"] == path.name
    assert (config.loss.name, config.loss.weighting) == ("cross_entropy", "none")
    execution = config.execution
    assert (execution.device, execution.dtype, execution.workers) == (
        "cuda:0",
        "float32",
        0,
    )
    assert execution.deterministic is execution.cache_samples is True

    protocol = config.protocol
    assert protocol.batch_size == 32
    assert protocol.shuffle is protocol.drop_last is False
    if strategy == "A":
        confirmation = (
            REPO
            / "configs"
            / (
                f"opensarship_model_selection_confirmation_{candidate.lower()}_unweighted.json"
            )
        )
        assert effective_template(load_config(confirmation)) == expected
        assert (protocol.partition, protocol.validation_partition) == (
            "train",
            "validation",
        )
        assert protocol.max_epochs == 300
        assert (
            protocol.monitor,
            protocol.checkpoint_comparison,
            protocol.min_delta,
        ) == (
            "validation_loss",
            "strict",
            0,
        )
        assert (protocol.lr_factor, protocol.lr_patience, protocol.stop_patience) == (
            0.2,
            10,
            15,
        )
        assert [
            config.execution_policy(phase) for phase in ("train", "validation", "test")
        ] == [ExecutionPolicy()] * 3
        counts = production.record["inputs"]["phases"]
        assert (counts["fitting"]["samples"], counts["validation"]["samples"]) == (
            538,
            135,
        )
        assert (ceil(538 / 32), 538 % 32, ceil(135 / 32), 135 % 32) == (17, 26, 5, 7)
        assert campaign.checkpoint_name == "best_model.pt"
    else:
        assert config.policy == ExecutionPolicy()
        assert (protocol.partition, protocol.validation_partition) == (
            "entire_train",
            None,
        )
        assert protocol.fitting_samples == 673
        assert protocol.complete_epochs == 14
        assert protocol.batches_per_epoch == ceil(673 / 32) == 22
        assert protocol.fitting_samples % protocol.batch_size == 1
        assert protocol.optimizer_updates == 14 * 22 == 308
        assert protocol.processed_observations == 14 * 673 == 9422
        assert protocol.checkpoint_role == "terminal"
        assert campaign.checkpoint_name == "terminal_model.pt"

    with torch.device("meta"):
        model = config.model.build(dtype=resolve_dtype(execution.dtype))
    weights = [param for param in model.parameters() if param.requires_grad]
    assert all(weight.dtype == torch.float32 and weight.is_meta for weight in weights)
    assert model.in_channels == 1
    assert (model.maxpool.kernel_size, model.maxpool.stride) == (4, 4)
    channels, kernel, parameter_count = (
        ((64, 128, 128), 12, 3713091)
        if candidate == "C2"
        else ((64, 64, 128), 18, 6168579)
    )
    assert sum(weight.numel() for weight in weights) == parameter_count
    assert (
        production.record["models"][candidate]["trainable_parameters"]
        == parameter_count
    )
    for conv, out in zip(
        (model.conv1, model.conv2, model.conv3), channels, strict=True
    ):
        assert conv.out_channels == out
        assert conv.kernel_size == (kernel, kernel)
        assert conv.padding == (kernel // 2, kernel // 2)
        assert conv.padding_mode == "zeros"
        assert conv.stride == (1, 1)
    if candidate == "C2":
        assert (
            model.fc1.out_features,
            model.fc2.out_features,
            model.fc3.out_features,
        ) == (256, 128, 3)
        assert not any(isinstance(layer, torch.nn.Dropout) for layer in model.modules())
    else:
        assert (model.lstm.hidden_size, model.lstm.num_layers, model.lstm.dropout) == (
            128,
            1,
            0,
        )
        assert (model.fc1.out_features, model.fc2.out_features, model.dropout.p) == (
            128,
            3,
            0.5,
        )
    optimizer = make_optimizer(model, protocol)
    assert isinstance(optimizer, torch.optim.Adam)
    assert {
        key: optimizer.defaults[key]
        for key in ("lr", "betas", "eps", "weight_decay", "amsgrad", "foreach", "fused")
    } == {
        "lr": 0.0001,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0,
        "amsgrad": False,
        "foreach": False,
        "fused": False,
    }


@pytest.mark.parametrize(("strategy", "candidate"), ARMS)
def test_production_dry_run(strategy, candidate, tmp_path, capsys):
    paths = expected_paths(f"{strategy}:{candidate}")
    bundle, output = tmp_path / "absent bundle", tmp_path / "absent output"
    module = campaign_corrected if strategy == "A" else campaign_fixed_budget
    assert (
        module.main(
            [
                "--config",
                str(REPO / paths["campaign"]),
                "--bundle-root",
                str(bundle),
                "--output-dir",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    quote = subprocess.list2cmdline if os.name == "nt" else shlex.join
    trainer = "train_corrected" if strategy == "A" else "train_fixed_budget"
    overrides = (
        ["--max-epochs", "300", "--deterministic", "--cache-samples"]
        if strategy == "A"
        else []
    )
    assert captured.out.splitlines()[1:] == [
        quote(
            [
                sys.executable,
                "-m",
                f"sar_classification.{trainer}",
                "--config",
                str(REPO / paths["single_run"]),
                "--dataset-root",
                str(bundle / "OpenSARShip"),
                "--archive-root",
                str(bundle / "historical_archive"),
                "--output-dir",
                str(output / f"seed-{seed:04}" / "attempt-001"),
                "--seed",
                str(seed),
                "--device",
                "cuda:0",
                "--workers",
                "0",
                *overrides,
            ]
        )
        for seed in SEEDS
    ]
    assert not bundle.exists() and not output.exists()


@pytest.mark.parametrize(
    ("case", "kind", "section", "field", "value", "message"),
    [
        (
            "A:C2",
            "single_run",
            "protocol",
            "max_epochs",
            299,
            "single-run configuration",
        ),
        ("A:L0", "single_run", "model", "dropout", 0.25, "single-run configuration"),
        (
            "B:L0",
            "single_run",
            "protocol",
            "learning_rate",
            0.001,
            "single-run configuration",
        ),
        ("B:C2", "campaign", None, "device", "cpu", "effective campaign configuration"),
        (
            "A:C2",
            "campaign",
            None,
            "training_config",
            "opensarship_final_fitting_a_l0.json",
            "paired single-run",
        ),
    ],
)
def test_reject_altered_production_settings(
    production, tmp_path, case, kind, section, field, value, message
):
    configs = tmp_path / "configs"
    configs.mkdir()
    for strategy, candidate in ARMS:
        for relative in expected_paths(f"{strategy}:{candidate}").values():
            shutil.copyfile(REPO / relative, tmp_path / relative)
    path = tmp_path / expected_paths(case)[kind]
    settings = read_json(path)
    target = settings if section is None else settings[section]
    target[field] = value
    write_json(path, settings)
    with pytest.raises(ValueError, match=message):
        verify_fitting_configurations(production, tmp_path)


def git(repo, *args):
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Synthetic",
            "-c",
            "user.email=synthetic@example.invalid",
            *args,
        ],
        cwd=repo,
        stderr=subprocess.PIPE,
        text=True,
    ).strip()


def commit(repo):
    git(repo, "add", "configs")
    git(repo, "commit", "--quiet", "-m", "Synthetic preflight fixture")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def synthetic_fitting(tmp_path):
    repo, bundle = tmp_path / "fixture-repo", tmp_path / "bundle"
    images, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    train, labels = write_partition(images, archive, "train", (1, 7, 1))
    valid, valid_labels = write_partition(images, archive, "validation", (5, 0, 0))
    combined = train[::2] + valid + train[1::2]
    combined_labels = labels[::2] + valid_labels + labels[1::2]
    _manifest(archive, "entire_train").write_text(",".join(combined), encoding="utf-8")
    for identifier in combined:
        image, _, _ = sample_reference(identifier)
        path = images / image
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(identifier.encode())  # Deliberately opaque, undecodable bytes.
    by_kind = {".txt": "manifest", ".tif": "tiff", ".xml": "xml"}
    files = {
        path.relative_to(bundle).as_posix(): {
            "kind": by_kind[path.suffix],
            "bytes": path.stat().st_size,
            "sha256": fingerprint(path),
        }
        for path in bundle.rglob("*")
        if path.is_file()
    }
    test_only = {
        _manifest(archive, "test"): "manifest",
        images / "held-out" / "Ship.xml": "xml",
        images / "held-out" / "Patch_Cal" / "ship_x0_y0.tif": "tiff",
    }
    inventory = {name: {"path": name, **file} for name, file in files.items()}
    for path, kind in test_only.items():
        name = path.relative_to(bundle).as_posix()
        inventory[name] = {"path": name, "kind": kind, "bytes": 1, "sha256": "a" * 64}
    inventory_path = bundle / "inventory.json"
    write_json(inventory_path, {"files": list(inventory.values())})
    manifest_paths = {
        name: _manifest(archive, name).relative_to(bundle).as_posix()
        for name in ("train", "validation", "entire_train")
    }
    common = {name: file for name, file in files.items() if file["kind"] != "manifest"}

    def mapping(*partitions):
        selected = common | {
            manifest_paths[name]: files[manifest_paths[name]] for name in partitions
        }
        counts = Counter(file["kind"] for file in selected.values())
        return {
            "input_files_sha256": record_sha256(selected),
            **{f"{kind}_count": counts[kind] for kind in by_kind.values()},
        }

    inputs = {
        "phases": {
            "fitting": partition("train", train, labels),
            "validation": partition("validation", valid, valid_labels),
            "entire_train": partition("entire_train", combined, combined_labels),
        },
        "class_order": list(OPENSARSHIP_CLASSES),
        "dataset_inventory_sha256": fingerprint(inventory_path),
        "manifests": {
            name: {"path": path, **files[path]} for name, path in manifest_paths.items()
        },
        "input_file_fingerprints": {
            "strategy_a": mapping("train", "validation"),
            "strategy_b_expected": mapping("entire_train"),
            "tiff_and_xml_input_files_sha256": record_sha256(common),
        },
    }
    scoring = partition("test", [f"unused-{i}" for i in range(169)], [0] * 169)
    del scoring["ordered_identifier_labels_sha256"]
    study_path = repo / STUDY_PATH
    study_path.parent.mkdir(parents=True)
    write_json(study_path, synthetic_spec(tmp_path, inputs, scoring))
    study = load_study(study_path, git_root=repo, allow_synthetic=True)
    for strategy, candidate in ARMS:
        paths = expected_paths(f"{strategy}:{candidate}")
        single = repo / paths["single_run"]
        config = study.experiment(strategy, candidate)
        record = effective_template(config)
        record["execution"].update(
            seed=config.execution.seed, output_dir=config.execution.output_dir
        )
        write_json(single, record)
        campaign = {
            **study.record["shared"]["campaign"],
            "training_config": single.name,
            "seeds": list(study.seeds),
            "device": "cpu",
            "workers": 0,
        }
        if strategy == "A":
            campaign.update(
                schema_version=3,
                max_epochs=config.protocol.max_epochs,
                deterministic=True,
                cache_samples=True,
            )
        else:
            campaign.update(schema_version=1, fitting_mode="fixed_budget")
        write_json(repo / paths["campaign"], campaign)
    git(repo, "init", "--quiet")
    revision = commit(repo)
    return (
        repo,
        bundle,
        test_only,
        revision,
        (
            digest(
                f"{identifier}\t{label}"
                for identifier, label in zip(combined, combined_labels, strict=True)
            ),
            digest(
                f"{identifier}\t{label}"
                for identifier, label in zip(
                    train + valid, labels + valid_labels, strict=True
                )
            ),
        ),
    )


def test_publish_preflight_in_original_order_without_test_access(
    synthetic_fitting, tmp_path, monkeypatch
):
    repo, bundle, test_only, revision, (combined, concatenated) = synthetic_fitting
    output = tmp_path / "fitting-preflight.json"
    open_file = Path.open

    def forbid(*args, **kwargs):
        pytest.fail(f"Unexpected test access or tensor load: {args}")

    def guard(path, *args, **kwargs):
        if path in test_only:
            forbid(path)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    monkeypatch.setattr(torch, "load", forbid)
    monkeypatch.setattr(dataset, "preprocess_image", forbid)
    with pytest.raises(ValueError, match="Unsupported final fitting study"):
        publish_fitting_preflight(bundle, output, git_root=repo)
    evidence = publish_fitting_preflight(
        bundle, output, git_root=repo, allow_synthetic=True
    )
    study = load_study(repo / STUDY_PATH, git_root=repo, allow_synthetic=True)
    assert (
        evidence
        == read_preflight(output, study)
        == {
            "schema_version": 1,
            "study_canonical_sha256": study.canonical_sha256,
            "fitting_revision": revision,
            "original_input_roots": {
                "dataset_root": str(bundle / "OpenSARShip"),
                "archive_root": str(bundle / "historical_archive"),
            },
            "entire_train_ordered_identifier_labels_sha256": combined,
            "configuration_paths": {
                f"{arm}:{candidate}": expected_paths(f"{arm}:{candidate}")
                for arm, candidate in ARMS
            },
        }
    )
    assert combined != concatenated
    original = output.read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        publish_fitting_preflight(bundle, output, git_root=repo, allow_synthetic=True)
    assert output.read_bytes() == original


def test_derive_pending_combined_digest(synthetic_fitting):
    repo, bundle, _, _, (combined, _) = synthetic_fitting
    inputs = read_json(repo / STUDY_PATH)["inputs"]
    inputs["phases"]["entire_train"]["ordered_identifier_labels_sha256"] = None
    assert _verify_fitting_inputs(bundle, inputs) == combined


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("dirty", "clean committed fitting checkout"),
        ("inventory", "Bundle inventory differs"),
        ("manifest", "Used input differs from bundle inventory"),
        ("tiff", "Used input differs from bundle inventory"),
        ("xml", "Used input differs from bundle inventory"),
        ("missing", "Missing, relocated or empty"),
        ("mapping", "strategy_b_expected fitting input mapping"),
        ("class_counts", "fitting class counts"),
        ("labels", "validation ordered identifier-label fingerprint"),
        ("order", "entire_train sample count or ordered identifier fingerprint"),
        ("union", "exact union"),
        ("overlap", "identifiers overlap"),
        ("blob", "committed config SHA-256 mismatch"),
    ],
)
def test_preflight_rejects_inconsistent_evidence(
    synthetic_fitting, tmp_path, change, message
):
    repo, bundle, _, _, _ = synthetic_fitting
    output = tmp_path / "fitting-preflight.json"
    study_path = repo / STUDY_PATH
    study = read_json(study_path)
    inputs = study["inputs"]
    inventory_path = bundle / "inventory.json"
    if change == "dirty":
        (repo / "untracked.txt").touch()
    elif change == "inventory":
        inventory_path.write_bytes(b"{}")
    elif change in ("manifest", "tiff", "xml", "missing"):
        first = "manifest" if change == "missing" else change
        name = next(
            row["path"]
            for row in read_json(inventory_path)["files"]
            if row["kind"] == first
        )
        if change == "missing":
            (bundle / name).unlink()
        else:
            (bundle / name).write_bytes(b"altered bundle contents")
    elif change == "blob":
        relative = expected_paths("A:C2")["single_run"]
        git(repo, "update-index", "--assume-unchanged", relative)
        path = repo / relative
        path.write_bytes(path.read_bytes() + b" ")
    else:
        if change == "mapping":
            inputs["input_file_fingerprints"]["strategy_b_expected"][
                "input_files_sha256"
            ] = "a" * 64
        elif change == "class_counts":
            inputs["phases"]["fitting"]["class_counts"] = [7, 1, 1]
        elif change == "labels":
            inputs["phases"]["validation"]["ordered_identifier_labels_sha256"] = (
                "b" * 64
            )
        elif change == "order":
            inputs["phases"]["entire_train"]["ordered_identifiers_sha256"] = "c" * 64
        else:
            phase = "entire_train" if change == "union" else "validation"
            manifest = inputs["manifests"][phase]
            path = bundle / manifest["path"]
            identifiers = path.read_text(encoding="utf-8").split(",")
            identifiers[-1] = (
                r"train\Patch_Cal\ship_x0_y0.tif"
                if change == "overlap"
                else r"unlisted\Patch_Cal\ship_x0_y0.tif"
            )
            payload = ",".join(identifiers).encode()
            path.write_bytes(payload)
            manifest.update(bytes=len(payload), sha256=fingerprint(path))
            inventory = read_json(inventory_path)
            for entry in inventory["files"]:
                if entry["path"] == manifest["path"]:
                    entry.update(manifest)
            write_json(inventory_path, inventory)
            inputs["dataset_inventory_sha256"] = fingerprint(inventory_path)
            inputs["phases"][phase]["ordered_identifiers_sha256"] = digest(identifiers)
        write_json(study_path, study)
        commit(repo)
    with pytest.raises(ValueError, match=message):
        publish_fitting_preflight(bundle, output, git_root=repo, allow_synthetic=True)
    assert not output.exists()
