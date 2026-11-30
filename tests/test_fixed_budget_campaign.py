"""CPU integration tests for fixed-budget campaign execution and acceptance."""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_corrected_campaign import GIT, fingerprints, synthetic_environment, unexpected
from test_corrected_experiment import write_partition
from test_fixed_budget import LR, RUN_FILES, settings

from sar_classification import campaign as shared
from sar_classification import campaign_corrected as corrected
from sar_classification import campaign_fixed_budget as fixed
from sar_classification import train_fixed_budget
from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification._campaign_lock import campaign_lock
from sar_classification.data.manifests import opensarship_torch_manifest
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training import runtime
from sar_classification.training.corrected_artifacts import read_record, same_record
from sar_classification.training.fixed_budget_artifacts import validate_fixed_budget_run
from sar_classification.training.fixed_budget_experiment import (
    train_fixed_budget_experiment,
)

SEEDS = (59, 57)


def write_record(path, record):
    path.write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def configure(root, architecture="TraditionalCNN", seeds=SEEDS):
    root.mkdir()
    single = root / "single run.json"
    # Exercise the campaign's device and worker overrides with different defaults.
    config = settings(root / "unused", architecture)
    config["execution"].update(device="auto", workers=2)
    write_record(single, config)
    plan = root / "campaign plan.json"
    write_record(
        plan,
        {
            "schema_version": 1,
            "fitting_mode": "fixed_budget",
            "training_config": single.name,
            "device": "cpu",
            "workers": 0,
            "seeds": list(seeds),
            "sequential": True,
            "fresh_initialization": True,
            "training_only": True,
        },
    )
    return plan


def make_inputs(root, *, inventory=True, partition="entire_train"):
    bundle = root / "bundle with spaces"
    dataset, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    identifiers, labels = write_partition(
        dataset, archive, partition, (2, 3, 4), pixels=True
    )
    files = {
        name: {
            "kind": {".txt": "manifest", ".xml": "xml", ".tif": "tiff"}[
                (bundle / name).suffix
            ],
            "bytes": (bundle / name).stat().st_size,
            "sha256": digest,
        }
        for name, digest in fingerprints(bundle).items()
    }
    if inventory:
        unused = [
            (
                opensarship_torch_manifest(Path("historical_archive"), name).as_posix(),
                "manifest",
            )
            for name in ("train", "validation", "test")
            if name != partition
        ] + [
            ("OpenSARShip/test-only/Patch_Cal/ship_x0_y0.tif", "tiff"),
            ("OpenSARShip/tensors/test_data_tensor_1D.pt", "reference"),
        ]
        write_record(
            bundle / "inventory.json",
            {
                "files": [
                    *({"path": name, **record} for name, record in files.items()),
                    *(
                        {"path": name, "kind": kind, "bytes": 1, "sha256": "0" * 64}
                        for name, kind in unused
                    ),
                ]
            },
        )
    return SimpleNamespace(
        bundle=bundle,
        dataset=dataset,
        archive=archive,
        identifiers=identifiers,
        labels=labels,
        files=files,
        manifest=opensarship_torch_manifest(archive, partition),
    )


def cpu_environment(mp, root, *, entire_train_only=True):
    synthetic_environment(mp, root)
    mp.setenv("CUDA_VISIBLE_DEVICES", "")
    mp.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    mp.setattr(runtime, "_git_info", lambda: GIT.copy())
    forbidden = [
        "/opensarship/tensors/",
        "/test-only/",
        "/valid_split.txt",
        "/test_split.txt",
    ]
    if entire_train_only:
        forbidden.append("/train_split.txt")
    hook = root / "hook" / "sitecustomize.py"
    with hook.open("a", encoding="utf-8") as stream:
        stream.write(
            f"""
forbidden = {forbidden!r}

def guard_fitting_input(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0]).replace(chr(92), '/').lower()
        if any(part in path for part in forbidden):
            raise AssertionError(f'Forbidden fitting input: {{path}}')

sys.addaudithook(guard_fitting_input)
"""
        )
    original_open = Path.open

    def fitting_only(path, *args, **kwargs):
        assert all(part not in path.as_posix().lower() for part in forbidden), path
        return original_open(path, *args, **kwargs)

    mp.setattr(Path, "open", fitting_only)


def cli_args(plan, inputs, output):
    return [
        "--config",
        str(plan),
        "--bundle-root",
        str(inputs.bundle),
        "--output-dir",
        str(output),
    ]


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"schema_version": True}, "schema_version"),
        ({"schema_version": 3}, "schema_version"),
        ({"fitting_mode": "corrected"}, "fitting_mode"),
        ({"seeds": [1, 1]}, "unique"),
        ({"seeds": []}, "nonempty"),
        ({"seeds": [True]}, "integers"),
        ({"seeds": [-1]}, "integers"),
        ({"seeds": [2**32]}, "integers"),
        ({"device": "cuda"}, "explicit"),
        ({"device": "auto"}, "explicit"),
        ({"workers": False}, "integer"),
        ({"sequential": False}, "must be true"),
        ({"fresh_initialization": 1}, "must be true"),
        ({"training_only": False}, "must be true"),
        ({"training_config": "../single run.json"}, "within"),
        ({"max_epochs": 3}, "exactly"),
        ({"resume": "terminal_model.pt"}, "exactly"),
        ({"replace_seed": 60}, "exactly"),
        ({"cache_samples": False}, "exactly"),
    ],
)
def test_strict_campaign_schema(tmp_path, changes, match):
    plan = configure(tmp_path / "configuration")
    write_record(plan, {**read_record(plan), **changes})
    with pytest.raises(ValueError, match=match):
        fixed.load_campaign(plan)


def test_config_discrimination_and_strict_cli(tmp_path, capsys):
    plan = configure(tmp_path / "configuration")
    for load in (shared.load_campaign, corrected.load_campaign):
        with pytest.raises(ValueError, match="exactly"):
            load(plan)
    campaign = fixed.load_campaign(plan)
    single = campaign.training_path
    template = read_record(single)
    write_record(single, {**template, "fitting_mode": "corrected"})
    with pytest.raises(ValueError, match="fitting_mode"):
        fixed.load_campaign(plan)
    write_record(single, template)
    args = [
        "--config",
        str(single),
        "--dataset-root",
        "missing",
        "--archive-root",
        "missing",
    ]
    for flag, value, match in (
        ("--seed", "-1", "seed"),
        ("--workers", "-1", "workers"),
        ("--max-epochs", "5", "unrecognized arguments"),
        ("--checkpoint-role", "best", "unrecognized arguments"),
    ):
        with pytest.raises(SystemExit) as exc:
            train_fixed_budget.main([*args, flag, value])
        assert exc.value.code == 2
        assert match in capsys.readouterr().err
    plan.write_bytes(
        plan.read_bytes().replace(b'"workers": 0', b'"workers": 0, "workers": 1')
    )
    with pytest.raises(ValueError, match="Duplicate"):
        fixed.load_campaign(plan)


def test_config_only_dry_run_preserves_windows_command_arguments(
    tmp_path, monkeypatch, capsys
):
    plan = configure(tmp_path / "configuration with spaces")
    write_record(plan, {**read_record(plan), "device": "cuda:2", "workers": 3})
    bundle, output = tmp_path / "missing bundle", tmp_path / "missing output"
    existing = set(tmp_path.rglob("*"))
    for owner, name in (
        (fixed, "input_files"),
        (shared, "campaign_lock"),
        (shared.subprocess, "run"),
        (torch, "load"),
        (torch.cuda, "is_available"),
    ):
        monkeypatch.setattr(owner, name, unexpected)
    args = cli_args(plan, SimpleNamespace(bundle=bundle), output)
    assert fixed.main([*args, "--dry-run"]) == 0
    _, *displayed = capsys.readouterr().out.splitlines()
    expected = [
        [
            sys.executable,
            "-m",
            "sar_classification.train_fixed_budget",
            "--config",
            str(plan.with_name("single run.json")),
            "--dataset-root",
            str(bundle / "OpenSARShip"),
            "--archive-root",
            str(bundle / "historical_archive"),
            "--output-dir",
            str(output / f"seed-{seed:04d}" / "attempt-001"),
            "--seed",
            str(seed),
            "--device",
            "cuda:2",
            "--workers",
            "3",
        ]
        for seed in SEEDS
    ]
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        shell = ctypes.WinDLL("shell32")
        parse = shell.CommandLineToArgvW
        parse.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int))
        parse.restype = ctypes.POINTER(wintypes.LPWSTR)
        free = ctypes.WinDLL("kernel32").LocalFree
        free.argtypes = (ctypes.c_void_p,)
        commands = []
        for line in displayed:
            count = ctypes.c_int()
            argv = parse(line, ctypes.byref(count))
            assert argv
            try:
                commands.append(argv[: count.value])
            finally:
                free(argv)
    else:
        import shlex

        commands = [shlex.split(line) for line in displayed]
    assert commands == expected
    assert set(tmp_path.rglob("*")) == existing
    with pytest.raises(SystemExit, match="2"):
        fixed.main([*args, "--dry-run", "--retry-incomplete", "59"])


@pytest.mark.parametrize(
    "fault", ["duplicate", "unsafe", "missing", "label", "count", "inventory"]
)
def test_verify_fitting_inputs(tmp_path, monkeypatch, fault):
    plan = configure(tmp_path / "configuration")
    inputs = make_inputs(tmp_path, inventory=fault == "inventory")
    cpu_environment(monkeypatch, tmp_path)
    campaign = fixed.load_campaign(plan)
    manifest = inputs.manifest
    xml = next(inputs.dataset.glob("*/Ship.xml"))
    tiff = next(inputs.dataset.glob("*/*/*.tif"))
    expected = {
        "duplicate": "duplicate",
        "unsafe": "relative sample path",
        "missing": "Missing",
        "label": "unknown ship",
        "count": "expected 9",
        "inventory": "differs from bundle inventory",
    }
    if fault == "duplicate":
        manifest.write_text(
            ",".join(
                [*inputs.identifiers[:-1], inputs.identifiers[0].replace("\\", "/")]
            ),
            encoding="utf-8",
        )
    elif fault == "unsafe":
        manifest.write_text(
            ",".join(["../" + inputs.identifiers[0], *inputs.identifiers[1:]]),
            encoding="utf-8",
        )
    elif fault == "missing":
        tiff.unlink()
    elif fault == "label":
        xml.write_bytes(xml.read_bytes().replace(b"Container Ship", b"unknown ship"))
    elif fault == "count":
        manifest.write_text(",".join(inputs.identifiers[:-1]), encoding="utf-8")
    else:
        tiff.write_bytes(tiff.read_bytes() + b"x")
    with pytest.raises(ValueError, match=expected[fault]):
        fixed.run_campaign(campaign, inputs.bundle, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_train_partition_and_output_protections(tmp_path, monkeypatch):
    plan = configure(tmp_path / "configuration")
    single = plan.with_name("single run.json")
    config = read_record(single)
    config["protocol"]["partition"] = "train"
    write_record(single, config)
    inputs = make_inputs(tmp_path, inventory=False, partition="train")
    campaign = fixed.load_campaign(plan)
    with pytest.raises(ValueError, match="outside the read-only bundle"):
        fixed.run_campaign(campaign, inputs.bundle, inputs.bundle / "result")
    with pytest.raises(ValueError, match="outside the read-only bundle"):
        fixed.run_campaign(campaign, inputs.bundle, tmp_path)
    with pytest.raises(ValueError, match="Git-tracked configuration"):
        fixed.run_campaign(campaign, inputs.bundle, tmp_path / "result")
    with pytest.raises(ValueError, match="Git-ignored"):
        fixed.run_campaign(campaign, inputs.bundle, shared._REPO / "src")
    cpu_environment(monkeypatch, tmp_path, entire_train_only=False)
    provenance = fixed._provenance(campaign, inputs.bundle)
    assert provenance["input_files"] == inputs.files
    assert provenance["dataset_inventory_sha256"] is None
    assert provenance["inputs"]["fitting"]["partition"] == "train"
    monkeypatch.setattr(shared, "_git_record", lambda: {**GIT, "dirty": True})
    with pytest.raises(ValueError, match="clean Git"):
        fixed.run_campaign(campaign, inputs.bundle, tmp_path / "result")


@pytest.fixture(scope="module")
def trials(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixed budget integration")
    inputs = make_inputs(root)
    campaigns = {}
    with pytest.MonkeyPatch.context() as mp:
        cpu_environment(mp, root)
        load = torch.load
        restorations = []

        def restricted_load(path, **kwargs):
            assert kwargs == {"map_location": "cpu", "weights_only": True}
            restorations.append(Path(path))
            return load(path, **kwargs)

        mp.setattr(torch, "load", restricted_load)
        for name in ("TraditionalCNN", "HybridCNNLSTM"):
            plan = configure(root / f"{name} plan", name)
            output = root / name
            assert fixed.main(cli_args(plan, inputs, output)) == 0
            campaigns[name] = SimpleNamespace(
                plan=plan,
                root=output,
                campaign=fixed.load_campaign(plan),
                inputs=inputs,
            )
    return SimpleNamespace(campaigns=campaigns, restorations=restorations)


@pytest.mark.parametrize("architecture", ["TraditionalCNN", "HybridCNNLSTM"])
def test_actual_campaign_registry_and_numerical_equivalence(
    trials, tmp_path, monkeypatch, architecture
):
    trial = trials.campaigns[architecture]
    inputs, root, campaign = trial.inputs, trial.root, trial.campaign
    metadata = fixed.read_campaign_metadata(root)
    frozen, status = metadata.specification, metadata.status
    provenance = frozen["provenance"]
    fitting = provenance["inputs"]["fitting"]
    assert frozen["fitting_mode"] == "fixed_budget"
    assert (
        frozen["schema_version"]
        == frozen["experiment_schema_version"]
        == frozen["run_artifact_schema_version"]
        == 1
    )
    assert frozen["checkpoint_role"] == "terminal"
    assert frozen["campaign_directory"] == str(root)
    assert "seed" not in provenance["environment"]
    assert provenance["environment"]["device"] == "cpu"
    assert provenance["git"] == GIT
    assert metadata.specification_sha256 == fingerprint(root / "campaign.json")
    assert metadata.status_sha256 == fingerprint(root / "status.json")
    configs = {"campaign": trial.plan, "single_run": campaign.training_path}
    assert provenance["configuration_sha256"] == {
        key: fingerprint(path) for key, path in configs.items()
    }
    assert provenance["configuration_canonical_sha256"] == {
        key: record_sha256(read_record(path)) for key, path in configs.items()
    }
    assert provenance["dataset_inventory_sha256"] == fingerprint(
        inputs.bundle / "inventory.json"
    )
    assert provenance["input_files"] == inputs.files
    assert provenance["input_files_sha256"] == record_sha256(inputs.files)
    assert (
        provenance["fitting_manifest"]
        == inputs.manifest.relative_to(inputs.bundle).as_posix()
    )
    assert len(inputs.files) == 11
    assert fitting["ordered_identifiers"] == inputs.identifiers
    assert fitting["ordered_labels"] == inputs.labels
    assert fitting["class_order"] == list(OPENSARSHIP_CLASSES)
    assert fitting["class_counts"] == [2, 3, 4]
    assert (
        fitting["ordered_identifiers_sha256"]
        == sha256("\n".join(inputs.identifiers).encode()).hexdigest()
    )
    assert (
        fitting["ordered_identifier_labels_sha256"]
        == sha256(
            "\n".join(
                f"{identifier}\t{label}"
                for identifier, label in zip(
                    inputs.identifiers, inputs.labels, strict=True
                )
            ).encode()
        ).hexdigest()
    )
    assert status["status"] == "training_complete"
    assert status["completed_seeds"] == list(metadata.seeds) == list(SEEDS)
    assert list(status["runs"]) == list(map(str, SEEDS))

    cpu_environment(monkeypatch, tmp_path)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        for seed in SEEDS:
            (attempt,) = status["runs"][str(seed)]
            run = root / attempt["run_dir"]
            config = campaign.effective_config(seed, run)
            assert attempt["status"] == "completed" and attempt["returncode"] == 0
            assert attempt["started_at"] <= attempt["ended_at"]
            assert attempt["duration_seconds"] >= attempt["total_fitting_seconds"]
            assert run.relative_to(root) == Path(f"seed-{seed:04d}/attempt-001")
            assert same_record(attempt["effective_config"], asdict(config))
            assert set(attempt["artifact_sha256"]) == RUN_FILES
            assert attempt["artifact_sha256"] == fingerprints(run)
            assert read_record(run / "config.json") == attempt["effective_config"]
            assert read_record(root / attempt["stdout"]) == read_record(
                run / "summary.json"
            )
            assert (root / attempt["stderr"]).read_bytes() == b""
            terminal = root / attempt["checkpoint"]
            assert terminal in trials.restorations
            assert attempt["terminal_checkpoint"] == {
                "role": "terminal",
                "filename": terminal.name,
                "terminal_epoch": 3,
                "sha256": fingerprint(terminal),
                "serialized_size_bytes": terminal.stat().st_size,
            }
            direct_config = replace(
                config,
                execution=replace(
                    config.execution, output_dir=str(tmp_path / str(seed))
                ),
            )
            direct = train_fixed_budget_experiment(
                direct_config, inputs.dataset, inputs.archive
            )
            checked = validate_fixed_budget_run(run)
            assert (
                (direct.optimizer_updates, direct.processed_observations)
                == (
                    attempt["observed_optimizer_updates"],
                    attempt["observed_processed_observations"],
                )
                == (9, 27)
            )
            assert direct.terminal_epoch == attempt["completed_epochs"] == 3
            for original, subprocess_row in zip(
                direct.history, checked["history"], strict=True
            ):
                assert replace(original, training_seconds=0) == replace(
                    subprocess_row, training_seconds=0
                )
                assert subprocess_row.learning_rate == LR
            a, b = (
                torch.load(path, map_location="cpu", weights_only=True)
                for path in (direct.checkpoint_path, terminal)
            )
            assert a.keys() == b.keys()
            assert all(torch.equal(a[key], b[key]) for key in a)
    finally:
        torch.set_num_threads(original_threads)


@pytest.fixture
def completed(trials, tmp_path, monkeypatch):
    trial = trials.campaigns["TraditionalCNN"]
    # Capture and restore the fixture bytes around each destructive test mutation.
    originals = {
        path: path.read_bytes()
        for path in trial.root.rglob("*")
        if path.is_file() and path.name != ".campaign.lock"
    }
    originals[trial.plan] = trial.plan.read_bytes()
    originals[trial.campaign.training_path] = trial.campaign.training_path.read_bytes()
    cpu_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(shared, "_run_training", unexpected)
    yield trial
    for path, contents in originals.items():
        if not path.exists() or path.read_bytes() != contents:
            path.write_bytes(contents)


def test_completed_seed_is_revalidated_and_skipped(completed, monkeypatch):
    checked = []
    load = torch.load

    def observe_load(path, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        checked.append(path)
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", observe_load)
    before = fixed.read_campaign_metadata(completed.root)
    assert (
        fixed.run_campaign(completed.campaign, completed.inputs.bundle, completed.root)
        == 0
    )
    assert checked == [
        completed.root / before.status["runs"][str(seed)][0]["checkpoint"]
        for seed in SEEDS
    ]
    assert (
        fixed.read_campaign_metadata(completed.root).status["runs"]
        == before.status["runs"]
    )
    for seed in (SEEDS[0], 123):
        with pytest.raises(ValueError, match="existing failed or interrupted seed"):
            fixed.run_campaign(
                completed.campaign, completed.inputs.bundle, completed.root, retry=seed
            )


def test_campaign_metadata_validates_status_binding_and_frozen_mapping(completed):
    root = completed.root
    status_path, spec_path = root / "status.json", root / "campaign.json"
    status = read_record(status_path)
    write_record(status_path, {**status, "specification_sha256": "0" * 64})
    with pytest.raises(ValueError, match="status disagrees with the frozen"):
        fixed.read_campaign_metadata(root)
    specification = read_record(spec_path)
    specification["provenance"]["input_files_sha256"] = "0" * 64
    write_record(spec_path, specification)
    write_record(
        status_path, {**status, "specification_sha256": fingerprint(spec_path)}
    )
    with pytest.raises(ValueError, match="fitting file mapping fingerprint"):
        fixed.read_campaign_metadata(root)


@pytest.mark.parametrize(
    "change", ["order", "raw_config", "budget", "runtime", "git", "input"]
)
def test_existing_specification_rejects_changes(completed, monkeypatch, change):
    trial = completed
    frozen = (trial.root / "campaign.json").read_bytes()
    status = (trial.root / "status.json").read_bytes()
    bundle = trial.inputs.bundle
    if change == "order":
        write_record(
            trial.plan, {**read_record(trial.plan), "seeds": list(reversed(SEEDS))}
        )
    elif change == "raw_config":
        trial.plan.write_bytes(trial.plan.read_bytes() + b"\n")
    elif change == "budget":
        config = read_record(trial.campaign.training_path)
        config["protocol"].update(
            complete_epochs=2, optimizer_updates=6, processed_observations=18
        )
        write_record(trial.campaign.training_path, config)
    elif change == "runtime":
        probe = fixed._runtime
        monkeypatch.setattr(
            fixed, "_runtime", lambda *args: {**probe(*args), "numpy": "different"}
        )
    elif change == "git":
        monkeypatch.setattr(fixed, "_runtime", lambda *args: {})
        monkeypatch.setattr(
            shared, "_git_record", lambda: {"commit": "b" * 40, "dirty": False}
        )
    else:
        # Same paths and identifiers under a relocated bundle are different inputs.
        bundle = make_inputs(trial.root.parent / "relocated inputs").bundle
    with pytest.raises(ValueError, match="Frozen campaign"):
        fixed.run_campaign(fixed.load_campaign(trial.plan), bundle, trial.root)
    assert (trial.root / "campaign.json").read_bytes() == frozen
    assert (trial.root / "status.json").read_bytes() == status


@pytest.mark.parametrize(
    "fault, match",
    [
        ("missing", "Missing"),
        ("registered", "artifacts have changed"),
        ("summary", "completed summary"),
        ("state", "Incompatible checkpoint tensor"),
        ("labels", "expected fitting input"),
        ("runtime", "expected runtime"),
        ("config", "expected configuration"),
    ],
)
def test_corrupted_completed_attempt_blocks_campaign(completed, fault, match):
    root = completed.root
    status = read_record(root / "status.json")
    attempt = status["runs"][str(SEEDS[0])][0]
    run = root / attempt["run_dir"]
    summary_path = run / "summary.json"
    summary = read_record(summary_path)
    if fault == "missing":
        (run / "history.csv").unlink()
    elif fault == "registered":
        summary_path.write_bytes(summary_path.read_bytes() + b"\n")
    else:
        if fault == "summary":
            summary["terminal_checkpoint"]["terminal_epoch"] = 2
        elif fault == "state":
            terminal = run / "terminal_model.pt"
            state = torch.load(terminal, map_location="cpu", weights_only=True)
            key = next(iter(state))
            state[key] = state[key].to(torch.float64)
            torch.save(state, terminal)
            summary["terminal_checkpoint"].update(
                sha256=fingerprint(terminal),
                serialized_size_bytes=terminal.stat().st_size,
            )
            summary["artifact_sha256"][terminal.name] = fingerprint(terminal)
        elif fault == "config":
            config = read_record(run / "config.json")
            config["execution"]["output_dir"] = str(run.with_name("attempt-999"))
            write_record(run / "config.json", config)
            attempt["effective_config"] = config
            summary["artifact_sha256"]["config.json"] = fingerprint(run / "config.json")
        else:
            environment = read_record(run / "environment.json")
            if fault == "labels":
                fitting = environment["inputs"]["fitting"]
                labels = fitting["ordered_labels"]
                labels[0], labels[-1] = labels[-1], labels[0]
                fitting["ordered_identifier_labels_sha256"] = sha256(
                    "\n".join(
                        f"{i}\t{label}"
                        for i, label in zip(
                            fitting["ordered_identifiers"], labels, strict=True
                        )
                    ).encode()
                ).hexdigest()
                loss = read_record(run / "resolved_loss.json")
                loss["fitting_input"] = fitting
                write_record(run / "resolved_loss.json", loss)
                summary["artifact_sha256"]["resolved_loss.json"] = fingerprint(
                    run / "resolved_loss.json"
                )
            else:
                environment["numpy"] = "different"
            write_record(run / "environment.json", environment)
            attempt["environment"] = environment
            summary["artifact_sha256"]["environment.json"] = fingerprint(
                run / "environment.json"
            )
        write_record(summary_path, summary)
        if fault in {"state", "labels", "runtime", "config"}:
            assert validate_fixed_budget_run(run, tensors=False)
        attempt["artifact_sha256"] = fingerprints(run)
        write_record(root / "status.json", status)
    with pytest.raises(ValueError, match=match):
        fixed.run_campaign(
            completed.campaign, completed.inputs.bundle, root, retry=SEEDS[0]
        )
    after = read_record(root / "status.json")
    assert after["status"] == "blocked"
    assert after["invalid_seed"] == SEEDS[0]
    assert after["completed_seeds"] == [SEEDS[1]]
    assert after["runs"] == status["runs"]


@pytest.mark.parametrize("kind", ["manifest", "tiff", "xml"])
def test_changed_input_bytes_prevent_acceptance(tmp_path, monkeypatch, kind):
    inputs = make_inputs(tmp_path)
    plan = configure(tmp_path / "configuration", seeds=(59,))
    output = tmp_path / "output"
    cpu_environment(monkeypatch, tmp_path)
    train = shared._run_training
    name = next(name for name, record in inputs.files.items() if record["kind"] == kind)

    def fit_and_change(command, *args):
        assert train(command, *args) == 0
        path = inputs.bundle / name
        times = path.stat()
        contents = path.read_bytes()
        # Change bytes in place with the same file size and mtime.
        path.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
        os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
        return 0

    monkeypatch.setattr(shared, "_run_training", fit_and_change)
    assert fixed.main(cli_args(plan, inputs, output)) == 1
    status = read_record(output / "status.json")
    (attempt,) = status["runs"]["59"]
    assert status["completed_seeds"] == []
    assert attempt["returncode"] == 0 and attempt["status"] == "failed"
    assert f"Fitting input has changed: {name}" in attempt["error"]
    assert (
        read_record(output / attempt["run_dir"] / "summary.json")["status"]
        == "completed"
    )


def test_changed_input_after_initial_probe_prevents_dispatch(tmp_path, monkeypatch):
    inputs = make_inputs(tmp_path)
    plan = configure(tmp_path / "configuration", seeds=(59,))
    output = tmp_path / "output"
    cpu_environment(monkeypatch, tmp_path)
    probe = fixed._runtime

    def probe_and_change(*args):
        result = probe(*args)
        inputs.manifest.write_bytes(inputs.manifest.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(fixed, "_runtime", probe_and_change)
    monkeypatch.setattr(shared, "_run_training", unexpected)
    assert fixed.main(cli_args(plan, inputs, output)) == 1
    assert read_record(output / "status.json")["runs"] == {"59": []}


_PARTIAL_FAILURE = """
from sar_classification.train_fixed_budget import main
from sar_classification.training import fixed_budget_experiment as engine

persist = engine.persist_epoch
def fail(writer, stream, row):
    if row.epoch == 2:
        raise RuntimeError('synthetic failure in epoch two')
    return persist(writer, stream, row)
engine.persist_epoch = fail
main()
"""

_ORPHAN_FAILURE = """
from sar_classification.train_fixed_budget import main
from sar_classification.training import fixed_budget_experiment as engine

write = engine.write_json
def fail(path, record):
    if path.name == 'summary.json' and record['status'] == 'completed':
        raise OSError('synthetic completion publication failure')
    return write(path, record)
engine.write_json = fail
try:
    main()
except SystemExit:
    # Simulate a launcher that returns success despite the fitting failure.
    raise SystemExit(0)
"""


def attempt_bytes(root, attempt):
    return {
        **fingerprints(root / attempt["run_dir"]),
        **{key: fingerprint(root / attempt[key]) for key in ("stdout", "stderr")},
    }


@pytest.mark.parametrize(
    "script", [_PARTIAL_FAILURE, _ORPHAN_FAILURE], ids=["partial", "orphan"]
)
def test_failed_subprocess_requires_explicit_retry(tmp_path, monkeypatch, script):
    inputs = make_inputs(tmp_path)
    plan = configure(tmp_path / "configuration", seeds=(59,))
    output = tmp_path / "output"
    args = cli_args(plan, inputs, output)
    cpu_environment(monkeypatch, tmp_path)
    train = shared._run_training

    def launch(command, *streams):
        return train([command[0], "-c", script, *command[3:]], *streams)

    monkeypatch.setattr(shared, "_run_training", launch)
    partial = script == _PARTIAL_FAILURE
    assert fixed.main(args) == (2 if partial else 1)
    status = read_record(output / "status.json")
    (failed,) = status["runs"]["59"]
    assert failed["status"] == "failed" and failed["returncode"] == (
        2 if partial else 0
    )
    assert failed["duration_seconds"] > 0 and failed["ended_at"]
    assert "artifact_sha256" not in failed
    assert status["completed_seeds"] == []
    failed_summary = read_record(output / failed["run_dir"] / "summary.json")
    assert failed_summary["status"] == "failed"
    assert failed_summary["completed_epochs"] == (1 if partial else 3)
    assert len(
        (output / failed["run_dir"] / "history.csv").read_bytes().splitlines()
    ) == (failed_summary["completed_epochs"] + 1)
    assert (output / failed["checkpoint"]).is_file() is not partial
    assert "synthetic" in (output / failed["stderr"]).read_text(encoding="utf-8")
    before = attempt_bytes(output, failed)
    monkeypatch.setattr(shared, "_run_training", unexpected)
    assert fixed.main(args) == 1
    assert read_record(output / "status.json")["runs"]["59"] == [failed]
    monkeypatch.setattr(shared, "_run_training", train)
    assert fixed.main([*args, "--retry-incomplete", "59"]) == 0
    old, new = read_record(output / "status.json")["runs"]["59"]
    assert old == failed and attempt_bytes(output, old) == before
    assert new["status"] == "completed" and new["attempt"] == 2
    assert new["run_dir"] == "seed-0059/attempt-002"
    assert new["effective_config"]["execution"]["seed"] == 59
    original_config = old["effective_config"]
    assert new["effective_config"] == {
        **original_config,
        "execution": {
            **original_config["execution"],
            "output_dir": str(output / new["run_dir"]),
        },
    }


_SUPERVISOR = """
import os
import sys
from pathlib import Path
from sar_classification import campaign as shared, campaign_fixed_budget as fixed

Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')
shared._check_locations = lambda *_: None
train = shared._run_training
def launch(command, *streams):
    return train([command[0], '-c', sys.argv[2], sys.argv[3], sys.argv[4], *command[3:]], *streams)
shared._run_training = launch
raise SystemExit(fixed.main(sys.argv[5:]))
"""

_HOLD_AFTER_FITTING = """
import sys
import time
from pathlib import Path
from sar_classification.train_fixed_budget import main

ready, release = map(Path, sys.argv[1:3])
main(sys.argv[3:])
ready.touch()
deadline = time.monotonic() + 45
while not release.exists() and time.monotonic() < deadline:
    time.sleep(0.05)
"""


def wait_until(predicate, timeout=40):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for the synthetic subprocess")
        time.sleep(0.05)


def test_supervisor_interruption_keeps_live_fitting_locked(tmp_path, monkeypatch):
    inputs = make_inputs(tmp_path)
    plan = configure(tmp_path / "configuration", seeds=(59,))
    output = tmp_path / "output"
    args = cli_args(plan, inputs, output)
    cpu_environment(monkeypatch, tmp_path)
    pid, ready, release = (tmp_path / name for name in ("pid", "ready", "release"))
    supervisor = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _SUPERVISOR,
            str(pid),
            _HOLD_AFTER_FITTING,
            str(ready),
            str(release),
            *args,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_until(lambda: ready.exists() or supervisor.poll() is not None)
        assert ready.exists(), f"Supervisor exited with {supervisor.poll()}"
        status_path = output / "status.json"
        before = status_path.read_bytes()
        campaign = fixed.load_campaign(plan)
        with pytest.raises(ValueError, match="already active"):
            fixed.run_campaign(campaign, inputs.bundle, output)
        assert status_path.read_bytes() == before
        os.kill(
            int(pid.read_text(encoding="utf-8")),
            signal.SIGTERM if os.name == "nt" else signal.SIGKILL,
        )
        assert supervisor.wait(timeout=15) != 0
        with pytest.raises(ValueError, match="already active"):
            fixed.run_campaign(campaign, inputs.bundle, output)
        assert status_path.read_bytes() == before
    finally:
        release.touch()
        if supervisor.poll() is None:
            supervisor.wait(timeout=50)

    def lock_available():
        try:
            with campaign_lock(output / ".campaign.lock"):
                return True
        except ValueError as exc:
            assert "already active" in str(exc)
            return False

    wait_until(lock_available)
    (running,) = read_record(status_path)["runs"]["59"]
    assert running["status"] == "running" and running["returncode"] is None
    orphan = output / running["run_dir"]
    assert validate_fixed_budget_run(orphan)["status"] == "completed"
    preserved = attempt_bytes(output, running)
    assert fixed.main(args) == 1
    (interrupted,) = read_record(status_path)["runs"]["59"]
    assert interrupted["status"] == "interrupted"
    assert interrupted["recovery_detected_at"]
    assert interrupted["returncode"] is None and "artifact_sha256" not in interrupted
    assert fixed.main([*args, "--retry-incomplete", "59"]) == 0
    after = read_record(status_path)
    assert after["completed_seeds"] == [59]
    assert [attempt["status"] for attempt in after["runs"]["59"]] == [
        "interrupted",
        "completed",
    ]
    assert attempt_bytes(output, interrupted) == preserved
