"""Acceptance checks for the frozen OpenSARShip production configurations."""

import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from sar_classification import campaign_corrected
from sar_classification.analysis.model_complexity import MAC_CONVENTION
from sar_classification.analysis.model_selection import _check_promotion_seal
from sar_classification.analysis.model_selection_ranking import RULE
from sar_classification.analysis.model_selection_spec import (
    effective_template,
    load_study,
    record_sha256,
)
from sar_classification.training.config import load_config
from sar_classification.training.corrected_artifacts import read_record, same_record
from sar_classification.training.corrected_experiment import _score
from sar_classification.training.losses import resolve_class_weights

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
STUDY_PATH = CONFIGS / "opensarship_model_selection_study.json"
COMPLEXITY_PATH = ROOT / "docs/reference/opensarship_model_selection_complexity.json"
PROMOTION_PATH = (
    ROOT / "docs/results/opensarship_model_selection/screening/promotion_manifest.json"
)
PREFIX = "opensarship-model-selection"
REFERENCES = {"CNN": "C0", "CNN-LSTM": "L0"}
SHORTLIST = {"CNN": ["C0", "C1", "C2"], "CNN-LSTM": ["L0", "L5", "L3"]}
CONFIRMATION_IDS = [cid for ids in SHORTLIST.values() for cid in ids]
FP32_WEIGHTS = [1.3228667974472046, 0.8123670220375061, 1.2970504760742188]

# Kernel, convolution channels, head dimensions, parameters, MACs per image.
# The head columns are the two dense widths for CNN and LSTM/dense widths for hybrid.
APPROVED = {
    "C0": (20, [64, 128, 128], [256, 128], 10_020_931, 4_525_450_624),
    "C1": (16, [64, 128, 128], [256, 128], 6_472_771, 2_896_347_520),
    "C2": (12, [64, 128, 128], [256, 128], 3_713_091, 1_629_267_328),
    "C3": (8, [64, 128, 128], [256, 128], 1_741_891, 724_210_048),
    "C4": (16, [32, 64, 128], [256, 128], 2_794_467, 877_306_240),
    "C5": (12, [32, 64, 64], [128, 64], 930_851, 445_657_792),
    "C6": (8, [32, 64, 64], [128, 64], 436_771, 198_092_992),
    "C7": (12, [32, 32, 64], [64, 32], 465_731, 261_167_712),
    "L0": (18, [64, 64, 128], [128, 128], 6_168_579, 2_016_023_168),
    "L1": (16, [64, 64, 128], [128, 128], 5_328_643, 1_595_163_008),
    "L2": (12, [64, 64, 128], [128, 128], 3_945_219, 901_981_568),
    "L3": (8, [64, 64, 128], [128, 128], 2_957_059, 406_851_968),
    "L4": (16, [32, 64, 128], [64, 128], 3_696_867, 880_419_200),
    "L5": (12, [32, 64, 64], [64, 64], 1_169_827, 446_993_088),
    "L6": (8, [32, 64, 64], [64, 64], 675_747, 199_428_288),
    "L7": (12, [32, 32, 64], [32, 64], 583_299, 261_575_360),
}


@pytest.fixture(scope="module")
def study():
    return load_study(STUDY_PATH)


@pytest.fixture(scope="module")
def promotion():
    return read_record(PROMOTION_PATH)


@pytest.fixture(scope="module")
def synthetic_image():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(45)
            yield torch.linspace(-1, 1, 128 * 128).reshape(1, 1, 128, 128)
    finally:
        torch.set_num_threads(previous_threads)


def test_production_identity_budgets_and_selection(study):
    record = study.record
    assert record["schema_version"] == 1
    assert record["study_id"] == PREFIX
    assert record["protocol_id"] == "opensarship-8.6.6-v1"
    assert record["campaign_naming"] == {
        "prefix": PREFIX,
        "git_config_directory": "configs",
    }
    assert record["families"] == {
        family: {"reference": cid} for family, cid in REFERENCES.items()
    }
    assert set(study.candidates) == set(APPROVED)
    assert (
        study.sha256
        == record_sha256(record)
        == ("221a00427091cdee563cb5030d2086970718f2728e556369551bc7fd2ba021ec")
    )
    assert record["stages"] == {
        "screening": {
            "seeds": [45, 46],
            "max_epochs": 100,
            "objectives": ["unweighted"],
            "run_count": 32,
        },
        "confirmation": {
            "seeds": [47, 48, 49],
            "max_epochs": 300,
            "objectives": ["unweighted", "weighted"],
            "run_count": 36,
        },
    }
    assert record["selection"] == RULE
    assert record["selection"]["ce_tolerance"] == 0.010
    assert record["selection"]["sensitivity_tolerances"] == [0, 0.005, 0.010, 0.020]


def test_common_protocol_and_fitting_objectives(study):
    common = study.record["common"]
    objectives = study.record["fitting_objectives"]
    phase = {
        "recurrent_state": "independent_image",
        "batch_tail": "process",
        "loss_denominator": "processed_samples",
        "accuracy_arithmetic": "integer_counts",
    }
    assert same_record(
        common,
        {
            "protocol": {
                "partition": "train",
                "validation_partition": "validation",
                "batch_size": 32,
                "shuffle": False,
                "optimizer": "Adam",
                "learning_rate": 0.0001,
                "betas": [0.9, 0.999],
                "epsilon": 1e-8,
                "weight_decay": 0,
                "amsgrad": False,
                "lr_factor": 0.2,
                "lr_patience": 10,
                "stop_patience": 15,
                "monitor": "validation_loss",
                "checkpoint_comparison": "strict",
                "min_delta": 0,
            },
            "policies": dict.fromkeys(("train", "validation", "test"), phase),
            "execution": {
                "device": "cuda:0",
                "workers": 0,
                "deterministic": True,
                "cache_samples": True,
                "dtype": "float32",
            },
            "validation_objective": "unweighted",
        },
    )
    assert same_record(
        objectives,
        {
            "unweighted": {"name": "cross_entropy", "weighting": "none"},
            "weighted": {
                "name": "cross_entropy",
                "weighting": "inverse_frequency_power",
                "exponent": 0.4,
                "normalization": "training_sample_mean",
            },
        },
    )
    for family, cid in (("cnn", "C0"), ("cnn_lstm", "L0")):
        for arm, objective in (("v", "unweighted"), ("w", "weighted")):
            previous = load_config(
                CONFIGS / f"opensarship_{family}_ablation_{arm}.json"
            )
            proposed = study.experiment("confirmation", cid, objective)
            before = effective_template(previous)
            after = effective_template(proposed)
            assert after["protocol"].pop("max_epochs") == 300
            del before["protocol"]["max_epochs"]
            assert same_record(after, before)

    fitting = study.record["inputs"]["fitting"]
    weighted = study.experiment("confirmation", "C0", "weighted").loss
    _, normalized = resolve_class_weights(
        weighted, tuple(fitting["class_counts"]), fitting["samples"]
    )
    assert torch.tensor(normalized, dtype=torch.float32, device="cpu").tolist() == (
        FP32_WEIGHTS
    )


def test_inputs_match_published_ablation_provenance(study):
    source = ROOT / "docs/results/opensarship_ablation/provenance.json"
    published = read_record(source)
    frozen = published["frozen_fitting_provenance"]
    assert frozen["git"]["commit"] == "ee0852c0bde98612a651e9b8d3d5ca7cc9538a69"
    assert published["analysis_code"]["git"]["commit"] == (
        "255049d9862b202dfaa0a8af67b09463fd707ecd"
    )
    expected = {
        "class_order": ["Cargo", "Bulk Carrier", "Container Ship"],
        "dataset_inventory_sha256": (
            "3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4"
        ),
        "fitting": {
            "partition": "train",
            "samples": 538,
            "class_counts": [99, 335, 104],
            "ordered_identifiers_sha256": (
                "2ed5ee0e060be7c021c2b48832a720abf93c3a70e8e2fedd81cd6c2d3b9dd848"
            ),
            "ordered_identifier_labels_sha256": (
                "23671a7df87ad1b100f5be50f48ff58c8592ec996d2ee24895dd866c01504fde"
            ),
        },
        "validation": {
            "partition": "validation",
            "samples": 135,
            "class_counts": [25, 84, 26],
            "ordered_identifiers_sha256": (
                "c10e953382fe31922363f20c10c43d24c55cbb010969dab308da8ea14573a02b"
            ),
            "ordered_identifier_labels_sha256": (
                "068d5fbe7a7e2598176bcc8ffbff6ced43e37e727b3ac72fef21a0e91b5a6f85"
            ),
        },
    }
    assert same_record(
        expected,
        {
            "class_order": frozen["class_order"],
            "dataset_inventory_sha256": frozen["dataset_inventory_sha256"],
            **frozen["inputs"],
        },
    )
    files = frozen["input_files"]
    assert Counter(value["kind"] for value in files.values()) == {
        "tiff": 673,
        "xml": 22,
        "manifest": 2,
    }
    expected["input_files_sha256"] = record_sha256(files)
    assert study.record["inputs"] == expected


@pytest.mark.parametrize("cid", APPROVED)
def test_exact_architecture_complexity_and_cpu_logits(study, cid, synthetic_image):
    kernel, channels, head, parameters, macs = APPROVED[cid]
    cnn = cid.startswith("C")
    family = "CNN" if cnn else "CNN-LSTM"
    model = {
        "architecture": "TraditionalCNN" if cnn else "HybridCNNLSTM",
        "in_channels": 1,
        "num_classes": 3,
        "conv_channels": channels,
        "kernel_sizes": [kernel] * 3,
    }
    if cnn:
        model["hidden_dims"] = head
    else:
        model.update(lstm_hidden_size=head[0], dense_hidden_size=head[1], dropout=0.5)
    candidate = study.candidates[cid]
    assert candidate.family == family
    assert same_record(candidate.model, model)
    assert {
        "id": cid,
        "family": family,
        "model": model,
    } in study.record["candidates"]

    complexity = candidate.complexity
    assert complexity["parameters"] == complexity["trainable_parameters"] == parameters
    assert complexity["macs_per_image"] == macs
    assert Counter(complexity["parameters_by_kind"]) == Counter(
        {
            kind: sum(
                layer["parameters"]
                for layer in complexity["layers"].values()
                if layer["kind"] == kind
            )
            for kind in ("convolution", "dense", "lstm")
        }
    )
    assert sum(complexity["parameters_by_kind"].values()) == parameters
    assert (
        sum(layer["macs_per_image"] for layer in complexity["layers"].values()) == macs
    )
    assert complexity["theoretical_parameter_storage_bytes"] == {
        "fp32": 4 * parameters,
        "fp16": 2 * parameters,
        "idealized_int8": parameters,
    }
    reference_parameters = APPROVED[REFERENCES[family]][-2]
    assert (
        complexity["trainable_parameter_reduction"] == reference_parameters - parameters
    )
    assert (
        complexity["trainable_parameter_reduction_fraction"]
        == (reference_parameters - parameters) / reference_parameters
    )

    experiment = study.experiment("screening", cid, "unweighted")
    with torch.device("cpu"), torch.inference_mode():
        network = experiment.build_model().eval()
        assert (
            sum(p.numel() for p in network.parameters() if p.requires_grad)
            == parameters
        )
        assert [
            layer.p
            for layer in network.modules()
            if isinstance(layer, torch.nn.Dropout)
        ] == ([] if cnn else [0.5])
        output = network(synthetic_image)
        logits = output if cnn else output[0]
    assert logits.shape == (1, 3)
    assert torch.isfinite(logits).all().item()


def render_complexity_reference(study):
    families = study.record["families"]
    candidates = {}
    for cid, candidate in study.candidates.items():
        reference_id = families[candidate.family]["reference"]
        baseline = study.candidates[reference_id].complexity["macs_per_image"]
        saved = baseline - candidate.complexity["macs_per_image"]
        candidates[cid] = {
            "family": candidate.family,
            "reference_id": reference_id,
            "model": candidate.model,
            **candidate.complexity,
            "mac_reduction_per_image": saved,
            "mac_reduction_fraction": saved / baseline,
        }
    payload = {
        "schema_version": 1,
        "study_id": study.record["study_id"],
        "study_sha256": study.sha256,
        "families": families,
        "mac_convention": MAC_CONVENTION,
        "candidates": candidates,
    }
    return (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def test_complexity_reference_regenerates(study):
    # Git may convert LF to CRLF in a Windows checkout.
    assert COMPLEXITY_PATH.read_bytes().replace(b"\r\n", b"\n") == (
        render_complexity_reference(study)
    )
    published = read_record(COMPLEXITY_PATH)
    assert published["mac_convention"] == MAC_CONVENTION
    for cid, record in published["candidates"].items():
        reference = REFERENCES[record["family"]]
        assert record["reference_id"] == reference
        baseline = APPROVED[reference][-1]
        saved = baseline - APPROVED[cid][-1]
        assert record["mac_reduction_per_image"] == saved
        assert record["mac_reduction_fraction"] == saved / baseline


def test_frozen_promotion_manifest(study, promotion):
    _check_promotion_seal(promotion)
    assert promotion["schema_version"] == 1
    assert promotion["manifest_sha256"] == (
        "e16e5af846c6fa37ab7b5d05cc7b2204e920ee68ab11574055f56cf3c4ec193f"
    )
    # Permit Git's Windows checkout line endings while pinning the original LF bytes.
    assert sha256(PROMOTION_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == (
        "08afd100eae9ec2bcfcbcc55b3e27fa00b95b13ae000d54f2b3e4e7fef42e364"
    )
    decision = promotion["decision"]
    assert decision["study_specification_sha256"] == study.sha256
    assert decision["selection_decisions"]["rule"] == RULE
    assert {
        family: [entry["candidate_id"] for entry in entries]
        for family, entries in decision["shortlist"].items()
    } == SHORTLIST
    for family, entries in decision["shortlist"].items():
        for entry in entries:
            candidate = study.candidates[entry["candidate_id"]]
            assert candidate.family == family
            assert same_record(entry["model"], candidate.model)
    assert decision["required_confirmation"] == {
        **study.record["stages"]["confirmation"],
        "fitting_objectives": study.record["fitting_objectives"],
        "validation_objective": "unweighted",
    }


def test_frozen_configuration_inventory(study, promotion):
    expected = {STUDY_PATH.name}
    for cid in APPROVED:
        stem = f"opensarship_model_selection_screening_{cid.lower()}_unweighted"
        expected.update((f"{stem}.json", f"{stem}_campaign.json"))
    decision = promotion["decision"]
    stage = decision["required_confirmation"]
    names = [
        study.campaign_name("confirmation", entry["candidate_id"], objective)
        for entries in decision["shortlist"].values()
        for entry in entries
        for objective in stage["objectives"]
    ]
    assert len(names) == len(set(names)) == 12
    assert len(names) * len(stage["seeds"]) == stage["run_count"] == 36
    for name in names:
        expected.update(
            Path(path).name for path in study.git_config_paths(name).values()
        )
    assert len(expected) == 1 + 32 + 24
    assert {
        path.name for path in CONFIGS.glob("opensarship_model_selection*.json")
    } == expected


@pytest.mark.parametrize("cid", APPROVED)
def test_screening_pair_and_dry_run(study, cid, tmp_path, monkeypatch, capsys):
    name = f"{PREFIX}-screening-{cid.lower()}-unweighted"
    assert study.campaign_name("screening", cid, "unweighted") == name
    stem = f"opensarship_model_selection_screening_{cid.lower()}_unweighted"
    paths = study.git_config_paths(name)
    assert paths == {
        "campaign": f"configs/{stem}_campaign.json",
        "single_run": f"configs/{stem}.json",
    }
    campaign_path, run_path = ROOT / paths["campaign"], ROOT / paths["single_run"]
    expected = study.experiment("screening", cid, "unweighted")
    run = load_config(run_path)
    assert read_record(run_path)["schema_version"] == run.schema_version == 2
    assert same_record(effective_template(run), effective_template(expected))
    assert run.execution.seed == 45
    assert run.execution.output_dir == f"runs/{name}/seed-0045/attempt-001"
    assert same_record(
        read_record(campaign_path),
        {
            "schema_version": 3,
            "training_config": run_path.name,
            "seeds": [45, 46],
            "max_epochs": 100,
            "device": "cuda:0",
            "workers": 0,
            "deterministic": True,
            "cache_samples": True,
            "sequential": True,
            "fresh_initialization": True,
            "training_only": True,
        },
    )
    campaign = campaign_corrected.load_campaign(campaign_path)
    assert campaign.training_path == run_path
    assert campaign.seeds == (45, 46)
    assert same_record(
        effective_template(campaign.config), effective_template(expected)
    )
    assert_campaign_dry_run(campaign, name, tmp_path, monkeypatch, capsys)


@pytest.mark.parametrize("cid", CONFIRMATION_IDS)
@pytest.mark.parametrize("objective", ["unweighted", "weighted"])
def test_confirmation_pair_and_dry_run(
    study, promotion, cid, objective, tmp_path, monkeypatch, capsys
):
    name = f"{PREFIX}-confirmation-{cid.lower()}-{objective}"
    stem = f"opensarship_model_selection_confirmation_{cid.lower()}_{objective}"
    assert study.campaign_name("confirmation", cid, objective) == name
    paths = study.git_config_paths(name)
    assert paths == {
        "campaign": f"configs/{stem}_campaign.json",
        "single_run": f"configs/{stem}.json",
    }
    campaign_path, run_path = ROOT / paths["campaign"], ROOT / paths["single_run"]
    expected = study.experiment("confirmation", cid, objective)
    record = read_record(run_path)
    run = load_config(run_path)
    assert record["schema_version"] == run.schema_version == 2
    assert same_record(effective_template(run), effective_template(expected))
    assert run.execution.seed == 47
    assert run.execution.output_dir == f"runs/{name}/seed-0047/attempt-001"
    decision = promotion["decision"]
    family = study.candidates[cid].family
    (model,) = (
        entry for entry in decision["shortlist"][family] if entry["candidate_id"] == cid
    )
    assert same_record(record["model"], model["model"])
    stage = decision["required_confirmation"]
    assert record["loss"] == stage["fitting_objectives"][objective]

    fitting = study.record["inputs"]["fitting"]
    assert fitting["class_counts"] == [99, 335, 104]
    _, normalized = resolve_class_weights(run.loss, (99, 335, 104), 538)
    assert torch.tensor(normalized, dtype=torch.float32, device="cpu").tolist() == (
        FP32_WEIGHTS if objective == "weighted" else [1.0, 1.0, 1.0]
    )
    assert same_record(
        read_record(campaign_path),
        {
            "schema_version": 3,
            "training_config": run_path.name,
            "seeds": [47, 48, 49],
            "max_epochs": 300,
            "device": "cuda:0",
            "workers": 0,
            "deterministic": True,
            "cache_samples": True,
            "sequential": True,
            "fresh_initialization": True,
            "training_only": True,
        },
    )
    campaign = campaign_corrected.load_campaign(campaign_path)
    assert campaign.training_path == run_path
    assert campaign.seeds == (47, 48, 49)
    assert campaign.config == run
    assert_campaign_dry_run(campaign, name, tmp_path, monkeypatch, capsys)


def test_confirmation_scoring_uses_unweighted_ce():
    run = load_config(
        CONFIGS / "opensarship_model_selection_confirmation_l5_weighted.json"
    )
    assert run.loss.weighting == "inverse_frequency_power"
    logits = torch.tensor([[1.0, 3.0, 0.0], [1.0, 4.0, 0.0]], device="cpu")
    labels = torch.tensor([0, 1], device="cpu")
    dataset = torch.utils.data.TensorDataset(logits, labels)
    loader = torch.utils.data.DataLoader(dataset, batch_size=run.protocol.batch_size)
    _, report = _score(
        torch.nn.Identity(),
        loader,
        torch.device("cpu"),
        run.execution_policy("validation"),
        (0, 1),
    )
    unweighted = torch.nn.functional.cross_entropy(logits, labels).item()
    assert report["unweighted_cross_entropy"] == pytest.approx(unweighted)


def assert_campaign_dry_run(campaign, name, tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Dry run attempted to launch, access a dataset or initialize CUDA")

    monkeypatch.setattr(campaign_corrected, "run_campaign", unexpected)
    monkeypatch.setattr(campaign_corrected, "make_dataset", unexpected)
    monkeypatch.setattr(subprocess, "run", unexpected)
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected)
    bundle = tmp_path / "placeholder bundle"
    output = tmp_path / "placeholder output" / name
    assert (
        campaign_corrected.main(
            [
                "--config",
                str(campaign.path),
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
    note, *commands = captured.out.splitlines()
    assert "provenance were not verified" in note
    assert len(commands) == len(campaign.seeds)
    quote = subprocess.list2cmdline if os.name == "nt" else shlex.join
    for seed, command in zip(campaign.seeds, commands, strict=True):
        attempt = output / f"seed-{seed:04d}" / "attempt-001"
        assert command == quote(
            [
                sys.executable,
                "-m",
                "sar_classification.train_corrected",
                "--config",
                str(campaign.training_path),
                "--dataset-root",
                str(bundle / "OpenSARShip"),
                "--archive-root",
                str(bundle / "historical_archive"),
                "--output-dir",
                str(attempt),
                "--seed",
                str(seed),
                "--device",
                "cuda:0",
                "--workers",
                "0",
                "--max-epochs",
                str(campaign.config.protocol.max_epochs),
                "--deterministic",
                "--cache-samples",
            ]
        )
    assert list(tmp_path.iterdir()) == []
