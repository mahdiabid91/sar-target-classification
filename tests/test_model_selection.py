"""CPU-only acceptance coverage for Task 8.6.6b."""

import csv
import json
import math
import shutil
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from test_ablation_analysis import (
    _STAMP,
    _fixture_inputs,
    _scoring,
    _specification,
    _write_attempt,
)
from test_corrected_campaign import unexpected

from sar_classification import campaign as shared
from sar_classification import campaign_corrected
from sar_classification._campaign_artifacts import fingerprint
from sar_classification.analysis import model_selection as cli
from sar_classification.analysis import model_selection_artifacts as artifacts
from sar_classification.analysis.ablation_provenance import expected_config
from sar_classification.analysis.model_complexity import inspect_model
from sar_classification.analysis.model_selection_ranking import (
    RULE,
    RankingPoint,
    pareto_frontier,
    promote,
    rank,
)
from sar_classification.analysis.model_selection_spec import (
    FAMILIES,
    PRODUCTION,
    SYNTHETIC,
    effective_template,
    load_study,
    parse_study,
    record_sha256,
)
from sar_classification.training import corrected_experiment, corrected_validation
from sar_classification.training.checkpoint import write_json
from sar_classification.training.config import parse_config

_CNN = (
    (20, (64, 128, 128), (256, 128), 10_020_931),
    (16, (64, 128, 128), (256, 128), 6_472_771),
    (12, (64, 128, 128), (256, 128), 3_713_091),
    (8, (64, 128, 128), (256, 128), 1_741_891),
    (16, (32, 64, 128), (256, 128), 2_794_467),
    (12, (32, 64, 64), (128, 64), 930_851),
    (8, (32, 64, 64), (128, 64), 436_771),
    (12, (32, 32, 64), (64, 32), 465_731),
)
_HYBRID = (
    (18, (64, 64, 128), 128, 128, 6_168_579),
    (16, (64, 64, 128), 128, 128, 5_328_643),
    (12, (64, 64, 128), 128, 128, 3_945_219),
    (8, (64, 64, 128), 128, 128, 2_957_059),
    (16, (32, 64, 128), 64, 128, 3_696_867),
    (12, (32, 64, 64), 64, 64, 1_169_827),
    (8, (32, 64, 64), 64, 64, 675_747),
    (12, (32, 32, 64), 32, 64, 583_299),
)
_SCREENING = {
    "C0": (0.100, 0),
    "C1": (0.600, 1),
    "C2": (0.608, 2),
    "C3": (0.615, 0),
    "C4": (0.621, 3),
    "L0": (0.100, 0),
    "L1": (0.600, 3),
    "L2": (0.605, 1),
    "L3": (0.612, 0),
    "L4": (0.621, 2),
}
_CONFIRMATION = {
    "C0": ((0.500, 1), (0.507, 0)),
    "C1": ((0.511, 0), (0.520, 0)),
    "C3": ((0.506, 1), (0.530, 0)),
    "L0": ((0.530, 0), (0.540, 0)),
    "L1": ((0.503, 1), (0.505, 2)),
    "L2": ((0.508, 0), (0.500, 2)),
}
_REVISIONS = {"screening": "a" * 40, "confirmation": "b" * 40}


def _intended_candidates():
    for family, table in (("CNN", _CNN), ("CNN-LSTM", _HYBRID)):
        prefix, _ = FAMILIES[family]
        for number, (kernel, channels, *hidden, expected) in enumerate(table):
            model = expected_config(family, "V")["model"]
            model.update(kernel_sizes=[kernel] * 3, conv_channels=list(channels))
            if family == "CNN":
                model["hidden_dims"] = list(hidden[0])
            else:
                model.update(lstm_hidden_size=hidden[0], dense_hidden_size=hidden[1])
            yield (
                {"id": f"{prefix}{number}", "family": family, "model": model},
                expected,
            )


def _study_record(*, production=False):
    common = json.loads(
        json.dumps(effective_template(parse_config(expected_config("CNN", "V"))))
    )
    del (
        common["schema_version"],
        common["model"],
        common["loss"],
        common["protocol"]["max_epochs"],
    )
    common["validation_objective"] = "unweighted"
    if production:
        counts = {"train": [99, 335, 104], "validation": [25, 84, 26]}
        candidates = [model for model, _ in _intended_candidates()]
    else:
        counts = {"train": [2, 3, 1], "validation": [2, 3, 1]}
        candidates = []
        for family, (prefix, _) in FAMILIES.items():
            for number in range(5):
                model = expected_config(family, "V")["model"]
                model.update(conv_channels=[1, 2, 3], kernel_sizes=[2] * 3)
                if family == "CNN":
                    model["hidden_dims"] = [8 - number, 3]
                else:
                    model.update(lstm_hidden_size=3, dense_hidden_size=8 - number)
                candidates.append(
                    {"id": f"{prefix}{number}", "family": family, "model": model}
                )
        common["protocol"]["batch_size"] = 2
        common["execution"]["device"] = "cpu"
    inputs, files, partitions = _fixture_inputs(counts)
    record = {
        "schema_version": 1,
        "study_id": "fixture-selection",
        "protocol_id": PRODUCTION if production else SYNTHETIC,
        "families": {
            family: {"reference": f"{prefix}0"}
            for family, (prefix, _) in FAMILIES.items()
        },
        "candidates": candidates,
        "stages": {
            "screening": {
                "seeds": [45, 46],
                "max_epochs": 100 if production else 2,
                "objectives": ["unweighted"],
                "run_count": len(candidates) * 2,
            },
            "confirmation": {
                "seeds": [47, 48, 49],
                "max_epochs": 300 if production else 3,
                "objectives": ["unweighted", "weighted"],
                "run_count": 36,
            },
        },
        "common": common,
        "fitting_objectives": {
            objective: expected_config("CNN", arm)["loss"]
            for objective, arm in (("unweighted", "V"), ("weighted", "W"))
        },
        "inputs": {
            "class_order": ["Cargo", "Bulk Carrier", "Container Ship"],
            "dataset_inventory_sha256": "1" * 64,
            "input_files_sha256": record_sha256(files),
            **{
                phase: {
                    k: v
                    for k, v in info.items()
                    if k not in ("dataset_root", "archive_root")
                }
                for phase, info in inputs.items()
            },
        },
        "selection": deepcopy(RULE),
        "campaign_naming": {
            "prefix": "fixture-selection",
            "git_config_directory": "configs",
        },
    }
    return record, inputs, files, partitions


def test_production_schema_and_candidate_counts():
    study = parse_study(_study_record(production=True)[0])
    assert [stage["run_count"] for stage in study.record["stages"].values()] == [32, 36]
    assert study.record["common"]["execution"]["device"] == "cuda:0"
    for candidate, expected in _intended_candidates():
        actual = study.candidates[candidate["id"]].complexity
        reference = study.record["families"][candidate["family"]]["reference"]
        original = study.candidates[reference].complexity["trainable_parameters"]
        assert actual["trainable_parameters"] == actual["parameters"] == expected
        assert actual["trainable_parameter_reduction"] == original - expected
        assert (
            actual["trainable_parameter_reduction_fraction"]
            == (original - expected) / original
        )
        assert actual["theoretical_parameter_storage_bytes"] == {
            "fp32": 4 * expected,
            "fp16": 2 * expected,
            "idealized_int8": expected,
        }
        assert sum(actual["parameters_by_kind"].values()) == expected
        assert (
            sum(layer["parameters"] for layer in actual["layers"].values()) == expected
        )


def test_cpu_forward_for_all_intended_models():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with (
            torch.device("cpu"),
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(),
        ):
            torch.random.default_generator.manual_seed(45)
            image = torch.linspace(-1, 1, 128 * 128).reshape(1, 1, 128, 128)
            for candidate, expected in _intended_candidates():
                config = {
                    **expected_config(candidate["family"], "V"),
                    "model": candidate["model"],
                }
                model = parse_config(config).build_model().eval()
                assert (
                    sum(p.numel() for p in model.parameters() if p.requires_grad)
                    == expected
                )
                output = model(image)
                logits = output[0] if isinstance(output, tuple) else output
                assert logits.shape == (1, 3), candidate["id"]
                assert torch.isfinite(logits).all().item(), candidate["id"]
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("family", FAMILIES)
def test_macs_use_actual_model_shapes(family):
    actual = inspect_model(parse_config(expected_config(family, "V")).model)
    layers = actual["layers"]
    if family == "CNN":
        expected = (
            129**2 * 64 * 20**2 + 33**2 * 64 * 128 * 20**2 + 9**2 * 128**2 * 20**2
        )
        expected += 128 * 4 * 256 + 256 * 128 + 128 * 3
    else:
        expected = 129**2 * 64 * 18**2 + 33**2 * 64**2 * 18**2 + 9**2 * 64 * 128 * 18**2
        recurrent = 128 * 4 * 128 * (4 + 128)
        expected += recurrent + (128 * 128) * 128 + 128 * 3
        assert layers["lstm"]["macs_per_image"] == recurrent
        assert layers["lstm"]["input_shapes"] == [[128, 4]]
        assert layers["lstm"]["parameters"] == 4 * 128 * (4 + 128 + 2)
    assert layers["conv3"]["output_shapes"][0][-2:] == [9, 9]
    assert actual["macs_per_image"] == expected


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("schema_version",), 2, "schema_version"),
        (("protocol_id",), "other", "protocol_id"),
        (("anything",), "bad", "exactly these fields"),
        (("families", "CNN", "reference"), "L0", "invalid reference"),
        (("candidates", 1, "id"), "C0", "Duplicate candidate ID"),
        (("candidates", 0, "family"), "CNN-LSTM", "Invalid candidate ID"),
        (("candidates", 0, "model", "architecture"), "HybridCNNLSTM", "model requires"),
        (("candidates", 0, "model", "num_classes"), 4, "3 classes"),
        (("candidates", 0, "model", "conv_channels"), [1, 0, 2], "integer >= 1"),
        (("candidates", 0, "model", "kernel_sizes"), [1, 2, 3], "same kernel"),
        (("stages", "screening", "seeds"), [45, 47], "overlap"),
        (
            ("stages", "screening", "objectives"),
            ["weighted"],
            "unexpected fitting objectives",
        ),
        (
            ("stages", "confirmation", "objectives"),
            ["unweighted"],
            "unexpected fitting objectives",
        ),
        (("stages", "screening", "run_count"), 19, "expected run budget"),
        (("fitting_objectives", "weighted", "exponent"), 0.5, "Unexpected weighted"),
        (("common", "validation_objective"), "weighted", "unweighted validation CE"),
        (
            ("inputs", "fitting", "class_counts"),
            [0, 3, 3],
            "invalid partition, sample count or class",
        ),
        (
            ("inputs", "validation", "ordered_identifiers_sha256"),
            "bad",
            "invalid ordered",
        ),
        (("campaign_naming", "git_config_directory"), "../configs", "portable"),
        (("selection", "ce_tolerance"), 0.02, "Unexpected selection rule"),
    ],
)
def test_invalid_study(path, value, match):
    record = _study_record()[0]
    node = record
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        parse_study(record)


def test_production_rules_cannot_use_synthetic_budgets_or_reference():
    record = _study_record(production=True)[0]
    record["stages"]["screening"]["max_epochs"] = 2
    with pytest.raises(ValueError, match="incorrect OpenSARShip stage budget"):
        parse_study(record)
    record["stages"]["screening"]["max_epochs"] = 100
    record["families"]["CNN"]["reference"] = "C1"
    with pytest.raises(ValueError, match="incorrect published reference"):
        parse_study(record)


def test_bad_pooled_spatial_dimensions(monkeypatch):
    with torch.device("meta"):
        model = parse_config(expected_config("CNN", "V")).build_model()
        model.maxpool = torch.nn.MaxPool2d(2)
    config = parse_config(expected_config("CNN", "V")).model
    monkeypatch.setattr(type(config), "build", lambda self: model)
    with pytest.raises(ValueError, match="convolution, pooling or head"):
        inspect_model(config)


def _p(cid, ce, f1, count=10, objective="unweighted"):
    return RankingPoint(cid, objective, ce, f1, count)


def test_ce_threshold_and_full_precision_f1():
    outside = math.nextafter(0.07, math.inf)
    lower_f1 = math.nextafter(0.85, 0)
    result = rank(
        [
            _p("C0", 0.06, 0.7),
            _p("C1", 0.07, 0.85, 20),
            _p("C2", outside, 1),
            _p("C3", 0.065, lower_f1, 5),
        ]
    )
    assert result["minimum_mean_validation_ce"] == 0.06
    assert result["ce_upper_bound_decimal"] == "0.07"
    assert [p["candidate_id"] for p in result["ce_eligible"]] == ["C0", "C1", "C3"]
    assert result["selected"]["candidate_id"] == "C1"
    assert (
        rank([_p("C0", 0.06, 0.5), _p("C1", math.nextafter(0.06, math.inf), 1)], 0)[
            "selected"
        ]["candidate_id"]
        == "C0"
    )


def test_parameter_id_and_objective_tie_break_order():
    contenders = [
        _p("C3", 0.600, 0.9, 10),
        _p("C2", 0.603, 0.9, 8),
        _p("C1", 0.605, 0.9, 8, "weighted"),
        _p("C1", 0.604, 0.9, 8),
    ]
    decision = rank(contenders)
    assert decision == rank(reversed(contenders))
    assert decision["fewest_trainable_parameters"] == 8
    assert [p["candidate_id"] for p in decision["parameter_ties_in_final_order"]] == [
        "C1",
        "C1",
        "C2",
    ]
    assert decision["selected"] == {"candidate_id": "C1", "objective": "unweighted"}


def test_sequential_promotion_recomputes_band_and_keeps_reference():
    points = [
        _p("C0", 0.5, 1),
        _p("C1", 0.600, 0.8),
        _p("C2", 0.608, 0.7),
        _p("C3", 0.615, 0.9),
    ]
    decision = promote(points, "C0")
    assert decision["retained_reference_id"] == "C0"
    assert decision["promoted_ids"] == ["C1", "C3"]
    assert promote(points, "C0", 0)["promoted_ids"] == ["C1", "C2"]
    assert [step["minimum_mean_validation_ce"] for step in decision["iterations"]] == [
        0.600,
        0.608,
    ]
    assert [
        [x["candidate_id"] for x in step["ce_eligible"]]
        for step in decision["iterations"]
    ] == [["C1", "C2"], ["C2", "C3"]]


def test_pareto_strict_domination_and_identical_points():
    points = [
        _p("C0", 0.50, 0.8, 10),
        _p("C1", 0.50, 0.8, 10),
        _p("C2", 0.50, 0.8, 11),
        _p("C3", 0.49, 0.7, 12),
        _p("C4", 0.51, 0.9, 20),
        _p("C5", 0.53, 0.6, 30),
        _p("C6", 0.60, 0.6, 1),
    ]
    assert [p["candidate_id"] for p in pareto_frontier(points)] == [
        "C0",
        "C1",
        "C3",
        "C4",
        "C6",
    ]


def _write_campaign(
    root,
    study,
    stage,
    cid,
    objective,
    blobs,
    base,
    partitions,
    *,
    model=None,
    cap=None,
    revision=None,
    runtime=None,
    seeds=None,
    retry_first=True,
):
    config = study.experiment(stage, cid, objective)
    if model:
        config = replace(config, model=model)
    if cap:
        config = replace(config, protocol=replace(config.protocol, max_epochs=cap))
    revision = revision or _REVISIONS[stage]
    name = study.campaign_name(stage, cid, objective)
    folder = root / name
    folder.mkdir(parents=True)
    seeds = seeds or study.record["stages"][stage]["seeds"]
    windows = cid.startswith("L")
    original = rf"X:\campaigns\{name}" if windows else f"/campaigns/{name}"
    provenance = deepcopy(base)
    provenance["git"]["commit"] = revision
    provenance["environment"].update(
        git=provenance["git"],
        device="cpu",
        requested_device="cpu",
        cuda_available=False,
        cuda_version=None,
        cudnn_version=None,
        **(runtime or {}),
    )
    effective = effective_template(config)
    paths = study.git_config_paths(name)
    definitions = {
        "single_run": asdict(config),
        "campaign": {
            "schema_version": 3,
            "training_config": Path(paths["single_run"]).name,
            "seeds": seeds,
            "max_epochs": config.protocol.max_epochs,
            **{
                key: effective["execution"][key]
                for key in ("device", "workers", "deterministic", "cache_samples")
            },
            "sequential": True,
            "fresh_initialization": True,
            "training_only": True,
        },
    }
    for key, path in paths.items():
        blob = (json.dumps(definitions[key], indent=2) + "\n").encode()
        blobs[revision, path] = blob
        registered = blob.replace(b"\n", b"\r\n") if windows else blob
        provenance["configuration_sha256"][key] = sha256(registered).hexdigest()

    switches = {
        key: definitions["campaign"][key]
        for key in ("sequential", "fresh_initialization", "training_only")
    }
    write_json(
        folder / "campaign.json",
        {
            "schema_version": 3,
            "experiment_schema_version": 2,
            "run_artifact_schema_version": 1,
            "seeds": seeds,
            "effective_single_run": effective,
            "campaign_directory": original,
            "created_at": _STAMP,
            **switches,
            "provenance": provenance,
        },
    )
    ce, errors = (
        _SCREENING[cid]
        if stage == "screening"
        else _CONFIRMATION[cid][objective == "weighted"]
    )

    def scoring(targets, epoch, seed):
        predictions = list(targets)
        for index in range(errors):
            predictions[index] = (targets[index] + 1) % 3
        if (
            stage == "confirmation"
            and cid == "C0"
            and objective == "unweighted"
            and seed == 47
        ):
            predictions = [1] * len(targets)
        return _scoring(
            targets,
            epoch,
            seed,
            predictions=predictions,
            loss_sum=(ce + 0.25 * (epoch - 1)) * len(targets),
        )

    attempts = {}
    for seed in seeds:
        audit = (
            [{"seed": seed, "attempt": 1, "status": "interrupted"}]
            if retry_first and seed == seeds[0]
            else []
        )
        number = len(audit) + 1
        separator = "\\" if windows else "/"
        original_run = separator.join(
            (original, *shared._attempt_paths(seed, number).parts)
        )
        run_config = replace(
            config,
            execution=replace(config.execution, seed=seed, output_dir=original_run),
        )
        completed = _write_attempt(
            folder,
            run_config,
            provenance,
            partitions,
            seed,
            number,
            score_fn=scoring,
            parameter_count=inspect_model(config.model)["trainable_parameters"],
        )
        attempts[str(seed)] = [*audit, completed]
    write_json(
        folder / "status.json",
        {
            "schema_version": 3,
            "specification_sha256": fingerprint(folder / "campaign.json"),
            "runs": attempts,
            "status": "training_complete",
            "completed_seeds": seeds,
            "invalid_seed": None,
            "error": None,
            "updated_at": _STAMP,
        },
    )
    return folder


@pytest.fixture(scope="module")
def completed_stages(tmp_path_factory):
    root = tmp_path_factory.mktemp("ms")
    screening, confirmation = root / "screening", root / "confirmation"
    record, inputs, files, partitions = _study_record()
    study = parse_study(record)
    base = _specification("CNN", "V", windows=False)[0]["provenance"]
    base.update(inputs=inputs, input_files=files)
    spec_path = root / "study.json"
    write_json(spec_path, record)
    blobs = {}
    for stage, stage_root, candidates in (
        ("screening", screening, _SCREENING),
        ("confirmation", confirmation, _CONFIRMATION),
    ):
        for cid in candidates:
            for objective in record["stages"][stage]["objectives"]:
                _write_campaign(
                    stage_root, study, stage, cid, objective, blobs, base, partitions
                )
    marked = (
        next(screening.glob("*c0-unweighted"))
        / shared._attempt_paths(45, 2)
        / "evaluation"
    )
    marked.mkdir()
    (marked / "predictions.csv").write_bytes(b"do not open")
    return root, spec_path, screening, confirmation, blobs, base, partitions


@pytest.fixture
def use_frozen_blobs(completed_stages, monkeypatch):
    blobs = completed_stages[4].copy()
    monkeypatch.setattr(
        artifacts, "_git_blob", lambda repo, revision, path: blobs.get((revision, path))
    )
    return blobs


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_synthetic_end_to_end(
    completed_stages, use_frozen_blobs, tmp_path, monkeypatch, capsys
):
    del use_frozen_blobs
    _, spec, screening, confirmation, *_ = completed_stages
    for module, attr in (
        (torch, "load"),
        (torch.cuda, "_lazy_init"),
        (corrected_validation, "restore_checkpoint"),
        (corrected_experiment, "_phase_input"),
        (corrected_experiment, "make_dataset"),
        (campaign_corrected, "make_dataset"),
        (campaign_corrected, "_verify_phase"),
    ):
        monkeypatch.setattr(module, attr, unexpected)
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path.name == "predictions.csv" and path.parent.name == "evaluation":
            unexpected()
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    source_paths = [
        p
        for stage in (screening, confirmation)
        for p in stage.rglob("*")
        if p.is_file()
    ]
    before = {
        path: fingerprint(path)
        for path in source_paths
        if path.parent.name != "evaluation"
    }
    screen_out, confirm_out = tmp_path / "screen-out", tmp_path / "confirm-out"

    def args(stage, root, output):
        return [
            "--stage",
            stage,
            "--study-config",
            str(spec),
            "--campaign-root",
            str(root),
            "--output-dir",
            str(output),
        ]

    assert cli.main(args("screening", screening, screen_out)) == 0
    assert "Validated 20" in capsys.readouterr().out
    manifest_path = screen_out / "promotion_manifest.json"
    manifest = _read(manifest_path)
    decision = manifest["decision"]
    assert decision["screening_fitting_revision"] == _REVISIONS["screening"]
    assert [entry["candidate_id"] for entry in decision["shortlist"]["CNN"]] == [
        "C0",
        "C1",
        "C3",
    ]
    assert [entry["candidate_id"] for entry in decision["shortlist"]["CNN-LSTM"]] == [
        "L0",
        "L2",
        "L1",
    ]
    assert decision["required_confirmation"]["seeds"] == [47, 48, 49]
    assert decision["required_confirmation"]["max_epochs"] == 3
    assert (
        decision["required_confirmation"]["fitting_objectives"]["weighted"]["exponent"]
        == 0.4
    )
    assert decision["screening_provenance"]["explicit_test_evaluation_artifacts"][
        "present"
    ]
    assert "/synthetic/" not in manifest_path.read_text(encoding="utf-8")
    assert "X:\\" not in manifest_path.read_text(encoding="utf-8")
    assert all(
        c["excluded_attempts"][0]["status"] == "interrupted"
        for c in decision["screening_provenance"]["campaigns"]
    )
    assert (
        cli.verify_promotion_manifest(load_study(spec), manifest_path, screening)
        == manifest
    )
    assert cli.main(args("screening", screening, tmp_path / "screen-again")) == 0
    assert (
        tmp_path / "screen-again" / "promotion_manifest.json"
    ).read_bytes() == manifest_path.read_bytes()

    assert (
        cli.main(
            args("confirmation", confirmation, confirm_out)
            + [
                "--promotion-manifest",
                str(manifest_path),
                "--screening-campaign-root",
                str(screening),
            ]
        )
        == 0
    )
    assert "Validated 36" in capsys.readouterr().out
    selected = _read(confirm_out / "final_selection.json")
    assert selected["promotion_manifest_sha256"] == manifest["manifest_sha256"]
    assert selected["confirmation_fitting_revision"] == _REVISIONS["confirmation"]
    assert selected["selected"]["CNN"]["candidate_id"] == "C0"
    assert (
        selected["selected"]["CNN"]["effective_single_run"]["loss"]["exponent"] == 0.4
    )
    hybrid = selected["selected"]["CNN-LSTM"]
    assert (hybrid["candidate_id"], hybrid["objective"]) == ("L2", "unweighted")
    assert hybrid["confirmation_seeds"] == [47, 48, 49]
    assert len(hybrid["selection_justification"]["pool"]) == 6
    assert hybrid["selection_justification"]["minimum_mean_validation_ce"] == 0.5
    stats = _read(confirm_out / "candidate_statistics.json")
    assert {seed for item in stats["combinations"] for seed in item["seeds"]} == {
        47,
        48,
        49,
    }
    assert len(stats["combinations"]) == 12
    assert _read(screen_out / "sensitivity_analysis.json")["hypothetical_decisions"][0][
        "families"
    ]["CNN"]["promoted_ids"] == ["C1", "C2"]
    assert {
        point["candidate_id"]
        for point in _read(screen_out / "pareto_frontier.json")["families"]["CNN"]
    } == {"C0", "C1", "C2", "C3", "C4"}
    assert (
        _read(confirm_out / "sensitivity_analysis.json")["hypothetical_decisions"][0][
            "families"
        ]["CNN"]["selected"]["objective"]
        == "unweighted"
    )
    contrasts = _read(confirm_out / "paired_objective_contrasts.json")
    c0 = next(
        item["differences"]
        for item in contrasts["paired_architectures"]
        if item["candidate_id"] == "C0"
    )
    assert c0["validation_ce"]["values_by_seed"] == pytest.approx(
        {str(seed): 0.007 for seed in (47, 48, 49)}
    )
    assert c0["validation_accuracy_pct"]["values_by_seed"]["47"] == 50
    assert c0["validation_macro_f1_proportion"]["values_by_seed"][
        "47"
    ] == pytest.approx((1 - 2 / 9) * 100)
    assert c0["validation_balanced_accuracy_proportion"]["values_by_seed"][
        "47"
    ] == pytest.approx((1 - 1 / 3) * 100)
    precision = c0["validation_cargo_precision_proportion"]
    assert precision["values_by_seed"] == {"47": None, "48": 0, "49": 0}
    assert precision["sample_sd"] == 0 and precision["n"] == 2
    assert c0["checkpoint_bytes"]["mean"] == 0
    assert c0["optimizer_updates"]["unit"] == "updates"
    assert c0["total_fitting_seconds"]["unit"] == "seconds"
    with (confirm_out / "per_run.csv").open(newline="", encoding="utf-8") as stream:
        runs = list(csv.DictReader(stream))
    assert len(runs) == 36 and all(
        row["stopping_reason"] == "max_epochs" for row in runs
    )
    assert all(
        int(row["checkpoint_bytes"]) == len(b"deliberately not a tensor file")
        for row in runs
    )
    with (confirm_out / "training_artifact_sha256.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        assert len(list(csv.DictReader(stream))) == 36 * 9
    assert before == {path: fingerprint(path) for path in before}


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("incomplete", "Missing completed seeds"),
        ("duplicate", "Invalid attempt records"),
        ("artifact", "SHA-256 mismatch for fitting artifact"),
        ("model", "Unexpected frozen configuration"),
        ("cap", "Unexpected frozen configuration"),
        ("seeds", "Incorrect screening seed set"),
        ("revision", "Cross-campaign provenance differs in git"),
        ("runtime", "Cross-campaign provenance differs in environment"),
        ("input_files", "Unexpected study input-file fingerprint"),
        ("misassigned", "Incorrect original campaign directory"),
        ("extra", "unexpected or incorrectly assigned campaigns"),
        ("unavailable", "frozen Git blob unavailable"),
        ("config_hash", "committed config SHA-256 mismatch"),
        ("config_record", "Committed campaign config disagrees"),
    ],
)
def test_reject_invalid_screening(
    completed_stages, use_frozen_blobs, tmp_path, case, match
):
    _, spec, source, _, _, base, partitions = completed_stages
    study = load_study(spec)
    root = tmp_path / "stage"
    shutil.copytree(source, root)
    cid, stage, objective = "C1", "screening", "unweighted"
    name = study.campaign_name(stage, cid, objective)
    campaign = root / name
    status_file = campaign / "status.json"
    definition = campaign / "campaign.json"
    if case in {"incomplete", "duplicate"}:
        status = _read(status_file)
        if case == "incomplete":
            status["runs"]["45"] = []
        else:
            status["runs"]["45"][0]["status"] = "completed"
        write_json(status_file, status)
    elif case == "artifact":
        (campaign / shared._attempt_paths(45, 2) / "best_model.pt").write_bytes(
            b"changed"
        )
    elif case in {"model", "cap", "revision", "runtime", "seeds", "input_files"}:
        shutil.rmtree(campaign)
        changes = {
            "model": {"model": study.experiment(stage, "C2", objective).model},
            "cap": {"cap": 1},
            "revision": {"revision": "c" * 40},
            "runtime": {"runtime": {"device_name": "other CPU"}},
            "seeds": {"seeds": [47, 48]},
            "input_files": {},
        }
        if case == "input_files":
            base = deepcopy(base)
            next(iter(base["input_files"].values()))["sha256"] = "2" * 64
        _write_campaign(
            root,
            study,
            stage,
            cid,
            objective,
            use_frozen_blobs,
            base,
            partitions,
            **changes[case],
        )
    elif case == "misassigned":
        renamed = root / "swap"
        campaign.rename(renamed)
        (root / study.campaign_name(stage, "C2", objective)).rename(campaign)
        renamed.rename(root / study.campaign_name(stage, "C2", objective))
    elif case == "extra":
        (root / study.campaign_name(stage, cid, "weighted")).mkdir()
    else:
        key = (_REVISIONS[stage], study.git_config_paths(name)["campaign"])
        if case == "unavailable":
            del use_frozen_blobs[key]
        else:
            config = json.loads(use_frozen_blobs[key])
            config["fresh_initialization"] = False
            blob = json.dumps(config).encode()
            use_frozen_blobs[key] = blob
            if case == "config_record":
                frozen = _read(definition)
                frozen["provenance"]["configuration_sha256"]["campaign"] = sha256(
                    blob
                ).hexdigest()
                write_json(definition, frozen)
                status = _read(status_file)
                status["specification_sha256"] = fingerprint(definition)
                write_json(status_file, status)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=match):
        cli.analyze(stage, spec, root, output)
    assert not output.exists()


@pytest.fixture(scope="module")
def promotion_record(completed_stages):
    root, spec, screening, _, blobs, *_ = completed_stages
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            artifacts,
            "_git_blob",
            lambda repo, revision, path: blobs.get((revision, path)),
        )
        cli.analyze("screening", spec, screening, root / "promotion")
    return root / "promotion" / "promotion_manifest.json"


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("tampered", "manifest SHA-256 mismatch"),
        ("resealed", "stale or disagrees"),
        ("different_study", "different study specification"),
        ("stale_status", "stale or disagrees"),
        ("missing_combination", "missing expected campaigns"),
        ("unpromoted_combination", "unexpected or incorrectly assigned"),
    ],
)
def test_reject_unverified_promotion_and_confirmation(
    completed_stages, use_frozen_blobs, promotion_record, tmp_path, case, match
):
    del use_frozen_blobs
    _, spec, screening, confirmation, *_ = completed_stages
    manifest = _read(promotion_record)
    if case in {"tampered", "resealed"}:
        manifest["decision"]["shortlist"]["CNN"][1]["candidate_id"] = "C2"
        if case == "resealed":
            manifest = cli._seal_promotion(
                manifest["decision"], manifest["analysis_code"]
            )
    if case == "different_study":
        changed = _read(spec)
        changed["study_id"] = "different-study"
        spec = tmp_path / "study.json"
        write_json(spec, changed)
    if case == "stale_status":
        screening = Path(shutil.copytree(screening, tmp_path / "screen"))
        status = next(screening.glob("*/status.json"))
        record = _read(status)
        record["updated_at"] = "2026-01-02T00:00:00+00:00"
        write_json(status, record)
    if case in {"missing_combination", "unpromoted_combination"}:
        confirmation = Path(shutil.copytree(confirmation, tmp_path / "confirm"))
        folder = next(confirmation.glob("*c1-weighted"))
        if case == "missing_combination":
            shutil.rmtree(folder)
        else:
            (confirmation / folder.name.replace("c1", "c2")).mkdir()
    path, output = tmp_path / "promotion.json", tmp_path / "out"
    write_json(path, manifest)
    with pytest.raises(ValueError, match=match):
        cli.analyze(
            "confirmation",
            spec,
            confirmation,
            output,
            promotion_manifest=path,
            screening_campaign_root=screening,
        )
    assert not output.exists()


def test_protect_output_paths(completed_stages, promotion_record, tmp_path):
    _, spec, screening, confirmation, *_ = completed_stages
    for path in (
        screening,
        screening / "uncreated",
        spec,
        spec / "uncreated",
        tmp_path,
    ):
        with pytest.raises((FileExistsError, ValueError)):
            cli.analyze("screening", spec, screening, path)
    for path in (promotion_record, promotion_record / "uncreated", screening / "extra"):
        with pytest.raises((FileExistsError, ValueError)):
            cli.analyze(
                "confirmation",
                spec,
                confirmation,
                path,
                promotion_manifest=promotion_record,
                screening_campaign_root=screening,
            )
    assert not (screening / "uncreated").exists()
    link = tmp_path / "link"
    try:
        link.symlink_to(screening, target_is_directory=True)
    except OSError:
        return
    with pytest.raises(ValueError, match="read-only"):
        cli.analyze("screening", spec, screening, link / "output")


def test_real_git_blob_hash_and_checkout_line_endings():
    repo = artifacts._REPO
    revision = cli._git_info()["commit"]
    path = "configs/opensarship_cnn_ablation_v.json"
    blob = artifacts._git_blob(repo, revision, path)
    assert blob is not None
    lf = blob.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    for content in (blob, lf, crlf):
        parsed, evidence = artifacts._verified_blob(
            repo, revision, path, sha256(content).hexdigest()
        )
        assert parsed["model"]["architecture"] == "TraditionalCNN"
        assert evidence["git_blob_sha256"] == sha256(blob).hexdigest()
        assert evidence["verified_byte_representation"] == (
            "raw_git_blob"
            if content == blob
            else "lf_checkout"
            if content == lf
            else "crlf_checkout"
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        artifacts._verified_blob(repo, revision, path, sha256(lf + b" ").hexdigest())
