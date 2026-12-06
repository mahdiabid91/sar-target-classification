import csv
import hashlib
import os
import shutil
from copy import deepcopy
from pathlib import Path
from pickle import UnpicklingError

import pytest
import torch
from test_corrected_experiment import _manifest, write_partition
from test_fixed_budget import RUN_FILES, read_json, settings, write_json
from torch.nn.functional import cross_entropy

from sar_classification import evaluate_fixed_budget
from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data import dataset as data_module
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.models import HybridCNNLSTM
from sar_classification.training import (
    corrected_experiment,
    fixed_budget_evaluation,
    fixed_budget_experiment,
)
from sar_classification.training.checkpoint_resolution import resolve_checkpoint
from sar_classification.training.config import parse_config
from sar_classification.training.fixed_budget_artifacts import validate_fixed_budget_run
from sar_classification.training.fixed_budget_config import parse_fixed_budget_config
from sar_classification.training.precision import resolve_dtype

ARCHITECTURES = ("TraditionalCNN", "HybridCNNLSTM")
EVAL_FILES = ("evaluation/evaluation.json", "evaluation/predictions.csv")


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected data access, tensor load, optimizer or forward pass")


def digests(run, names=RUN_FILES):
    return {name: fingerprint(run / name) for name in names}


def exit_state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def partition_digest(rows):
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def cpu_runtime():
    original = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        torch.set_num_threads(2)
        try:
            yield
        finally:
            torch.set_num_threads(original)


def inputs(root, *, test_counts=(2, 7, 0)):
    dataset, archive = root / "images", root / "archive"
    ids, _ = write_partition(dataset, archive, "train", (3, 3, 3), pixels=True)
    _manifest(archive, "entire_train").write_text(",".join(ids), encoding="utf-8")
    write_partition(dataset, archive, "validation", (1, 1, 1), pixels=True)
    identifiers, labels = write_partition(
        dataset, archive, "test", test_counts, pixels=True
    )
    return (dataset, archive), identifiers, labels


def fit_fixed(config, roots, patch):
    partition = config.protocol.partition
    open_partition = data_module.read_opensarship_torch_partition
    preprocess = data_module.preprocess_image
    opened = []

    def only_fitting(archive, name, **kwargs):
        assert name == partition
        opened.append(name)
        return open_partition(archive, name, **kwargs)

    def only_fitting_images(path, channels):
        assert path.is_relative_to(roots[0] / "train")
        return preprocess(path, channels)

    with patch.context() as guard:
        guard.setattr(data_module, "read_opensarship_torch_partition", only_fitting)
        guard.setattr(data_module, "load_historical_splits", unexpected)
        guard.setattr(data_module, "preprocess_image", only_fitting_images)
        result = fixed_budget_experiment.train_fixed_budget_experiment(config, *roots)
    assert opened == [partition]
    return result


@pytest.fixture(scope="module", params=ARCHITECTURES)
def fitted(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("terminal")
    roots, identifiers, labels = inputs(root)
    config = parse_fixed_budget_config(settings(root / "fit", request.param))
    with pytest.MonkeyPatch.context() as patch:
        result = fit_fixed(config, roots, patch)
    assert (result.terminal_epoch, result.optimizer_updates) == (3, 9)
    assert result.processed_observations == 27
    assert tuple(row.processed_observations for row in result.history) == (9, 9, 9)
    return result.checkpoint_path.parent, config, roots, identifiers, labels


@pytest.fixture
def fixed_run(fitted, tmp_path):
    source, _, roots, identifiers, labels = fitted
    run = shutil.copytree(source, tmp_path / "campaign" / "seed" / "attempt")
    return run, roots, identifiers, labels


def reference(config, roots, path, *, state=None, batch_size=4):
    dtype = resolve_dtype(config.execution.dtype)
    model = config.model.build(dtype=dtype)
    if state is None:
        state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    dataset = data_module.OpenSARShipDataset(
        *roots,
        partition="test",
        validate_all_splits=False,
        require_historical_count=False,
    )
    logits, targets, numerator = [], [], 0.0
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            batch = [
                dataset[i] for i in range(start, min(start + batch_size, len(dataset)))
            ]
            images, labels = zip(*batch, strict=True)
            image_tensor = torch.stack(images).to(dtype)
            target = torch.tensor(labels)
            if isinstance(model, HybridCNNLSTM):
                shape = (1, len(batch), model.lstm.hidden_size)
                state = (
                    torch.zeros(shape, dtype=dtype),
                    torch.zeros(shape, dtype=dtype),
                )
                output, _ = model(image_tensor, state)
            else:
                output = model(image_tensor)
            logits.append(output)
            targets.extend(labels)
            numerator += len(batch) * cross_entropy(output, target).item()
    return logits, targets, numerator


def predictions(run):
    with (run / EVAL_FILES[1]).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        assert next(reader) == ["identifier", "target", "prediction"]
        return [(identifier, int(t), int(p)) for identifier, t, p in reader]


def independent_metrics(report, rows, numerator):
    n = len(rows)
    counts = [
        [sum(t == i and p == j for _, t, p in rows) for j in range(3)] for i in range(3)
    ]
    assert report["class_order"] == list(OPENSARSHIP_CLASSES)
    assert report["confusion_matrix"] == counts
    assert report["expected_samples"] == report["processed_samples"] == n
    assert report["cross_entropy_numerator"] == numerator
    assert report["cross_entropy_denominator"] == n
    assert report["unweighted_cross_entropy"] == numerator / n
    correct = sum(t == p for _, t, p in rows)
    assert type(report["correct_predictions"]) is int
    assert report["correct_predictions"] == correct
    assert report["accuracy_pct"] == 100 * correct / n
    for i, name in enumerate(OPENSARSHIP_CLASSES):
        tp = sum(t == p == i for _, t, p in rows)
        fp = sum(t != i and p == i for _, t, p in rows)
        fn = sum(t == i and p != i for _, t, p in rows)
        assert report["per_class"][name] == {
            "support": tp + fn,
            "correct": tp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": (2 * tp) / (2 * tp + fp + fn) if tp + fp + fn else None,
        }
    for field, column in (("macro_f1", "f1"), ("balanced_accuracy", "recall")):
        terms = [
            item[column]
            for item in report["per_class"].values()
            if item[column] is not None
        ]
        # Python sum and statistics.mean round differently when adding fractions.
        assert report[field] == pytest.approx(sum(terms) / len(terms), abs=1e-15, rel=0)


def test_terminal_inference_reference_coverage_and_determinism(
    fitted, tmp_path, monkeypatch
):
    source, config, roots, identifiers, labels = fitted
    run = shutil.copytree(source, tmp_path / "first")
    repeat = shutil.copytree(source, tmp_path / "repeat")
    before = digests(run)
    checkpoint = run / "terminal_model.pt"
    logits, targets, numerator = reference(config, roots, checkpoint)
    assert targets == labels

    observed_images, observed_rows, observed_logits, observed_loads = [], [], [], []
    initialized, observed_loaders, observed_manifests = [], [], []
    model_type = type(config.model.build())
    forward, init_state = model_type.forward, HybridCNNLSTM.init_state
    load = torch.load
    get_item = data_module.OpenSARShipDataset.__getitem__
    preprocess = data_module.preprocess_image
    read_xml = data_module.read_ship_xml
    read_partition = data_module.read_opensarship_torch_partition
    make_loader = corrected_experiment.make_loader

    def observe_forward(model, images, *args):
        assert not args and not model.training and not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        observed_images.append(len(images))
        outputs = forward(model, images)
        recorded = outputs[0] if isinstance(outputs, tuple) else outputs
        assert recorded.dtype == torch.float32
        observed_logits.append(recorded.clone())
        return outputs

    def observe_state(model, size):
        state = init_state(model, size)
        assert all(t.shape[1] == size and not t.count_nonzero() for t in state)
        initialized.append(state)
        return state

    def observe_load(path, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        observed_loads.append(kwargs)
        return load(path, **kwargs)

    def observe_row(dataset, index):
        assert dataset.partition == "test"
        observed_rows.append(dataset.identifiers[index])
        return get_item(dataset, index)

    def observe_pixels(path, channels):
        assert path.is_relative_to(roots[0] / "test")
        return preprocess(path, channels)

    def observe_xml(path):
        assert path == roots[0] / "test" / "Ship.xml"
        return read_xml(path)

    def observe_manifest(archive, partition, **kwargs):
        assert archive == roots[1] and partition == "test"
        observed_manifests.append(partition)
        return read_partition(archive, partition, **kwargs)

    def observe_loader(*args, **kwargs):
        loader = make_loader(*args, **kwargs)
        observed_loaders.append((loader.generator.initial_seed(), loader.num_workers))
        return loader

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", observe_load)
        patch.setattr(torch.optim.Adam, "__init__", unexpected)
        patch.setattr(model_type, "forward", observe_forward)
        patch.setattr(HybridCNNLSTM, "init_state", observe_state)
        patch.setattr(data_module.OpenSARShipDataset, "__getitem__", observe_row)
        patch.setattr(data_module, "preprocess_image", observe_pixels)
        patch.setattr(data_module, "read_ship_xml", observe_xml)
        patch.setattr(data_module, "read_opensarship_torch_partition", observe_manifest)
        patch.setattr(data_module, "load_historical_splits", unexpected)
        patch.setattr(corrected_experiment, "make_loader", observe_loader)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            report = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
                run, *roots, batch_size=4, device="cpu", workers=0
            )
            assert torch.is_autocast_enabled("cpu")

    assert len(observed_loads) == 1
    assert observed_manifests == ["test"]
    assert observed_rows == identifiers
    assert observed_images == [4, 4, 1]
    assert observed_loaders == [(59, 0)]
    if model_type is HybridCNNLSTM:
        assert [hidden.shape[1] for hidden, _ in initialized] == observed_images
        assert len({tensor.data_ptr() for pair in initialized for tensor in pair}) == 6
    else:
        assert initialized == []
    for actual, expected in zip(observed_logits, logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    reference_predictions = torch.cat(logits).argmax(1).tolist()
    rows = predictions(run)
    assert rows == list(zip(identifiers, labels, reference_predictions, strict=True))
    independent_metrics(report, rows, numerator)
    print(
        config.model.architecture,
        "predictions",
        reference_predictions,
        "CE",
        report["unweighted_cross_entropy"],
        "correct",
        report["correct_predictions"],
        "macro F1",
        report["macro_f1"],
        "balanced accuracy",
        report["balanced_accuracy"],
        "confusion",
        report["confusion_matrix"],
    )
    assert report["input"]["ordered_identifiers_sha256"] == partition_digest(
        identifiers
    )
    assert report["input"]["ordered_identifier_labels_sha256"] == partition_digest(
        f"{identifier}\t{label}"
        for identifier, label in zip(identifiers, labels, strict=True)
    )
    assert report["input"]["class_counts"] == [2, 7, 0]
    assert report["selected_checkpoint"]["terminal_epoch"] == 3
    assert report["selected_checkpoint"]["sha256"] == before["terminal_model.pt"]
    assert report["fitting_artifact_sha256"] == before == digests(run)

    repeated = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
        repeat, *roots, batch_size=4, device="cpu", workers=0
    )
    assert {k: v for k, v in report.items() if k != "scoring_seconds"} == {
        k: v for k, v in repeated.items() if k != "scoring_seconds"
    }
    assert digests(run, EVAL_FILES[1:]) == digests(repeat, EVAL_FILES[1:])
    assert digests(repeat) == before


def test_evaluates_terminal_even_when_earlier_ce_is_lower(tmp_path, monkeypatch):
    roots, _, _ = inputs(tmp_path)
    config = parse_fixed_budget_config(settings(tmp_path / "trajectory"))
    train_epoch = fixed_budget_experiment.train_epoch_with_policy
    states = []

    def controlled_epoch(model, *args, **kwargs):
        # Drive distinct real forwards and Adam updates, with deliberately worse later logits.
        with torch.no_grad():
            model.fc3.weight.zero_()
            bias = [0.5, 0.0, 0.0] if not states else [0.0, 8.0, 0.0]
            model.fc3.bias.copy_(torch.tensor(bias))
        metrics = train_epoch(model, *args, **kwargs)
        states.append(exit_state(model))
        return metrics

    monkeypatch.setattr(
        fixed_budget_experiment, "train_epoch_with_policy", controlled_epoch
    )
    result = fit_fixed(config, roots, monkeypatch)
    losses = [row.fitting_ce for row in result.history]
    assert losses.index(min(losses)) == 0
    path = result.checkpoint_path
    early, _, _ = reference(config, roots, path, state=states[0])
    final, _, _ = reference(config, roots, path)
    early_predictions = torch.cat(early).argmax(1).tolist()
    final_predictions = torch.cat(final).argmax(1).tolist()
    assert early_predictions != final_predictions
    report = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
        path.parent, *roots, batch_size=4
    )
    assert [p for _, _, p in predictions(path.parent)] == final_predictions
    assert report["selected_checkpoint"]["terminal_epoch"] == 3
    print(
        "trajectory fitting CE",
        losses,
        "earlier",
        early_predictions,
        "terminal",
        final_predictions,
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_valid_corrected_and_fixed_runs_with_identical_tensors(
    tmp_path, monkeypatch, architecture
):
    roots, _, _ = inputs(tmp_path, test_counts=(41, 90, 38))
    raw = settings(tmp_path / "fixed", architecture)
    raw["protocol"].update(
        complete_epochs=1, optimizer_updates=3, processed_observations=9
    )
    fixed = parse_fixed_budget_config(raw)
    fixed_result = fit_fixed(fixed, roots, monkeypatch)
    protocol = {
        k: v
        for k, v in raw["protocol"].items()
        if k
        not in {
            "fitting_samples",
            "complete_epochs",
            "batches_per_epoch",
            "optimizer_updates",
            "processed_observations",
            "checkpoint_role",
            "foreach",
            "fused",
        }
    }
    protocol.update(
        partition="train",
        validation_partition="validation",
        monitor="validation_loss",
        max_epochs=1,
    )
    corrected_run = tmp_path / "corrected"
    corrected = parse_config(
        {
            "schema_version": 2,
            "model": raw["model"],
            "protocol": protocol,
            "execution": {**raw["execution"], "output_dir": str(corrected_run)},
            "loss": {
                "weighting": "inverse_frequency_power",
                "exponent": 0.4,
                "normalization": "training_sample_mean",
            },
        }
    )
    corrected_experiment.train_corrected_experiment(corrected, *roots)
    selected = resolve_checkpoint(corrected_run)
    prediction_file = corrected_run / "validation/predictions.csv"
    saved_predictions = prediction_file.read_bytes()
    prediction_file.unlink()
    try:
        with pytest.raises(
            ValueError, match="requires independent corrected fitting hashes"
        ):
            resolve_checkpoint(corrected_run, verify_predictions=False)
        with pytest.raises(ValueError, match="independent registry"):
            resolve_checkpoint(
                corrected_run,
                recorded_hashes={
                    **selected.fitting_artifact_sha256,
                    "validation/predictions.csv": "0" * 64,
                },
                verify_predictions=False,
            )
        without_predictions = resolve_checkpoint(
            corrected_run,
            recorded_hashes=selected.fitting_artifact_sha256,
            verify_predictions=False,
        )
        assert without_predictions.sha256 == selected.sha256
        assert (
            without_predictions.fitting_artifact_sha256
            == selected.fitting_artifact_sha256
        )
        for key, tensor in selected.model.state_dict().items():
            assert torch.equal(tensor, without_predictions.model.state_dict()[key])
    finally:
        prediction_file.write_bytes(saved_predictions)
    terminal = resolve_checkpoint(fixed_result.checkpoint_path.parent)
    assert (selected.role, selected.path.name, selected.epoch) == (
        "validation_selected_best",
        "best_model.pt",
        1,
    )
    assert (terminal.role, terminal.path.name, terminal.epoch) == (
        "terminal",
        "terminal_model.pt",
        1,
    )
    assert selected.artifact_schema_version == terminal.artifact_schema_version == 1
    for checkpoint in (selected, terminal):
        assert (
            checkpoint.sha256
            == checkpoint.registered_sha256
            == fingerprint(checkpoint.path)
        )
        assert checkpoint.serialized_size_bytes == checkpoint.path.stat().st_size
        assert checkpoint.model is not None and checkpoint.dtype == torch.float32
    for name, value in selected.model.state_dict().items():
        torch.testing.assert_close(
            value, terminal.model.state_dict()[name], rtol=0, atol=0
        )
    assert set(selected.fitting_artifact_sha256) == {
        "best_model.pt",
        "config.json",
        "environment.json",
        "history.csv",
        "resolved_loss.json",
        "summary.json",
        "validation/evaluation.json",
        "validation/predictions.csv",
        "validation_history.jsonl",
    }
    before = digests(corrected_run, selected.fitting_artifact_sha256)
    report_a = corrected_experiment.evaluate_corrected_experiment(corrected_run, *roots)
    report_b = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
        terminal.path.parent, *roots, batch_size=4
    )
    assert (corrected_run / EVAL_FILES[1]).read_bytes() == (
        terminal.path.parent / EVAL_FILES[1]
    ).read_bytes()
    for key in (
        "expected_samples",
        "processed_samples",
        "correct_predictions",
        "accuracy_pct",
        "macro_f1",
        "balanced_accuracy",
        "confusion_matrix",
        "class_order",
        "per_class",
        "unweighted_cross_entropy",
        "cross_entropy_numerator",
        "cross_entropy_denominator",
        "policy",
        "predictions_sha256",
    ):
        assert report_a[key] == report_b[key], key
    assert report_a["processed_samples"] == 169
    assert digests(corrected_run, before) == before
    other = corrected_run / "terminal_model.pt"
    other.touch()
    with pytest.raises(ValueError, match="Conflicting terminal"):
        resolve_checkpoint(corrected_run, tensors=False)
    other.unlink()
    (corrected_run / "validation" / "predictions.csv").unlink()
    with pytest.raises(ValueError, match="predictions"):
        resolve_checkpoint(corrected_run, tensors=False)


@pytest.mark.parametrize(
    "fault, match",
    [
        ("missing", "terminal_model"),
        ("corrupt", "SHA-256 mismatch"),
        ("conflicting", "inventory"),
        ("running", "completion status"),
        ("failed", "completion status"),
        ("interrupted", "completion status"),
        ("reason", "completed summary"),
        ("epoch", "terminal checkpoint"),
        ("role", "terminal checkpoint"),
        ("size", "terminal checkpoint"),
        ("schema", "schema or completion"),
        ("rehashed_nonfinite", "Nonfinite checkpoint tensor"),
        ("rehashed_invalid", "Unsupported operand|Weights only load failed"),
    ],
)
def test_resolution_rejects_bad_completed_records(fixed_run, monkeypatch, fault, match):
    run, roots, _, _ = fixed_run
    path = run / "terminal_model.pt"
    summary = read_json(run, "summary.json")
    if fault == "missing":
        path.unlink()
    elif fault == "conflicting":
        shutil.copyfile(path, run / "best_model.pt")
    elif fault == "corrupt":
        path.write_bytes(b"corrupted")
    elif fault in ("running", "failed", "interrupted"):
        summary["status"] = fault
    elif fault == "reason":
        summary["completion_reason"] = "early_stopping"
    elif fault == "schema":
        summary["artifact_schema_version"] = True
    elif fault in ("epoch", "role", "size"):
        key, value = {
            "epoch": ("terminal_epoch", 2),
            "role": ("role", "validation_selected_best"),
            "size": ("serialized_size_bytes", 1),
        }[fault]
        summary["terminal_checkpoint"][key] = value
    else:
        if fault == "rehashed_nonfinite":
            state = torch.load(path, map_location="cpu", weights_only=True)
            state[next(iter(state))].flatten()[0] = float("nan")
            torch.save(state, path)
        else:
            path.write_bytes(b"corrupted")
        digest = fingerprint(path)
        summary["artifact_sha256"][path.name] = digest
        summary["terminal_checkpoint"].update(
            sha256=digest, serialized_size_bytes=path.stat().st_size
        )
    write_json(run, "summary.json", summary)
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", unexpected)
    with pytest.raises((ValueError, UnpicklingError), match=match):
        fixed_budget_evaluation.evaluate_fixed_budget_experiment(
            run, *roots, batch_size=4
        )
    assert not (run / "evaluation").exists()


@pytest.mark.parametrize(
    "override",
    [
        {"device": "gpu"},
        {"workers": -1},
        {"workers": True},
        {"batch_size": 0},
        {"batch_size": 2.5},
    ],
)
def test_invalid_explicit_overrides(fixed_run, monkeypatch, override):
    run, roots, _, _ = fixed_run
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", unexpected)
    with pytest.raises(ValueError):
        fixed_budget_evaluation.evaluate_fixed_budget_experiment(
            run, *roots, **override
        )
    assert not (run / "evaluation").exists()


@pytest.fixture
def evaluated(fixed_run):
    run, roots, _, _ = fixed_run
    before = digests(run)
    report = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
        run, *roots, batch_size=4
    )
    return run, roots, before, report


def test_offline_post_evaluation_validation_and_overwrite(evaluated, monkeypatch):
    run, roots, before, report = evaluated
    evaluation_hashes = digests(run, EVAL_FILES)
    monkeypatch.setattr(torch, "load", unexpected)
    monkeypatch.setattr(data_module, "preprocess_image", unexpected)
    monkeypatch.setattr(data_module, "read_ship_xml", unexpected)
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", unexpected)
    with pytest.raises(ValueError, match="inventory"):
        validate_fixed_budget_run(run, tensors=False)
    checked = validate_fixed_budget_run(
        run, tensors=False, scope="post_evaluation", recorded_hashes=before
    )
    assert checked["artifact_sha256"] == before == digests(run)
    assert checked["evaluation"] == report
    assert checked["evaluation_artifact_sha256"] == {
        Path(name).name: digest for name, digest in evaluation_hashes.items()
    }
    with pytest.raises(FileExistsError, match="already exists"):
        fixed_budget_evaluation.evaluate_fixed_budget_experiment(run, *roots)
    assert digests(run, EVAL_FILES) == evaluation_hashes


@pytest.mark.parametrize("phase", ["run", "evaluation"])
def test_metadata_only_resolution_and_empty_inventory_scope(
    fixed_run, monkeypatch, phase
):
    run, _, _, _ = fixed_run
    monkeypatch.setattr(torch, "load", unexpected)
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", unexpected)
    checked = resolve_checkpoint(run, tensors=False)
    assert checked.model is None and checked.role == "terminal" and checked.epoch == 3
    assert checked.fitting_artifact_sha256 == digests(run)
    if phase == "evaluation":
        (run / phase).mkdir()
    with pytest.raises(ValueError, match="incomplete|inventory"):
        validate_fixed_budget_run(run, tensors=False, scope="post_evaluation")
    with pytest.raises(ValueError, match="scope"):
        validate_fixed_budget_run(run, tensors=False, scope="ignore_extras")


@pytest.mark.parametrize(
    "fault, match",
    [
        ("extra_root", "inventory"),
        ("extra_evaluation", "evaluation directory"),
        ("missing_predictions", "evaluation directory"),
        ("missing_completion", "evaluation directory"),
        ("running", "evaluation protocol"),
        ("predictions_bytes", "SHA-256"),
        ("predictions_rehashed", "confusion matrix"),
        ("targets_rehashed", "confusion matrix"),
        ("identifiers_rehashed", "identifiers, labels or order"),
        ("unsafe_identifier_rehashed", "relative sample path"),
        ("reordered_rows_rehashed", "identifiers, labels or order"),
        ("confusion", "confusion matrix"),
        ("accuracy", "test accuracy"),
        ("ce", "test CE"),
        ("count", "test correct count"),
        ("class_counts", "test class counts"),
        ("checkpoint_sha", "checkpoint identity"),
        ("fitting_sha", "checkpoint identity"),
        ("runtime_amp", "runtime and execution"),
        ("runtime_device", "resolved device"),
        ("runtime_dtype", "runtime and execution"),
        ("runtime_deterministic", "runtime and execution"),
        ("loader_seed", "loader settings"),
        ("execution_workers", "effective evaluation execution"),
    ],
)
def test_rejects_inconsistent_evaluation_evidence(evaluated, fault, match):
    run, _, before, report = evaluated
    out = run / "evaluation"
    path = out / "predictions.csv"
    change = deepcopy(report)
    if fault == "extra_root":
        (run / "extra").touch()
    elif fault == "extra_evaluation":
        (out / "extra").touch()
    elif fault == "missing_predictions":
        path.unlink()
    elif fault == "missing_completion":
        (out / "evaluation.json").unlink()
    elif fault == "predictions_bytes":
        with path.open("ab") as stream:
            stream.write(b"more")
    elif fault.endswith("_rehashed"):
        rows = [list(row) for row in predictions(run)]
        if fault == "predictions_rehashed":
            rows[0][2] = (rows[0][2] + 1) % 3
        elif fault == "targets_rehashed":
            rows[0][1] = (rows[0][1] + 1) % 3
            change["input"]["ordered_identifier_labels_sha256"] = partition_digest(
                f"{identifier}\t{label}" for identifier, label, _ in rows
            )
        elif fault == "identifiers_rehashed":
            rows[0][0] = "test\\Patch_Cal\\ship_x99_y0.tif"
        elif fault == "unsafe_identifier_rehashed":
            rows[0][0] = "..\\test\\Patch_Cal\\ship_x99_y0.tif"
            change["input"]["ordered_identifiers_sha256"] = partition_digest(
                identifier for identifier, _, _ in rows
            )
        else:
            rows.reverse()
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("identifier", "target", "prediction"))
            writer.writerows(rows)
        change["predictions_sha256"] = fingerprint(path)
    elif fault == "confusion":
        change["confusion_matrix"][0][0] += 1
    else:
        section, key, value = {
            "running": (None, "status", "running"),
            "accuracy": (None, "accuracy_pct", 101.0),
            "ce": (None, "unweighted_cross_entropy", 29.0),
            "count": (None, "correct_predictions", True),
            "class_counts": ("input", "class_counts", [0, 7, 2]),
            "checkpoint_sha": ("selected_checkpoint", "sha256", "a" * 64),
            "fitting_sha": ("fitting_artifact_sha256", "summary.json", "b" * 64),
            "runtime_amp": ("environment", "amp", True),
            "runtime_device": ("environment", "device", "cuda:0"),
            "runtime_dtype": ("environment", "actual_dtype", "float64"),
            "runtime_deterministic": ("environment", "deterministic_algorithms", False),
            "loader_seed": ("input", "loader_seed", 0),
            "execution_workers": ("execution", "workers", 3),
        }[fault]
        parent = change if section is None else change[section]
        parent[key] = value
    if fault != "missing_completion":
        write_json(out, "evaluation.json", change)
    with pytest.raises(ValueError, match=match):
        validate_fixed_budget_run(run, tensors=False, scope="post_evaluation")
    assert digests(run) == before


def directory_link(path, target):
    if os.name == "nt":
        from _winapi import CreateJunction

        CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_linked_output_and_linked_evaluation_artifact_are_rejected(fixed_run, tmp_path):
    run, roots, _, _ = fixed_run
    before = digests(run)
    linked = run / "evaluation"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"unmodified")
    directory_link(linked, outside)
    with pytest.raises(FileExistsError, match="already exists"):
        fixed_budget_evaluation.evaluate_fixed_budget_experiment(run, *roots)
    with pytest.raises(ValueError, match="Unsafe or incomplete"):
        validate_fixed_budget_run(run, tensors=False, scope="post_evaluation")
    if os.name == "nt":
        linked.rmdir()
    else:
        linked.unlink()
    fixed_budget_evaluation.evaluate_fixed_budget_experiment(run, *roots, batch_size=4)
    (run / EVAL_FILES[1]).unlink()
    directory_link(run / EVAL_FILES[1], outside)
    with pytest.raises(ValueError, match="relocated"):
        validate_fixed_budget_run(run, tensors=False, scope="post_evaluation")
    assert sentinel.read_bytes() == b"unmodified"
    assert digests(run) == before
    alias = tmp_path / "unsafe-run"
    directory_link(alias, run)
    with pytest.raises(ValueError, match="Unsafe fitting run"):
        resolve_checkpoint(alias, tensors=False)


@pytest.mark.parametrize("stage", ["inference", "predictions", "completion"])
def test_failures_preserve_fitting_and_allow_retry(fixed_run, monkeypatch, stage):
    run, roots, _, _ = fixed_run
    before = digests(run)
    campaign = run.parent.parent
    for name in ("campaign.json", "status.json"):
        (campaign / name).write_bytes(b"frozen synthetic campaign metadata")
    campaign_before = digests(campaign, ("campaign.json", "status.json"))

    def fail(*args, **kwargs):
        raise OSError("injected evaluation failure")

    with monkeypatch.context() as patch:
        if stage == "inference":
            model = resolve_checkpoint(run, tensors=False).config.model.build()
            patch.setattr(type(model), "forward", fail)
        elif stage == "predictions":

            def partial(path, *args):
                path.write_bytes(b"partial output")
                fail()

            patch.setattr(fixed_budget_evaluation, "write_predictions", partial)
        else:
            replace = Path.replace

            def fail_completion(path, target):
                if target == run / EVAL_FILES[0]:
                    assert (run / EVAL_FILES[1]).is_file()
                    assert not target.exists()
                    fail()
                return replace(path, target)

            patch.setattr(Path, "replace", fail_completion)

        with pytest.raises(OSError, match="injected evaluation failure"):
            fixed_budget_evaluation.evaluate_fixed_budget_experiment(
                run, *roots, batch_size=4
            )
    assert digests(run) == before
    assert digests(campaign, campaign_before) == campaign_before
    assert not (run / "evaluation").exists()
    assert validate_fixed_budget_run(run, tensors=False, recorded_hashes=before)
    report = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
        run, *roots, batch_size=4
    )
    assert report["status"] == "completed" and digests(run) == before


def test_fitting_identity_is_rechecked_after_inference(fixed_run, monkeypatch):
    run, roots, _, _ = fixed_run
    before = digests(run)
    summary = run / "summary.json"
    original = summary.read_bytes()
    score = fixed_budget_evaluation._score_test

    def changed_summary(*args, **kwargs):
        result = score(*args, **kwargs)
        summary.write_bytes(original + b"\n")
        return result

    monkeypatch.setattr(fixed_budget_evaluation, "_score_test", changed_summary)
    try:
        with pytest.raises(ValueError, match="Fitting artifact changed.*summary.json"):
            fixed_budget_evaluation.evaluate_fixed_budget_experiment(
                run, *roots, batch_size=4
            )
        assert summary.read_bytes() == original + b"\n"
        assert not (run / "evaluation").exists()
    finally:
        summary.write_bytes(original)
    assert digests(run) == before


def test_competing_output_is_preserved(fixed_run, monkeypatch):
    run, roots, _, _ = fixed_run
    before = digests(run)
    out = run / "evaluation"
    mkdir = Path.mkdir

    def competing_mkdir(path, *args, **kwargs):
        if path == out:
            mkdir(out)
            (out / "sentinel").write_bytes(b"competing writer")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", competing_mkdir)
    with pytest.raises(FileExistsError):
        fixed_budget_evaluation.evaluate_fixed_budget_experiment(
            run, *roots, batch_size=4
        )
    assert (out / "sentinel").read_bytes() == b"competing writer"
    assert set(out.iterdir()) == {out / "sentinel"}
    assert digests(run) == before


def test_uncached_float64_and_wrapped_loader_seed(tmp_path, monkeypatch):
    roots, _, labels = inputs(tmp_path)
    run = tmp_path / "fit"
    raw = settings(run)
    raw["execution"].update(dtype="float64", cache_samples=False, seed=2**32 - 1)
    config = parse_fixed_budget_config(raw)
    result = fit_fixed(config, roots, monkeypatch)
    logits, targets, numerator = reference(config, roots, result.checkpoint_path)
    assert targets == labels and all(output.dtype == torch.float64 for output in logits)
    report = fixed_budget_evaluation.evaluate_fixed_budget_experiment(
        run, *roots, batch_size=4
    )
    assert report["input"]["loader_seed"] == 1
    assert not report["execution"]["cache_samples"]
    assert report["environment"]["requested_dtype"] == "float64"
    assert report["environment"]["actual_dtype"] == "float64"
    independent_metrics(report, predictions(run), numerator)


def test_cli_records_defaults_and_overrides(fixed_run, capsys):
    run, (dataset, archive), _, _ = fixed_run
    args = [
        "--run-dir",
        str(run),
        "--dataset-root",
        str(dataset),
        "--archive-root",
        str(archive),
        "--device",
        "auto",
        "--workers",
        "0",
    ]
    evaluate_fixed_budget.main(args)
    report = read_json(run, EVAL_FILES[0])
    assert report["input"]["batch_size"] == 32
    assert report["requested_overrides"] == {"device": "auto", "workers": 0}
    assert (
        report["execution"]["device"]
        == report["environment"]["requested_device"]
        == "auto"
    )
    assert report["environment"]["device"] == "cpu"
    assert '"status": "completed"' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        evaluate_fixed_budget.main(args)
    assert "already exists" in capsys.readouterr().err
