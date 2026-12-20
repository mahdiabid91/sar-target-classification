"""CPU tests for the sibling ``sar_inference`` package, using synthetic fixtures only.

No dataset, trained checkpoint or GPU is needed. Bundles here hold random weights
and declare ``trained: false`` unless a test is about the output labelling.
"""

import ast
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

import sar_inference
from sar_classification.compression import (
    dynamic_benchmark,
    mixed_admission,
    pruning_structure,
    static_pilot,
)
from sar_classification.data.preprocessing import (
    decode_calibrated_tiff,
    preprocess_array,
    preprocess_image,
)
from sar_classification.training.checkpoint import save_checkpoint
from sar_classification.training.config import HybridModelConfig, ModelConfig
from sar_inference import bundle as bundle_module
from sar_inference import cli
from sar_inference.bundle import (
    CLASSES,
    INPUT_CONTRACT,
    MANIFEST_NAME,
    WEIGHTS_NAME,
    Manifest,
    load_bundle,
    parse_manifest,
    read_manifest,
    write_bundle,
)
from sar_inference.errors import BundleError, InputError
from sar_inference.predictor import Predictor, validate_batch
from sar_inference.smoke import BANNER, run_smoke_test
from sar_inference.variants import REGISTERED_VARIANTS

REPO = Path(__file__).resolve().parents[1]
TINY_CNN = {
    "architecture": "TraditionalCNN",
    "in_channels": 1,
    "conv_channels": [4, 6, 6],
    "kernel_sizes": [3, 3, 3],
    "hidden_dims": [8, 8],
    "num_classes": 3,
}
TINY_LSTM = {
    "architecture": "HybridCNNLSTM",
    "in_channels": 1,
    "conv_channels": [4, 4, 6],
    "kernel_sizes": [3, 3, 3],
    "lstm_hidden_size": 8,
    "dense_hidden_size": 8,
    "num_classes": 3,
    "dropout": 0.5,
}
MINIMAL_CNN = {
    **TINY_CNN,
    "conv_channels": [1, 1, 1],
    "kernel_sizes": [1, 1, 1],
    "hidden_dims": [1, 1],
}  # 19 parameters: smaller than any serialized file, so size checks pass
TINY = {"cnn": TINY_CNN, "lstm": TINY_LSTM}


def build(model):
    config = (
        ModelConfig if model["architecture"] == "TraditionalCNN" else HybridModelConfig
    )(**model)
    return config.build()


def make_checkpoint(path, model, seed=1):
    torch.manual_seed(seed)
    network = build(model)
    save_checkpoint(path, network)
    return network


def make_bundle(root, model, name="bundle", trained=False, seed=1, variant="TEST"):
    checkpoint = root / f"{name}-source.pt"
    make_checkpoint(checkpoint, model, seed)
    return write_bundle(
        root / name,
        variant=variant,
        model=model,
        checkpoint=checkpoint,
        trained=trained,
        provenance={"note": "synthetic test fixture"},
    )


def assemble(root, model, state, name="manual", trained=False, mutate=None):
    """Write a bundle by hand so that tests can corrupt it in controlled ways."""
    directory = root / name
    directory.mkdir()
    buffer = BytesIO()
    torch.save(state, buffer)
    payload = buffer.getvalue()
    (directory / WEIGHTS_NAME).write_bytes(payload)
    parameters = sum(p.numel() for p in build(model).parameters())
    manifest = Manifest(
        variant="TEST",
        trained=trained,
        model=model,
        parameters=parameters,
        weights_bytes=len(payload),
        weights_sha256=hashlib.sha256(payload).hexdigest(),
        provenance={},
    ).to_json()
    if mutate:
        mutate(manifest)
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def good_state(model, seed=1):
    torch.manual_seed(seed)
    return {k: v.detach().clone() for k, v in build(model).state_dict().items()}


def chip(seed=0, size=140):
    generator = np.random.RandomState(seed)
    array = generator.uniform(0.0, 4.0, size=(size, size, 2)).astype(np.float32)
    return array


def write_tiff(path, array):
    tifffile.imwrite(path, array, photometric="minisblack", planarconfig="contig")
    return path


@pytest.fixture
def no_deserialization(monkeypatch):
    """Return a function that arms a trap: any later torch.load fails the test."""

    def arm():
        def refuse(*args, **kwargs):
            raise AssertionError("torch.load was reached")

        monkeypatch.setattr(torch, "load", refuse)

    return arm


# --- registered architectures ------------------------------------------------


@pytest.mark.parametrize("variant", sorted(REGISTERED_VARIANTS))
def test_registered_architecture_parameter_counts(variant):
    spec = REGISTERED_VARIANTS[variant]
    parse = bundle_module._model_config(spec["model"])
    model = parse.build()
    assert sum(p.numel() for p in model.parameters()) == spec["parameters"]


@pytest.mark.parametrize("variant,config", [("C2-FP32", "a_c2"), ("L0-FP32", "a_l0")])
def test_registered_models_match_the_frozen_fitting_configurations(variant, config):
    path = REPO / "configs" / f"opensarship_final_fitting_{config}.json"
    recorded = json.loads(path.read_text(encoding="utf-8"))["model"]
    assert recorded == REGISTERED_VARIANTS[variant]["model"]


@pytest.mark.parametrize("variant", sorted(REGISTERED_VARIANTS))
def test_registered_architecture_round_trip_and_inference(tmp_path, variant):
    spec = REGISTERED_VARIANTS[variant]
    manifest = make_bundle(tmp_path, spec["model"], variant=variant)
    assert manifest.parameters == spec["parameters"]
    predictor = Predictor.from_bundle(tmp_path / "bundle")
    image = preprocess_array(chip(), 1)
    result = predictor.predict(image)[0]
    assert result.predicted_class in CLASSES
    assert result.trained is False
    assert abs(sum(result.probabilities) - 1.0) < 1e-5


# --- bundle round trip -------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(TINY))
def test_bundle_round_trip_is_bit_exact(tmp_path, kind):
    model = TINY[kind]
    network = make_checkpoint(tmp_path / "ref.pt", model)
    make_bundle(tmp_path, model)
    predictor = Predictor.from_bundle(tmp_path / "bundle")
    batch = torch.stack([preprocess_array(chip(i), 1) for i in range(3)])
    network.eval()
    with torch.inference_mode():
        direct = network(batch)
        direct = direct[0] if kind == "lstm" else direct
    torch.testing.assert_close(predictor.logits(batch), direct, atol=1e-6, rtol=1e-6)
    assert predictor.manifest.parameters == sum(p.numel() for p in network.parameters())


def test_write_bundle_copies_checkpoint_bytes_and_refuses_overwrite(tmp_path):
    source = tmp_path / "source.pt"
    make_checkpoint(source, TINY_CNN)
    manifest = write_bundle(
        tmp_path / "b", variant="T", model=TINY_CNN, checkpoint=source, trained=False
    )
    copied = (tmp_path / "b" / WEIGHTS_NAME).read_bytes()
    assert copied == source.read_bytes()
    assert manifest.weights_sha256 == hashlib.sha256(copied).hexdigest()
    with pytest.raises(BundleError, match="overwrite"):
        write_bundle(
            tmp_path / "b",
            variant="T",
            model=TINY_CNN,
            checkpoint=source,
            trained=False,
        )


def test_write_bundle_removes_a_directory_that_fails_verification(tmp_path):
    state = good_state(TINY_CNN)
    state["fc3.bias"] = state["fc3.bias"].double()
    bad = tmp_path / "bad.pt"
    torch.save(state, bad)
    with pytest.raises(BundleError):
        write_bundle(
            tmp_path / "b", variant="T", model=TINY_CNN, checkpoint=bad, trained=False
        )
    assert not (tmp_path / "b").exists()


def test_loading_does_not_disturb_the_global_random_state(tmp_path):
    make_bundle(tmp_path, TINY_LSTM)
    torch.manual_seed(123)
    expected = torch.rand(4)
    torch.manual_seed(123)
    load_bundle(tmp_path / "bundle")
    assert torch.equal(torch.rand(4), expected)


def test_loaded_model_is_in_evaluation_mode_without_gradients(tmp_path):
    make_bundle(tmp_path, TINY_LSTM)
    loaded = load_bundle(tmp_path / "bundle")
    assert not loaded.model.training
    assert all(not p.requires_grad for p in loaded.model.parameters())
    assert all(
        p.dtype == torch.float32 and p.device.type == "cpu"
        for p in loaded.model.parameters()
    )


# --- manifest validation -----------------------------------------------------


def manifest_dict(tmp_path, model=TINY_CNN):
    make_bundle(tmp_path, model)
    return json.loads((tmp_path / "bundle" / MANIFEST_NAME).read_text())


def test_valid_manifest_parses_and_round_trips(tmp_path):
    document = manifest_dict(tmp_path)
    assert parse_manifest(document).to_json() == document
    assert read_manifest(tmp_path / "bundle").variant == "TEST"


def _drop(key):
    def edit(d):
        del d[key]

    return edit


MUTATIONS = {
    "unknown_top_level_key": lambda d: d.update(extra=1),
    "missing_provenance": _drop("provenance"),
    "future_schema": lambda d: d.update(schema_version=2),
    "boolean_schema": lambda d: d.update(schema_version=True),
    "wrong_bundle_type": lambda d: d.update(bundle_type="other"),
    "variant_with_path": lambda d: d.update(variant="../x"),
    "variant_empty": lambda d: d.update(variant=""),
    "trained_not_boolean": lambda d: d.update(trained="yes"),
    "classes_reordered": lambda d: d.update(classes=list(reversed(CLASSES))),
    "classes_renamed": lambda d: d.update(classes=["a", "b", "c"]),
    "input_height": lambda d: d["input"].update(height=64),
    "input_dtype": lambda d: d["input"].update(dtype="float64"),
    "input_normalization": lambda d: d["input"]["normalization"].update(mean=0.485),
    "input_preprocessing": lambda d: d["input"].update(preprocessing="custom"),
    "input_channels_true": lambda d: d["input"].update(channels=True),
    "input_channels_float": lambda d: d["input"].update(channels=1.0),
    "input_height_float": lambda d: d["input"].update(height=128.0),
    "input_width_float": lambda d: d["input"].update(width=128.0),
    "input_height_true_width": lambda d: d["input"].update(width=True),
    "input_dtype_case": lambda d: d["input"].update(dtype="Float32"),
    "input_mean_integer": lambda d: d["input"]["normalization"].update(mean=1),
    "input_std_string": lambda d: d["input"]["normalization"].update(std="0.5"),
    "input_normalization_extra": lambda d: d["input"]["normalization"].update(x=0),
    "input_extra_key": lambda d: d["input"].update(extra=1),
    "input_not_object": lambda d: d.update(input=[1, 128, 128]),
    "unsupported_architecture": lambda d: d["model"].update(architecture="Evil"),
    "dynamic_import_style": lambda d: d["model"].update(architecture="os.system"),
    "extra_model_key": lambda d: d["model"].update(extra=1),
    "missing_model_key": lambda d: d["model"].pop("hidden_dims"),
    "three_input_channels": lambda d: d["model"].update(in_channels=3),
    "four_classes": lambda d: d["model"].update(num_classes=4),
    "oversized_channels": lambda d: d["model"].update(conv_channels=[10**6, 4, 4]),
    "oversized_kernel": lambda d: d["model"].update(kernel_sizes=[999, 3, 3]),
    "channels_not_list": lambda d: d["model"].update(conv_channels="4,6,6"),
    "channel_boolean": lambda d: d["model"].update(conv_channels=[True, 6, 6]),
    "channel_float": lambda d: d["model"].update(conv_channels=[4.0, 6, 6]),
    "channel_negative": lambda d: d["model"].update(conv_channels=[-4, 6, 6]),
    "parameters_zero": lambda d: d.update(parameters=0),
    "parameters_wrong_type": lambda d: d.update(parameters="many"),
    "recurrent_state_wrong": lambda d: d.update(recurrent_state="carried"),
    "weights_path_traversal": lambda d: d["weights"].update(file="../weights.pt"),
    "weights_other_name": lambda d: d["weights"].update(file="other.pt"),
    "weights_bytes_zero": lambda d: d["weights"].update(bytes=0),
    "weights_bytes_huge": lambda d: d["weights"].update(bytes=2**40),
    "weights_sha_uppercase": lambda d: d["weights"].update(
        sha256=d["weights"]["sha256"].upper()
    ),
    "weights_sha_short": lambda d: d["weights"].update(sha256="abc"),
    "weights_extra_key": lambda d: d["weights"].update(url="http://example.com"),
    "provenance_nested": lambda d: d.update(provenance={"a": {"b": 1}}),
    "provenance_not_object": lambda d: d.update(provenance=[1]),
    "provenance_long_string": lambda d: d.update(provenance={"a": "x" * 600}),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_invalid_manifests_are_rejected(tmp_path, name):
    document = manifest_dict(tmp_path)
    MUTATIONS[name](document)
    with pytest.raises(BundleError):
        parse_manifest(document)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["model"].update(dropout=1.5),
        lambda d: d["model"].update(dropout=-0.1),
        lambda d: d["model"].update(dropout="0.5"),
        lambda d: d["model"].update(lstm_hidden_size=0),
        lambda d: d["model"].update(lstm_hidden_size=10**6),
        lambda d: d["model"].pop("dropout"),
        lambda d: d.update(recurrent_state="none"),
    ],
)
def test_invalid_recurrent_model_blocks_are_rejected(tmp_path, edit):
    document = manifest_dict(tmp_path, TINY_LSTM)
    edit(document)
    with pytest.raises(BundleError):
        parse_manifest(document)


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        "null",
        '{"schema_version": 1, "schema_version": 1}',
        '{"dropout": NaN}',
        '{"dropout": Infinity}',
        "\ufeff",
    ],
)
def test_malformed_manifest_text_is_rejected(tmp_path, text):
    make_bundle(tmp_path, TINY_CNN)
    (tmp_path / "bundle" / MANIFEST_NAME).write_text(text, encoding="utf-8")
    with pytest.raises(BundleError):
        load_bundle(tmp_path / "bundle")


def test_duplicate_keys_in_a_complete_manifest_are_rejected(tmp_path):
    make_bundle(tmp_path, TINY_CNN)
    path = tmp_path / "bundle" / MANIFEST_NAME
    path.write_text(
        path.read_text().replace(
            '"trained": false,', '"trained": false, "trained": true,'
        )
    )
    with pytest.raises(BundleError, match="Duplicate"):
        read_manifest(tmp_path / "bundle")


def test_non_utf8_and_oversized_manifests_are_rejected(tmp_path):
    make_bundle(tmp_path, TINY_CNN)
    path = tmp_path / "bundle" / MANIFEST_NAME
    path.write_bytes(b"\xff\xfe{}")
    with pytest.raises(BundleError):
        read_manifest(tmp_path / "bundle")
    path.write_bytes(b" " * (bundle_module.MAX_MANIFEST_BYTES + 1))
    with pytest.raises(BundleError, match="too large"):
        read_manifest(tmp_path / "bundle")


def test_missing_directory_and_files_are_rejected(tmp_path):
    with pytest.raises(BundleError, match="not found"):
        load_bundle(tmp_path / "absent")
    make_bundle(tmp_path, TINY_CNN)
    (tmp_path / "bundle" / WEIGHTS_NAME).unlink()
    with pytest.raises(BundleError, match="regular file"):
        load_bundle(tmp_path / "bundle")
    (tmp_path / "bundle" / MANIFEST_NAME).unlink()
    with pytest.raises(BundleError, match="regular file"):
        load_bundle(tmp_path / "bundle")


def test_symbolic_link_weights_are_rejected(tmp_path):
    make_bundle(tmp_path, TINY_CNN)
    weights = tmp_path / "bundle" / WEIGHTS_NAME
    moved = tmp_path / "elsewhere.pt"
    shutil.move(weights, moved)
    try:
        weights.symlink_to(moved)
    except OSError:
        pytest.skip("Symbolic links are not available")
    with pytest.raises(BundleError, match="regular file"):
        load_bundle(tmp_path / "bundle")


def test_symbolic_link_detection_is_enforced_even_without_link_privileges(
    tmp_path, monkeypatch
):
    make_bundle(tmp_path, TINY_CNN)
    real = Path.is_symlink
    monkeypatch.setattr(
        Path, "is_symlink", lambda self: self.name == WEIGHTS_NAME or real(self)
    )
    with pytest.raises(BundleError, match="regular file"):
        load_bundle(tmp_path / "bundle")


def _json_round_trip(tmp_path, edit):
    """Rewrite the stored manifest as JSON text after editing it."""
    document = manifest_dict(tmp_path)
    edit(document)
    path = tmp_path / "bundle" / MANIFEST_NAME
    path.write_text(json.dumps(document), encoding="utf-8")
    return read_manifest(tmp_path / "bundle")


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["input"].update(channels=True),
        lambda d: d["input"].update(channels=1.0),
        lambda d: d["input"].update(height=128.0),
        lambda d: d["input"].update(width=True),
    ],
)
def test_input_contract_json_types_are_enforced_in_manifest_text(tmp_path, edit):
    with pytest.raises(BundleError, match="input contract"):
        _json_round_trip(tmp_path, edit)


def test_equivalent_float_spellings_of_the_normalization_are_accepted(tmp_path):
    make_bundle(tmp_path, TINY_CNN)
    path = tmp_path / "bundle" / MANIFEST_NAME
    text = path.read_text()
    assert text.count("0.5") == 2
    path.write_text(text.replace("0.5", "5e-1"))
    assert read_manifest(tmp_path / "bundle").variant == "TEST"


# --- resource limits: bounded before any real allocation ---------------------

HUGE_CNN = {
    **TINY_CNN,
    "conv_channels": [1024, 1024, 1024],
    "kernel_sizes": [32, 32, 32],
    "hidden_dims": [4096, 4096],
}
HUGE_LSTM = {
    **TINY_LSTM,
    "conv_channels": [1024, 1024, 1024],
    "kernel_sizes": [32, 32, 32],
    "lstm_hidden_size": 2048,
    "dense_hidden_size": 4096,
}


def analytic_count(model):
    """Independent closed-form parameter count for the two architectures."""
    c1, c2, c3 = model["conv_channels"]
    k1, k2, k3 = model["kernel_sizes"]
    conv = (
        model["in_channels"] * c1 * k1**2
        + c1
        + c1 * c2 * k2**2
        + c2
        + c2 * c3 * k3**2
        + c3
    )
    classes = model["num_classes"]
    if model["architecture"] == "TraditionalCNN":
        h1, h2 = model["hidden_dims"]
        return conv + (c3 * 4 * h1 + h1) + (h1 * h2 + h2) + (h2 * classes + classes)
    hidden, dense = model["lstm_hidden_size"], model["dense_hidden_size"]
    lstm = 4 * hidden * (4 + hidden) + 2 * 4 * hidden
    return conv + lstm + (c3 * hidden * dense + dense) + (dense * classes + classes)


@pytest.fixture
def no_real_model(monkeypatch):
    """Return a function that arms a trap on the real-allocation path."""

    def arm():
        def refuse(*args, **kwargs):
            raise AssertionError("a real model was about to be allocated")

        monkeypatch.setattr(bundle_module, "_build", refuse)

    return arm


@pytest.mark.parametrize(
    "model",
    [TINY_CNN, TINY_LSTM] + [spec["model"] for spec in REGISTERED_VARIANTS.values()],
)
def test_allocation_free_count_matches_the_closed_form_and_a_real_model(model):
    counted = bundle_module.count_parameters(model)
    assert counted == analytic_count(model)
    assert counted == sum(p.numel() for p in build(model).parameters())
    assert counted <= bundle_module.MAX_PARAMETERS


def test_registered_variants_keep_their_recorded_counts_under_the_limit():
    for spec in REGISTERED_VARIANTS.values():
        assert bundle_module.count_parameters(spec["model"]) == spec["parameters"]
    assert bundle_module.MAX_PARAMETERS == bundle_module.MAX_WEIGHTS_BYTES // 4


@pytest.mark.parametrize("model", [HUGE_CNN, HUGE_LSTM])
def test_counting_uses_the_meta_device_and_rejects_excessive_models(
    monkeypatch, no_real_model, model
):
    devices = []
    no_real_model()
    register = torch.nn.Module.register_parameter

    def spy(self, name, param):
        if param is not None:
            devices.append(param.device.type)
        return register(self, name, param)

    monkeypatch.setattr(torch.nn.Module, "register_parameter", spy)
    assert analytic_count(model) > 10 * bundle_module.MAX_PARAMETERS // 10 * 10
    with pytest.raises(BundleError, match="above the limit"):
        bundle_module.count_parameters(model)
    assert devices and set(devices) == {"meta"}  # shapes only; no storage


def _huge_manifest(tmp_path, model, lie=True):
    document = manifest_dict(tmp_path)
    document["model"] = json.loads(json.dumps(model))
    document["recurrent_state"] = (
        "independent_image" if model["architecture"] == "HybridCNNLSTM" else "none"
    )
    if lie:  # a self-consistent lie: declared count and bytes agree with the model
        document["parameters"] = analytic_count(model)
        document["weights"]["bytes"] = bundle_module.MAX_WEIGHTS_BYTES
    (tmp_path / "bundle" / MANIFEST_NAME).write_text(json.dumps(document))
    return tmp_path / "bundle"


@pytest.mark.parametrize("model", [HUGE_CNN, HUGE_LSTM])
def test_excessive_manifest_is_rejected_before_weights_or_a_real_model(
    tmp_path, no_real_model, no_deserialization, model
):
    directory = _huge_manifest(tmp_path, model)
    no_real_model()
    no_deserialization()
    with pytest.raises(BundleError, match="above the limit"):
        read_manifest(directory)
    (directory / WEIGHTS_NAME).unlink()  # never opened: the manifest fails first
    with pytest.raises(BundleError, match="above the limit"):
        load_bundle(directory)


def test_declared_parameter_count_is_never_trusted(tmp_path, no_real_model):
    directory = _huge_manifest(tmp_path, HUGE_CNN, lie=False)
    no_real_model()
    document = json.loads((directory / MANIFEST_NAME).read_text())
    document["parameters"] = 1  # claims a tiny model for an enormous architecture
    (directory / MANIFEST_NAME).write_text(json.dumps(document))
    with pytest.raises(BundleError, match="above the limit"):
        load_bundle(directory)
    # Within the limit, a wrong declaration is still rejected, with no real model.
    document["model"] = REGISTERED_VARIANTS["C2-FP32"]["model"]
    document["parameters"] = 5
    (directory / MANIFEST_NAME).write_text(json.dumps(document))
    with pytest.raises(BundleError, match="manifest declares"):
        load_bundle(directory)


def test_weights_bytes_must_be_able_to_hold_the_declared_parameters(
    tmp_path, no_real_model
):
    spec = REGISTERED_VARIANTS["C2-FP32"]
    directory = _huge_manifest(tmp_path, spec["model"], lie=False)
    no_real_model()
    document = json.loads((directory / MANIFEST_NAME).read_text())
    document["parameters"] = spec["parameters"]
    document["weights"]["bytes"] = 1000
    (directory / MANIFEST_NAME).write_text(json.dumps(document))
    with pytest.raises(BundleError, match="too small"):
        load_bundle(directory)


@pytest.mark.parametrize("model", [HUGE_CNN, HUGE_LSTM])
def test_write_bundle_rejects_excessive_models_before_reading_or_building(
    tmp_path, no_real_model, model
):
    checkpoint = tmp_path / "tiny.pt"
    no_real_model()
    checkpoint.write_bytes(b"not read")
    with pytest.raises(BundleError, match="above the limit"):
        write_bundle(
            tmp_path / "out",
            variant="T",
            model=model,
            checkpoint=checkpoint,
            trained=False,
        )
    assert not (tmp_path / "out").exists()


def test_build_applies_the_same_bound_as_defense_in_depth(monkeypatch):
    calls = []
    register = torch.nn.Module.register_parameter

    def spy(self, name, param):
        if param is not None:
            calls.append(param.device.type)
        return register(self, name, param)

    monkeypatch.setattr(torch.nn.Module, "register_parameter", spy)
    manifest = Manifest(
        variant="T",
        trained=False,
        model=HUGE_CNN,
        parameters=1,
        weights_bytes=1,
        weights_sha256="0" * 64,
        provenance={},
    )
    with pytest.raises(BundleError, match="above the limit"):
        bundle_module._build(manifest)
    assert set(calls) == {"meta"}  # the real (CPU) build never started


# --- checkpoint integrity: rejected before deserialization ---------------------


def test_appended_byte_is_rejected_before_deserialization(tmp_path, no_deserialization):
    make_bundle(tmp_path, TINY_CNN)
    no_deserialization()
    path = tmp_path / "bundle" / WEIGHTS_NAME
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(BundleError, match="size"):
        load_bundle(tmp_path / "bundle")


def test_truncated_file_is_rejected_before_deserialization(
    tmp_path, no_deserialization
):
    make_bundle(tmp_path, TINY_CNN)
    no_deserialization()
    path = tmp_path / "bundle" / WEIGHTS_NAME
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(BundleError, match="size"):
        load_bundle(tmp_path / "bundle")


def test_same_size_substitution_is_rejected_before_deserialization(
    tmp_path, no_deserialization
):
    make_bundle(tmp_path, TINY_CNN)
    no_deserialization()
    path = tmp_path / "bundle" / WEIGHTS_NAME
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(BundleError, match="SHA-256"):
        load_bundle(tmp_path / "bundle")


def test_other_models_weights_are_rejected_before_deserialization(
    tmp_path, no_deserialization
):
    make_bundle(tmp_path, TINY_CNN, name="a", seed=1)
    make_bundle(tmp_path, TINY_CNN, name="b", seed=2)
    no_deserialization()
    shutil.copyfile(tmp_path / "b" / WEIGHTS_NAME, tmp_path / "a" / WEIGHTS_NAME)
    with pytest.raises(BundleError, match="SHA-256"):
        load_bundle(tmp_path / "a")


def test_pinned_digest_is_checked_before_the_weights_are_opened(
    tmp_path, no_deserialization
):
    make_bundle(tmp_path, TINY_CNN)
    no_deserialization()
    (tmp_path / "bundle" / WEIGHTS_NAME).unlink()
    with pytest.raises(BundleError, match="pinned"):
        load_bundle(tmp_path / "bundle", expected_weights_sha256="0" * 64)
    with pytest.raises(BundleError, match="64 lowercase"):
        load_bundle(tmp_path / "bundle", expected_weights_sha256="XYZ")


def test_pinned_digest_accepts_the_matching_value(tmp_path):
    manifest = make_bundle(tmp_path, TINY_CNN)
    loaded = load_bundle(
        tmp_path / "bundle", expected_weights_sha256=manifest.weights_sha256
    )
    assert loaded.manifest.weights_sha256 == manifest.weights_sha256


def test_only_the_verified_bytes_are_deserialized_with_restricted_loading(
    tmp_path, monkeypatch
):
    make_bundle(tmp_path, TINY_CNN)
    calls = []
    real = torch.load

    def spy(source, *args, **kwargs):
        calls.append((type(source), kwargs))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    load_bundle(tmp_path / "bundle")
    assert len(calls) == 1
    source, kwargs = calls[0]
    assert source is BytesIO
    assert kwargs["weights_only"] is True
    assert kwargs["map_location"] == "cpu"


def test_a_pickle_with_a_code_payload_is_rejected_without_executing_it(tmp_path):
    flag = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return os.mkdir, (str(flag),)

    directory = assemble(tmp_path, MINIMAL_CNN, {"conv1.weight": Payload()})
    with pytest.raises(BundleError, match="restricted loading"):
        load_bundle(directory)
    assert not flag.exists()


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda s: s.pop("fc3.bias"),
        lambda s: s.update(extra=torch.zeros(1)),
        lambda s: s.update({"fc3.bias": torch.zeros(7)}),
        lambda s: s.update({"fc3.bias": s["fc3.bias"].double()}),
        lambda s: s.update({"fc3.bias": s["fc3.bias"].half()}),
        lambda s: s.update({"fc3.bias": torch.full_like(s["fc3.bias"], float("nan"))}),
        lambda s: s.update({"fc3.bias": torch.full_like(s["fc3.bias"], float("inf"))}),
        lambda s: s.update({"fc3.bias": "not a tensor"}),
    ],
)
def test_malformed_state_dicts_are_rejected(tmp_path, corrupt):
    state = good_state(TINY_CNN)
    corrupt(state)
    with pytest.raises(BundleError, match="restricted loading"):
        load_bundle(assemble(tmp_path, TINY_CNN, state))


@pytest.mark.parametrize("payload", [[1, 2, 3], torch.zeros(3), "text", None])
def test_checkpoints_that_are_not_state_dicts_are_rejected(tmp_path, payload):
    with pytest.raises(BundleError, match="restricted loading"):
        load_bundle(assemble(tmp_path, MINIMAL_CNN, payload))


def test_wrong_architecture_for_the_weights_is_rejected(tmp_path):
    state = good_state(TINY_CNN)
    with pytest.raises(BundleError, match="restricted loading"):
        load_bundle(assemble(tmp_path, TINY_LSTM, state))
    other = dict(TINY_CNN, conv_channels=[4, 6, 8])
    with pytest.raises(BundleError, match="restricted loading"):
        load_bundle(assemble(tmp_path, other, state, name="other"))


def test_a_manifest_parameter_count_that_disagrees_is_rejected(tmp_path):
    state = good_state(TINY_CNN)
    directory = assemble(
        tmp_path,
        TINY_CNN,
        state,
        mutate=lambda d: d.update(parameters=d["parameters"] + 1),
    )
    with pytest.raises(BundleError, match="parameters"):
        load_bundle(directory)


# --- inputs ----------------------------------------------------------------


@pytest.fixture
def predictors(tmp_path):
    make_bundle(tmp_path, TINY_CNN, name="cnn", seed=3)
    make_bundle(tmp_path, TINY_LSTM, name="lstm", seed=4)
    return {
        "cnn": Predictor.from_bundle(tmp_path / "cnn"),
        "lstm": Predictor.from_bundle(tmp_path / "lstm"),
    }


GOOD = torch.zeros(1, 1, 128, 128)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(1, 1, 128, 128, dtype=torch.float64),
        torch.zeros(1, 1, 128, 128, dtype=torch.float16),
        torch.zeros(1, 1, 128, 128, dtype=torch.uint8),
        torch.zeros(1, 1, 64, 64),
        torch.zeros(1, 1, 128, 129),
        torch.zeros(1, 2, 128, 128),
        torch.zeros(1, 3, 128, 128),
        torch.zeros(0, 1, 128, 128),
        torch.zeros(2, 128, 128),
        torch.zeros(128, 128),
        torch.zeros(1, 1, 1, 128, 128),
        torch.full((1, 1, 128, 128), float("nan")),
        torch.full((1, 1, 128, 128), float("inf")),
        torch.full((1, 1, 128, 128), float("-inf")),
        np.zeros((1, 1, 128, 128), dtype=np.float64),
        np.zeros((1, 1, 128, 128), dtype=np.int32),
        [[0.0]],
        "image.tif",
        None,
        3.5,
    ],
)
@pytest.mark.parametrize("kind", ["cnn", "lstm"])
def test_malformed_inputs_are_rejected(predictors, kind, bad):
    with pytest.raises(InputError):
        predictors[kind].predict(bad)


def test_single_images_and_numpy_float32_are_accepted(predictors):
    image = preprocess_array(chip(), 1)
    batch = predictors["cnn"].predict(image.unsqueeze(0))[0]
    assert predictors["cnn"].predict(image)[0].logits == batch.logits
    assert predictors["cnn"].predict(image.numpy())[0].logits == batch.logits


def test_validation_never_casts_or_moves_the_caller_tensor():
    tensor = torch.zeros(1, 1, 128, 128)
    assert validate_batch(tensor).dtype == torch.float32
    with pytest.raises(InputError, match="float32"):
        validate_batch(tensor.double())
    assert tensor.dtype == torch.float32


def test_outputs_are_fp32_logits_softmax_probabilities_and_class_names(predictors):
    batch = torch.stack([preprocess_array(chip(i), 1) for i in range(4)])
    for predictor in predictors.values():
        logits = predictor.logits(batch)
        assert logits.dtype == torch.float32 and tuple(logits.shape) == (4, 3)
        for row, prediction in zip(logits, predictor.predict(batch)):
            assert prediction.class_names == CLASSES
            assert prediction.logits == tuple(float(v) for v in row)
            assert prediction.predicted_index == int(torch.argmax(row))
            assert prediction.predicted_class == CLASSES[prediction.predicted_index]
            assert sum(prediction.probabilities) == pytest.approx(1.0, abs=1e-6)
            assert prediction.probabilities == tuple(
                float(v) for v in torch.softmax(row, dim=0)
            )


def test_predictions_declare_whether_the_bundle_is_trained(tmp_path):
    make_bundle(tmp_path, TINY_CNN, name="trained", trained=True)
    make_bundle(tmp_path, TINY_CNN, name="synthetic", trained=False)
    image = preprocess_array(chip(), 1)
    assert Predictor.from_bundle(tmp_path / "trained").predict(image)[0].trained is True
    assert (
        Predictor.from_bundle(tmp_path / "synthetic").predict(image)[0].trained is False
    )


def test_batch_size_is_validated(tmp_path):
    make_bundle(tmp_path, TINY_CNN)
    for bad in (0, 257, -1, True, 2.0):
        with pytest.raises(ValueError):
            Predictor.from_bundle(tmp_path / "bundle", batch_size=bad)


def test_chunking_does_not_change_results(predictors, tmp_path):
    batch = torch.stack([preprocess_array(chip(i), 1) for i in range(5)])
    for kind, name in (("cnn", "cnn"), ("lstm", "lstm")):
        small = Predictor.from_bundle(tmp_path / name, batch_size=2)
        torch.testing.assert_close(
            small.logits(batch), predictors[kind].logits(batch), atol=1e-5, rtol=1e-5
        )


# --- recurrent state independence ----------------------------------------------


def test_recurrent_predictions_do_not_depend_on_batch_neighbours_or_history(predictors):
    predictor = predictors["lstm"]
    images = torch.stack([preprocess_array(chip(i), 1) for i in range(4)])
    together = predictor.logits(images)
    alone = torch.cat([predictor.logits(images[i : i + 1]) for i in range(4)])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-5)
    reversed_rows = predictor.logits(images.flip(0)).flip(0)
    torch.testing.assert_close(together, reversed_rows, atol=1e-5, rtol=1e-5)
    # An earlier call must leave no state behind.
    torch.testing.assert_close(predictor.logits(images), together, atol=1e-6, rtol=1e-6)
    predictor.logits(images[:1] * 3.0)
    torch.testing.assert_close(predictor.logits(images), together, atol=1e-6, rtol=1e-6)


def test_recurrent_forward_uses_a_zero_state_not_a_carried_one(predictors):
    predictor = predictors["lstm"]
    model = predictor._model
    image = preprocess_array(chip(1), 1).unsqueeze(0)
    with torch.inference_mode():
        zero_state = model(image)[0]
        carried = (torch.ones(1, 1, 8), torch.ones(1, 1, 8))
        other = model(image, carried)[0]
    torch.testing.assert_close(
        predictor.logits(image), zero_state, atol=1e-6, rtol=1e-6
    )
    assert not torch.allclose(zero_state, other, atol=1e-4)


def test_evaluation_mode_disables_dropout_for_repeatability(predictors):
    image = preprocess_array(chip(2), 1)
    first = torch.tensor(predictors["lstm"].predict(image)[0].logits)
    for _ in range(3):
        again = torch.tensor(predictors["lstm"].predict(image)[0].logits)
        torch.testing.assert_close(again, first, atol=1e-6, rtol=1e-6)
    predictors["lstm"]._model.train()  # a caller flipping the mode must not leak in
    leaked = torch.tensor(predictors["lstm"].predict(image)[0].logits)
    torch.testing.assert_close(leaked, first, atol=1e-6, rtol=1e-6)


# --- preprocessing -----------------------------------------------------------


def test_file_input_uses_the_unmodified_historical_preprocessing(predictors, tmp_path):
    path = write_tiff(tmp_path / "chip.tif", chip(5, 140))
    expected = preprocess_image(path, channels=1)
    assert torch.equal(predictors["cnn"].preprocess(path), expected)
    assert torch.equal(
        expected, preprocess_array(decode_calibrated_tiff(path), channels=1)
    )
    via_file = predictors["cnn"].predict_file(path)
    via_tensor = predictors["cnn"].predict(expected)[0]
    assert via_file.logits == via_tensor.logits
    assert via_file.source == str(path)


def test_chip_channel_index_one_is_the_one_used(predictors, tmp_path):
    array = chip(6, 129)
    first = write_tiff(tmp_path / "a.tif", array)
    changed = array.copy()
    changed[:, :, 0] += 100.0
    second = write_tiff(tmp_path / "b.tif", changed)
    assert (
        predictors["cnn"].predict_file(first).logits
        == predictors["cnn"].predict_file(second).logits
    )
    changed[:, :, 1] += 1.0
    third = write_tiff(tmp_path / "c.tif", changed)
    assert (
        predictors["cnn"].predict_file(first).logits
        != predictors["cnn"].predict_file(third).logits
    )


def test_batch_of_files_matches_individual_files(predictors, tmp_path):
    paths = [write_tiff(tmp_path / f"{i}.tif", chip(i, 130 + i)) for i in range(3)]
    batch = predictors["cnn"].predict_files(paths)
    for path, result in zip(paths, batch):
        single = predictors["cnn"].predict_file(path)
        assert result.source == str(path)
        torch.testing.assert_close(
            torch.tensor(result.logits),
            torch.tensor(single.logits),
            atol=1e-5,
            rtol=1e-5,
        )


def test_invalid_images_fail_without_partial_results(predictors, tmp_path):
    good = write_tiff(tmp_path / "good.tif", chip(1))
    rectangle = chip(1, 112)[
        :96
    ]  # the historical swapped-axis padding cannot reach 128
    small = write_tiff(tmp_path / "small.tif", rectangle)
    # A conventional single-band float32 grayscale TIFF, shape (140, 140). No
    # explicit planar configuration: older tifffile rejects "contig" for one sample.
    wrong_channels = tmp_path / "one_channel.tif"
    tifffile.imwrite(
        wrong_channels, np.zeros((140, 140), dtype=np.float32), photometric="minisblack"
    )
    wrong_dtype = write_tiff(
        tmp_path / "uint8.tif", np.zeros((140, 140, 2), dtype=np.uint8)
    )
    nonfinite = chip(1)
    nonfinite[3, 3, 1] = np.nan
    nan_path = write_tiff(tmp_path / "nan.tif", nonfinite)
    junk = tmp_path / "junk.tif"
    junk.write_bytes(b"not a tiff")
    for bad in (
        small,
        wrong_channels,
        wrong_dtype,
        nan_path,
        junk,
        tmp_path / "missing.tif",
        tmp_path,
    ):
        with pytest.raises(InputError):
            predictors["cnn"].predict_files([good, bad])
    with pytest.raises(InputError, match="At least one"):
        predictors["cnn"].predict_files([])


@pytest.mark.parametrize(
    "shape,accepted",
    [
        ((2, 2), True),
        ((96, 96), True),
        ((140, 140), True),
        ((128, 140), True),
        ((129, 200), True),
        ((96, 112), False),
        ((100, 160), False),
        ((120, 125), False),
    ],
)
def test_documented_chip_sizes_follow_the_unmodified_historical_padding(
    predictors, tmp_path, shape, accepted
):
    path = write_tiff(tmp_path / "c.tif", np.ones((*shape, 2), dtype=np.float32))
    if accepted:
        assert predictors["cnn"].preprocess(path).shape == (1, 128, 128)
    else:
        with pytest.raises(InputError):
            predictors["cnn"].preprocess(path)


def test_oversized_image_files_are_refused_before_decoding(
    predictors, tmp_path, monkeypatch
):
    path = write_tiff(tmp_path / "big.tif", chip(1))
    monkeypatch.setattr("sar_inference.predictor.MAX_IMAGE_BYTES", 10)
    with pytest.raises(InputError, match="too large"):
        predictors["cnn"].preprocess(path)


# --- smoke mode ----------------------------------------------------------------


def strip_logits(record):
    """Drop the raw logits; recurrent CPU kernels may differ in the last bits."""
    return {
        **record,
        "results": [
            {k: v for k, v in r.items() if k != "logits"} for r in record["results"]
        ],
    }


def test_smoke_test_is_deterministic_labelled_and_needs_no_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        torch, "load", lambda *a, **k: pytest.fail("no checkpoint expected")
    )
    first, second = run_smoke_test(), run_smoke_test()
    assert strip_logits(first) == strip_logits(second)
    assert first["passed"] and first["trained"] is False
    assert "RANDOM WEIGHTS" in first["notice"] and first["notice"] == BANNER
    assert [r["variant"] for r in first["results"]] == list(REGISTERED_VARIANTS)
    for row in first["results"]:
        assert row["parameters"] == REGISTERED_VARIANTS[row["variant"]]["parameters"]
        assert "NOT trained" in row["weights"]
        assert all(row["checks"].values())
        assert "predicted" not in json.dumps(row).lower()
    assert list(tmp_path.iterdir()) == []


def test_smoke_test_selects_variants_and_rejects_unknown_names():
    assert [r["variant"] for r in run_smoke_test(["L0-FP32"])["results"]] == ["L0-FP32"]
    with pytest.raises(ValueError, match="Unknown"):
        run_smoke_test(["C2-FP64"])


def test_smoke_test_leaves_the_global_random_state_alone():
    torch.manual_seed(7)
    expected = torch.rand(3)
    torch.manual_seed(7)
    run_smoke_test(["C2-P25-W"])
    assert torch.equal(torch.rand(3), expected)


# --- command line ----------------------------------------------------------------


def run_cli(capsys, *argv):
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_cli_smoke_text_and_json(capsys):
    code, out, _ = run_cli(capsys, "--smoke-test")
    assert code == 0
    assert out.count(BANNER) == 2
    assert all(name in out for name in REGISTERED_VARIANTS)
    code, out, _ = run_cli(capsys, "--smoke-test", "--json", "--variant", "C2-FP32")
    document = json.loads(out)
    assert code == 0 and document["trained"] is False
    assert document["mode"] == "synthetic_smoke_test"
    assert [r["variant"] for r in document["results"]] == ["C2-FP32"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--smoke-test", "--bundle", "x"],
        ["--smoke-test", "image.tif"],
        ["--smoke-test", "--verify-only"],
        ["--smoke-test", "--expect-sha256", "0" * 64],
        ["image.tif"],
        ["--bundle", "x"],
        ["--bundle", "x", "--verify-only", "image.tif"],
        ["--bundle", "x", "--variant", "C2-FP32", "image.tif"],
        ["--smoke-test", "--variant", "nonsense"],
    ],
)
def test_cli_rejects_inconsistent_arguments(capsys, argv):
    with pytest.raises(SystemExit) as raised:
        cli.main(argv)
    assert raised.value.code == 2


def test_cli_inference_json_for_a_trained_bundle(capsys, tmp_path):
    manifest = make_bundle(tmp_path, TINY_CNN, trained=True, variant="CNN-TEST")
    path = write_tiff(tmp_path / "chip.tif", chip(1))
    code, out, err = run_cli(
        capsys,
        "--bundle",
        str(tmp_path / "bundle"),
        "--expect-sha256",
        manifest.weights_sha256,
        "--json",
        str(path),
    )
    assert code == 0 and err == ""
    document = json.loads(out)
    assert document["mode"] == "inference" and document["trained"] is True
    assert "warning" not in document
    assert document["bundle"]["weights_sha256"] == manifest.weights_sha256
    (result,) = document["results"]
    assert result["image"] == str(path)
    assert result["class_names"] == list(CLASSES)
    assert result["predicted_class"] == CLASSES[result["predicted_index"]]
    assert len(result["logits"]) == len(result["probabilities"]) == 3
    assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-6)
    expected = Predictor.from_bundle(tmp_path / "bundle").predict_file(path)
    assert tuple(result["logits"]) == expected.logits


def test_cli_text_output_and_synthetic_bundle_warning(capsys, tmp_path):
    make_bundle(tmp_path, TINY_LSTM, trained=False)
    path = write_tiff(tmp_path / "chip.tif", chip(1))
    code, out, _ = run_cli(
        capsys, "--bundle", str(tmp_path / "bundle"), str(path), str(path)
    )
    assert code == 0
    assert out.startswith(cli.SYNTHETIC_WARNING)
    assert "trained=false" in out and out.count("probabilities:") == 2
    code, out, _ = run_cli(
        capsys, "--bundle", str(tmp_path / "bundle"), "--json", str(path)
    )
    assert json.loads(out)["warning"] == cli.SYNTHETIC_WARNING


def test_trained_declaration_is_a_claim_that_the_loader_cannot_verify(capsys, tmp_path):
    # Random weights in a bundle that declares trained=true load and run without
    # any warning: only an independently pinned digest can establish provenance.
    manifest = make_bundle(tmp_path, TINY_CNN, trained=True)
    path = write_tiff(tmp_path / "chip.tif", chip(1))
    code, out, _ = run_cli(capsys, "--bundle", str(tmp_path / "bundle"), str(path))
    assert code == 0 and "WARNING" not in out
    assert "declared trained=true" in out
    pinned = ["--expect-sha256", "0" * 64]
    code, out, err = run_cli(
        capsys, "--bundle", str(tmp_path / "bundle"), *pinned, str(path)
    )
    assert code == 1 and "pinned" in err
    assert manifest.weights_sha256 != "0" * 64


def test_self_consistent_manifest_does_not_authenticate_substituted_weights(tmp_path):
    make_bundle(tmp_path, TINY_CNN, name="original", seed=1)
    original = read_manifest(tmp_path / "original")
    forged = make_bundle(tmp_path, TINY_CNN, name="forged", seed=2, trained=True)
    # The forged bundle verifies cleanly on its own...
    load_bundle(tmp_path / "forged")
    # ...and is rejected only when compared with the independent digest.
    with pytest.raises(BundleError, match="pinned"):
        load_bundle(
            tmp_path / "forged", expected_weights_sha256=original.weights_sha256
        )
    assert forged.weights_sha256 != original.weights_sha256


def test_cli_verify_only(capsys, tmp_path):
    manifest = make_bundle(tmp_path, TINY_CNN, trained=True)
    code, out, _ = run_cli(
        capsys, "--bundle", str(tmp_path / "bundle"), "--verify-only"
    )
    assert code == 0 and manifest.weights_sha256 in out and "trained: true" in out
    code, out, _ = run_cli(
        capsys, "--bundle", str(tmp_path / "bundle"), "--verify-only", "--json"
    )
    assert json.loads(out)["verified"] is True


def test_cli_reports_errors_on_stderr_with_exit_code_one(capsys, tmp_path):
    make_bundle(tmp_path, TINY_CNN)
    path = write_tiff(tmp_path / "chip.tif", chip(1))
    for argv in (
        ["--bundle", str(tmp_path / "absent"), str(path)],
        ["--bundle", str(tmp_path / "bundle"), "--expect-sha256", "0" * 64, str(path)],
        ["--bundle", str(tmp_path / "bundle"), str(tmp_path / "missing.tif")],
        ["--bundle", str(tmp_path / "bundle"), "--batch-size", "0", str(path)],
    ):
        code, out, err = run_cli(capsys, *argv)
        assert code == 1 and out == "" and err.startswith("error: ")
    (tmp_path / "bundle" / WEIGHTS_NAME).write_bytes(b"corrupt")
    code, out, err = run_cli(capsys, "--bundle", str(tmp_path / "bundle"), str(path))
    assert code == 1 and out == "" and "size" in err


def test_module_invocation_runs_the_smoke_test_outside_the_checkout(tmp_path):
    environment = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    result = subprocess.run(
        [sys.executable, "-m", "sar_inference", "--smoke-test", "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=environment,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["passed"] and document["trained"] is False
    assert strip_logits(document) == strip_logits(run_smoke_test())


# --- preservation ----------------------------------------------------------------


def test_package_exposes_the_documented_api():
    for name in sar_inference.__all__:
        assert hasattr(sar_inference, name)
    assert sar_inference.SCHEMA_VERSION == 1
    assert INPUT_CONTRACT["preprocessing"] == "opensarship-historical-v1"


def test_the_new_package_lies_outside_every_historical_source_fingerprint():
    package = (REPO / "src/sar_inference").resolve()
    assert package.is_dir()
    assert not package.is_relative_to((REPO / "src/sar_classification").resolve())
    recorded = {
        "static_pilot": set(static_pilot._source_fingerprints()),
        "mixed_admission": set(mixed_admission._sources()["raw"]["files_sha256"]),
        "mixed_admission_lf": set(
            mixed_admission._sources()["lf_normalized"]["files_sha256"]
        ),
        "pruning_structure": set(pruning_structure.fixture_sources()),
        "dynamic_benchmark": {
            p.relative_to(REPO).as_posix()
            for p in dynamic_benchmark._python_sources(REPO / "src/sar_classification")
        },
    }
    for name, files in recorded.items():
        assert files, name
        assert not any("sar_inference" in file for file in files), name


def test_the_package_imports_nothing_that_loads_code_or_uses_the_network():
    forbidden_modules = {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "pickle",
        "importlib",
        "runpy",
        "ctypes",
    }
    forbidden_calls = {"eval", "exec", "__import__", "compile"}
    for path in (REPO / "src/sar_inference").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"{path.name}: {node.func.id}"
                )
                continue
            else:
                continue
            assert not names & forbidden_modules, f"{path.name}: {names}"


def test_manifest_is_the_only_source_of_model_choice_and_never_imports_code():
    document = {"architecture": "sar_classification.models.cnn.TraditionalCNN"}
    with pytest.raises(BundleError, match="Unsupported architecture"):
        bundle_module._model_config(document)
    assert copy.deepcopy(document) == document
