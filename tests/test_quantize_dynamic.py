"""Synthetic CPU coverage of the approved OpenSARShip dynamic INT8 paths."""

from hashlib import sha256
from math import nextafter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import LSTM as DynamicLSTM
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
from torch.ao.quantization import default_dynamic_qconfig

from sar_classification.compression import dynamic_numerics, dynamic_pilot
from sar_classification.compression.quantize_dynamic import (
    load_dynamic_artifact,
    quantize_dynamic_model,
    save_dynamic_artifact,
)
from sar_classification.training.checkpoint import restore_checkpoint, save_checkpoint
from sar_classification.training.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CANDIDATES = {
    "C2-DYN-LIN": {"fc1": DynamicLinear, "fc2": DynamicLinear, "fc3": DynamicLinear},
    "L0-DYN-LIN": {"fc1": DynamicLinear, "fc2": DynamicLinear},
    "L0-DYN-LSTM": {"lstm": DynamicLSTM},
    "L0-DYN-BOTH": {"lstm": DynamicLSTM, "fc1": DynamicLinear, "fc2": DynamicLinear},
}
FP32_PERMUTATION_TOLERANCE = {"atol": 1e-6, "rtol": 1e-5}


def build_model(family):
    path = CONFIGS / f"opensarship_final_fitting_a_{family.lower()}.json"
    config = load_config(path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(413)
        return config.model.build()


@pytest.fixture(scope="module")
def onednn():
    backend = torch.backends.quantized
    if "onednn" not in backend.supported_engines:
        pytest.skip("The approved oneDNN quantization backend is unavailable")
    previous_engine = backend.engine
    previous_threads = torch.get_num_threads()
    backend.engine = "onednn"
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)
        backend.engine = previous_engine


@pytest.mark.parametrize(
    "check",
    [
        dynamic_numerics._check_linear_lattice,
        dynamic_numerics._check_linear_asymmetric,
        dynamic_numerics._check_lstm,
    ],
    ids=["linear-integer-lattice", "linear-asymmetric-and-bias", "lstm-recurrence"],
)
def test_dynamic_int8_numerical_fidelity(onednn, check):
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        check()


def test_numerical_preflight_preserves_rng_and_runtime(onednn):
    rng = torch.random.get_rng_state()
    threads = (torch.get_num_threads(), torch.get_num_interop_threads())
    deterministic = torch.are_deterministic_algorithms_enabled()
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        dynamic_numerics.require_dynamic_numerics()
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(dtype)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert (torch.get_num_threads(), torch.get_num_interop_threads()) == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert torch.backends.quantized.engine == "onednn"


def test_pilot_rejects_repeatable_wrong_arithmetic_before_accessing_inputs(
    onednn, tmp_path, monkeypatch
):
    # Reproduce the observed finite DGX result on every invocation.
    def broken_forward(self, inputs):
        return inputs.new_tensor(
            [[-9, 118, -1, 0, 0, -1, -2, -32, -64, -9, 118, -1, 0, 0, -1, -2, -31.625]]
        )

    def unexpected(*args):
        pytest.fail("The failed preflight advanced the pilot")

    monkeypatch.setattr(DynamicLinear, "forward", broken_forward)
    monkeypatch.setattr(dynamic_pilot, "registered_inputs", unexpected)
    monkeypatch.setattr(dynamic_pilot, "new_directory", unexpected)
    output = tmp_path / "experiment" / "pilot"
    rng = torch.random.get_rng_state()
    with pytest.raises(
        RuntimeError, match=r"preflight failed for oneDNN .*integer lattice"
    ):
        dynamic_pilot.run_pilot(tmp_path / "snapshot", tmp_path / "bundle", output)
    assert not output.parent.exists()
    assert torch.equal(torch.random.get_rng_state(), rng)


def read_archive(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def approved_weight_observer():
    return default_dynamic_qconfig.weight(
        factory_kwargs={"device": "cpu", "dtype": torch.float32}
    )


def quantize_reference_weight(weight):
    observer = approved_weight_observer()
    observer(weight.detach())
    scale, zero_point = observer.calculate_qparams()
    return torch.quantize_per_tensor(
        weight.detach(), scale.item(), zero_point.item(), torch.qint8
    )


def unpacked_tensor(model, key):
    name, parameter = key.split(".")
    layer = model.model.get_submodule(name)
    if isinstance(layer, DynamicLSTM):
        state = (
            layer.get_weight() if parameter.startswith("weight") else layer.get_bias()
        )
        return state[parameter]
    if isinstance(layer, DynamicLinear):
        return getattr(layer, parameter)()
    return getattr(layer, parameter)


def assert_same_quantized_weight(actual, expected):
    assert actual.dtype == expected.dtype == torch.qint8
    assert actual.qscheme() == expected.qscheme() == torch.per_tensor_affine
    assert actual.q_scale() == expected.q_scale()
    assert actual.q_zero_point() == expected.q_zero_point()
    assert torch.equal(actual.int_repr(), expected.int_repr())


@pytest.mark.parametrize("candidate,targets", CANDIDATES.items(), ids=CANDIDATES)
def test_frozen_candidate_conversion_and_exact_restricted_reload(
    onednn, tmp_path, candidate, targets
):
    source = build_model(candidate[:2])
    source.conv1.eval()
    source_modes = {name: layer.training for name, layer in source.named_modules()}
    original = {key: tensor.clone() for key, tensor in source.state_dict().items()}
    rng_state = torch.random.get_rng_state()
    model = quantize_dynamic_model(source, candidate)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    path = tmp_path / "dynamic.pt"
    save_dynamic_artifact(path, model)
    archive = read_archive(path)
    assert archive["candidate"] == candidate
    assert archive["architecture"] == type(source).__name__
    assert archive["backend"] == "onednn"
    assert archive["torch_version"] == str(torch.__version__)
    assert archive["tensors"].keys() == original.keys()
    restored = load_dynamic_artifact(path, candidate=candidate)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    for key, tensor in archive["tensors"].items():
        assert type(tensor) is torch.Tensor and tensor.device.type == "cpu"
        layer, parameter = key.split(".")
        restored_tensor = unpacked_tensor(restored, key)
        if layer in targets and parameter.startswith("weight"):
            expected_weight = quantize_reference_weight(original[key])
            assert tensor.q_scale() > 0 and tensor.q_zero_point() == 0
            assert_same_quantized_weight(tensor, expected_weight)
            assert_same_quantized_weight(restored_tensor, expected_weight)
        else:
            assert tensor.dtype == restored_tensor.dtype == torch.float32
            assert torch.equal(tensor, original[key])
            assert torch.equal(restored_tensor, original[key])

    for name, original_layer in source.named_children():
        converted_layer = model.model.get_submodule(name)
        restored_layer = restored.model.get_submodule(name)
        expected_type = targets.get(name, type(original_layer))
        assert type(converted_layer) is type(restored_layer) is expected_type
        assert (
            converted_layer is not original_layer
            and restored_layer is not converted_layer
        )
    assert all(not layer.training for layer in model.modules())
    assert all(not layer.training for layer in restored.modules())

    generator = torch.Generator().manual_seed(196)
    images = torch.randn(32, 1, 128, 128, generator=generator)
    with torch.inference_mode():
        for size in (1, 8, 32, 7):
            batch = images[:size]
            expected = model(batch)
            assert expected.shape == (size, 3) and expected.dtype == torch.float32
            assert torch.isfinite(expected).all()
            assert torch.equal(expected, restored(batch))

    assert source_modes == {
        name: layer.training for name, layer in source.named_modules()
    }
    assert source.state_dict().keys() == original.keys()
    for key, tensor in source.state_dict().items():
        assert torch.equal(tensor, original[key])
    assert type(source.fc1) is nn.Linear
    if candidate.startswith("L0"):
        assert type(source.lstm) is nn.LSTM


@pytest.mark.parametrize("candidate", ("C2-DYN-LIN", "L0-DYN-BOTH"))
@pytest.mark.parametrize("ambient_dtype", (torch.float64, torch.bfloat16))
def test_conversion_uses_fp32_observer_regardless_of_default_dtype(
    onednn, candidate, ambient_dtype
):
    source = build_model(candidate[:2])
    weight_prefixes = tuple(f"{name}.weight" for name in CANDIDATES[candidate])
    keys = [key for key in source.state_dict() if key.startswith(weight_prefixes)]
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        reference = quantize_dynamic_model(source, candidate)
        torch.set_default_dtype(ambient_dtype)
        converted = quantize_dynamic_model(source, candidate)
        assert torch.get_default_dtype() == ambient_dtype
    finally:
        torch.set_default_dtype(previous_dtype)
    for key in keys:
        assert_same_quantized_weight(
            unpacked_tensor(converted, key), unpacked_tensor(reference, key)
        )


def test_conversion_restores_rng_when_quantization_raises(onednn, monkeypatch):
    def fail_after_random_draw(*_args, **_kwargs):
        torch.rand(1)
        raise RuntimeError("Synthetic conversion failure")

    source = build_model("L0")
    monkeypatch.setattr(
        "sar_classification.compression.quantize_dynamic.quantize_dynamic",
        fail_after_random_draw,
    )
    rng_state = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match="Synthetic conversion failure"):
        quantize_dynamic_model(source, "L0-DYN-BOTH")
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize(
    "candidate", [name for name in CANDIDATES if name.startswith("L0")]
)
def test_l0_passes_fresh_zero_states_and_remains_batch_slot_independent(
    onednn, candidate
):
    model = quantize_dynamic_model(build_model("L0"), candidate)
    lstm, fc1, fc2 = model.model.lstm, model.model.fc1, model.model.fc2
    calls = {layer: [] for layer in (lstm, fc1, fc2)}

    def capture(layer, args, output):
        calls[layer].append((args, output))

    images = torch.randn(3, 1, 128, 128, generator=torch.Generator().manual_seed(491))
    # A cycle and a swap expose fixed slot reorderings that commute with either alone.
    orders = ([2, 0, 1], [1, 0, 2])
    with torch.inference_mode():
        with (
            lstm.register_forward_hook(capture),
            fc1.register_forward_hook(capture),
            fc2.register_forward_hook(capture),
        ):
            logits = model(images)
            singleton_logits = model(images[:1])
            repeated_logits = model(images)
            assert torch.equal(repeated_logits, logits)
            permuted_logits = [model(images[order]) for order in orders]

        states = [state for (_, state), _ in calls[lstm]]
        sizes = (3, 1, 3, 3, 3)
        for state, size in zip(states, sizes, strict=True):
            for tensor in state:
                assert tensor.shape == (1, size, 128)
                assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
                assert torch.count_nonzero(tensor) == 0
        assert len(
            {tensor.data_ptr() for pair in states for tensor in pair}
        ) == 2 * len(sizes)

        (features, state), (sequence, (hidden, cell)) = calls[lstm][0]
        for order, ((permuted_features, _), _) in zip(
            orders, calls[lstm][3:], strict=True
        ):
            torch.testing.assert_close(
                permuted_features,
                features[order],
                **FP32_PERMUTATION_TOLERANCE,
                msg=lambda msg: f"FP32 CNN features after batch permutation: {msg}",
            )

            # Replay the same values and state in new slots. Both LSTMs compute
            # floating-point gate and state updates.
            permuted_state = tuple(tensor[:, order] for tensor in state)
            torch.testing.assert_close(
                lstm(features[order], permuted_state),
                (sequence[order], (hidden[:, order], cell[:, order])),
                **FP32_PERMUTATION_TOLERANCE,
                msg=lambda msg: f"LSTM replay with identical input rows: {msg}",
            )

        # Replay each Linear's own captured input. Identical values preserve the
        # batch-wide activation qparams and the integer dot products.
        for name, layer in (("fc1", fc1), ("fc2", fc2)):
            (inputs,), outputs = calls[layer][0]
            tolerance = (
                {"atol": 0, "rtol": 0}
                if isinstance(layer, DynamicLinear)
                else FP32_PERMUTATION_TOLERANCE
            )
            for order in orders:
                torch.testing.assert_close(
                    layer(inputs[order]),
                    outputs[order],
                    **tolerance,
                    msg=lambda msg, name=name: (
                        f"{name} replay with fixed inputs: {msg}"
                    ),
                )

        # Verify the live path also preserves slot alignment between layers.
        # Dropout is an identity in evaluation mode.
        live_logits = (logits, singleton_logits, repeated_logits, *permuted_logits)
        for lstm_call, fc1_call, fc2_call, output in zip(
            calls[lstm], calls[fc1], calls[fc2], live_logits, strict=True
        ):
            _, (sequence, _) = lstm_call
            (fc1_input,), fc1_output = fc1_call
            (fc2_input,), fc2_output = fc2_call
            torch.testing.assert_close(
                (fc1_input, fc2_input, output),
                (sequence.flatten(1), fc1_output.relu(), fc2_output),
                atol=0,
                rtol=0,
                msg=lambda msg: f"L0 forward layer connections: {msg}",
            )
            assert torch.isfinite(output).all()


def test_existing_fp32_checkpoint_cannot_be_overwritten(onednn, tmp_path):
    path = tmp_path / "fp32.pt"
    save_checkpoint(path, build_model("C2"))
    digest = sha256(path.read_bytes()).digest()
    source = build_model("C2")
    restore_checkpoint(path, source, finite=True)
    quantized = quantize_dynamic_model(source, "C2-DYN-LIN")
    with pytest.raises(FileExistsError):
        save_dynamic_artifact(path, quantized)
    assert sha256(path.read_bytes()).digest() == digest


@pytest.mark.parametrize(
    "case, message",
    [
        ("unknown candidate", "Unknown dynamic INT8 candidate"),
        ("wrong family", "frozen HybridCNNLSTM architecture"),
        ("wrong kernel", "Layer conv1"),
        ("wrong pooling", "Layer maxpool"),
        ("wrong dtype", "Incompatible tensor conv1.weight"),
        ("nonfinite", "Nonfinite tensor fc1.bias"),
        ("preassigned qconfig", "preassigned qconfig"),
    ],
)
def test_conversion_rejects_incompatible_sources(onednn, case, message):
    source = build_model("C2")
    candidate = "C2-DYN-LIN"
    if case == "unknown candidate":
        candidate = "unknown"
    elif case == "wrong family":
        candidate = "L0-DYN-LIN"
    elif case == "wrong kernel":
        source.conv1 = nn.Conv2d(1, 64, 20, padding=10)
    elif case == "wrong pooling":
        source.maxpool.return_indices = True
    elif case == "wrong dtype":
        source.double()
    elif case == "nonfinite":
        with torch.no_grad():
            source.fc1.bias[0] = float("nan")
    elif case == "preassigned qconfig":
        source.fc1.qconfig = None
    with pytest.raises(ValueError, match=message):
        quantize_dynamic_model(source, candidate)


@pytest.fixture(scope="module")
def combined_artifact(onednn, tmp_path_factory):
    path = tmp_path_factory.mktemp("dynamic") / "l0.pt"
    model = quantize_dynamic_model(build_model("L0"), "L0-DYN-BOTH")
    save_dynamic_artifact(path, model)
    return path, model


@pytest.mark.parametrize("supported", [[], ["onednn", "x86"]])
def test_backend_is_explicit(
    onednn, combined_artifact, monkeypatch, tmp_path, supported
):
    path, model = combined_artifact
    backend = SimpleNamespace(supported_engines=supported, engine="x86")
    monkeypatch.setattr(torch.backends, "quantized", backend)
    message = "requires (?:the 'onednn'|active) quantization backend"
    with pytest.raises(ValueError, match=message):
        quantize_dynamic_model(build_model("C2"), "C2-DYN-LIN")
    with pytest.raises(ValueError, match=message):
        load_dynamic_artifact(path, candidate=model.candidate)
    with pytest.raises(ValueError, match=message):
        save_dynamic_artifact(tmp_path / "wrong-backend.pt", model)
    with pytest.raises(ValueError, match=message):
        model(torch.zeros(1, 1, 128, 128))
    assert backend.engine == "x86"


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("candidate", "L0-DYN-LIN"),
        ("architecture", "TraditionalCNN"),
        ("backend", "x86"),
        ("torch_version", "0.0.0"),
        ("unexpected", "field"),
    ],
)
def test_reload_rejects_incompatible_metadata(
    combined_artifact, tmp_path, field, value
):
    path, model = combined_artifact
    payload = read_archive(path)
    payload[field] = value
    malformed = tmp_path / "metadata.pt"
    torch.save(payload, malformed)
    match = "artifact fields" if field == "unexpected" else f"artifact {field}"
    with pytest.raises(ValueError, match=match):
        load_dynamic_artifact(malformed, candidate=model.candidate)


def test_reload_rejects_wrong_requested_candidate(combined_artifact):
    path, _ = combined_artifact
    with pytest.raises(ValueError, match="artifact candidate"):
        load_dynamic_artifact(path, candidate="L0-DYN-LSTM")


@pytest.mark.parametrize(
    "key,replace,match",
    [
        ("lstm.weight_ih_l0", None, "Tensor keys"),
        ("lstm.weight_hh_l0", lambda x: x[:, :1], "Incompatible tensor"),
        ("lstm.weight_ih_l0", lambda x: x.int_repr(), "Incompatible tensor"),
        ("lstm.bias_hh_l0", lambda x: x.double(), "Incompatible tensor"),
        ("fc1.bias", lambda x: torch.full_like(x, float("inf")), "Nonfinite tensor"),
        ("conv1.weight", lambda x: x.flatten(), "Incompatible tensor"),
        ("fc2.weight", lambda x: x.int_repr(), "Incompatible tensor"),
        (
            "lstm.weight_ih_l0",
            lambda x: torch.quantize_per_channel(
                x.dequantize(),
                torch.ones(x.shape[0]),
                torch.zeros(x.shape[0], dtype=torch.long),
                0,
                torch.qint8,
            ),
            "Invalid quantization scheme",
        ),
        (
            "lstm.weight_hh_l0",
            lambda x: torch.quantize_per_tensor(x.dequantize(), 0.1, 1, torch.qint8),
            "Invalid quantization scale or zero point",
        ),
        (
            "fc2.weight",
            lambda x: torch.quantize_per_tensor(
                x.dequantize(), float("inf"), 0, torch.qint8
            ),
            "Invalid quantization scale or zero point",
        ),
    ],
)
def test_reload_rejects_malformed_tensors(
    combined_artifact, tmp_path, key, replace, match
):
    path, model = combined_artifact
    payload = read_archive(path)
    tensors = payload["tensors"]
    tensor = tensors.pop(key)
    if replace is not None:
        tensors[key] = replace(tensor)
    malformed = tmp_path / "tensors.pt"
    torch.save(payload, malformed)
    with pytest.raises(ValueError, match=match):
        load_dynamic_artifact(malformed, candidate=model.candidate)


@pytest.mark.parametrize("scale_kind", ("reciprocal_overflow", "below_observer_floor"))
def test_reload_rejects_positive_undersized_scales(
    combined_artifact, tmp_path, scale_kind
):
    path, model = combined_artifact
    payload = read_archive(path)
    key = "fc2.weight"
    weight = payload["tensors"][key]
    scale = (
        1e-300
        if scale_kind == "reciprocal_overflow"
        else nextafter(approved_weight_observer().eps.item(), 0.0)
    )
    payload["tensors"][key] = torch._make_per_tensor_quantized_tensor(
        weight.int_repr(), scale, weight.q_zero_point()
    )
    malformed = tmp_path / "undersized_scale.pt"
    torch.save(payload, malformed)
    with pytest.raises(ValueError, match="Invalid quantization scale or zero point"):
        load_dynamic_artifact(malformed, candidate=model.candidate)


def test_reload_accepts_weight_scale_at_observer_floor(onednn, tmp_path):
    candidate = "C2-DYN-LIN"
    minimum_scale = approved_weight_observer().eps.item()
    source = build_model("C2")
    with torch.no_grad():
        source.fc3.weight.fill_(minimum_scale)
    converted = quantize_dynamic_model(source, candidate)
    path = tmp_path / "observer_floor.pt"
    save_dynamic_artifact(path, converted)

    weight = read_archive(path)["tensors"]["fc3.weight"]
    assert weight.q_scale() == minimum_scale
    assert torch.count_nonzero(weight.int_repr()) == weight.numel()
    restored = load_dynamic_artifact(path, candidate=candidate)
    assert_same_quantized_weight(unpacked_tensor(restored, "fc3.weight"), weight)


def test_reload_rejects_opaque_packed_lstm_state(combined_artifact, tmp_path):
    _, model = combined_artifact
    malformed = tmp_path / "packed.pt"
    torch.save(model.model.lstm.state_dict(), malformed)
    with pytest.raises(
        ValueError, match="Cannot load restricted dynamic INT8 artifact"
    ):
        load_dynamic_artifact(malformed, candidate=model.candidate)
