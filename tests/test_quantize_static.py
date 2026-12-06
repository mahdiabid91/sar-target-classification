"""Synthetic qualification for the registered OpenSARShip static INT8 models."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.nn.intrinsic import quantized as nniq
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
from torch.ao.quantization import HistogramObserver, QConfig

from sar_classification.compression import (
    dynamic_numerics,
    quantize_static,
    static_numerics,
)
from sar_classification.compression.quantize_static import (
    StaticCalibration,
    ordered_calibration_sha256,
    quantize_static_model,
)
from sar_classification.compression.static_artifact import (
    load_static_artifact,
    save_static_artifact,
)
from sar_classification.training.config import load_config

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_CANDIDATES = ("C2-STATIC", "L0-STATIC")
_CONVS = ("conv1", "conv2", "conv3")


@pytest.fixture(scope="module")
def onednn():
    backend = torch.backends.quantized
    if "onednn" not in backend.supported_engines:
        pytest.skip("The approved oneDNN quantization backend is unavailable")
    previous = backend.engine
    backend.engine = "onednn"
    try:
        yield
    finally:
        backend.engine = previous


def _build(candidate):
    family = candidate.split("-")[0].lower()
    model_config = load_config(
        _CONFIGS / f"opensarship_final_fitting_a_{family}.json"
    ).model
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(413)
        return model_config.build()


def _images(size):
    generator = torch.Generator(device="cpu").manual_seed(971)
    return (
        torch.rand(size, 1, 128, 128, generator=generator, dtype=torch.float32) * 2 - 1
    )


@pytest.fixture(scope="module", params=_CANDIDATES)
def registered(request, onednn):
    candidate = request.param
    source = _build(candidate)
    initial = deepcopy(source.state_dict())
    source.conv2.eval()
    modes = {name: layer.training for name, layer in source.named_modules()}
    images = _images(5)
    ids = ("synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d", "synthetic-e")
    batches_seen = []

    def batches():
        for batch, sample_ids in ((images[:3], ids[:3]), (images[3:], ids[3:])):
            torch.rand(2)  # Simulate CPU RNG consumption by iterator initialization.
            batches_seen.append(len(batch))
            yield batch, sample_ids

    rng = torch.random.get_rng_state()
    converted = quantize_static_model(
        source, candidate, batches(), calibration=StaticCalibration("fixture", 5, 3)
    )
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert batches_seen == [3, 2]
    assert modes == {name: layer.training for name, layer in source.named_modules()}
    assert initial.keys() == source.state_dict().keys()
    assert all(
        torch.equal(value, source.state_dict()[name]) for name, value in initial.items()
    )
    assert all(not hasattr(layer, "qconfig") for layer in source.modules())
    return candidate, source, converted, images, ids


def test_static_int8_numerical_smoke(onednn):
    static_numerics.require_static_numerics()


@pytest.mark.parametrize(
    "in_channels,out_channels,size,kernel",
    [
        (1, 64, 128, 12),
        (64, 128, 32, 12),
        (128, 128, 8, 12),
        (1, 64, 128, 18),
        (64, 64, 32, 18),
        (64, 128, 8, 18),
    ],
)
def test_convolution_registered_geometries(
    onednn, in_channels, out_channels, size, kernel
):
    static_numerics._check_convolution(
        in_channels=in_channels,
        out_channels=out_channels,
        size=size,
        kernel=kernel,
        channels_last=in_channels > 1,
        output_scale=1 / 16,
    )


def test_unfused_convolution_and_registered_linear_widths(onednn):
    static_numerics._check_convolution(relu=False, output_scale=1 / 16)
    for in_features, out_features in ((512, 256), (256, 128), (128, 3)):
        static_numerics._check_linears(
            in_features=in_features,
            out_features=out_features,
            batch_size=7,
            output_scale=1 / 16,
        )


def test_static_preflight_preserves_rng_settings_and_is_independent(
    onednn, monkeypatch
):
    def broken_dynamic(*args):
        pytest.fail("A static check touched dynamic execution")

    monkeypatch.setattr(dynamic_numerics, "require_dynamic_numerics", broken_dynamic)
    monkeypatch.setattr(DynamicLinear, "forward", broken_dynamic)
    dtype = torch.get_default_dtype()
    rng = torch.random.get_rng_state()
    runtime = (
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
        torch.backends.mkldnn.enabled,
        torch.backends.quantized.engine,
        torch.are_deterministic_algorithms_enabled(),
    )
    torch.set_default_dtype(torch.float64)
    try:
        static_numerics.require_static_numerics()
        source = _build("C2-STATIC")
        images = _images(1)
        model = quantize_static_model(
            source,
            "C2-STATIC",
            [(images, ("a",))],
            calibration=StaticCalibration("test", 1, 1),
        )
        assert model(images).dtype == torch.float32
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(dtype)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert runtime == (
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
        torch.backends.mkldnn.enabled,
        torch.backends.quantized.engine,
        torch.are_deterministic_algorithms_enabled(),
    )


@pytest.mark.parametrize("layer_type", [nniq.ConvReLU2d, nnq.Linear, nniq.LinearReLU])
def test_static_preflight_rejects_repeatable_finite_code_fault(
    onednn, monkeypatch, layer_type
):
    forward = layer_type.forward
    injected = []

    def wrong(self, images):
        actual = forward(self, images)
        codes = actual.int_repr().contiguous()
        codes.view(-1)[0] ^= 1
        injected.append(type(self))
        return torch._make_per_tensor_quantized_tensor(
            codes, actual.q_scale(), actual.q_zero_point()
        )

    monkeypatch.setattr(layer_type, "forward", wrong)
    rng = torch.random.get_rng_state()
    with pytest.raises(
        RuntimeError, match="Static INT8 numerical compatibility preflight failed"
    ):
        static_numerics.require_static_numerics()
    assert injected == [layer_type]
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_stock_parity_and_calibration_qparams(registered, monkeypatch):
    candidate, source, converted, images, ids = registered
    stock = deepcopy(source).eval()
    adapter_type = quantize_static._candidate_spec(candidate)[1]
    adapter = adapter_type(deepcopy(stock)).eval()
    observers = {
        name: HistogramObserver(
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            quant_min=0,
            quant_max=255,
            bins=2048,
            reduce_range=False,
        )
        for name in converted.activation_qparams
    }

    def observe(observer):
        def hook(layer, args, output):
            observer(output)

        return hook

    handles = []
    for name, observer in observers.items():
        # Eager fusion observes after ReLU for the convolution and hidden Linear pairs.
        layer = {
            "conv1": "relu1",
            "conv2": "relu2",
            "conv3": "relu3",
            "fc1": "relu4",
            "fc2": "relu5",
        }.get(name, name)
        handles.append(getattr(adapter, layer).register_forward_hook(observe(observer)))
    with torch.no_grad():
        for batch in (images[:3], images[3:]):
            expected = stock(batch)
            if candidate == "L0-STATIC":
                expected = expected[0]
            torch.testing.assert_close(adapter(batch), expected, atol=0, rtol=0)
    for handle in handles:
        handle.remove()
    assert converted.activation_qparams == {
        name: tuple(value.item() for value in observer.calculate_qparams())
        for name, observer in observers.items()
    }
    digest = sha256(
        b"".join(len(i.encode()).to_bytes(8, "big") + i.encode() for i in ids)
    ).hexdigest()
    assert converted.calibration == {
        "identity": "fixture",
        "preprocessing": "synthetic-cpu-fp32",
        "inventory_sha256": digest,
        "expected_inventory_sha256": None,
        "sample_count": 5,
        "batch_size": 3,
        "batch_count": 2,
        "tail_size": 2,
    }
    assert len(converted.source["state_sha256"]) == 64

    # Break the stock forward to verify conversion gates before fusion.
    original = type(source).forward

    def shifted_logits(self, *args):
        output = original(self, *args)
        if isinstance(output, tuple):
            return output[0] + 1, output[1]
        return output + 1

    monkeypatch.setattr(type(source), "forward", shifted_logits)
    monkeypatch.setattr(
        quantize_static,
        "fuse_modules",
        lambda *a, **k: pytest.fail("Fused before parity"),
    )
    with pytest.raises(AssertionError, match="differs from stock FP32 logits"):
        quantize_static_model(
            source,
            candidate,
            [(images[:1], ("a",))],
            calibration=StaticCalibration("x", 1, 1),
        )


def test_operator_coverage_boundaries_and_exact_reload(
    registered, tmp_path, monkeypatch
):
    candidate, source, converted, _, _ = registered
    c2 = candidate == "C2-STATIC"
    model = converted.model
    expected_types = dict.fromkeys(_CONVS, nniq.ConvReLU2d)
    if c2:
        expected_types.update(fc1=nniq.LinearReLU, fc2=nniq.LinearReLU, fc3=nnq.Linear)
    for name, layer_type in expected_types.items():
        layer = getattr(model, name)
        assert type(layer) is layer_type
        weight = layer.weight()
        assert (
            weight.dtype == torch.qint8 and weight.qscheme() == torch.per_channel_affine
        )
        assert weight.q_per_channel_axis() == 0
        assert not weight.q_per_channel_zero_points().any()
        assert torch.equal(layer.bias(), getattr(source, name).bias)
    kernel, padding = (12, 6) if c2 else (18, 9)
    for name in _CONVS:
        layer = getattr(model, name)
        assert layer.kernel_size == (kernel, kernel)
        assert layer.padding == (padding, padding)
    assert model.maxpool.kernel_size == model.maxpool.stride == 4
    assert type(model.input_quant) is nnq.Quantize
    assert type(model.trunk_dequant) is nnq.DeQuantize
    if c2:
        assert type(model.head_quant) is nnq.Quantize
        assert type(model.logits_dequant) is nnq.DeQuantize
    else:
        assert type(model.lstm) is nn.LSTM and model.lstm.batch_first
        assert type(model.fc1) is type(model.fc2) is nn.Linear
        assert model.dropout.p == 0.5 and not model.dropout.training
        assert tuple(dict(model.named_parameters())) == (
            "lstm.weight_ih_l0",
            "lstm.weight_hh_l0",
            "lstm.bias_ih_l0",
            "lstm.bias_hh_l0",
            "fc1.weight",
            "fc1.bias",
            "fc2.weight",
            "fc2.bias",
        )
        for name, param in model.named_parameters():
            assert param.dtype == torch.float32 and torch.equal(
                param, source.state_dict()[name]
            )

    path = tmp_path / "static.pt"
    rng = torch.random.get_rng_state()
    save_static_artifact(path, converted)
    contents = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_static_artifact(path, converted)
    assert path.read_bytes() == contents
    assert sorted(tmp_path.iterdir()) == [path]

    def recalibration(*args, **kwargs):
        pytest.fail("Reload must not run eager calibration or conversion")

    monkeypatch.setattr(quantize_static, "prepare", recalibration)
    monkeypatch.setattr(quantize_static, "convert", recalibration)
    reloaded = load_static_artifact(path, candidate=candidate)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert reloaded.activation_qparams == converted.activation_qparams
    assert reloaded.calibration == converted.calibration
    assert reloaded.source == converted.source
    archive = torch.load(path, weights_only=True)
    assert all(type(tensor) is torch.Tensor for tensor in archive["tensors"].values())
    assert archive["observer_config"]["activation"] == {
        "type": "HistogramObserver",
        "dtype": "quint8",
        "qscheme": "per_tensor_affine",
        "quant_min": 0,
        "quant_max": 255,
        "reduce_range": False,
        "eps": torch.finfo(torch.float32).eps,
        "bins": 2048,
        "is_dynamic": False,
    }
    assert archive["observer_config"]["weight"] == {
        "type": "PerChannelMinMaxObserver",
        "dtype": "qint8",
        "qscheme": "per_channel_symmetric",
        "quant_min": -128,
        "quant_max": 127,
        "ch_axis": 0,
        "reduce_range": False,
        "eps": torch.finfo(torch.float32).eps,
        "is_dynamic": False,
    }

    observed = {}

    def capture(name):
        def hook(layer, args, output):
            observed.setdefault(name, []).append((args[0], output))

        return hook

    sites = ("input_quant", "maxpool", "trunk_dequant", *expected_types)
    sites += ("head_quant", "logits_dequant") if c2 else ("lstm", "fc1", "fc2")
    handles = [
        getattr(model, name).register_forward_hook(capture(name)) for name in sites
    ]
    images = _images(32)
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as trace:
            logits = converted(images[:1])
        for handle in handles:
            handle.remove()
        for batch in (images[31:], images[25:], images[24:], images[6:], images):
            actual = converted(batch)
            assert actual.shape == (len(batch), 3) and actual.dtype == torch.float32
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, reloaded(batch), atol=0, rtol=0)
            torch.testing.assert_close(
                actual[-1:], converted(images[-1:]), atol=1e-6, rtol=1e-5
            )
    ops = {event.key: event.count for event in trace.key_averages()}
    assert ops["quantized::conv2d_relu"] == 3
    assert (
        ops.get("quantized::max_pool2d", 0) + ops.get("aten::quantized_max_pool2d", 0)
        == 3
    )
    assert ops.get("quantized::linear_relu", 0) == (2 if c2 else 0)
    assert ops.get("quantized::linear", 0) == (1 if c2 else 0)
    assert ops.get("aten::lstm", 0) == (0 if c2 else 1)
    assert not ops.get("quantized::linear_dynamic", 0)
    assert observed["input_quant"][0][0].dtype == logits.dtype == torch.float32
    assert len(observed["maxpool"]) == 3
    for name in (*expected_types, "maxpool"):
        for before, after in observed[name]:
            assert before.dtype == after.dtype == torch.quint8
    qpool, trunk = observed["trunk_dequant"][0]
    assert qpool.dtype == torch.quint8 and trunk.dtype == torch.float32
    assert trunk.shape == (1, 128, 2, 2)
    if c2:
        flat, requantized = observed["head_quant"][0]
        assert flat.dtype == torch.float32 and requantized.dtype == torch.quint8
        assert flat.shape == (1, 512)
        torch.testing.assert_close(flat, trunk.flatten(1), atol=0, rtol=0)
        assert observed["logits_dequant"][0][0].dtype == torch.quint8
    else:
        sequence, _ = observed["lstm"][0]
        assert sequence.shape == (1, 128, 4)
        torch.testing.assert_close(sequence, trunk.reshape(1, 128, 4), atol=0, rtol=0)
        for name in ("fc1", "fc2"):
            assert all(tensor.dtype == torch.float32 for tensor in observed[name][0])


def test_l0_fresh_state_and_sequence_semantics(registered):
    candidate, _, model, images, _ = registered
    if candidate == "C2-STATIC":
        return
    captured = []
    handle = model.model.lstm.register_forward_pre_hook(
        lambda module, args: captured.append(args)
    )
    with torch.inference_mode():
        first = model(images)
        intervening = model(images[:2].flip(0))
        repeat = model(images)
    handle.remove()
    assert intervening.shape == (2, 3)
    torch.testing.assert_close(first, repeat, atol=0, rtol=0)
    pointers = set()
    for (sequence, state), batch_size in zip(captured, (5, 2, 5), strict=True):
        assert sequence.shape == (batch_size, 128, 4)
        for tensor in state:
            assert tensor.shape == (1, batch_size, 128)
            assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
            assert not tensor.count_nonzero()
            pointers.add(tensor.data_ptr())
    assert len(pointers) == 6


def test_calibration_rejects_malformed_input_and_order(onednn):
    model = _build("C2-STATIC")
    good = _images(1)
    nan_image = good.clone().fill_(float("nan"))
    inf_image = good.clone().fill_(float("inf"))
    recipe = StaticCalibration("test", 1, 1)
    bound = StaticCalibration("test", 1, 1, ordered_calibration_sha256(("other",)))
    cases = (
        ([], recipe, "Expected 1 calibration samples"),
        ([good], recipe, "must contain images"),
        ([(good[:0], ())], recipe, "requires CPU FP32 images"),
        ([(torch.zeros(1, 1, 128, 128, device="meta"), ("a",))], recipe, "CPU FP32"),
        ([(good.double(), ("a",))], recipe, "CPU FP32"),
        ([(good[:, :, :10], ("a",))], recipe, "CPU FP32"),
        ([(nan_image, ("a",))], recipe, "Nonfinite"),
        ([(inf_image, ("a",))], recipe, "Nonfinite"),
        ([(good, "a")], recipe, "requires 1 images and sample IDs"),
        ([(good, ("",))], recipe, "nonempty strings"),
        ([(good, ("a",)), (good, ("a",))], StaticCalibration("two", 2, 1), "Duplicate"),
        ([(good, ("a",)), (good, ("b",))], recipe, "Too many"),
        ([(good, ("a",))], bound, "does not match the declared order"),
    )
    for batches, calibration, match in cases:
        with pytest.raises(ValueError, match=match):
            quantize_static_model(model, "C2-STATIC", batches, calibration=calibration)


def test_strategy_a_calibration_contract():
    digest = ordered_calibration_sha256(f"synthetic-{index}" for index in range(538))
    recipe = StaticCalibration.strategy_a(digest)
    assert (
        recipe.sample_count,
        recipe.batch_size,
        recipe.batch_count,
        recipe.tail_size,
    ) == (
        538,
        32,
        17,
        26,
    )
    assert "no-augmentation" in recipe.preprocessing
    assert ordered_calibration_sha256(["a", "bc"]) != ordered_calibration_sha256(
        ["ab", "c"]
    )
    assert ordered_calibration_sha256(["a", "b"]) != ordered_calibration_sha256(
        ["b", "a"]
    )
    with pytest.raises(ValueError, match="Strategy A"):
        StaticCalibration("strategy-a-fitting", 537, 32, digest)
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        quantize_static_model(_build("C2-STATIC"), "C2-STATIC", [], calibration=recipe)


@pytest.mark.parametrize("fault", ["wrong-observer", "uninitialized", "weight-code"])
def test_conversion_faults_fail_closed(onednn, monkeypatch, fault):
    model = _build("C2-STATIC")
    recipe = StaticCalibration("test", 1, 1)
    if fault == "wrong-observer":
        qconfig = QConfig(
            activation=HistogramObserver.with_args(bins=64),
            weight=quantize_static._weight_observer,
        )
        monkeypatch.setattr(quantize_static, "_QCONFIG", qconfig)
        error = "does not match the approved settings"
    elif fault == "uninitialized":
        monkeypatch.setattr(HistogramObserver, "forward", lambda self, values: values)
        error = "Uninitialized or invalid calibration observer"
    else:
        convert = quantize_static.convert

        def tamper(adapter, **kwargs):
            convert(adapter, **kwargs)
            layer = adapter.conv1
            weight = layer.weight()
            codes = weight.int_repr().contiguous()
            codes.view(-1)[0] ^= 1
            changed = torch._make_per_channel_quantized_tensor(
                codes,
                weight.q_per_channel_scales(),
                weight.q_per_channel_zero_points(),
                0,
            )
            layer.set_weight_bias(changed, layer.bias())

        monkeypatch.setattr(quantize_static, "convert", tamper)
        error = "Converted weight codes disagree"
    with pytest.raises(ValueError, match=error):
        quantize_static_model(
            model, "C2-STATIC", [(_images(1), ("a",))], calibration=recipe
        )


@pytest.fixture(scope="module")
def c2_archive(onednn, tmp_path_factory):
    path = tmp_path_factory.mktemp("static-artifact") / "original.pt"
    model = quantize_static_model(
        _build("C2-STATIC"),
        "C2-STATIC",
        [(_images(1), ("a",))],
        calibration=StaticCalibration("artifact", 1, 1),
    )
    save_static_artifact(path, model)
    return path


def test_reload_rejects_malformed_metadata_and_tensors(c2_archive, tmp_path):
    original = torch.load(c2_archive, weights_only=True)
    weight = original["tensors"]["conv1.weight"]
    codes = weight.int_repr()
    scales = weight.q_per_channel_scales()
    zeros = weight.q_per_channel_zero_points()
    other_axis = torch._make_per_channel_quantized_tensor(
        codes, scales[:1], zeros[:1], 1
    )
    bad_scale = scales.clone()
    bad_scale[0] = float("nan")
    mutators = (
        (("schema_version",), True, "schema_version"),
        (("candidate",), "L0-STATIC", "candidate"),
        (("architecture",), "HybridCNNLSTM", "architecture"),
        (("backend",), "x86", "backend"),
        (("torch_version",), "changed", "torch_version"),
        (("onednn_version",), "changed", "onednn_version"),
        (("observer_config", "weight", "reduce_range"), 0, "observer_config"),
        (("calibration", "tail_size"), 2, "calibration"),
        (("calibration", "inventory_sha256"), "malformed", "calibration"),
        (("source", "state_sha256"), None, "source provenance"),
        (("tensors", "unexpected"), torch.tensor(0), "tensor keys"),
        (("tensors", "conv1.weight"), weight.dequantize(), "Invalid static tensor"),
        (("tensors", "conv1.weight"), other_axis, "per-channel"),
        (
            ("tensors", "conv1.weight"),
            torch.quantize_per_tensor(weight.dequantize(), 1, 0, torch.qint8),
            "per-channel",
        ),
        (
            ("tensors", "conv1.weight"),
            torch._make_per_channel_quantized_tensor(codes, bad_scale, zeros, 0),
            "scales or zero points",
        ),
        (
            ("tensors", "conv1.weight"),
            torch._make_per_channel_quantized_tensor(codes, scales, zeros + 1, 0),
            "scales or zero points",
        ),
        (
            ("tensors", "conv1.bias"),
            torch.zeros(64, device="meta"),
            "Invalid static tensor",
        ),
        (("tensors", "conv1.bias"), torch.zeros(63), "Invalid static tensor"),
        (("tensors", "conv1.bias"), torch.full((64,), float("inf")), "Nonfinite"),
        (("tensors", "conv1.bias"), torch.zeros(64), "FP32 payload differs"),
        (("tensors", "input_quant.scale"), torch.tensor(0.0), "Invalid activation"),
        (("tensors", "conv1.scale"), torch.tensor(float("nan")), "Invalid activation"),
        (("tensors", "head_quant.zero_point"), torch.tensor(256), "Invalid activation"),
        (("tensors", "fc3.zero_point"), torch.tensor(12.0), "Invalid static tensor"),
        (("tensors", "fc3.scale"), torch.ones(1), "Invalid static tensor"),
        (("tensors", "missing"), None, "tensor keys"),
        (("calibration",), nn.Linear(1, 1), "restricted static INT8"),
    )
    path = tmp_path / "malformed.pt"
    for keys, value, match in mutators:
        payload = deepcopy(original)
        cursor = payload
        for key in keys[:-1]:
            cursor = cursor[key]
        if keys[-1] == "missing":
            del cursor["fc3.weight"]
        else:
            cursor[keys[-1]] = value
        torch.save(payload, path)
        with pytest.raises(ValueError, match=match):
            load_static_artifact(path, candidate="C2-STATIC")


def test_save_rejects_changed_activation_qparams(registered, tmp_path):
    _, _, model, _, _ = registered
    changed = deepcopy(model)
    changed.model.conv1.scale *= 2
    path = tmp_path / "tampered.pt"
    with pytest.raises(ValueError, match="activation qparams changed"):
        save_static_artifact(path, changed)
    assert not path.exists()
