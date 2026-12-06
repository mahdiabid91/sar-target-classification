"""Synthetic regression for the registered OpenSARShip mixed INT8 candidate."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.nn.intrinsic import quantized as nniq
from torch.ao.nn.quantized.dynamic import LSTM as DynamicLSTM
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
from torch.ao.quantization import HistogramObserver, PerChannelMinMaxObserver

from sar_classification.compression import (
    dynamic_numerics,
    mixed_artifact,
    quantize_mixed,
    quantize_static,
    static_numerics,
)
from sar_classification.compression.mixed_admission_smoke import smoke
from sar_classification.compression.mixed_artifact import (
    load_mixed_artifact,
    save_mixed_artifact,
)
from sar_classification.compression.quantize_mixed import (
    MIXED_CANDIDATE,
    quantize_mixed_model,
)
from sar_classification.compression.quantize_static import StaticCalibration
from sar_classification.training.config import load_config

_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/opensarship_final_fitting_a_l0.json"
)
_CONVS = ("conv1", "conv2", "conv3")
_ACTIVATIONS = ("input_quant", *_CONVS)
_IDS = ("synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d", "synthetic-e")
_CHECKPOINT_SHA256 = "ab" * 32


@pytest.fixture(scope="module")
def onednn():
    backend = torch.backends.quantized
    previous_engine, previous_threads = backend.engine, torch.get_num_threads()
    backend.engine = "onednn"
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)
        backend.engine = previous_engine


def _source():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(413)
        return load_config(_CONFIG).model.build()


def _images(size):
    generator = torch.Generator(device="cpu").manual_seed(971)
    return (
        torch.rand(size, 1, 128, 128, generator=generator, dtype=torch.float32) * 2 - 1
    )


def _ordered_digest(ids):
    chunks = [identifier.encode("utf-8") for identifier in ids]
    return sha256(
        b"".join(len(chunk).to_bytes(8, "big") + chunk for chunk in chunks)
    ).hexdigest()


def _unexpected(*args, **kwargs):
    pytest.fail("Execution advanced past a failed prerequisite")


def test_fp32_adapter_matches_registered_l0():
    source = _source().eval()
    adapter = quantize_static._StaticL0(deepcopy(source)).eval()
    assert sum(parameter.numel() for parameter in source.parameters()) == 6_168_579
    for name, channels in zip(_CONVS, ((1, 64), (64, 64), (64, 128)), strict=True):
        layer = getattr(adapter, name)
        assert (layer.in_channels, layer.out_channels) == channels
        assert layer.kernel_size == (18, 18)
        assert layer.padding == (9, 9)
        assert layer.stride == layer.dilation == (1, 1)
        assert layer.groups == 1
    assert adapter.maxpool.kernel_size == adapter.maxpool.stride == 4
    assert adapter.lstm.batch_first and adapter.lstm.num_layers == 1
    assert (adapter.lstm.input_size, adapter.lstm.hidden_size) == (4, 128)
    assert adapter.fc1.in_features == 16_384 and adapter.fc1.out_features == 128
    assert adapter.fc2.in_features == 128 and adapter.fc2.out_features == 3
    assert adapter.dropout.p == 0.5 and not adapter.dropout.training
    with torch.inference_mode():
        images = _images(3)
        for batch in (images[:1], images):
            assert torch.equal(adapter(batch), source(batch)[0])


def test_calibrates_only_the_trunk_and_preserves_source(onednn, monkeypatch):
    source = _source()
    source.conv2.eval()
    before = deepcopy(source.state_dict())
    modes = {name: layer.training for name, layer in source.named_modules()}
    images = _images(5)
    expected = _ordered_digest(_IDS)
    batches_seen = []

    def batches():
        for batch, ids in ((images[:3], _IDS[:3]), (images[3:], _IDS[3:])):
            torch.rand(1)
            batches_seen.append(ids)
            yield batch, ids

    observers = {
        name: HistogramObserver(
            bins=2048,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            quant_min=0,
            quant_max=255,
            reduce_range=False,
            eps=torch.finfo(torch.float32).eps,
        )
        for name in _ACTIVATIONS
    }
    adapter = quantize_static._StaticL0(deepcopy(source)).eval()
    for site, layer in zip(
        _ACTIVATIONS, ("input_quant", "relu1", "relu2", "relu3"), strict=True
    ):

        def capture(_layer, _args, output, observer=observers[site]):
            observer(output)

        getattr(adapter, layer).register_forward_hook(capture)
    with torch.no_grad():
        adapter.features(images[:3])
        adapter.features(images[3:])

    head_batches = []
    stock_forward = nn.LSTM.forward

    def record_head(layer, sequence, state):
        if layer.hidden_size == 128:
            head_batches.append(len(sequence))
        return stock_forward(layer, sequence, state)

    monkeypatch.setattr(nn.LSTM, "forward", record_head)
    rng = torch.random.get_rng_state()
    model = quantize_mixed_model(
        source, batches(), calibration=StaticCalibration("synthetic", 5, 3, expected)
    )
    assert head_batches == [1, 1]  # Stock and adapter parity before observation.
    assert batches_seen == [_IDS[:3], _IDS[3:]]
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert modes == {name: layer.training for name, layer in source.named_modules()}
    assert before.keys() == source.state_dict().keys()
    assert all(
        torch.equal(value, source.state_dict()[key]) for key, value in before.items()
    )
    assert all(not hasattr(layer, "qconfig") for layer in source.modules())
    assert all(not layer.training for layer in model.modules())
    assert model.calibration == {
        "identity": "synthetic",
        "preprocessing": "synthetic-cpu-fp32",
        "inventory_sha256": expected,
        "expected_inventory_sha256": expected,
        "sample_count": 5,
        "batch_size": 3,
        "batch_count": 2,
        "tail_size": 2,
    }
    assert model.activation_qparams == {
        name: tuple(value.item() for value in observer.calculate_qparams())
        for name, observer in observers.items()
    }


def test_rejects_bad_calibration_and_adapter_parity(monkeypatch):
    # This exercises FP32 input checks independently of native INT8 execution.
    monkeypatch.setattr(quantize_mixed, "require_mixed_numerics", lambda: None)
    monkeypatch.setattr(quantize_mixed, "_convert_static_layers", _unexpected)
    source, images = _source(), _images(2)
    recipe = StaticCalibration("synthetic", 2, 1, _ordered_digest(_IDS[:2]))
    valid = (images[:1], (_IDS[0],))
    cases = (
        ([], "Expected 2 calibration samples"),
        ([images], "must contain images and ordered sample IDs"),
        ([(images.double(), _IDS[:2])], "CPU FP32"),
        ([(images[:, :, :10], _IDS[:2])], "CPU FP32"),
        ([(images, _IDS[:2])], "requires 1 images and sample IDs"),
        ([(images[:1] * float("inf"), (_IDS[0],))], "Nonfinite"),
        ([valid, valid], "Duplicate"),
        ([valid, (images[1:], ("",))], "nonempty strings"),
        ([valid, (images[1:], (_IDS[2],))], "does not match the declared order"),
        ([valid, (images[1:], (_IDS[1],)), valid], "Too many"),
    )
    for batches, error in cases:
        with pytest.raises(ValueError, match=error):
            quantize_mixed_model(source, batches, calibration=recipe)

    with pytest.raises(ValueError, match="source checkpoint SHA-256"):
        quantize_mixed_model(
            source, [], calibration=StaticCalibration.strategy_a(_ordered_digest(_IDS))
        )

    forward = quantize_static._StaticL0.forward
    monkeypatch.setattr(
        quantize_static._StaticL0, "forward", lambda self, x: forward(self, x) + 1
    )
    monkeypatch.setattr(quantize_static, "_prepare", _unexpected)
    with pytest.raises(AssertionError, match="differs from stock FP32 logits"):
        quantize_mixed_model(source, [valid], calibration=recipe)


def _assert_archived_weights(tensors, source):
    counts = dict.fromkeys(("static", "recurrent", "linear"), 0)
    params = source.state_dict()
    assert tensors.keys() == params.keys() | {
        f"{name}.{suffix}"
        for name in _ACTIVATIONS
        for suffix in ("scale", "zero_point")
    }
    for key, fp32 in params.items():
        name, parameter = key.split(".")
        archived = tensors[key]
        if parameter.startswith("bias"):
            assert archived.dtype == torch.float32 and torch.equal(archived, fp32)
            continue
        if name in _CONVS:
            observer = PerChannelMinMaxObserver(
                dtype=torch.qint8, qscheme=torch.per_channel_symmetric
            )
            observer(fp32)
            scales, zeros = observer.calculate_qparams()
            expected = torch.quantize_per_channel(
                fp32, scales.double(), zeros.long(), 0, torch.qint8
            )
            assert archived.qscheme() == torch.per_channel_affine
            assert archived.q_per_channel_axis() == 0
            assert torch.equal(
                archived.q_per_channel_scales(), expected.q_per_channel_scales()
            )
            assert torch.equal(
                archived.q_per_channel_zero_points(),
                expected.q_per_channel_zero_points(),
            )
            group = "static"
        else:
            approved = torch.ao.quantization.default_dynamic_qconfig.weight()
            approved(fp32)
            scale, zero = approved.calculate_qparams()
            expected = torch.quantize_per_tensor(
                fp32, scale.item(), zero.item(), torch.qint8
            )
            assert archived.qscheme() == torch.per_tensor_affine
            assert (
                archived.q_scale() == expected.q_scale()
                and archived.q_zero_point() == 0
            )
            group = "recurrent" if name == "lstm" else "linear"
        assert archived.dtype == torch.qint8
        assert torch.equal(archived.int_repr(), expected.int_repr())
        counts[group] += archived.numel()
    assert counts == {"static": 4_002_048, "recurrent": 67_584, "linear": 2_097_536}
    assert sum(counts.values()) == 6_167_168


def test_mixed_int8_smoke(onednn, tmp_path, monkeypatch):
    source, images = _source(), _images(32)
    digest = _ordered_digest(_IDS)
    converted = quantize_mixed_model(
        source,
        [(images[:3], _IDS[:3]), (images[3:5], _IDS[3:])],
        calibration=StaticCalibration("synthetic", 5, 3, digest),
        source_checkpoint_sha256=_CHECKPOINT_SHA256,
    )
    path = tmp_path / f"{MIXED_CANDIDATE}.pt"
    rng = torch.random.get_rng_state()
    globals_before = torch.serialization.get_safe_globals()
    save_mixed_artifact(path, converted)
    content = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_mixed_artifact(path, converted)
    assert path.read_bytes() == content and list(tmp_path.iterdir()) == [path]
    print(f"{MIXED_CANDIDATE} synthetic archive: {len(content):,} bytes")
    payload = torch.load(path, weights_only=True)
    assert torch.serialization.get_unsafe_globals_in_checkpoint(path) == []
    assert payload["candidate"] == MIXED_CANDIDATE
    assert payload["architecture"] == "HybridCNNLSTM"
    assert payload["format"] == "opensarship-eager-mixed-int8"
    assert payload["schema_version"] == 1 and payload["backend"] == "onednn"
    assert payload["source"]["checkpoint_sha256"] == _CHECKPOINT_SHA256
    assert all(type(tensor) is torch.Tensor for tensor in payload["tensors"].values())
    _assert_archived_weights(payload["tensors"], source)
    assert payload["observer_config"] == {
        "activation": {
            "type": "HistogramObserver",
            "dtype": "quint8",
            "qscheme": "per_tensor_affine",
            "quant_min": 0,
            "quant_max": 255,
            "reduce_range": False,
            "eps": torch.finfo(torch.float32).eps,
            "bins": 2048,
            "is_dynamic": False,
        },
        "weight": {
            "type": "PerChannelMinMaxObserver",
            "dtype": "qint8",
            "qscheme": "per_channel_symmetric",
            "quant_min": -128,
            "quant_max": 127,
            "reduce_range": False,
            "eps": torch.finfo(torch.float32).eps,
            "ch_axis": 0,
            "is_dynamic": False,
        },
    }

    monkeypatch.setattr(quantize_static, "prepare", _unexpected)
    monkeypatch.setattr(quantize_static, "convert", _unexpected)
    monkeypatch.setattr(quantize_mixed, "_convert", _unexpected)
    restored = load_mixed_artifact(path)
    assert torch.serialization.get_safe_globals() == globals_before
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert restored.activation_qparams == converted.activation_qparams
    assert (
        restored.calibration == converted.calibration
        and restored.source == converted.source
    )
    for name, qparams in restored.activation_qparams.items():
        assert qparams == (
            payload["tensors"][f"{name}.scale"].item(),
            payload["tensors"][f"{name}.zero_point"].item(),
        )
    _assert_archived_weights(
        mixed_artifact._export_tensors(
            restored,
            quantize_static._StaticL0(source),
            quantize_mixed._TRUNK_TYPES,
            _ACTIVATIONS,
            dynamic_targets=quantize_mixed._DYNAMIC_HEAD,
        ),
        source,
    )

    _assert_operator_execution(converted, images)
    fitting = SimpleNamespace(
        images=images.repeat(17, 1, 1, 1)[:538],
        record={"rows": [{"identifier": str(index)} for index in range(538)]},
    )
    evidence = smoke(MIXED_CANDIDATE, restored, fitting, converted=converted)
    assert evidence["converted_vs_reloaded_bit_exact"]
    assert evidence["int8_weight_elements"] == 6_167_168
    assert [(row["start_index"], row["batch_size"]) for row in evidence["checks"]] == [
        (0, 1),
        (0, 7),
        (0, 8),
        (512, 26),
        (0, 32),
    ]

    converted.model.conv1.scale *= 2
    with pytest.raises(ValueError, match="Model activation qparams changed for conv1"):
        save_mixed_artifact(tmp_path / "changed.pt", converted)
    assert list(tmp_path.iterdir()) == [path]

    restored.train()
    with pytest.raises(ValueError, match="requires evaluation mode"):
        restored(images[:1])


def _assert_operator_execution(converted, images):
    model = converted.model
    assert type(model.input_quant) is nnq.Quantize
    assert type(model.trunk_dequant) is nnq.DeQuantize
    assert all(type(getattr(model, name)) is nniq.ConvReLU2d for name in _CONVS)
    assert type(model.lstm) is DynamicLSTM and model.lstm.batch_first
    assert type(model.fc1) is type(model.fc2) is DynamicLinear
    assert model.dropout.p == 0.5 and not model.dropout.training
    observed = {}

    def capture(name):
        def hook(_layer, inputs, output):
            observed.setdefault(name, []).append((inputs, output))

        return hook

    sites = (*_ACTIVATIONS, "maxpool", "trunk_dequant", "lstm", "fc1", "fc2")
    handles = [
        getattr(model, name).register_forward_hook(capture(name)) for name in sites
    ]
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as trace:
            first = converted(images[:3])
        converted(images[5:7])
        assert torch.equal(
            first.view(torch.int32), converted(images[:3]).view(torch.int32)
        )
    for handle in handles:
        handle.remove()
    ops = {event.key: event.count for event in trace.key_averages()}
    assert ops["quantized::conv2d_relu"] == 3
    assert (
        ops.get("quantized::max_pool2d", 0) + ops.get("aten::quantized_max_pool2d", 0)
        == 3
    )
    assert ops["aten::quantized_lstm"] == 1
    assert ops["quantized::linear_dynamic"] == 2
    assert not any(
        ops.get(name)
        for name in ("aten::lstm", "aten::conv2d", "aten::linear", "quantized::linear")
    )
    assert all(
        args[0].dtype == torch.float32 and result.dtype == torch.quint8
        for args, result in observed["input_quant"]
    )
    for name in (*_CONVS, "maxpool"):
        assert all(
            args[0].dtype == result.dtype == torch.quint8
            for args, result in observed[name]
        )
    states = []
    for index, batch_size in enumerate((3, 2, 3)):
        (pooled,), trunk = observed["trunk_dequant"][index]
        assert pooled.dtype == torch.quint8 and trunk.dtype == torch.float32
        assert trunk.shape == (batch_size, 128, 2, 2)
        (sequence, state), (recurrent_output, _) = observed["lstm"][index]
        assert torch.equal(sequence, trunk.reshape(batch_size, 128, 4))
        assert recurrent_output.shape == (batch_size, 128, 128)
        for tensor in state:
            assert tensor.shape == (1, batch_size, 128)
            assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
            assert not tensor.count_nonzero()
            states.append(tensor.data_ptr())
        (dense,), hidden = observed["fc1"][index]
        (classifier,), logits = observed["fc2"][index]
        assert dense.shape == (batch_size, 16_384)
        assert hidden.shape == classifier.shape == (batch_size, 128)
        assert all(
            tensor.dtype == torch.float32
            for tensor in (dense, hidden, classifier, logits)
        )
        assert torch.equal(dense, recurrent_output.reshape(batch_size, 16_384))
        assert torch.equal(classifier, hidden.relu())
    assert len(set(states)) == 6


@pytest.fixture(scope="module")
def schema_payload():
    # Assemble the declared tensor types independently of any packed operators.
    source = _source()
    tensors = {}
    for key, tensor in source.state_dict().items():
        name, parameter = key.split(".")
        if parameter.startswith("bias"):
            tensors[key] = tensor
        elif name in _CONVS:
            tensors[key] = torch.quantize_per_channel(
                tensor,
                torch.full((len(tensor),), 0.125),
                torch.zeros(len(tensor), dtype=torch.int64),
                0,
                torch.qint8,
            )
        else:
            tensors[key] = torch.quantize_per_tensor(tensor, 0.125, 0, torch.qint8)
    for name in _ACTIVATIONS:
        tensors[f"{name}.scale"] = torch.tensor(0.125)
        tensors[f"{name}.zero_point"] = torch.tensor(0)
    return {
        **mixed_artifact._metadata(),
        "calibration": quantize_static._calibration_record(
            StaticCalibration("synthetic", 5, 3), _ordered_digest(_IDS)
        ),
        "source": {
            "checkpoint_sha256": None,
            "state_sha256": quantize_static._state_sha256(source.state_dict()),
            "fp32_payload_sha256": quantize_static._state_sha256(
                {
                    key: value
                    for key, value in source.state_dict().items()
                    if ".bias" in key
                }
            ),
        },
        "tensors": tensors,
    }


def test_restricted_loader_rejects_malformed_metadata_and_tensors(
    schema_payload, monkeypatch
):
    monkeypatch.setattr(mixed_artifact, "require_mixed_numerics", lambda: None)
    monkeypatch.setattr(mixed_artifact, "_restore_adapter", _unexpected)
    cases = (
        ((), "extra", None, "artifact fields"),
        ((), "format", "opensarship-eager-static-int8", "artifact format"),
        ((), "schema_version", True, "schema_version"),
        ((), "candidate", "L0-STATIC", "candidate"),
        ((), "architecture", "TraditionalCNN", "architecture"),
        ((), "architecture_config_sha256", "0" * 64, "architecture_config_sha256"),
        ((), "backend", "fbgemm", "backend"),
        ((), "torch_version", "0", "torch_version"),
        ((), "torch_git_version", "0", "torch_git_version"),
        ((), "onednn_version", "0", "onednn_version"),
        (("dynamic_module_versions",), "lstm", 0, "dynamic_module_versions"),
        (("observer_config", "activation"), "quant_max", 127, "observer_config"),
        (("calibration",), "tail_size", 3, "calibration record"),
        (("calibration",), "inventory_sha256", "invalid", "calibration record"),
        (("source",), "checkpoint_sha256", "invalid", "source provenance"),
        (("source",), "fp32_payload_sha256", "0" * 64, "FP32 payload differs"),
        (("tensors",), "packed", torch.zeros(1), "tensor keys"),
        (
            ("tensors",),
            "fc2.weight",
            torch.zeros(3, 128),
            "Invalid static tensor fc2.weight",
        ),
        (("tensors",), "fc2.bias", torch.zeros(4), "Invalid static tensor fc2.bias"),
        (
            ("tensors",),
            "fc2.bias",
            torch.zeros(3, device="meta"),
            "Invalid static tensor fc2.bias",
        ),
        (
            ("tensors",),
            "fc2.bias",
            torch.zeros(3, requires_grad=True),
            "Invalid static tensor fc2.bias",
        ),
        (("tensors",), "fc2.bias", torch.full((3,), float("nan")), "Nonfinite"),
        (("tensors",), "fc2.bias", torch.zeros(3), "FP32 payload differs"),
        (
            ("tensors",),
            "input_quant.scale",
            torch.tensor(float("inf")),
            "activation scale",
        ),
        (("tensors",), "conv3.zero_point", torch.tensor(256), "activation scale"),
        (("tensors",), "conv2.scale", torch.tensor([0.125]), "Invalid static tensor"),
        (
            ("tensors",),
            "lstm.weight_ih_l0",
            torch.quantize_per_tensor(torch.zeros(512, 4), 0.125, 1, torch.qint8),
            "quantization scale or zero point",
        ),
        (
            ("tensors",),
            "fc2.weight",
            torch.quantize_per_tensor(torch.zeros(3, 128), 0.1, 0, torch.qint8),
            "FP32 dynamic weight scale",
        ),
        (
            ("tensors",),
            "fc2.weight",
            torch.quantize_per_channel(
                torch.zeros(3, 128),
                torch.ones(3),
                torch.zeros(3, dtype=torch.int64),
                0,
                torch.qint8,
            ),
            "quantization scheme",
        ),
        (
            ("tensors",),
            "conv1.weight",
            torch.quantize_per_channel(
                torch.zeros(64, 1, 18, 18),
                torch.ones(1),
                torch.zeros(1, dtype=torch.int64),
                1,
                torch.qint8,
            ),
            "per-channel weight quantization",
        ),
        (
            ("tensors",),
            "conv1.weight",
            torch.quantize_per_channel(
                torch.zeros(64, 1, 18, 18),
                torch.ones(64),
                torch.ones(64, dtype=torch.int64),
                0,
                torch.qint8,
            ),
            "per-channel weight scales or zero points",
        ),
    )
    for keys, key, value, message in cases:
        payload = schema_payload.copy()
        record = payload
        for parent in keys:
            record[parent] = record[parent].copy()
            record = record[parent]
        record[key] = value
        archive = BytesIO()
        torch.save(payload, archive)
        archive.seek(0)
        with pytest.raises(ValueError, match=message):
            load_mixed_artifact(archive)

    archive = BytesIO()
    torch.save(
        {**schema_payload, "unexpected": StaticCalibration("synthetic", 5, 3)}, archive
    )
    archive.seek(0)
    with pytest.raises(ValueError, match="Cannot load restricted mixed INT8 artifact"):
        load_mixed_artifact(archive)


@pytest.mark.parametrize("gate", ["static", "dynamic"])
def test_mixed_numerical_failure_precedes_inputs_and_repacking(
    onednn, monkeypatch, gate
):
    if gate == "static":

        def fault(layer, inputs):
            actual = original(layer, inputs)
            codes = actual.int_repr()
            codes[0, 0] = 132
            return torch._make_per_tensor_quantized_tensor(
                codes, actual.q_scale(), actual.q_zero_point()
            )

        original = nnq.Linear.forward
        monkeypatch.setattr(nnq.Linear, "forward", fault)
        monkeypatch.setattr(dynamic_numerics, "require_dynamic_numerics", _unexpected)
    else:

        def fault(layer, inputs):
            return original(layer, inputs) + 1

        # Isolate the dynamic fault even on a host that fails the static oracle.
        monkeypatch.setattr(static_numerics, "require_static_numerics", lambda: None)
        original = DynamicLinear.forward
        monkeypatch.setattr(DynamicLinear, "forward", fault)

    class Untouched:
        __iter__ = __fspath__ = _unexpected

    monkeypatch.setattr(quantize_mixed, "_validated_source_state", _unexpected)
    monkeypatch.setattr(mixed_artifact, "_restore_adapter", _unexpected)
    monkeypatch.setattr(torch, "load", _unexpected)
    message = f"{gate.capitalize()} INT8 numerical compatibility preflight failed"
    rng = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match=message):
        quantize_mixed_model(
            None, Untouched(), calibration=StaticCalibration("synthetic", 1, 1)
        )
    with pytest.raises(RuntimeError, match=message):
        load_mixed_artifact(Untouched())
    assert torch.equal(torch.random.get_rng_state(), rng)
