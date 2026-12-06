"""Registered OpenSARShip eager static INT8 models and ordered calibration."""

import re
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.nn.intrinsic import quantized as nniq
from torch.ao.quantization import (
    DeQuantStub,
    HistogramObserver,
    PerChannelMinMaxObserver,
    QConfig,
    QuantStub,
    convert,
    fuse_modules,
    prepare,
)

from .quantize_dynamic import (
    _C2,
    _L0,
    _MODULE_ATTRIBUTES,
    _reference,
    _validate_architecture,
    _validate_tensors,
)
from .static_numerics import require_static_backend, require_static_numerics

_CONVS = ("conv1", "conv2", "conv3")
_CONV_FUSIONS = (("conv1", "relu1"), ("conv2", "relu2"), ("conv3", "relu3"))
_C2_FUSIONS = _CONV_FUSIONS + (("fc1", "relu4"), ("fc2", "relu5"))
_TRUNK_TYPES = dict.fromkeys(_CONVS, nniq.ConvReLU2d)
_C2_TYPES = {
    **_TRUNK_TYPES,
    "fc1": nniq.LinearReLU,
    "fc2": nniq.LinearReLU,
    "fc3": nnq.Linear,
}
_C2_ACTIVATIONS = ("input_quant", *_CONVS, "head_quant", "fc1", "fc2", "fc3")
_L0_ACTIVATIONS = ("input_quant", *_CONVS)
_STRATEGY_A = "strategy-a-fitting"
_EPS = torch.finfo(torch.float32).eps
_MAX_ACTIVATION_SCALE = torch.finfo(torch.float32).max / 255
_MAX_WEIGHT_SCALE = torch.finfo(torch.float32).max / 128

_OBSERVER_CONFIG = {
    "activation": {
        "type": "HistogramObserver",
        "dtype": "quint8",
        "qscheme": "per_tensor_affine",
        "quant_min": 0,
        "quant_max": 255,
        "reduce_range": False,
        "eps": _EPS,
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
        "eps": _EPS,
        "ch_axis": 0,
        "is_dynamic": False,
    },
}


def _activation_observer():
    return HistogramObserver(
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
        quant_min=0,
        quant_max=255,
        reduce_range=False,
        eps=_EPS,
        bins=2048,
        is_dynamic=False,
        factory_kwargs={"device": "cpu", "dtype": torch.float32},
    )


def _weight_observer():
    return PerChannelMinMaxObserver(
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        quant_min=-128,
        quant_max=127,
        reduce_range=False,
        eps=_EPS,
        ch_axis=0,
        is_dynamic=False,
        factory_kwargs={"device": "cpu", "dtype": torch.float32},
    )


_QCONFIG = QConfig(activation=_activation_observer, weight=_weight_observer)


def _validate_observer(observer, expected_type, role):
    message = f"Static INT8 {role} observer does not match the approved settings"
    if type(observer) is not expected_type:
        raise ValueError(message)
    settings = _OBSERVER_CONFIG[role]
    actual = {
        "type": type(observer).__name__,
        "dtype": str(observer.dtype).removeprefix("torch."),
        "qscheme": str(observer.qscheme).removeprefix("torch."),
        "eps": observer.eps.item(),
    }
    actual.update(
        {key: getattr(observer, key) for key in settings.keys() - actual.keys()}
    )
    if any(
        type(actual[key]) is not type(value) or actual[key] != value
        for key, value in settings.items()
    ):
        raise ValueError(message)


def _is_sha256(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def ordered_calibration_sha256(sample_ids):
    """Hash unique ordered UTF-8 sample IDs with uint64 big-endian byte lengths."""
    digest = sha256()
    seen = set()
    for sample_id in sample_ids:
        if type(sample_id) is not str or not sample_id.strip():
            raise ValueError("Calibration sample IDs must be nonempty strings")
        if sample_id in seen:
            raise ValueError(f"Duplicate calibration sample ID {sample_id!r}")
        seen.add(sample_id)
        try:
            encoded = sample_id.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Calibration sample IDs must be valid UTF-8") from error
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    if not seen:
        raise ValueError("Expected at least one calibration sample ID")
    return digest.hexdigest()


@dataclass(frozen=True)
class StaticCalibration:
    """Declare one ordered pass of CPU FP32 calibration image batches."""

    identity: str
    sample_count: int
    batch_size: int
    expected_inventory_sha256: str | None = None

    def __post_init__(self):
        if type(self.identity) is not str or not self.identity.strip():
            raise ValueError("Expected a nonempty calibration identity")
        for name in ("sample_count", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Invalid calibration {name}")
        expected = self.expected_inventory_sha256
        if expected is not None and not _is_sha256(expected):
            raise ValueError("Invalid expected calibration inventory SHA-256")
        if self.identity == _STRATEGY_A and (
            self.sample_count != 538 or self.batch_size != 32 or expected is None
        ):
            raise ValueError(
                "Strategy A requires 538 fitting samples, batch size 32 and an inventory hash"
            )

    @classmethod
    def strategy_a(cls, ordered_inventory_sha256: str):
        """Bind the future pilot to the digest computed from its ordered manifest."""
        return cls(_STRATEGY_A, 538, 32, ordered_inventory_sha256)

    @property
    def preprocessing(self):
        if self.identity == _STRATEGY_A:
            return "opensarship-channel1-historical-crop-normalize-0.5-no-augmentation"
        return "synthetic-cpu-fp32"

    @property
    def batch_count(self):
        return (self.sample_count + self.batch_size - 1) // self.batch_size

    @property
    def tail_size(self):
        return (self.sample_count - 1) % self.batch_size + 1


class _StaticTrunk(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.input_quant = QuantStub()
        self.conv1, self.conv2, self.conv3 = source.conv1, source.conv2, source.conv3
        self.relu1, self.relu2, self.relu3 = nn.ReLU(), nn.ReLU(), nn.ReLU()
        self.maxpool = source.maxpool
        self.trunk_dequant = DeQuantStub()

    def features(self, images):
        features = self.input_quant(images)
        features = self.maxpool(self.relu1(self.conv1(features)))
        features = self.maxpool(self.relu2(self.conv2(features)))
        features = self.maxpool(self.relu3(self.conv3(features)))
        return self.trunk_dequant(features)


class _StaticC2(_StaticTrunk):
    def __init__(self, source):
        super().__init__(source)
        self.head_quant = QuantStub()
        self.fc1, self.fc2, self.fc3 = source.fc1, source.fc2, source.fc3
        self.relu4, self.relu5 = nn.ReLU(), nn.ReLU()
        self.logits_dequant = DeQuantStub()

    def forward(self, images):
        features = self.head_quant(self.features(images).flatten(start_dim=1))
        features = self.relu4(self.fc1(features))
        features = self.relu5(self.fc2(features))
        return self.logits_dequant(self.fc3(features))


class _StaticL0(_StaticTrunk):
    def __init__(self, source):
        super().__init__(source)
        self.lstm, self.dropout = source.lstm, source.dropout
        self.fc1, self.fc2, self.relu = source.fc1, source.fc2, source.relu

    def forward(self, images):
        batch_size = images.size(0)
        sequence = self.features(images).reshape(batch_size, 128, 4)
        shape = (1, batch_size, 128)
        state = (sequence.new_zeros(shape), sequence.new_zeros(shape))
        sequence, _ = self.lstm(sequence, state)
        features = self.dropout(sequence).reshape(batch_size, -1)
        features = self.dropout(self.relu(self.fc1(features)))
        return self.fc2(features)


_CANDIDATES = {
    "C2-STATIC": (_C2, _StaticC2, _C2_TYPES, _C2_FUSIONS, _C2_ACTIVATIONS),
    "L0-STATIC": (_L0, _StaticL0, _TRUNK_TYPES, _CONV_FUSIONS, _L0_ACTIVATIONS),
}


def _candidate_spec(candidate):
    if type(candidate) is not str or candidate not in _CANDIDATES:
        raise ValueError(f"Unknown static INT8 candidate: {candidate!r}")
    return _CANDIDATES[candidate]


def _validate_images(images):
    if (
        not isinstance(images, torch.Tensor)
        or images.device.type != "cpu"
        or images.dtype != torch.float32
        or images.layout != torch.strided
        or images.ndim != 4
        or images.shape[0] == 0
        or images.shape[1:] != (1, 128, 128)
    ):
        raise ValueError(
            "Static INT8 requires CPU FP32 images with shape (B, 1, 128, 128), B >= 1"
        )


class StaticInt8Model(nn.Module):
    """CPU logits interface for a calibrated or restored static candidate."""

    def __init__(self, model, candidate, calibration, source, activation_qparams):
        super().__init__()
        self.model = model
        self.candidate = candidate
        self._calibration = deepcopy(calibration)
        self._source = dict(source)
        self._activation_qparams = dict(activation_qparams)
        self.eval()

    @property
    def calibration(self):
        return deepcopy(self._calibration)

    @property
    def source(self):
        return dict(self._source)

    @property
    def activation_qparams(self):
        """Return the frozen output (scale, zero point) for each quantization site."""
        return dict(self._activation_qparams)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        require_static_backend()
        if self.training:
            raise ValueError("Static INT8 requires evaluation mode")
        _validate_images(images)
        with torch.autocast(device_type="cpu", enabled=False):
            return self.model(images)


def _state_sha256(state):
    digest = sha256()
    for name in sorted(state):
        tensor = state[name].detach().contiguous().numpy().astype("<f4", copy=False)
        digest.update(f"{name}:{tensor.shape}\n".encode("ascii"))
        digest.update(memoryview(tensor).cast("B"))
    return digest.hexdigest()


def _fp32_payload_sha256(state, targets):
    weight_prefixes = tuple(f"{layer}.weight" for layer in targets)
    return _state_sha256(
        {
            name: tensor
            for name, tensor in state.items()
            if not name.startswith(weight_prefixes)
            and not name.endswith((".scale", ".zero_point"))
        }
    )


def _calibration_record(recipe, inventory_sha256):
    return {
        "identity": recipe.identity,
        "preprocessing": recipe.preprocessing,
        "inventory_sha256": inventory_sha256,
        "expected_inventory_sha256": recipe.expected_inventory_sha256,
        "sample_count": recipe.sample_count,
        "batch_size": recipe.batch_size,
        "batch_count": recipe.batch_count,
        "tail_size": recipe.tail_size,
    }


def _check_finite_activation(_observer, inputs):
    if not all(torch.isfinite(bound).item() for bound in torch.aminmax(inputs[0])):
        raise ValueError("Nonfinite calibration activation")


def _calibrate(
    adapter,
    source,
    batches,
    recipe,
    targets,
    fusions,
    activation_names,
    *,
    trunk_only=False,
):
    sample_ids = []
    observers = {}
    for batch_index, batch in enumerate(batches):
        if batch_index >= recipe.batch_count:
            raise ValueError("Too many calibration batches")
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError(
                "Each calibration batch must contain images and ordered sample IDs"
            )
        images, ids = batch
        _validate_images(images)
        expected = (
            recipe.tail_size
            if batch_index == recipe.batch_count - 1
            else recipe.batch_size
        )
        if (
            images.shape[0] != expected
            or not isinstance(ids, (tuple, list))
            or len(ids) != expected
        ):
            raise ValueError(
                f"Calibration batch {batch_index + 1} requires {expected} images and sample IDs"
            )
        if not torch.isfinite(images).all().item():
            raise ValueError("Nonfinite calibration images")
        if batch_index == 0:
            reference = source(images[:1])
            if isinstance(reference, tuple):
                reference = reference[0]
            torch.testing.assert_close(
                adapter(images[:1]),
                reference,
                atol=0,
                rtol=0,
                msg=lambda error: (
                    f"Static adapter differs from stock FP32 logits.\n{error}"
                ),
            )
            observers = _prepare(adapter, targets, fusions, activation_names)
        observed = adapter.features(images) if trunk_only else adapter(images)
        if not torch.isfinite(observed).all().item():
            raise ValueError(
                "Nonfinite calibration features"
                if trunk_only
                else "Nonfinite calibration logits"
            )
        sample_ids.extend(ids)

    if len(sample_ids) != recipe.sample_count:
        raise ValueError(
            f"Expected {recipe.sample_count} calibration samples, got {len(sample_ids)}"
        )
    digest = ordered_calibration_sha256(sample_ids)
    if (
        recipe.expected_inventory_sha256 is not None
        and digest != recipe.expected_inventory_sha256
    ):
        raise ValueError(
            "Calibration inventory SHA-256 does not match the declared order"
        )
    qparams = {}
    for name, observer in observers.items():
        if (
            not torch.isfinite(observer.min_val).item()
            or not torch.isfinite(observer.max_val).item()
            or not torch.isfinite(observer.histogram).all().item()
            or observer.histogram.sum().item() <= 0
        ):
            raise ValueError(
                f"Uninitialized or invalid calibration observer for {name}"
            )
        scale, zero_point = observer.calculate_qparams()
        pair = (scale.item(), zero_point.item())
        _validate_activation_pair(name, *pair)
        qparams[name] = pair
    return _calibration_record(recipe, digest), qparams


def _prepare(adapter, targets, fusions, activation_names):
    fuse_modules(adapter, [list(pair) for pair in fusions], inplace=True)
    for name, layer in adapter.named_children():
        if name in activation_names or type(layer) is DeQuantStub:
            layer.qconfig = _QCONFIG
    prepare(adapter, inplace=True)
    observers = {}
    for name, layer in adapter.named_children():
        if name in activation_names:
            observer = layer.activation_post_process
            _validate_observer(observer, HistogramObserver, "activation")
            observer.register_forward_pre_hook(_check_finite_activation)
            observers[name] = observer
            if name in targets:
                _validate_observer(
                    layer.qconfig.weight(), PerChannelMinMaxObserver, "weight"
                )
        elif hasattr(layer, "activation_post_process"):
            raise ValueError(f"Unexpected static observer for {name}")
    if observers.keys() != set(activation_names):
        raise ValueError("Missing registered static activation observers")
    return observers


def _validate_activation_pair(name, scale, zero_point):
    if not (
        type(scale) is float
        and _EPS <= scale <= _MAX_ACTIVATION_SCALE
        and type(zero_point) is int
        and 0 <= zero_point <= 255
    ):
        raise ValueError(f"Invalid activation scale or zero point for {name}")


def _layer_qparams(layer):
    if type(layer) is nnq.Quantize:
        if (
            layer.scale.shape != (1,)
            or layer.scale.dtype != torch.float32
            or layer.scale.device.type != "cpu"
            or layer.zero_point.shape != (1,)
            or layer.zero_point.dtype != torch.int64
            or layer.zero_point.device.type != "cpu"
        ):
            raise ValueError("Invalid activation quantizer buffers")
        return layer.scale.item(), layer.zero_point.item()
    return layer.scale, layer.zero_point


def _validate_weight(weight, source_shape, name):
    if (
        weight.shape != source_shape
        or weight.dtype != torch.qint8
        or weight.device.type != "cpu"
        or weight.layout != torch.strided
        or weight.qscheme() != torch.per_channel_affine
        or weight.q_per_channel_axis() != 0
    ):
        raise ValueError(f"Invalid per-channel weight quantization for {name}")
    scales, zeros = weight.q_per_channel_scales(), weight.q_per_channel_zero_points()
    if (
        scales.shape != (source_shape[0],)
        or zeros.shape != scales.shape
        or scales.dtype != torch.float64
        or zeros.dtype != torch.int64
        or scales.device.type != "cpu"
        or zeros.device.type != "cpu"
        or not ((scales >= _EPS) & (scales <= _MAX_WEIGHT_SCALE)).all().item()
        or not torch.equal(scales.float().double(), scales)
        or torch.count_nonzero(zeros).item() != 0
    ):
        raise ValueError(f"Invalid per-channel weight scales or zero points for {name}")


def _verify_converted_weights(model, source_state, targets):
    for name in targets:
        layer = getattr(model, name)
        weight, bias = layer.weight(), layer.bias()
        source = source_state[f"{name}.weight"]
        _validate_weight(weight, source.shape, name)
        source = source.flatten(1)
        # Symmetric [-128, 127] uses (127 - (-128)) / 2, with FP32 eps.
        scales = (source.abs().amax(dim=1) / 127.5).clamp_min(_EPS).double()
        # The eager CPU quantizer rounds after multiplying by a FP32 reciprocal.
        inverse = scales.reciprocal().float()
        codes = (source * inverse[:, None]).round().clamp(-128, 127).to(torch.int8)
        if not torch.equal(weight.q_per_channel_scales(), scales):
            raise ValueError(
                f"Converted weight scales disagree with the FP32 source for {name}"
            )
        if not torch.equal(weight.int_repr().flatten(1), codes):
            raise ValueError(
                f"Converted weight codes disagree with the FP32 source for {name}"
            )
        if bias.dtype != torch.float32 or not torch.equal(
            bias, source_state[f"{name}.bias"]
        ):
            raise ValueError(
                f"Converted bias disagrees with the FP32 source for {name}"
            )


def _validate_converted(adapter, expected, targets):
    layers = dict(adapter.named_children())
    if (
        type(adapter) is not type(expected)
        or layers.keys() != dict(expected.named_children()).keys()
    ):
        raise ValueError("Model layers do not match the registered static architecture")
    for name, reference in expected.named_children():
        layer = layers[name]
        ref_type = type(reference)
        layer_type = targets.get(name, ref_type)
        attributes = _MODULE_ATTRIBUTES.get(ref_type, ())
        if layer_type is nn.LSTM:
            attributes += ("proj_size",)
        if ref_type is QuantStub:
            layer_type = nnq.Quantize
        elif ref_type is DeQuantStub:
            layer_type = nnq.DeQuantize
        elif name.startswith("relu") and name != "relu":
            layer_type, attributes = nn.Identity, ()
        if (
            type(layer) is not layer_type
            or layer.training
            or any(
                getattr(layer, attr) != getattr(reference, attr) for attr in attributes
            )
            or (layer_type is nnq.Quantize and layer.dtype != torch.quint8)
        ):
            raise ValueError(
                f"Layer {name} does not match the registered static architecture"
            )


def _validate_calibration_request(calibration, source_checkpoint_sha256):
    if type(calibration) is not StaticCalibration:
        raise ValueError("Expected a StaticCalibration recipe")
    if (
        source_checkpoint_sha256 is not None or calibration.identity == _STRATEGY_A
    ) and not _is_sha256(source_checkpoint_sha256):
        raise ValueError("Expected the source checkpoint SHA-256")


def _validated_source_state(model, reference):
    _validate_architecture(model, reference, ())
    source_state = dict(model.state_dict())
    _validate_tensors(source_state, reference, ())
    if any(hasattr(layer, "qconfig") for layer in model.modules()):
        raise ValueError("Expected an FP32 model without a preassigned qconfig")
    return source_state


def _check_activation_qparams(adapter, qparams, operation):
    for name, pair in qparams.items():
        if _layer_qparams(getattr(adapter, name)) != pair:
            raise ValueError(
                f"{operation} changed frozen activation qparams for {name}"
            )


def _convert_static_layers(adapter, qparams):
    require_static_backend()
    convert(adapter, inplace=True)
    # Eager conversion can create modules with the default training flag.
    adapter.eval()
    for name in qparams:
        layer = getattr(adapter, name)
        if type(layer) is nnq.Quantize:
            layer.scale = layer.scale.float()
    _check_activation_qparams(adapter, qparams, "Conversion")


def quantize_static_model(
    model: nn.Module,
    candidate: str,
    batches,
    *,
    calibration: StaticCalibration,
    source_checkpoint_sha256: str | None = None,
) -> StaticInt8Model:
    """Verify FP32 parity, observe one ordered pass and convert on active oneDNN.

    Each item in batches is (images, sample_ids). The caller supplies processed
    CPU FP32 images and the corresponding ordered sample identifiers.
    """
    config, adapter_type, targets, fusions, activation_names = _candidate_spec(
        candidate
    )
    _validate_calibration_request(calibration, source_checkpoint_sha256)
    require_static_numerics()
    reference = _reference(config)
    source_state = _validated_source_state(model, reference)

    with (
        torch.random.fork_rng(devices=[]),
        torch.device("cpu"),
        torch.no_grad(),
        torch.autocast(device_type="cpu", enabled=False),
    ):
        source = deepcopy(model).eval()
        adapter = adapter_type(source).eval()
        record, qparams = _calibrate(
            adapter, source, batches, calibration, targets, fusions, activation_names
        )
        _convert_static_layers(adapter, qparams)
        _validate_converted(adapter, adapter_type(reference), targets)
        _verify_converted_weights(adapter, source_state, targets)
        float_params = dict(adapter.named_parameters())
        expected_float_names = {
            name for name in source_state if name.split(".", 1)[0] not in targets
        }
        if float_params.keys() != expected_float_names:
            raise ValueError("Conversion changed the registered FP32 parameter keys")
        for name, param in float_params.items():
            if param.dtype != torch.float32 or not torch.equal(
                param, source_state[name]
            ):
                raise ValueError(f"Conversion changed FP32 parameter {name}")
        provenance = {
            "state_sha256": _state_sha256(source_state),
            "checkpoint_sha256": source_checkpoint_sha256,
            "fp32_payload_sha256": _fp32_payload_sha256(source_state, targets),
        }
    return StaticInt8Model(adapter, candidate, record, provenance, qparams)
