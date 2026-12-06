"""Verify the registered L0 operators and same-batch CPU logits."""

from contextlib import ExitStack

import torch
from torch import nn

from .._campaign_artifacts import record_sha256
from ..training.corrected_artifacts import require
from .dynamic_pilot import logits_forward, trace_operators
from .quantize_dynamic import _dynamic_layer_tensors
from .quantize_mixed import _DYNAMIC_HEAD, MIXED_CANDIDATE
from .quantize_static import _CONVS, _TRUNK_TYPES
from .static_pilot import _check_logits
from .static_pilot_inputs import fp32_sha256

WEIGHT_ELEMENTS = {
    "L0-FP32": 0,
    "L0-DYN-LIN": 2_097_536,
    "L0-DYN-BOTH": 2_165_120,
    "L0-STATIC": 4_002_048,
    MIXED_CANDIDATE: 6_167_168,
}
STANDALONE_SLICES = ((0, 1), (0, 8), (0, 32))
MIXED_SLICES = ((0, 1), (0, 7), (0, 8), (512, 26), (0, 32))


def _static(candidate):
    return candidate in ("L0-STATIC", MIXED_CANDIDATE)


def _targets(candidate):
    targets = dict(_TRUNK_TYPES) if _static(candidate) else {}
    if candidate == "L0-DYN-LIN":
        targets.update({name: _DYNAMIC_HEAD[name] for name in ("fc1", "fc2")})
    elif candidate in ("L0-DYN-BOTH", MIXED_CANDIDATE):
        targets.update(_DYNAMIC_HEAD)
    return targets


def operator_counts(trace):
    return {
        "fp32_convolutions": trace.get("aten::conv2d", 0),
        "fused_int8_convolutions": trace.get("quantized::conv2d_relu", 0),
        "int8_pools": trace.get("quantized::max_pool2d", 0)
        + trace.get("aten::quantized_max_pool2d", 0),
        "fp32_lstm": trace.get("aten::lstm", 0),
        "dynamic_int8_lstm": trace.get("aten::quantized_lstm", 0),
        "dynamic_int8_linears": trace.get("quantized::linear_dynamic", 0),
        "static_int8_linears": trace.get("quantized::linear", 0)
        + trace.get("quantized::linear_relu", 0),
    }


def expected_counts(candidate):
    targets = _targets(candidate)
    return {
        "fp32_convolutions": 0 if _static(candidate) else 3,
        "fused_int8_convolutions": 3 if _static(candidate) else 0,
        "int8_pools": 3 if _static(candidate) else 0,
        "fp32_lstm": int("lstm" not in targets),
        "dynamic_int8_lstm": int("lstm" in targets),
        "dynamic_int8_linears": sum(name in targets for name in ("fc1", "fc2")),
        "static_int8_linears": 0,
    }


def slice_record(rows, start, size):
    return {
        "start_index": start,
        "batch_size": size,
        "ordered_rows_sha256": record_sha256(rows[start : start + size]),
    }


def _weight_elements(model, candidate):
    targets = _targets(candidate)
    types = dict.fromkeys(_CONVS, nn.Conv2d) | {
        "lstm": nn.LSTM,
        "fc1": nn.Linear,
        "fc2": nn.Linear,
    }
    count = 0
    for name, kind in (types | targets).items():
        layer = getattr(model, name)
        require(type(layer) is kind, f"Unexpected {candidate} module type at {name}")
        if name in targets:
            weights = (
                [layer.weight()]
                if name in _CONVS
                else [
                    tensor
                    for key, tensor in _dynamic_layer_tensors(layer, name).items()
                    if key.startswith("weight")
                ]
            )
            require(
                all(tensor.dtype == torch.qint8 for tensor in weights),
                f"Expected qint8 weights at {name}",
            )
            count += sum(tensor.numel() for tensor in weights)
    require(count == WEIGHT_ELEMENTS[candidate], f"Wrong {candidate} weight coverage")
    return count


def _checked_forward(forward, deployed, candidate, images, states, *, trace=False):
    static = _static(candidate)
    batch = len(images)
    observed = {}

    def capture(name):
        def hook(_module, args, output):
            observed.setdefault(name, []).append((args, output))

        return hook

    names = (*_CONVS, "maxpool", "lstm", "fc1", "fc2")
    if static:
        names += ("input_quant", "trunk_dequant")
    with ExitStack() as stack:
        for name in names:
            stack.enter_context(
                getattr(deployed, name).register_forward_hook(capture(name))
            )
        if trace:
            logits, operators = trace_operators(forward, images, include_pool=True)
        else:
            logits, operators = forward(images), None
    _check_logits(logits, batch)
    require(
        all(
            len(observed.get(name, ())) == (3 if name == "maxpool" else 1)
            for name in names
        ),
        f"Unexpected {candidate} forward call counts",
    )
    trunk_dtype = torch.quint8 if static else torch.float32
    for name in (*_CONVS, "maxpool"):
        require(
            all(
                args[0].dtype == output.dtype == trunk_dtype
                for args, output in observed[name]
            ),
            f"Wrong {candidate} trunk dtype at {name}",
        )
    if static:
        (raw,), quantized = observed["input_quant"][0]
        (pooled,), trunk = observed["trunk_dequant"][0]
        require(
            raw is images
            and raw.dtype == torch.float32
            and quantized.dtype == torch.quint8
            and pooled is observed["maxpool"][-1][1]
            and trunk.dtype == torch.float32
            and torch.equal(pooled.dequantize(), trunk),
            f"Wrong {candidate} quantize/dequantize boundary",
        )
    else:
        trunk = observed["maxpool"][-1][1]

    (sequence, state), (recurrent_output, _) = observed["lstm"][0]
    require(
        trunk.shape == (batch, 128, 2, 2)
        and sequence.dtype == recurrent_output.dtype == torch.float32
        and sequence.shape == (batch, 128, 4)
        and torch.equal(sequence, trunk.reshape(batch, 128, 4))
        and recurrent_output.shape == (batch, 128, 128),
        f"Wrong {candidate} FP32 recurrent boundary or sequence axes",
    )
    require(len(state) == 2, f"Expected hidden and cell states for {candidate}")
    for tensor in state:
        require(
            tensor.dtype == torch.float32
            and tensor.device.type == "cpu"
            and tensor.shape == (1, batch, 128)
            and not torch.count_nonzero(tensor).item()
            and tensor.data_ptr() not in states,
            f"Expected fresh FP32 zero states for {candidate}",
        )
        # Retain the allocations across invocations so their addresses cannot be recycled.
        states[tensor.data_ptr()] = tensor
    (dense,), hidden = observed["fc1"][0]
    (classifier,), result = observed["fc2"][0]
    require(
        all(tensor.dtype == torch.float32 for tensor in (dense, hidden, classifier))
        and dense.shape == (batch, 16_384)
        and hidden.shape == classifier.shape == (batch, 128)
        and torch.equal(dense, recurrent_output.reshape(batch, 16_384))
        and torch.equal(classifier, hidden.relu())
        and result is logits,
        f"Wrong {candidate} FP32 dense boundary",
    )
    return logits, operators


@torch.inference_mode()
def smoke(candidate, deployed, fitting, *, converted=None):
    """Inspect fitting forwards and compare each batch only with itself."""
    mixed = candidate == MIXED_CANDIDATE
    slices = MIXED_SLICES if mixed else STANDALONE_SLICES
    adapter = getattr(deployed, "model", deployed)
    count = _weight_elements(adapter, candidate)
    forward = logits_forward(deployed)
    states, checks = {}, []
    comparison = None if converted is None else logits_forward(converted)
    for index, (start, size) in enumerate(slices):
        batch = fitting.images[start : start + size]
        logits, observed = _checked_forward(
            forward, adapter, candidate, batch, states, trace=index == 0
        )
        if index == 0:
            operators = operator_counts(observed)
            require(
                operators == expected_counts(candidate),
                f"Unexpected {candidate} operators: {observed}",
            )
        if comparison is not None:
            original, _ = _checked_forward(
                comparison, converted.model, candidate, batch, states
            )
            require(
                torch.equal(logits.view(torch.int32), original.view(torch.int32)),
                f"{candidate} restricted reload changed logits at B={size}",
            )
        checks.append(
            {
                **slice_record(fitting.record["rows"], start, size),
                "fp32_logits_sha256": fp32_sha256(logits),
            }
        )
    repeated, _ = _checked_forward(
        forward, adapter, candidate, fitting.images[:1], states
    )
    repeat_digest = fp32_sha256(repeated)
    require(
        repeat_digest == checks[0]["fp32_logits_sha256"],
        f"{candidate} smoke repeat changed logits",
    )
    return {
        "finite_fp32_logits": True,
        "weights_only": True,
        "converted_vs_reloaded_bit_exact": comparison is not None,
        "trace_batch_size": 1,
        "operator_counts": operators,
        "int8_weight_elements": count,
        "fp32_boundaries_and_sequence_axes": True,
        "fresh_zero_states": True,
        "checks": checks,
        "repeated_first_fp32_logits_sha256": repeat_digest,
    }
