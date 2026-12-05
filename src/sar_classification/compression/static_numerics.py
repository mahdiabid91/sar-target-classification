"""Independent arithmetic checks for the oneDNN eager static INT8 path."""

import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.nn.intrinsic import quantized as nniq
from torch.nn import functional as F

STATIC_BACKEND = "onednn"
_INPUT_SCALE = 1 / 8
_INPUT_ZERO = 113
_OUTPUT_ZERO = 137


def require_static_backend():
    if (
        STATIC_BACKEND not in torch.backends.quantized.supported_engines
        or not torch.backends.mkldnn.is_available()
    ):
        raise ValueError("Static INT8 requires the oneDNN CPU backend")
    if torch.backends.quantized.engine != STATIC_BACKEND:
        raise ValueError("Static INT8 requires the active quantization engine 'onednn'")


def _activate(codes):
    values = (codes.float() - _INPUT_ZERO) * _INPUT_SCALE
    inputs = torch.quantize_per_tensor(values, _INPUT_SCALE, _INPUT_ZERO, torch.quint8)
    torch.testing.assert_close(inputs.int_repr(), codes.to(torch.uint8), atol=0, rtol=0)
    return inputs


def _parameters(codes, output_scale):
    channels = codes.size(0)
    scales = torch.tensor([1 / 16, 1 / 8, 1 / 4], dtype=torch.float64)
    scales = scales[torch.arange(channels) % 3]
    shape = (channels,) + (1,) * (codes.ndim - 1)
    weights = torch.quantize_per_channel(
        (codes * scales.reshape(shape)).float(),
        scales,
        torch.zeros(channels, dtype=torch.int64),
        0,
        torch.qint8,
    )
    torch.testing.assert_close(weights.int_repr(), codes.to(torch.int8), atol=0, rtol=0)
    # On the fractional lattice the odd bias numerator excludes half-code ties.
    bias_unit = output_scale if output_scale == 1 / 128 else 1 / 256
    bias = (2 * (torch.arange(channels) % 7) - 5).float() * bias_unit
    bias[-1] = -3 * bias_unit
    bias[-2] = 9 * bias_unit
    return weights, scales, bias


def _requantize(accumulated, scales, bias, output_scale, relu):
    # All products and sums in these fixtures fit in the FP32 significand when
    # expressed on their common power-of-two lattice, including the offset.
    shape = (1, scales.numel()) + (1,) * (accumulated.ndim - 2)
    values = accumulated * (_INPUT_SCALE * scales.reshape(shape))
    values = values + bias.reshape(shape)
    if relu:
        values = values.clamp_min(0)
    return (values / output_scale).round().add(_OUTPUT_ZERO).clamp(0, 255)


def _check_output(actual, expected, scale):
    if (
        actual.dtype != torch.quint8
        or actual.qscheme() != torch.per_tensor_affine
        or actual.q_scale() != scale
        or actual.q_zero_point() != _OUTPUT_ZERO
    ):
        raise AssertionError("Unexpected static activation dtype or qparams")
    torch.testing.assert_close(
        actual.int_repr(), expected.to(torch.uint8), atol=0, rtol=0
    )
    torch.testing.assert_close(
        actual.dequantize(), (expected.float() - _OUTPUT_ZERO) * scale, atol=0, rtol=0
    )


def _check_convolution(
    *,
    in_channels=2,
    out_channels=5,
    size=8,
    kernel=4,
    relu=True,
    channels_last=False,
    output_scale=1 / 128,
):
    shape = (2, in_channels, size, size)
    codes = (torch.arange(torch.Size(shape).numel()).reshape(shape) * 73 + 19) % 256
    if channels_last:
        codes = codes.contiguous(memory_format=torch.channels_last)
    inputs = _activate(codes)
    padding = kernel // 2
    weights = torch.zeros(
        (out_channels, in_channels, kernel, kernel), dtype=torch.int64
    )
    # Integer cross-correlation with three nonzero taps per row. Padded
    # activation codes represent real zero, so center first and pad with 0.
    centered = F.pad(codes - _INPUT_ZERO, (padding,) * 4)
    extent = size + 2 * padding - kernel + 1
    accum = torch.zeros((2, out_channels, extent, extent), dtype=torch.int64)
    for row in range(out_channels - 2):
        for tap, (y, x) in enumerate(((0, 0), (padding, 1), (kernel - 1, kernel - 1))):
            column = (row + tap) % in_channels
            code = (23, -11, 5)[tap] * (1 if row % 2 == 0 else -1)
            weights[row, column, y, x] = code
            accum[:, row] += centered[:, column, y : y + extent, x : x + extent] * code

    weight, scales, bias = _parameters(weights, output_scale)
    layer_type = nniq.ConvReLU2d if relu else nnq.Conv2d
    layer = layer_type(in_channels, out_channels, kernel, padding=padding)
    layer.set_weight_bias(weight, bias)
    layer.scale, layer.zero_point = output_scale, _OUTPUT_ZERO
    actual = layer(inputs)
    expected = _requantize(accum, scales, bias, output_scale, relu)
    _check_output(actual, expected, output_scale)
    assert (expected == 255).any()
    if not relu:
        assert (expected == 0).any()
    pooled = expected.unfold(2, 4, 4).unfold(3, 4, 4).amax(dim=(-1, -2))
    _check_output(nn.MaxPool2d(4, stride=4)(actual), pooled, output_scale)


def _check_linears(
    *, in_features=8, out_features=5, batch_size=3, output_scale=1 / 128
):
    codes = (
        torch.arange(batch_size * in_features).reshape(batch_size, in_features) * 73
        + 19
    ) % 256
    # High unsigned codes with opposing high signed pairs exercise partial-sum
    # saturation. The first true dot product nearly cancels, the next two clip.
    codes[:3, :4] = torch.tensor(
        [[255, 254, 254, 255], [255, 255, 0, 0], [0, 0, 255, 255]]
    )
    inputs = _activate(codes)
    weights = torch.zeros((out_features, in_features), dtype=torch.int64)
    for row in range(out_features - 2):
        weights[row, row % in_features] = 23
        weights[row, (row + 1) % in_features] = -11
        weights[row, (row + 3) % in_features] = 5
    weights[0, :4] = torch.tensor([127, 126, -127, -126])
    weight, scales, bias = _parameters(weights, output_scale)
    accum = (codes - _INPUT_ZERO) @ weights.T

    for layer_type, relu in ((nnq.Linear, False), (nniq.LinearReLU, True)):
        layer = layer_type(in_features, out_features)
        layer.set_weight_bias(weight, bias)
        layer.scale, layer.zero_point = output_scale, _OUTPUT_ZERO
        expected = _requantize(accum, scales, bias, output_scale, relu)
        _check_output(layer(inputs), expected, output_scale)
        assert (expected == 255).any()
        if not relu:
            assert (expected == 0).any()


def require_static_numerics():
    """Run the static oneDNN gate at the caller's current CPU thread settings."""
    require_static_backend()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode():
        for name, check in (
            ("fused convolution and pooling", _check_convolution),
            ("static Linear and fused Linear–ReLU", _check_linears),
        ):
            try:
                check()
            except (AssertionError, RuntimeError) as error:
                raise RuntimeError(
                    f"Static INT8 numerical compatibility preflight failed for oneDNN "
                    f"({name}). Verify the installed PyTorch/oneDNN CPU build.\n{error}"
                ) from error
