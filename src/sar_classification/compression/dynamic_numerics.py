"""Synthetic numerical checks for the approved dynamic INT8 CPU path."""

import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear

from .quantize_dynamic import _convert, _require_backend


def _integer_linear(inputs, scale, zero_point, weight, bias):
    # The fixtures fix the activation qparams from their extrema and [0, 127].
    # Accumulate centered integer codes independently of the packed operator.
    codes = (inputs.double() / scale + zero_point).round().to(torch.int64)
    weight_codes = weight.int_repr().to(torch.int64) - weight.q_zero_point()
    accumulated = (codes - zero_point) @ weight_codes.T
    return (accumulated.double() * (scale * weight.q_scale()) + bias).float()


def _check_linear_lattice():
    inputs = torch.tensor([[-9, 118, -1, 0, 1, 2, 32, 64]], dtype=torch.float32)
    identity = torch.eye(8, dtype=torch.float32)
    weights = torch.cat((identity, -identity, identity.new_zeros((1, 8))))
    bias = inputs.new_zeros(17)
    bias[-1] = 0.375
    weight = torch.quantize_per_tensor(weights, 1.0, 0, torch.qint8)
    layer = DynamicLinear(8, 17).eval()
    layer.set_weight_bias(weight, bias)

    # Every number in this probe is exactly representable, including the bias.
    torch.testing.assert_close(
        layer(inputs), _integer_linear(inputs, 1.0, 9, weight, bias), atol=0, rtol=0
    )


def _check_linear_asymmetric():
    inputs = torch.tensor(
        [[-0.75, -0.51, 1.12, 7.1875], [2.41, 0.31, -0.62, 3.68]], dtype=torch.float32
    )
    source = nn.Sequential(nn.Linear(4, 3, dtype=torch.float32)).eval()
    source[0].weight.copy_(
        inputs.new_tensor([[0.5, -0.75, 1.5, -1], [1, 2, -0.25, 1], [0, 0, 0, 0]])
    )
    bias = inputs.new_tensor([0.125, -0.5, -0.625])
    source[0].bias.copy_(bias)
    layer = _convert(source, ("0",))[0]
    actual = layer(inputs)

    # Span 127/16 gives scale 1/16 and zero point 12. Interior inputs round.
    expected = _integer_linear(inputs, 1 / 16, 12, layer.weight(), bias)
    torch.testing.assert_close(actual[:, :2], expected[:, :2], atol=4e-6, rtol=0)
    torch.testing.assert_close(actual[:, 2], bias[2].expand(2), atol=0, rtol=0)


def _check_lstm():
    source = nn.Sequential(nn.LSTM(4, 3, batch_first=True, dtype=torch.float32)).eval()
    lstm = source[0]
    for parameter, stride, period, scale in (
        (lstm.weight_ih_l0, 7, 19, 0.05),
        (lstm.weight_hh_l0, 11, 17, 0.04),
        (lstm.bias_ih_l0, 3, 13, 0.025),
        (lstm.bias_hh_l0, 5, 11, 0.02),
    ):
        values = (torch.arange(parameter.numel()) * stride + 3) % period - period // 2
        parameter.copy_(values.reshape_as(parameter).float() * scale)
    inputs = ((torch.arange(32).reshape(2, 4, 4) * 7) % 23 - 6).float() / 8

    # Compute the gates explicitly in FP32, with a separate zero state.
    hidden = inputs.new_zeros((2, 3))
    cell = torch.zeros_like(hidden)
    sequence = []
    for timestep in inputs.unbind(dim=1):
        gates = timestep @ lstm.weight_ih_l0.T + lstm.bias_ih_l0
        gates = gates + hidden @ lstm.weight_hh_l0.T + lstm.bias_hh_l0
        ingate, forgetgate, candidate, outgate = gates.chunk(4, dim=1)
        cell = forgetgate.sigmoid() * cell + ingate.sigmoid() * candidate.tanh()
        hidden = outgate.sigmoid() * cell.tanh()
        sequence.append(hidden)

    layer = _convert(source, ("0",))[0]
    state = (inputs.new_zeros((1, 2, 3)), inputs.new_zeros((1, 2, 3)))
    outputs, (final_hidden, final_cell) = layer(inputs, state)
    # Windows oneDNN differs from FP32 by 0.00506 for sequence/hidden and
    # 0.00809 for cell at most. Allow 0.01 for the fixture's quantization error.
    torch.testing.assert_close(
        (outputs, final_hidden, final_cell),
        (torch.stack(sequence, dim=1), hidden.unsqueeze(0), cell.unsqueeze(0)),
        atol=0.01,
        rtol=0,
    )


def require_dynamic_numerics():
    """Reject incorrect oneDNN arithmetic before evaluating or timing models."""
    _require_backend()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode():
        for name, check in (
            ("Linear integer lattice", _check_linear_lattice),
            ("Linear asymmetric activations and bias", _check_linear_asymmetric),
            ("LSTM recurrence", _check_lstm),
        ):
            try:
                check()
            except (AssertionError, RuntimeError) as error:
                raise RuntimeError(
                    f"Dynamic INT8 numerical compatibility preflight failed for oneDNN "
                    f"({name}). Use the approved Windows oneDNN environment or "
                    f"verify numerical compatibility of the installed PyTorch/oneDNN "
                    f"CPU build before retrying.\n{error}"
                ) from error
