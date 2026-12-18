"""Parameter shapes and single-image MACs from the two validated model configs."""

from math import prod

from ..training.config import HybridModelConfig, ModelConfig


def _extent(size, kernel, padding, stride, dilation=1):
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def analyze_config(config):
    """Return historical complexity metadata and the unpacked parameter shapes."""
    if type(config) not in (ModelConfig, HybridModelConfig):
        raise ValueError("Unsupported model configuration")
    layers, shapes = {}, {}
    by_kind = {"convolution": 0, "dense": 0, "lstm": 0}

    def layer(name, kind, inputs, outputs, parameters, repetitions):
        counts = {key: prod(shape) for key, shape in parameters.items()}
        count = sum(counts.values())
        weights = sum(size for key, size in counts.items() if key.startswith("weight"))
        layers[name] = {
            "kind": kind,
            "parameters": count,
            "trainable_parameters": count,
            "macs_per_image": weights * repetitions,
            "input_shapes": [inputs],
            "output_shapes": [outputs],
        }
        by_kind[kind] += count
        shapes.update({f"{name}.{key}": value for key, value in parameters.items()})

    channels, side = config.in_channels, 128
    for i, (width, kernel) in enumerate(
        zip(config.conv_channels, config.kernel_sizes, strict=True), 1
    ):
        output = _extent(side, kernel, kernel // 2, 1)
        layer(
            f"conv{i}",
            "convolution",
            [channels, side, side],
            [width, output, output],
            {"weight": (width, channels, kernel, kernel), "bias": (width,)},
            output**2,
        )
        side, channels = _extent(output, 4, 0, 4), width
    if side != 2:
        raise ValueError("Incompatible final pooled spatial dimensions")
    features = channels * side**2
    if type(config) is HybridModelConfig:
        inputs, hidden = side**2, config.lstm_hidden_size
        gates = 4 * hidden
        layer(
            "lstm",
            "lstm",
            [channels, inputs],
            [channels, hidden],
            {
                "weight_ih_l0": (gates, inputs),
                "weight_hh_l0": (gates, hidden),
                "bias_ih_l0": (gates,),
                "bias_hh_l0": (gates,),
            },
            channels,
        )
        features = channels * hidden
        head = (config.dense_hidden_size, config.num_classes)
    else:
        head = (*config.hidden_dims, config.num_classes)
    for i, width in enumerate(head, 1):
        layer(
            f"fc{i}",
            "dense",
            [features],
            [width],
            {"weight": (width, features), "bias": (width,)},
            1,
        )
        features = width

    total = sum(by_kind.values())
    return {
        "parameters": total,
        "trainable_parameters": total,
        "parameters_by_kind": by_kind,
        "layers": layers,
        "theoretical_parameter_storage_bytes": {
            "fp32": 4 * total,
            "fp16": 2 * total,
            "idealized_int8": total,
        },
        "macs_per_image": sum(row["macs_per_image"] for row in layers.values()),
    }, shapes
