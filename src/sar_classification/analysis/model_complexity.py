"""Inspect parameter counts and analytical MACs for the existing models."""

from collections import defaultdict

import torch
from torch import nn

from ..training.corrected_artifacts import require

MAC_CONVENTION = {
    "images": 1,
    "input_shape": [1, 128, 128],
    "method": "One MAC per weight multiply-accumulate at each output position or step",
    "included": [
        "convolution kernels",
        "linear weights",
        "LSTM input and recurrent gate matrices",
    ],
    "excluded": [
        "bias additions",
        "activations",
        "pooling",
        "dropout",
        "LSTM elementwise state updates",
        "data movement",
    ],
}


def _layer_cost(module, inputs, output):
    if isinstance(module, nn.Conv2d):
        return "convolution", module.weight.numel() * output.shape[-2] * output.shape[
            -1
        ]
    if isinstance(module, nn.Linear):
        return "dense", module.weight.numel() * (output.numel() // module.out_features)
    if isinstance(module, nn.LSTM):
        require(
            module.num_layers == 1
            and module.batch_first
            and not module.bidirectional
            and module.proj_size == 0,
            "MAC estimation requires the existing single-layer unidirectional LSTM",
        )
        per_step = module.weight_ih_l0.numel() + module.weight_hh_l0.numel()
        return "lstm", inputs[0].shape[1] * per_step
    raise ValueError(f"Unsupported parameterized layer: {type(module).__name__}")


def inspect_model(config):
    """Run shape propagation through the actual model without allocating weights."""
    layers = {}

    def record(name, module, inputs, output):
        kind, macs = _layer_cost(module, inputs, output)
        parameters = tuple(module.parameters(recurse=False))
        layer = layers.setdefault(
            name,
            {
                "kind": kind,
                "parameters": sum(p.numel() for p in parameters),
                "trainable_parameters": sum(
                    p.numel() for p in parameters if p.requires_grad
                ),
                "macs_per_image": 0,
                "input_shapes": [],
                "output_shapes": [],
            },
        )
        layer["macs_per_image"] += macs
        layer["input_shapes"].append(list(inputs[0].shape[1:]))
        layer["output_shapes"].append(
            list((output[0] if kind == "lstm" else output).shape[1:])
        )

    with torch.device("meta"), torch.inference_mode():
        model = config.build().eval()
        for name, module in model.named_modules():
            if any(True for _ in module.parameters(recurse=False)):
                module.register_forward_hook(
                    lambda module, inputs, output, name=name: record(
                        name, module, inputs, output
                    )
                )
        try:
            output = model(torch.empty(1, config.in_channels, 128, 128))
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"Incompatible input, convolution, pooling or head dimensions: {exc}"
            ) from exc
        logits = output[0] if isinstance(output, tuple) else output
        require(
            tuple(logits.shape) == (1, config.num_classes), "Invalid model output shape"
        )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(
        sum(layer["parameters"] for layer in layers.values()) == total
        and sum(layer["trainable_parameters"] for layer in layers.values())
        == trainable,
        "Model parameters do not match the inspected layers",
    )
    by_kind = defaultdict(int, {"convolution": 0, "dense": 0, "lstm": 0})
    for layer in layers.values():
        by_kind[layer["kind"]] += layer["parameters"]
    return {
        "parameters": total,
        "trainable_parameters": trainable,
        "parameters_by_kind": dict(by_kind),
        "layers": layers,
        "theoretical_parameter_storage_bytes": {
            "fp32": 4 * total,
            "fp16": 2 * total,
            "idealized_int8": total,
        },
        "macs_per_image": sum(layer["macs_per_image"] for layer in layers.values()),
    }


def relative_to_reference(candidate, reference):
    baseline = reference["trainable_parameters"]
    saved = baseline - candidate["trainable_parameters"]
    return {
        **candidate,
        "trainable_parameter_reduction": saved,
        "trainable_parameter_reduction_fraction": saved / baseline,
    }
