"""Physical FP32 reconstruction of the registered Strategy A models."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .._campaign_artifacts import record_sha256
from ..analysis.model_complexity import inspect_model
from ..training.config import LossConfig, load_config
from ..training.corrected_artifacts import require
from .static_pilot_inputs import fp32_sha256

REPO = Path(__file__).resolve().parents[3]
SEEDS = range(57, 62)
COUNTS = {
    "C2-Control": ((64, 128, 128), 3713091, 1629267328),
    "C2-P25": ((48, 96, 96), 2129651, 945257600),
    "C2-P50": ((32, 64, 64), 988579, 445715328),
    "L0-Control": ((64, 64, 128), 6168579, 2016023168),
    "L0-P25": ((48, 48, 96), 3897219, 1200728640),
    "L0-P50": ((32, 32, 64), 2123523, 592960000),
}
ALGORITHM = "original-fp32-filter-l1-cpu-fsum-index-ascending-v1"
CONVS = ("conv1", "conv2", "conv3")


@dataclass(frozen=True)
class Arm:
    family: str
    level: str
    objective: str

    @property
    def imported(self):
        return self.level in ("Control", "P25") and self.objective == "V"

    @property
    def counts(self):
        if self.level == "P12.5":
            return {
                "C2": ((56, 112, 112), 2866075, 1264204032),
                "L0": ((56, 56, 112), 4970691, 1582435168),
            }[self.family]
        return COUNTS[f"{self.family}-{self.level}"]


FOLLOWUP = {
    f"{family}-{level}-{objective}": Arm(family, level, objective)
    for family in ("C2", "L0")
    for level in ("Control", "P12.5", "P25")
    for objective in ("V", "W")
}
ARMS = {
    **{name: Arm(*name.split("-"), "V") for name in COUNTS},
    **FOLLOWUP,
}
WEIGHTED = LossConfig(
    weighting="inverse_frequency_power",
    exponent=0.4,
    normalization="training_sample_mean",
)


def arm_config(arm, seed, output):
    spec = ARMS[arm]
    family = spec.family.lower()
    config = load_config(REPO / f"configs/opensarship_final_fitting_a_{family}.json")
    return replace(
        config,
        model=replace(config.model, conv_channels=spec.counts[0]),
        loss=WEIGHTED if spec.objective == "W" else config.loss,
        protocol=replace(config.protocol, learning_rate=2e-5, max_epochs=8),
        execution=replace(config.execution, seed=seed, output_dir=str(output)),
    )


def complexity(arm):
    result = inspect_model(arm_config(arm, 57, ".").model)
    require(
        (result["trainable_parameters"], result["macs_per_image"])
        == ARMS[arm].counts[1:],
        f"Unexpected complexity for {arm}",
    )
    return result


def state_digest(state):
    """Bind names, shapes, FP32 dtype and little-endian contiguous CPU bytes."""
    records = {}
    for key, tensor in state.items():
        require(
            tensor.device.type == "cpu"
            and tensor.dtype == torch.float32
            and torch.isfinite(tensor).all().item(),
            f"Invalid CPU FP32 tensor {key}",
        )
        records[key] = [list(tensor.shape), "float32", fp32_sha256(tensor)]
    return record_sha256(records)


def rankings(state):
    # Rank prior to any axis selection. Python floats are binary64.
    result = []
    for layer in CONVS:
        weights = state[f"{layer}.weight"]
        require(
            weights.device.type == "cpu" and weights.dtype == torch.float32,
            "Ranking requires original CPU FP32 filters",
        )
        scores = [math.fsum(row.abs().reshape(-1).double().tolist()) for row in weights]
        require(
            all(math.isfinite(score) for score in scores), "Nonfinite filter importance"
        )
        result.append(
            sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        )
    return result


def retained(arm, ranks):
    return [
        sorted(order[:width])
        for order, width in zip(ranks, ARMS[arm].counts[0], strict=True)
    ]


def reconstruct(source, arm, keep):
    family = ARMS[arm].family
    state = source.state_dict()
    original = COUNTS[f"{family}-Control"][0]
    widths = ARMS[arm].counts[0]
    require(
        tuple(getattr(source, layer).out_channels for layer in CONVS) == original,
        "Expected registered full-width convolutions",
    )
    compact = {key: value.detach().clone().contiguous() for key, value in state.items()}
    inputs = torch.tensor([0], dtype=torch.long)
    for layer, indices, width, full in zip(CONVS, keep, widths, original, strict=True):
        require(
            len(indices) == width
            and indices == sorted(set(indices))
            and all(type(i) is int and 0 <= i < full for i in indices),
            f"Invalid retained indices in {layer}",
        )
        outputs = torch.tensor(indices, dtype=torch.long)
        key = f"{layer}.weight"
        compact[key] = state[key].index_select(0, outputs).index_select(1, inputs)
        compact[f"{layer}.bias"] = state[f"{layer}.bias"].index_select(0, outputs)
        inputs = outputs
    block = 4 if family == "C2" else 128
    columns = (inputs[:, None] * block + torch.arange(block)).flatten()
    compact["fc1.weight"] = state["fc1.weight"].index_select(1, columns)
    return compact
