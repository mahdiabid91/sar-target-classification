"""Atomic run records and restricted parameter-only checkpoints."""

import json
from pathlib import Path

import torch


def new_directory(path, *input_roots):
    path = Path(path).resolve()
    for root in input_roots:
        if path.is_relative_to(Path(root).resolve()):
            raise ValueError(
                f"Experiment output is inside a read-only input root: {path}"
            )
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def save_checkpoint(path, model):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, *, finite=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Checkpoint keys do not match the recorded model")
    for key, ref in expected.items():
        tensor = state[key]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != ref.shape
            or tensor.dtype != ref.dtype
        ):
            raise ValueError(f"Incompatible checkpoint tensor: {key}")
        if finite and not torch.isfinite(tensor).all().item():
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")
    model.load_state_dict(state, strict=True)
