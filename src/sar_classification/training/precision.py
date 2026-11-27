"""Supported model precision and dtype validation at the execution boundary."""

from itertools import chain

import torch

_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def resolve_dtype(name: str) -> torch.dtype:
    if not isinstance(name, str) or name not in _DTYPES:
        raise ValueError("dtype must be float32 or float64")
    return _DTYPES[name]


def model_dtype(model: torch.nn.Module) -> torch.dtype | None:
    """Report the actual floating dtype of the parameters and buffers."""
    dtypes = {
        tensor.dtype
        for tensor in chain(model.parameters(), model.buffers())
        if tensor.is_floating_point() or tensor.is_complex()
    }
    if not dtypes:
        return None
    if len(dtypes) != 1:
        raise ValueError("Model parameters and floating buffers must share a dtype")
    (dtype,) = dtypes
    if dtype not in _DTYPES.values():
        raise ValueError("Model dtype must be float32 or float64")
    return dtype
