"""Historical OpenSARShip transforms, without XML or dataset iteration."""

from contextlib import nullcontext
from os import PathLike
from pathlib import Path
from typing import BinaryIO

import imageio.v2 as imageio
import numpy as np
import torch
from torchvision.transforms import functional as F


class PreprocessingError(ValueError):
    """An image cannot be processed under the established historical convention."""


def validate_channels(channels: int) -> None:
    """Only the historically used one/three-channel conventions are supported."""
    if type(channels) is not int or channels not in (1, 3):
        raise PreprocessingError("channels must be 1 or 3")


def validate_decoded_image(image: np.ndarray) -> None:
    """Require the observed calibrated TIFF layout; never silently rescale/cast."""
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        raise PreprocessingError("Expected an HWC NumPy array")
    if min(image.shape[:2]) < 2 or image.shape[2] != 2:
        raise PreprocessingError("Expected H,W >= 2 and exactly two decoded channels")
    if image.dtype != np.float32:
        raise PreprocessingError("Expected calibrated float32 pixels")
    if not np.isfinite(image).all():
        raise PreprocessingError("Nonfinite decoded pixels")


def decode_calibrated_tiff(path: str | Path | BinaryIO) -> np.ndarray:
    """Use the historical imageio v2 API and verify its actual decoded output."""
    try:
        # Explicit TIFF selection avoids unrelated plugin probing for malformed
        # input. Own the stream so a decoder failure cannot leave the file open.
        with (
            Path(path).open("rb")
            if isinstance(path, (str, PathLike))
            else nullcontext(path)
        ) as stream:
            image = imageio.imread(stream, format="TIFF")
    except Exception as error:
        raise PreprocessingError(
            f"Image decoding failed: {type(error).__name__}"
        ) from error
    validate_decoded_image(image)
    return image


def historical_square_pad(image: torch.Tensor, channels: int) -> torch.Tensor:
    """Preserve the historical swapped-axis padding calculations and truncation.

    Input is a single-channel CHW tensor. The original names w,h represented
    height,width; hp was nevertheless passed as horizontal padding. This matters
    for rectangular images and must not be silently corrected during reproduction.
    """
    validate_channels(channels)
    if image.ndim != 3 or image.shape[0] != 1 or min(image.shape[1:]) < 2:
        raise PreprocessingError("Expected a single-channel CHW tensor with H,W >= 2")
    height, width = image.shape[1:]
    maximum = max(height, width, 129)
    horizontal = int((maximum - height) / 2)
    vertical = int((maximum - width) / 2)
    return F.pad(
        image, [horizontal, vertical, horizontal, vertical], 0, "constant"
    ).repeat(channels, 1, 1)


def preprocess_array(image: np.ndarray, channels: int = 1) -> torch.Tensor:
    """Return normalized float32 (C,128,128), selecting decoded channel index 1.

    Float32 ToTensor preserves intensity scale; no division by 255, interpolation,
    clipping, or channel/polarization interpretation is introduced.
    """
    validate_channels(channels)
    validate_decoded_image(image)
    tensor = F.to_tensor(image[:, :, 1])
    tensor = historical_square_pad(tensor, channels)
    tensor = historical_center_crop(tensor)
    mean = [0.5] if channels == 1 else [0.485, 0.456, 0.406]
    std = [0.5] if channels == 1 else [0.229, 0.224, 0.225]
    tensor = F.normalize(tensor, mean, std)
    if not torch.isfinite(tensor).all().item():
        raise PreprocessingError("Nonfinite output after normalization")
    return tensor


def historical_center_crop(image: torch.Tensor) -> torch.Tensor:
    """Use torchvision 0.8.2's integer half-up offsets, not modern Python round.

    Historical source: torchvision/transforms/functional.py v0.8.2, lines 353-379.
    Its crop was a tensor slice, without modern CenterCrop's extra zero padding.
    Fail explicitly when legacy rectangular padding cannot supply a 128x128 crop.
    """
    height, width = image.shape[-2:]
    if height < 128 or width < 128:
        raise PreprocessingError(
            "Historical padding leaves a dimension smaller than 128"
        )
    top = int((height - 128 + 1) * 0.5)
    left = int((width - 128 + 1) * 0.5)
    return image[..., top : top + 128, left : left + 128]


def preprocess_image(path: str | Path, channels: int = 1) -> torch.Tensor:
    """Decode and transform one image without reading labels."""
    return preprocess_array(decode_calibrated_tiff(path), channels)
