"""CPU FP32 inference over verified bundles and the historical preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sar_classification.data.preprocessing import PreprocessingError, preprocess_image

from .bundle import CLASSES, INPUT_CONTRACT, LoadedBundle, Manifest, load_bundle
from .errors import InputError

MAX_IMAGE_BYTES = 256 << 20
_SHAPE = (
    INPUT_CONTRACT["channels"],
    INPUT_CONTRACT["height"],
    INPUT_CONTRACT["width"],
)


@dataclass(frozen=True)
class Prediction:
    """FP32 output for one image.

    ``logits`` and ``probabilities`` are in ``class_names`` order. ``source`` is
    the image path for file input, or the batch position for tensor input.
    ``trained`` repeats the bundle's self-declared status. It is not verified:
    a ``false`` declaration flags synthetic output, but a ``true`` declaration
    is only a claim by whoever made the bundle.
    """

    source: str
    predicted_index: int
    predicted_class: str
    logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    class_names: tuple[str, ...]
    trained: bool


def validate_batch(images) -> torch.Tensor:
    """Return a contiguous ``(B, 1, 128, 128)`` float32 CPU tensor, or raise.

    Accepts a ``torch.Tensor`` or ``numpy.ndarray``, either one image of shape
    ``(1, 128, 128)`` or a batch. Nothing is cast, scaled, clipped or moved:
    the input must already be float32, finite and in the normalized range
    produced by the historical preprocessing.
    """
    if isinstance(images, np.ndarray):
        if images.dtype != np.float32:
            raise InputError(f"Expected float32 input, got {images.dtype}")
        images = torch.from_numpy(np.ascontiguousarray(images))
    if not isinstance(images, torch.Tensor):
        raise InputError("Expected a torch.Tensor or numpy.ndarray")
    if images.device.type != "cpu":
        raise InputError("Input must be on the CPU")
    if images.dtype != torch.float32:
        raise InputError(f"Expected float32 input, got {images.dtype}")
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4 or tuple(images.shape[1:]) != _SHAPE or images.shape[0] < 1:
        raise InputError(
            f"Expected shape (B, {_SHAPE[0]}, {_SHAPE[1]}, {_SHAPE[2]}) with B >= 1 "
            f"or a single {_SHAPE}, got {tuple(images.shape)}"
        )
    if not torch.isfinite(images).all().item():
        raise InputError("Input contains nonfinite values")
    return images.detach().contiguous()


class Predictor:
    """Run a verified bundle on CPU in FP32 evaluation mode.

    Each image is classified independently. For the recurrent architecture the
    LSTM state starts at zero for every image and is discarded afterwards, so a
    prediction never depends on batch composition or on earlier calls.
    """

    def __init__(self, bundle: LoadedBundle, *, batch_size: int = 32):
        if type(batch_size) is not int or not 1 <= batch_size <= 256:
            raise ValueError("batch_size must be an integer in [1, 256]")
        self._bundle = bundle
        self._model = bundle.model
        self._batch_size = batch_size

    @classmethod
    def from_bundle(
        cls,
        directory,
        *,
        expected_weights_sha256: str | None = None,
        batch_size: int = 32,
    ) -> Predictor:
        """Verify and load a bundle directory, then wrap it."""
        return cls(
            load_bundle(directory, expected_weights_sha256=expected_weights_sha256),
            batch_size=batch_size,
        )

    @property
    def manifest(self) -> Manifest:
        return self._bundle.manifest

    @property
    def class_names(self) -> tuple[str, ...]:
        return CLASSES

    @torch.inference_mode()
    def logits(self, images) -> torch.Tensor:
        """Return raw FP32 logits, shape ``(B, 3)``, for validated input."""
        batch = validate_batch(images)
        self._model.eval()
        parts = []
        for start in range(0, batch.shape[0], self._batch_size):
            chunk = batch[start : start + self._batch_size]
            output = self._model(chunk)
            if self.manifest.recurrent:
                # The model returns (logits, state). A fresh zero state is
                # created inside the call and the final state is dropped.
                output = output[0]
            parts.append(output)
        logits = torch.cat(parts)
        if (
            logits.dtype != torch.float32
            or tuple(logits.shape) != (batch.shape[0], len(CLASSES))
            or not torch.isfinite(logits).all().item()
        ):
            raise InputError("Model produced invalid or nonfinite logits")
        return logits

    def predict(self, images, sources=None) -> list[Prediction]:
        """Classify a tensor or array, returning one ``Prediction`` per image."""
        logits = self.logits(images)
        probabilities = torch.softmax(logits, dim=1)
        count = logits.shape[0]
        if sources is None:
            sources = [f"batch[{i}]" for i in range(count)]
        if len(sources) != count:
            raise ValueError("One source label per image is required")
        results = []
        for source, row, probs in zip(sources, logits, probabilities, strict=True):
            index = int(torch.argmax(row))
            results.append(
                Prediction(
                    source=str(source),
                    predicted_index=index,
                    predicted_class=CLASSES[index],
                    logits=tuple(float(v) for v in row),
                    probabilities=tuple(float(v) for v in probs),
                    class_names=CLASSES,
                    trained=self.manifest.trained,
                )
            )
        return results

    def preprocess(self, path) -> torch.Tensor:
        """Apply the unmodified historical preprocessing to one image file."""
        path = Path(path)
        try:
            if not path.is_file():
                raise InputError(f"Image file not found: {path}")
            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise InputError(f"Image file is too large: {path}")
            return preprocess_image(path, channels=INPUT_CONTRACT["channels"])
        except PreprocessingError as error:
            raise InputError(f"{path}: {error}") from error

    def predict_files(self, paths) -> list[Prediction]:
        """Preprocess every file first, then classify; no partial results."""
        paths = [Path(p) for p in paths]
        if not paths:
            raise InputError("At least one image path is required")
        tensors = [self.preprocess(path) for path in paths]
        return self.predict(torch.stack(tensors), sources=[str(p) for p in paths])

    def predict_file(self, path) -> Prediction:
        return self.predict_files([path])[0]
