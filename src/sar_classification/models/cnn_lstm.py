"""Hybrid CNN-LSTM from the historical OpenSARShip PyTorch experiment."""

import torch
from torch import nn

from .cnn import _positive_dimensions, _positive_integer

RecurrentState = tuple[torch.Tensor, torch.Tensor]


class HybridCNNLSTM(nn.Module):
    """Classify 128×128 patches using the CNN feature maps as an LSTM sequence.

    Defaults match the final OpenSARShip experiment. Each channel of the pooled
    feature map supplies four spatial values to one recurrent step. The dense
    head uses the full recurrent output sequence. Recurrent state belongs to the
    caller.
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        conv_channels: tuple[int, int, int] = (64, 64, 128),
        kernel_sizes: tuple[int, int, int] = (18, 18, 18),
        lstm_hidden_size: int = 128,
        dense_hidden_size: int = 128,
        num_classes: int = 3,
        dropout: float = 0.5,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        _positive_integer("in_channels", in_channels)
        _positive_dimensions("conv_channels", conv_channels, 3)
        _positive_dimensions("kernel_sizes", kernel_sizes, 3)
        _positive_integer("lstm_hidden_size", lstm_hidden_size)
        _positive_integer("dense_hidden_size", dense_hidden_size)
        _positive_integer("num_classes", num_classes)
        if type(dropout) not in (int, float) or not 0 <= dropout <= 1:
            raise ValueError("dropout must be a probability in [0, 1]")
        self.in_channels = in_channels

        first, second, third = conv_channels
        kernel1, kernel2, kernel3 = kernel_sizes
        # Preserve the archive's native initialization and parameter creation order.
        self.conv1 = nn.Conv2d(
            in_channels, first, kernel1, padding=kernel1 // 2, dtype=dtype
        )
        self.conv2 = nn.Conv2d(
            first, second, kernel2, padding=kernel2 // 2, dtype=dtype
        )
        self.conv3 = nn.Conv2d(
            second, third, kernel3, padding=kernel3 // 2, dtype=dtype
        )
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=4, stride=4)
        # The archived LSTM passed dropout=0.5, which has no effect with one layer.
        self.lstm = nn.LSTM(
            input_size=4, hidden_size=lstm_hidden_size, batch_first=True, dtype=dtype
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(third * lstm_hidden_size, dense_hidden_size, dtype=dtype)
        self.fc2 = nn.Linear(dense_hidden_size, num_classes, dtype=dtype)

    def init_state(self, batch_size: int) -> RecurrentState:
        """Create fresh zero hidden and cell tensors on the LSTM's device and dtype."""
        _positive_integer("batch_size", batch_size)
        shape = (1, batch_size, self.lstm.hidden_size)
        weight = self.lstm.weight_ih_l0
        return weight.new_zeros(shape), weight.new_zeros(shape)

    def forward(
        self, images: torch.Tensor, state: RecurrentState | None = None
    ) -> tuple[torch.Tensor, RecurrentState]:
        """Return raw logits and the updated state, starting at zero if omitted."""
        if (
            images.ndim != 4
            or images.shape[1:] != (self.in_channels, 128, 128)
            or images.size(0) == 0
        ):
            raise ValueError(
                f"Expected input shape (B, {self.in_channels}, 128, 128) with B >= 1, "
                f"got {tuple(images.shape)}"
            )
        batch_size = images.size(0)
        if state is None:
            state = self.init_state(batch_size)
        elif not isinstance(state, tuple) or len(state) != 2:
            raise ValueError("Expected a recurrent state tuple (hidden, cell)")
        else:
            expected = (1, batch_size, self.lstm.hidden_size)
            for name, tensor in zip(("hidden", "cell"), state, strict=True):
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"Expected {name} state to be a tensor")
                if tensor.shape != expected:
                    raise ValueError(
                        f"Expected {name} state shape {expected}, got {tuple(tensor.shape)}"
                    )

        features = self.maxpool(self.relu(self.conv1(images)))
        features = self.maxpool(self.relu(self.conv2(features)))
        features = self.maxpool(self.relu(self.conv3(features)))
        sequence = features.reshape(batch_size, self.conv3.out_channels, 4)
        sequence, next_state = self.lstm(sequence, state)
        features = self.dropout(sequence).reshape(batch_size, -1)
        features = self.dropout(self.relu(self.fc1(features)))
        return self.fc2(features), next_state
