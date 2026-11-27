"""Traditional CNN from the historical OpenSARShip PyTorch experiment."""

import torch
from torch import nn


def _positive_integer(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _positive_dimensions(name: str, values: tuple[int, ...], length: int) -> None:
    if not isinstance(values, tuple) or len(values) != length:
        raise ValueError(f"{name} must be a tuple of {length} positive integers")
    for value in values:
        _positive_integer(name, value)


class TraditionalCNN(nn.Module):
    """Classify 128×128 patches with three convolution blocks and two hidden layers.

    Defaults match the final OpenSARShip experiment. Each square kernel gets
    symmetric zero padding of half its width, rounded down. Convolution uses
    stride one and pooling uses fixed 4×4 windows with stride four.
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        conv_channels: tuple[int, int, int] = (64, 128, 128),
        kernel_sizes: tuple[int, int, int] = (20, 20, 20),
        hidden_dims: tuple[int, int] = (256, 128),
        num_classes: int = 3,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        _positive_integer("in_channels", in_channels)
        _positive_dimensions("conv_channels", conv_channels, 3)
        _positive_dimensions("kernel_sizes", kernel_sizes, 3)
        _positive_dimensions("hidden_dims", hidden_dims, 2)
        _positive_integer("num_classes", num_classes)
        self.in_channels = in_channels

        first, second, third = conv_channels
        kernel1, kernel2, kernel3 = kernel_sizes
        hidden1, hidden2 = hidden_dims
        # Native Conv2d and Linear initialization matches the archived constructors.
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
        self.fc1 = nn.Linear(third * 2 * 2, hidden1, dtype=dtype)
        self.fc2 = nn.Linear(hidden1, hidden2, dtype=dtype)
        self.fc3 = nn.Linear(hidden2, num_classes, dtype=dtype)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return unnormalized classification logits for a batch of CHW patches."""
        if images.ndim != 4 or images.shape[1:] != (self.in_channels, 128, 128):
            raise ValueError(
                f"Expected input shape (B, {self.in_channels}, 128, 128), "
                f"got {tuple(images.shape)}"
            )
        features = self.maxpool(self.relu(self.conv1(images)))
        features = self.maxpool(self.relu(self.conv2(features)))
        features = self.maxpool(self.relu(self.conv3(features)))
        features = features.flatten(start_dim=1)
        features = self.relu(self.fc1(features))
        features = self.relu(self.fc2(features))
        return self.fc3(features)
