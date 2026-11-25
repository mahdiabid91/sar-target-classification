"""Structural, functional, and dataset checks for the historical CNN on CPU."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sar_classification.data.dataset import OpenSARShipDataset
from sar_classification.models import TraditionalCNN


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def historical_cnn():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return TraditionalCNN()


def reference_forward(images, parameters):
    """Functional transcription of the exact archived OpenSARShip forward pass."""
    for layer in ("conv1", "conv2", "conv3"):
        images = F.conv2d(
            images,
            parameters[f"{layer}.weight"],
            parameters[f"{layer}.bias"],
            stride=1,
            padding=10,
            dilation=1,
            groups=1,
        )
        images = F.max_pool2d(images.relu(), kernel_size=4, stride=4)
    features = images.view(-1, 512)
    features = F.linear(
        features, parameters["fc1.weight"], parameters["fc1.bias"]
    ).relu()
    features = F.linear(
        features, parameters["fc2.weight"], parameters["fc2.bias"]
    ).relu()
    return F.linear(features, parameters["fc3.weight"], parameters["fc3.bias"])


def test_historical_layer_parameters(historical_cnn):
    model = historical_cnn
    counts = {
        name: sum(p.numel() for p in layer.parameters() if p.requires_grad)
        for name, layer in model.named_children()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    }
    assert counts == {
        "conv1": 25_664,
        "conv2": 3_276_928,
        "conv3": 6_553_728,
        "fc1": 131_328,
        "fc2": 32_896,
        "fc3": 387,
    }
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 10_020_931
    for conv in (model.conv1, model.conv2, model.conv3):
        assert conv.kernel_size == (20, 20)
        assert conv.padding == (10, 10)
        assert conv.stride == conv.dilation == (1, 1)
        assert conv.groups == 1 and conv.padding_mode == "zeros"
        assert conv.bias is not None
    pool = model.maxpool
    assert (pool.kernel_size, pool.stride, pool.padding, pool.dilation) == (4, 4, 0, 1)
    assert not pool.ceil_mode and not pool.return_indices


def test_historical_cpu_shapes_reference_and_backward(historical_cnn):
    model = historical_cnn
    shapes = []

    def record_shape(module, inputs, output):
        shapes.append((tuple(inputs[0].shape), tuple(output.shape)))

    layers = (
        model.conv1,
        model.conv2,
        model.conv3,
        model.maxpool,
        model.fc1,
        model.fc2,
        model.fc3,
    )
    handles = [layer.register_forward_hook(record_shape) for layer in layers]
    images = torch.randn(1, 1, 128, 128, generator=torch.Generator().manual_seed(7))
    try:
        logits = model(images)
    finally:
        for handle in handles:
            handle.remove()
    assert shapes == [
        ((1, 1, 128, 128), (1, 64, 129, 129)),
        ((1, 64, 129, 129), (1, 64, 32, 32)),
        ((1, 64, 32, 32), (1, 128, 33, 33)),
        ((1, 128, 33, 33), (1, 128, 8, 8)),
        ((1, 128, 8, 8), (1, 128, 9, 9)),
        ((1, 128, 9, 9), (1, 128, 2, 2)),
        ((1, 512), (1, 256)),
        ((1, 256), (1, 128)),
        ((1, 128), (1, 3)),
    ]
    assert logits.device.type == "cpu"
    assert torch.isfinite(logits).all()
    with torch.no_grad():
        expected = reference_forward(images, model.state_dict())
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)

    loss = nn.CrossEntropyLoss()(logits, torch.tensor([2]))
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert len(gradients) == 12
    assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
    assert torch.count_nonzero(model.fc3.bias.grad) == 3
    model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_configurable_model_returns_raw_logits_in_train_and_eval(batch_size):
    model = TraditionalCNN(
        in_channels=2,
        conv_channels=(2, 3, 4),
        kernel_sizes=(2, 3, 4),
        hidden_dims=(6, 5),
        num_classes=4,
    )
    assert model.conv1.in_channels == 2
    assert [c.out_channels for c in (model.conv1, model.conv2, model.conv3)] == [
        2,
        3,
        4,
    ]
    assert [c.kernel_size[0] for c in (model.conv1, model.conv2, model.conv3)] == [
        2,
        3,
        4,
    ]
    assert model.fc1.in_features == 16
    assert model.fc1.out_features == 6 and model.fc2.out_features == 5
    assert not any(isinstance(layer, nn.Dropout) for layer in model.modules())
    images = torch.ones(batch_size, 2, 128, 128)
    with torch.no_grad():
        train_logits = model(images)
        eval_logits = model.eval()(images)
        assert torch.equal(train_logits, eval_logits)
        model.fc3.weight.zero_()
        model.fc3.bias.copy_(torch.tensor([-3.0, 0.0, 2.0, 5.0]))
        raw_logits = model(images)
    assert train_logits.shape == (batch_size, 4)
    assert torch.equal(raw_logits, model.fc3.bias.expand(batch_size, 4))


@pytest.mark.parametrize(
    "argument,value",
    [
        ("in_channels", 0),
        ("in_channels", True),
        ("conv_channels", (2, 3)),
        ("conv_channels", (2, -1, 3)),
        ("kernel_sizes", 3),
        ("kernel_sizes", (2, 3, 1.5)),
        ("hidden_dims", (6,)),
        ("hidden_dims", (6, 0)),
        ("num_classes", False),
    ],
)
def test_rejects_invalid_constructor_arguments(argument, value):
    with pytest.raises(ValueError, match=argument):
        TraditionalCNN(**{argument: value})


@pytest.mark.parametrize("shape", [(1, 128, 128), (1, 2, 128, 128), (1, 1, 64, 128)])
def test_rejects_wrong_input_shape(shape):
    model = TraditionalCNN(conv_channels=(2, 2, 2), kernel_sizes=(3, 3, 3))
    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.zeros(shape))


def test_dataset_batch_goes_directly_to_historical_cnn(historical_cnn, monkeypatch):
    identifiers = ("scene/Patch_Cal/Cargo_x1_y2.tif", "scene/Patch_Cal/Cargo_x3_y4.tif")
    splits = SimpleNamespace(partitions={"train": identifiers})
    monkeypatch.setattr(
        "sar_classification.data.dataset.load_historical_splits", lambda *args: splits
    )
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        root = Path(temporary)
        (root / "scene/Patch_Cal").mkdir(parents=True)
        records = []
        for identifier, (x, y, label) in zip(
            identifiers, ((1, 2, "Cargo"), (3, 4, "Container Ship")), strict=True
        ):
            pixels = np.full((73, 73, 2), y / 2, dtype=np.float32)
            tifffile.imwrite(
                root / identifier,
                pixels,
                photometric="minisblack",
                planarconfig="contig",
            )
            records.append(
                f"<ship><SARShipInformation><Center_x>{x}</Center_x>"
                f"<Center_y>{y}</Center_y></SARShipInformation>"
                f"<MarineTrafficInformation><Elaborated_type>{label}</Elaborated_type>"
                "</MarineTrafficInformation></ship>"
            )
        (root / "scene/Ship.xml").write_text(
            "<ShipList>" + "".join(records) + "</ShipList>"
        )
        dataset = OpenSARShipDataset(root, archive_root=root)
        images, labels = next(iter(DataLoader(dataset, batch_size=2)))

    assert images.shape == (2, 1, 128, 128) and images.dtype == torch.float32
    assert labels.dtype == torch.int64 and labels.tolist() == [0, 2]
    with torch.no_grad():
        logits = historical_cnn(images)
        assert logits.shape == (2, 3) and torch.isfinite(logits).all()
        assert torch.isfinite(nn.CrossEntropyLoss()(logits, labels))
