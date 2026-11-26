"""CPU checks for the historical OpenSARShip CNN-LSTM and its state interface."""

from contextlib import ExitStack

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from sar_classification.models import HybridCNNLSTM
from sar_classification.training.checkpoint import restore_checkpoint, save_checkpoint


class HistoricalReference(nn.Module):
    """Transcribe the active archive class with the final OpenSARShip settings."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, (18, 18), (1, 1), (9, 9), (1, 1))
        self.conv2 = nn.Conv2d(64, 64, (18, 18), (1, 1), (9, 9), (1, 1))
        self.conv3 = nn.Conv2d(64, 128, (18, 18), (1, 1), (9, 9), (1, 1))
        with pytest.warns(UserWarning, match="dropout option adds dropout"):
            self.lstm = nn.LSTM(4, 128, 1, dropout=0.5, batch_first=True)
        self.fc1 = nn.Linear(128 * 128, 128)
        self.fc2 = nn.Linear(128, 3)

    def forward(self, images, state):
        x = F.max_pool2d(F.relu(self.conv1(images)), (4, 4), (4, 4), 0)
        x = F.max_pool2d(F.relu(self.conv2(x)), (4, 4), (4, 4), 0)
        x = F.max_pool2d(F.relu(self.conv3(x)), (4, 4), (4, 4), 0)
        sequence, state = self.lstm(x.reshape(-1, 128, 2 * 2), state)
        x = F.dropout(sequence, 0.5, training=self.training)
        x = x.reshape(*x.size()[:-2], -1)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, 0.5, training=self.training)
        return self.fc2(x), state, sequence


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def historical_pair():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = HistoricalReference()
        expected_rng = torch.get_rng_state()
        torch.manual_seed(42)
        model = HybridCNNLSTM()
        assert torch.equal(torch.get_rng_state(), expected_rng)
    return model, reference


@pytest.fixture
def small_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        return HybridCNNLSTM(
            in_channels=2,
            conv_channels=(2, 2, 3),
            kernel_sizes=(2, 3, 4),
            lstm_hidden_size=5,
            dense_hidden_size=16,
            num_classes=4,
        )


def test_default_architecture_and_seeded_initialization(historical_pair):
    model, reference = historical_pair
    shapes_and_counts = {
        "conv1.weight": ((64, 1, 18, 18), 20_736),
        "conv1.bias": ((64,), 64),
        "conv2.weight": ((64, 64, 18, 18), 1_327_104),
        "conv2.bias": ((64,), 64),
        "conv3.weight": ((128, 64, 18, 18), 2_654_208),
        "conv3.bias": ((128,), 128),
        "lstm.weight_ih_l0": ((512, 4), 2_048),
        "lstm.weight_hh_l0": ((512, 128), 65_536),
        "lstm.bias_ih_l0": ((512,), 512),
        "lstm.bias_hh_l0": ((512,), 512),
        "fc1.weight": ((128, 16_384), 2_097_152),
        "fc1.bias": ((128,), 128),
        "fc2.weight": ((3, 128), 384),
        "fc2.bias": ((3,), 3),
    }
    for architecture in (model, reference):
        parameters = dict(architecture.named_parameters())
        assert list(parameters) == list(shapes_and_counts)
        assert {
            k: (p.shape, p.numel()) for k, p in parameters.items() if p.requires_grad
        } == (shapes_and_counts)
        assert (
            sum(p.numel() for p in parameters.values() if p.requires_grad) == 6_168_579
        )
    for name, parameter in model.state_dict().items():
        assert torch.equal(parameter, reference.state_dict()[name])

    for conv in (model.conv1, model.conv2, model.conv3):
        assert conv.kernel_size == (18, 18) and conv.padding == (9, 9)
        assert conv.stride == conv.dilation == (1, 1)
        assert conv.groups == 1 and conv.padding_mode == "zeros"
    pool = model.maxpool
    assert (pool.kernel_size, pool.stride, pool.padding, pool.dilation) == (4, 4, 0, 1)
    assert not pool.ceil_mode and not pool.return_indices
    lstm = model.lstm
    assert (lstm.input_size, lstm.hidden_size, lstm.num_layers, lstm.proj_size) == (
        4,
        128,
        1,
        0,
    )
    assert lstm.bias and lstm.batch_first and not lstm.bidirectional
    assert lstm.dropout == 0 and reference.lstm.dropout == 0.5
    assert [layer for layer in model.modules() if isinstance(layer, nn.Dropout)] == [
        model.dropout
    ]
    assert model.dropout.p == 0.5 and not model.dropout.inplace


@pytest.mark.parametrize(
    "batch_size,nonzero_state,training",
    [
        (1, False, False),
        (1, True, False),
        (2, False, False),
        (2, True, False),
        (2, True, True),
    ],
)
def test_historical_forward_matches_reference(
    historical_pair, batch_size, nonzero_state, training
):
    model, reference = historical_pair
    model.train(training)
    reference.train(training)
    generator = torch.Generator().manual_seed(11)
    images = torch.randn(batch_size, 1, 128, 128, generator=generator)
    state_shape = (1, batch_size, 128)
    state = tuple(
        torch.randn(state_shape, generator=generator)
        if nonzero_state
        else torch.zeros(state_shape)
        for _ in range(2)
    )
    stage_shapes = []
    sequences = []

    def record_shape(_layer, _inputs, output):
        stage_shapes.append(tuple(output.shape))

    def record_sequence(_layer, inputs, output):
        assert inputs[0].shape == (batch_size, 128, 4)
        sequences.append(output[0])

    with ExitStack() as hooks, torch.no_grad(), torch.random.fork_rng(devices=[]):
        for layer in (model.conv1, model.conv2, model.conv3, model.maxpool, model.fc1):
            hooks.enter_context(layer.register_forward_hook(record_shape))
        hooks.enter_context(model.lstm.register_forward_hook(record_sequence))
        torch.manual_seed(21)
        initial_rng = torch.get_rng_state()
        expected, expected_state, expected_sequence = reference(images, state)
        reference_rng = torch.get_rng_state()
        torch.set_rng_state(initial_rng)
        actual, actual_state = model(images, state)
        actual_rng = torch.get_rng_state()

    assert stage_shapes == [
        (batch_size, 64, 129, 129),
        (batch_size, 64, 32, 32),
        (batch_size, 64, 33, 33),
        (batch_size, 64, 8, 8),
        (batch_size, 128, 9, 9),
        (batch_size, 128, 2, 2),
        (batch_size, 128),
    ]
    assert len(sequences) == 1 and sequences[0].shape == (batch_size, 128, 128)
    assert actual.shape == (batch_size, 3)
    assert actual_state[0].shape == actual_state[1].shape == state_shape
    for observed, archived in zip(
        (actual, *actual_state, sequences[0]),
        (expected, *expected_state, expected_sequence),
        strict=True,
    ):
        torch.testing.assert_close(observed, archived, rtol=0, atol=0)
    assert torch.equal(actual_rng, reference_rng)
    assert torch.equal(actual_rng, initial_rng) == (not training)


def test_channel_sequence_and_full_sequence_flattening(small_model):
    model = small_model.eval()
    pooled_marker = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    sequence_marker = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5)
    dense_inputs = []

    def mark_last_pool(_layer, _inputs, output):
        if output.shape[-2:] == (2, 2):
            return pooled_marker

    def mark_sequence(_layer, inputs, output):
        # Each step gets four adjacent spatial values from one channel.
        expected = torch.tensor(
            [
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
                [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]],
            ],
            dtype=torch.float32,
        )
        assert torch.equal(inputs[0], expected)
        return sequence_marker, output[1]

    def capture_dense(_layer, inputs):
        dense_inputs.append(inputs[0])

    with ExitStack() as hooks, torch.no_grad():
        hooks.enter_context(model.maxpool.register_forward_hook(mark_last_pool))
        hooks.enter_context(model.lstm.register_forward_hook(mark_sequence))
        hooks.enter_context(model.fc1.register_forward_pre_hook(capture_dense))
        logits, _ = model(torch.zeros(2, 2, 128, 128))
    assert logits.shape == (2, 4)
    assert len(dense_inputs) == 1
    assert torch.equal(dense_inputs[0][0], torch.arange(15, dtype=torch.float32))
    assert torch.equal(dense_inputs[0][1], torch.arange(15, 30, dtype=torch.float32))


@pytest.mark.parametrize("training", [True, False])
def test_dropout_is_called_at_two_historical_locations(small_model, training):
    model = small_model.train(training)
    images = torch.ones(2, 2, 128, 128)
    events = []
    dropout_calls = []

    def record_layer(layer, inputs, output):
        events.append(layer)
        if layer is model.dropout:
            dropout_calls.append((inputs[0], output))

    with ExitStack() as hooks, torch.no_grad(), torch.random.fork_rng(devices=[]):
        for layer in (
            model.maxpool,
            model.relu,
            model.lstm,
            model.dropout,
            model.fc1,
            model.fc2,
        ):
            hooks.enter_context(layer.register_forward_hook(record_layer))
        model.fc1.weight.zero_()
        model.fc1.bias.fill_(1)
        torch.manual_seed(22)
        model(images)

    assert events == [model.relu, model.maxpool] * 3 + [
        model.lstm,
        model.dropout,
        model.fc1,
        model.relu,
        model.dropout,
        model.fc2,
    ]
    assert [before.shape for before, _ in dropout_calls] == [(2, 3, 5), (2, 16)]
    for before, after in dropout_calls:
        if training:
            assert torch.all((after == 0) | (after == 2 * before))
            assert torch.any((before != 0) & (after == 0))
            assert torch.any(after != 0)
        else:
            assert torch.equal(before, after)


def test_state_initialization_follows_model_and_allocates_independent_tensors(
    small_model,
):
    model = small_model.to(dtype=torch.float64).eval()
    images = torch.zeros(1, 2, 128, 128, dtype=torch.float64)
    hidden, cell = model.init_state(1)
    for tensor in (hidden, cell):
        assert tensor.shape == (1, 1, 5)
        assert tensor.device == images.device and tensor.dtype == images.dtype
        assert not tensor.requires_grad and torch.count_nonzero(tensor) == 0
    hidden.fill_(3)
    assert not torch.count_nonzero(cell)
    assert not torch.count_nonzero(model.init_state(1)[0])
    with torch.no_grad():
        logits, next_state = model(images, (hidden, cell))
    for tensor in (logits, *next_state):
        assert tensor.dtype == torch.float64 and tensor.device.type == "cpu"


@pytest.mark.parametrize(
    "shape", [(1, 128, 128), (1, 1, 128, 128), (1, 2, 64, 128), (0, 2, 128, 128)]
)
def test_invalid_image_shape(small_model, shape):
    with pytest.raises(ValueError, match="Expected input shape"):
        small_model(torch.zeros(shape))


@pytest.mark.parametrize(
    "kind,error,match",
    [
        ("list", ValueError, "state tuple"),
        ("missing cell", ValueError, "state tuple"),
        ("non-tensor", TypeError, "cell state to be a tensor"),
        ("wrong layers", ValueError, "hidden state shape"),
        ("wrong batch", ValueError, "hidden state shape"),
        ("wrong width", ValueError, "cell state shape"),
    ],
)
def test_invalid_state(small_model, kind, error, match):
    h, c = small_model.init_state(2)
    states = {
        "list": [h, c],
        "missing cell": (h,),
        "non-tensor": (h, None),
        "wrong layers": (torch.zeros(2, 2, 5), c),
        "wrong batch": (h[:, :1], c),
        "wrong width": (h, c[:, :, :4]),
    }
    with pytest.raises(error, match=match):
        small_model(torch.zeros(2, 2, 128, 128), states[kind])


@pytest.mark.parametrize("size", [0, -1, True, 1.0])
def test_invalid_state_batch_size(small_model, size):
    with pytest.raises(ValueError, match="batch_size"):
        small_model.init_state(size)


@pytest.mark.parametrize(
    "argument,value",
    [
        ("in_channels", 0),
        ("conv_channels", (2, 3)),
        ("kernel_sizes", (2, 0, 4)),
        ("lstm_hidden_size", 0),
        ("dense_hidden_size", 0),
        ("num_classes", 0),
        ("dropout", -0.1),
        ("dropout", 1.1),
        ("dropout", float("nan")),
    ],
)
def test_invalid_architecture_argument(argument, value):
    with pytest.raises(ValueError, match=argument):
        HybridCNNLSTM(**{argument: value})


def test_caller_controls_state_and_gradients_across_batches(small_model):
    model = small_model.eval()
    generator = torch.Generator().manual_seed(15)
    first = torch.randn(2, 2, 128, 128, generator=generator)
    second = torch.randn(2, 2, 128, 128, generator=generator)
    start = tuple(t.requires_grad_() for t in model.init_state(2))

    _, carried = model(first, start)
    for tensor in carried:
        tensor.retain_grad()
    logits, carried_next = model(second, carried)
    with torch.no_grad():
        fresh_logits, fresh_next = model(second, model.init_state(2))
        implicit_logits, implicit_next = model(second)
    assert not torch.equal(logits, fresh_logits)
    assert all(
        not torch.equal(a, b) for a, b in zip(carried_next, fresh_next, strict=True)
    )
    assert torch.equal(fresh_logits, implicit_logits)
    assert all(
        torch.equal(a, b) for a, b in zip(fresh_next, implicit_next, strict=True)
    )

    F.cross_entropy(logits, torch.tensor([1, 2])).backward()
    for tensor in (*start, *carried):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad)


def test_historical_backward_adam_and_parameter_checkpoint(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model = HybridCNNLSTM()
        images = torch.randn(2, 1, 128, 128)
        state = tuple(torch.randn_like(t).requires_grad_() for t in model.init_state(2))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        before = model.fc2.bias.detach().clone()
        logits, updated = model(images, state)
        assert all(torch.isfinite(t).all() for t in (logits, *updated))
        loss = F.cross_entropy(logits, torch.tensor([0, 2]))
        assert torch.isfinite(loss)
        loss.backward()
        for tensor in (*model.parameters(), *state):
            assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert all(torch.count_nonzero(tensor.grad) for tensor in state)
        optimizer.step()
        assert not torch.equal(before, model.fc2.bias)
        restored = HybridCNNLSTM()

    path = tmp_path / "parameters.pt"
    save_checkpoint(path, model)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert saved.keys() == dict(model.named_parameters()).keys()
    restore_checkpoint(path, restored)
    with torch.no_grad():
        expected_logits, expected_state = model.eval()(images, state)
        logits, updated = restored.eval()(images, state)
    assert torch.equal(logits, expected_logits)
    assert all(torch.equal(a, b) for a, b in zip(updated, expected_state, strict=True))
