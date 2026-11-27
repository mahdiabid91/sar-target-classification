"""Native initialization, execution and checkpoint restoration on synthetic CPU data."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from sar_classification.training.checkpoint import restore_checkpoint, save_checkpoint
from sar_classification.training.config import load_config
from sar_classification.training.engine import (
    evaluate_with_policy,
    train_epoch_with_policy,
)
from sar_classification.training.precision import model_dtype, resolve_dtype
from sar_classification.training.runtime import make_loader

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=["cnn", "cnn_lstm"])
def tiny_config(request, tmp_path):
    name = request.param
    source = CONFIGS / f"opensarship_{name}_corrected_example.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    data["model"].update(conv_channels=[2, 2, 3], kernel_sizes=[3, 3, 3])
    if name == "cnn":
        data["model"]["hidden_dims"] = [5, 4]
    else:
        data["model"].update(lstm_hidden_size=3, dense_hidden_size=5)
    data["protocol"]["batch_size"] = 2
    data["execution"]["device"] = "cpu"
    del data["loss"]
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return load_config(path)


def test_native_initialization_and_rng_match_implicit_torch_construction(tiny_config):
    previous = torch.get_default_dtype()
    kwargs = asdict(tiny_config.model)
    del kwargs["architecture"]
    with torch.random.fork_rng(devices=[]):
        # Construct both explicit dtypes under the same float32 global default.
        try:
            torch.set_default_dtype(torch.float32)
            states = {}
            for name in ("float32", "float64"):
                dtype = resolve_dtype(name)
                config = replace(
                    tiny_config, execution=replace(tiny_config.execution, dtype=name)
                )
                torch.manual_seed(611)
                model = config.build_model()
                assert torch.get_default_dtype() is torch.float32
                actual_rng = torch.random.get_rng_state()
                states[name] = model.state_dict()

                torch.set_default_dtype(dtype)
                torch.manual_seed(611)
                native = type(model)(**kwargs)
                torch.set_default_dtype(torch.float32)
                torch.testing.assert_close(actual_rng, torch.random.get_rng_state())
                torch.testing.assert_close(
                    states[name], native.state_dict(), rtol=0, atol=0
                )

            torch.manual_seed(611)
            historical = type(model)(**kwargs)
            assert model_dtype(historical) is torch.float32
            torch.testing.assert_close(
                states["float32"], historical.state_dict(), rtol=0, atol=0
            )
            assert not torch.equal(
                states["float64"]["conv1.weight"],
                states["float32"]["conv1.weight"].double(),
            )
        finally:
            torch.set_default_dtype(previous)


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_execution_and_checkpoint_round_trip(tiny_config, name, tmp_path):
    config = replace(tiny_config, execution=replace(tiny_config.execution, dtype=name))
    dtype = resolve_dtype(config.execution.dtype)
    images = torch.randn(
        5, 1, 128, 128, dtype=torch.float32, generator=torch.Generator().manual_seed(72)
    )
    labels = torch.tensor([2, 0, 1, 2, 0], dtype=torch.long)
    dataset = TensorDataset(images, labels)

    def build():
        model = config.build_model()
        model.register_buffer("scale", torch.ones(2, dtype=dtype))
        return model

    def execute():
        torch.manual_seed(163)
        model = build()
        assert model_dtype(model) is dtype
        assert all(p.dtype == dtype for p in model.parameters())
        before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
        loader = make_loader(dataset, config)
        cached_images, cached_labels = loader.dataset.tensors
        assert cached_images.dtype is images.dtype is torch.float32
        assert cached_labels.dtype is labels.dtype is torch.long
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        batch_sizes, losses, steps = [], [], []

        def inspect_forward(_model, inputs, output):
            assert inputs[0].dtype == dtype
            batch_sizes.append(len(inputs[0]))
            if isinstance(output, tuple):
                logits, states = output
                assert all(
                    state.dtype == dtype and state.device == CPU for state in states
                )
                assert all(state.shape == (1, len(logits), 3) for state in states)
            else:
                logits = output
            assert logits.dtype == dtype

        def inspect_loss(_criterion, inputs, value):
            logits, targets = inputs
            assert logits.dtype == value.dtype == dtype
            assert targets.dtype is torch.long
            assert torch.isfinite(value)
            losses.append(value.item())

        def inspect_step(_optimizer, _args, _kwargs):
            gradients = [p.grad for p in model.parameters()]
            assert all(g is not None and g.dtype == dtype for g in gradients)
            assert all(torch.isfinite(g).all() for g in gradients)
            steps.append(1)

        step_hook = optimizer.register_step_post_hook(inspect_step)
        with (
            model.register_forward_hook(inspect_forward),
            criterion.register_forward_hook(inspect_loss),
        ):
            if hasattr(model, "init_state"):
                assert all(
                    state.dtype == dtype and not torch.count_nonzero(state)
                    for state in model.init_state(1)
                )
            training = train_epoch_with_policy(
                model,
                loader,
                criterion,
                optimizer,
                CPU,
                policy=config.execution_policy("train"),
            )
            evaluation = evaluate_with_policy(
                model, loader, criterion, CPU, policy=config.execution_policy("test")
            )
        step_hook.remove()
        assert batch_sizes == [2, 2, 1] * 2
        assert len(steps) == 3
        assert training.samples == evaluation.metrics.samples == 5
        assert training.loss == (2 * losses[0] + 2 * losses[1] + losses[2]) / 5
        assert (
            evaluation.metrics.loss == (2 * losses[3] + 2 * losses[4] + losses[5]) / 5
        )
        assert evaluation.targets == labels.tolist()
        assert any(
            not torch.equal(t, before[key]) for key, t in model.state_dict().items()
        )

        predictions = []
        with torch.inference_mode():
            for features in images.split(2):
                output = model(features.to(dtype))
                logits = output[0] if isinstance(output, tuple) else output
                predictions.extend(logits.argmax(1).tolist())
        assert evaluation.predictions == predictions
        assert evaluation.metrics.correct == sum(
            label == pred
            for label, pred in zip(labels.tolist(), predictions, strict=True)
        )
        return model, training, evaluation

    with torch.random.fork_rng(devices=[]):
        model, training, evaluation = execute()
        repeated, repeated_training, repeated_eval = execute()
        torch.testing.assert_close(
            model.state_dict(), repeated.state_dict(), rtol=0, atol=0
        )
        assert training == repeated_training and evaluation == repeated_eval
        assert training.accounting == repeated_training.accounting
        assert evaluation.metrics.accounting == repeated_eval.metrics.accounting

        path = tmp_path / "synthetic.pt"
        save_checkpoint(path, model)
        restored = build()
        restore_checkpoint(path, restored)
        torch.testing.assert_close(
            model.state_dict(), restored.state_dict(), rtol=0, atol=0
        )
        assert (
            evaluate_with_policy(
                restored,
                make_loader(dataset, config),
                nn.CrossEntropyLoss(),
                CPU,
                policy=config.execution_policy("test"),
            )
            == evaluation
        )

        mismatched = restored.to(
            torch.float32 if dtype is torch.float64 else torch.float64
        )
        with pytest.raises(ValueError, match="Incompatible checkpoint tensor"):
            restore_checkpoint(path, mismatched)


def test_policy_engine_rejects_mixed_model_dtypes(tiny_config):
    model = tiny_config.build_model()
    model.register_buffer("double_buffer", torch.ones(1, dtype=torch.float64))
    dataset = TensorDataset(
        torch.zeros(1, 1, 128, 128), torch.zeros(1, dtype=torch.long)
    )
    with pytest.raises(ValueError, match="floating buffers must share a dtype"):
        evaluate_with_policy(
            model,
            make_loader(dataset, tiny_config),
            nn.CrossEntropyLoss(),
            CPU,
            policy=tiny_config.execution_policy("test"),
        )
