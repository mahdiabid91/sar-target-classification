"""Independent constructor and shape-propagation references for metadata verification."""

from dataclasses import replace

import pytest

from sar_classification.analysis.config_complexity import analyze_config
from sar_classification.analysis.model_complexity import inspect_model
from sar_classification.compression.pruning_plan import analytical_complexity
from sar_classification.compression.structured_pruning import REPO, arm_config
from sar_classification.training.config import load_config


@pytest.mark.parametrize("family", ["C2", "L0"])
@pytest.mark.parametrize("level", ["Control", "P12.5", "P25", "P50"])
def test_pruning_config_matches_both_independent_references(family, level):
    arm = f"{family}-{level}" + ("-W" if level == "P12.5" else "")
    config = arm_config(arm, 57, ".").model
    report, shapes = analyze_config(config)
    assert report == analytical_complexity(arm) == inspect_model(config)
    params = dict(config.build().named_parameters())
    assert shapes == {name: tuple(p.shape) for name, p in params.items()}
    assert report["parameters"] == sum(p.numel() for p in params.values())


@pytest.mark.parametrize(
    "path",
    sorted(
        (REPO / "configs").glob(
            "opensarship_model_selection_screening_*_unweighted.json"
        )
    ),
    ids=lambda path: path.stem,
)
def test_selection_configs(path):
    config = load_config(path).model
    assert analyze_config(config)[0] == inspect_model(config)


def test_varied_and_unsupported_configs():
    cnn = replace(
        arm_config("C2-Control", 57, ".").model,
        in_channels=3,
        conv_channels=(3, 4, 7),
        kernel_sizes=(3, 6, 1),
        hidden_dims=(13, 11),
    )
    hybrid = replace(
        arm_config("L0-Control", 57, ".").model,
        conv_channels=(2, 5, 9),
        kernel_sizes=(2, 1, 5),
        lstm_hidden_size=6,
        dense_hidden_size=7,
    )
    for config in (cnn, hybrid):
        assert analyze_config(config)[0] == inspect_model(config)
    with pytest.raises(ValueError, match="Unsupported"):
        analyze_config(object())
