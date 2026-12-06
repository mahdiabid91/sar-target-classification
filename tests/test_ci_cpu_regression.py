"""Verify that hosted regression selection fails closed."""

from types import SimpleNamespace

import pytest
import torch
from torch.ao.nn import quantized as nnq
from torch.ao.nn.intrinsic import quantized as nniq

from scripts import ci_cpu_regression as _CI


@pytest.mark.parametrize(
    "ordinary_code, fused_fault, compatible",
    [(133, False, True), (131, False, False), (132, False, None), (131, True, None)],
)
def test_classification_requires_the_exact_static_signature(
    monkeypatch, ordinary_code, fused_fault, compatible
):
    if "onednn" not in torch.backends.quantized.supported_engines:
        pytest.skip("This policy test needs the oneDNN backend")

    def replace_code(layer_type, code):
        forward = layer_type.forward

        def altered(self, inputs):
            output = forward(self, inputs)
            codes = output.int_repr()
            codes[0, 0] = code
            return torch._make_per_tensor_quantized_tensor(
                codes, output.q_scale(), output.q_zero_point()
            )

        monkeypatch.setattr(layer_type, "forward", altered)

    replace_code(nnq.Linear, ordinary_code)
    if fused_fault:
        replace_code(nniq.LinearReLU, 138)
    records = []
    if compatible is None:
        with pytest.raises(RuntimeError, match="Static INT8 numerical compatibility"):
            _CI.probe_static(records.append)
    else:
        assert _CI.probe_static(records.append) is compatible
    assert any(line.startswith("Linear expected codes: [[133,") for line in records)
    assert any(
        line.startswith(f"Linear observed codes: [[{ordinary_code},")
        for line in records
    )


@pytest.mark.parametrize("compatible", [True, False])
def test_collection_deselects_exact_ids_only_and_keeps_mandatory_tests(compatible):
    policy = _CI.Regression(compatible)
    dynamic = [f"{node}[a]" for node in _CI._DYNAMIC_SMOKE]
    rejection = list(_CI._MIXED_REJECTION)
    keep = (
        "tests/test_quantize_static.py::test_convolution_registered_geometries[probe]"
    )
    similar = {
        test + "_different_test" for test in (_CI._STATIC_SMOKE, _CI._MIXED_SMOKE)
    }
    nodes = {*dynamic, *rejection, *_CI._INCOMPATIBLE_ONLY_OMISSIONS, keep, *similar}
    items = [SimpleNamespace(nodeid=node) for node in nodes]
    deselected = []

    def remember_deselected(items):
        deselected.extend(items)

    config = SimpleNamespace(
        hook=SimpleNamespace(pytest_deselected=remember_deselected)
    )

    policy.pytest_collection_modifyitems(config, items)

    omissions = set() if compatible else set(_CI._INCOMPATIBLE_ONLY_OMISSIONS)
    assert {item.nodeid for item in deselected} == omissions
    assert {item.nodeid for item in items} == nodes - omissions
    assert policy.mandatory == set(dynamic + rejection) | (
        {_CI._STATIC_SMOKE, _CI._MIXED_SMOKE} if compatible else set()
    )
    if not compatible:
        with pytest.raises(pytest.UsageError, match="Stale static CI omissions"):
            policy.pytest_collection_modifyitems(config, items)


def test_missing_or_skipped_mandatory_smoke_fails():
    policy = _CI.Regression(compatible=True)
    items = [
        SimpleNamespace(nodeid=node)
        for node in policy.smoke
        if node != _CI._MIXED_SMOKE
    ]
    with pytest.raises(
        pytest.UsageError, match="Mandatory INT8 smoke test not collected"
    ):
        policy.pytest_collection_modifyitems(None, items)

    items.append(SimpleNamespace(nodeid=_CI._MIXED_SMOKE))
    policy.pytest_collection_modifyitems(None, items)
    policy.passed.update(policy.mandatory)
    assert not policy.report([])
    policy.pytest_runtest_logreport(
        SimpleNamespace(
            nodeid=_CI._MIXED_SMOKE, skipped=True, failed=False, when="setup"
        )
    )
    assert policy.report([])
