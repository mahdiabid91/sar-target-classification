"""Run the hosted CPU regression with an evidence-based static INT8 policy."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from sar_classification.compression import (
    mixed_artifact,
    quantize_mixed,
    static_numerics,
    static_pilot,
)

_DYNAMIC_SMOKE = (
    "tests/test_quantize_dynamic.py::test_frozen_candidate_conversion_and_exact_restricted_reload",
    "tests/test_quantize_dynamic.py::test_l0_passes_fresh_zero_states_and_remains_batch_slot_independent",
    "tests/test_quantize_dynamic.py::test_dynamic_int8_numerical_fidelity",
)
_STATIC_SMOKE = "tests/test_quantize_static.py::test_static_int8_numerical_smoke"
_STATIC_MODULE = "tests/test_quantize_static.py"
_PILOT_MODULE = "tests/test_static_pilot.py"
_MIXED_MODULE = "tests/test_quantize_mixed.py"
_MIXED_SMOKE = f"{_MIXED_MODULE}::test_mixed_int8_smoke"
_MIXED_REJECTION = (
    f"{_MIXED_MODULE}::test_mixed_numerical_failure_precedes_inputs_and_repacking[static]",
    f"{_MIXED_MODULE}::test_mixed_numerical_failure_precedes_inputs_and_repacking[dynamic]",
)
# Exact node IDs only. A missing ID is a policy error, so test changes require review.
_INCOMPATIBLE_ONLY_OMISSIONS = (
    _STATIC_SMOKE,
    f"{_STATIC_MODULE}::test_static_preflight_preserves_rng_settings_and_is_independent",
    f"{_STATIC_MODULE}::test_static_preflight_rejects_repeatable_finite_code_fault[LinearReLU]",
    *(
        f"{_STATIC_MODULE}::{test}[{candidate}]"
        for test in (
            "test_stock_parity_and_calibration_qparams",
            "test_operator_coverage_boundaries_and_exact_reload",
            "test_l0_fresh_state_and_sequence_semantics",
            "test_save_rejects_changed_activation_qparams",
        )
        for candidate in ("C2-STATIC", "L0-STATIC")
    ),
    f"{_STATIC_MODULE}::test_calibration_rejects_malformed_input_and_order",
    *(
        f"{_STATIC_MODULE}::test_conversion_faults_fail_closed[{fault}]"
        for fault in ("wrong-observer", "uninitialized", "weight-code")
    ),
    f"{_STATIC_MODULE}::test_reload_rejects_malformed_metadata_and_tensors",
    f"{_PILOT_MODULE}::test_fresh_cli_configures_cpu_and_runs_only_static_preflight",
    f"{_PILOT_MODULE}::test_quantized_group_reloads_and_scores_without_dynamic_operators[C2-3712384]",
    f"{_PILOT_MODULE}::test_quantized_group_reloads_and_scores_without_dynamic_operators[L0-4002048]",
    _MIXED_SMOKE,
    f"{_MIXED_MODULE}::test_calibrates_only_the_trunk_and_preserves_source",
)


def probe_static(record):
    """Observe the unmodified arithmetic fixtures and accept one exact signature."""
    operators = ("ConvReLU2d", "MaxPool2d", "Linear", "LinearReLU")
    seen = []
    compatible = True
    check_output = static_numerics._check_output

    def observe(actual, expected, scale):
        nonlocal compatible
        operator = operators[len(seen)]
        seen.append(operator)
        codes = actual.int_repr()
        reference = expected.to(torch.uint8)
        if codes.shape != reference.shape:
            raise AssertionError(f"{operator} output shape differs from the oracle")
        differences = (codes != reference).nonzero().tolist()
        record(f"{operator}: {len(differences)}/{reference.numel()} code mismatches")
        if operator in ("Linear", "LinearReLU"):
            record(f"{operator} expected codes: {reference.tolist()}")
            record(f"{operator} observed codes: {codes.tolist()}")
        if differences:
            record(f"{operator} mismatch indices: {differences[:16]}")
        if (
            operator == "Linear"
            and tuple(reference.shape) == (3, 5)
            and differences == [[0, 0]]
            and reference[0, 0].item() == 133
            and codes[0, 0].item() == 131
        ):
            compatible = False
            # Only in the CI observer, verify metadata and dequantization
            # against the documented saturated code, then check fused Linear too.
            expected = expected.clone()
            expected[0, 0] = 131
        check_output(actual, expected, scale)

    backend = torch.backends.quantized
    previous = backend.engine
    backend.engine = static_numerics.STATIC_BACKEND
    try:
        with patch.object(static_numerics, "_check_output", observe):
            static_numerics.require_static_numerics()
    finally:
        backend.engine = previous
    if tuple(seen) != operators:
        raise RuntimeError(f"Incomplete static oracle execution: {seen}")
    return compatible


def verify_pilot_rejection():
    """Verify the production static pilot and mixed guards in a fresh process."""
    static_pilot._configure_cpu()
    if probe_static(print):
        raise RuntimeError("The documented mismatch is absent at pilot thread settings")

    class UntouchedInput:
        def __fspath__(self):
            raise AssertionError("Production code accessed an experiment path")

        def __iter__(self):
            raise AssertionError("Production code accessed calibration batches")

    def expect_rejection(operation, *args, **kwargs):
        try:
            operation(*args, **kwargs)
        except RuntimeError as error:
            if (
                "Static INT8 numerical compatibility preflight failed for oneDNN "
                "(static Linear"
                not in str(error)
                or not isinstance(error.__cause__, AssertionError)
            ):
                raise
        else:
            raise RuntimeError(f"{operation.__name__} accepted the rejected backend")

    with TemporaryDirectory() as directory:
        output = Path(directory) / "output"
        expect_rejection(
            static_pilot.run_pilot, UntouchedInput(), UntouchedInput(), output
        )
        if list(Path(directory).iterdir()):
            raise RuntimeError("The rejected pilot created output")
    print("Production pilot rejected static arithmetic before input access or output.")
    expect_rejection(
        quantize_mixed.quantize_mixed_model,
        None,
        UntouchedInput(),
        calibration=quantize_mixed.StaticCalibration("ci-synthetic", 1, 1),
    )
    expect_rejection(mixed_artifact.load_mixed_artifact, UntouchedInput())
    print(
        "Production mixed conversion and reload rejected static arithmetic before input access."
    )


class Regression:
    def __init__(self, compatible):
        self.omit = () if compatible else _INCOMPATIBLE_ONLY_OMISSIONS
        self.smoke = (*_DYNAMIC_SMOKE, *_MIXED_REJECTION)
        if compatible:
            self.smoke += (_STATIC_SMOKE, _MIXED_SMOKE)
        self.selected = set()
        self.mandatory = set()
        self.passed = set()
        self.started = set()
        self.skipped = set()
        self.failed = set()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        omitted = [item for item in items if item.nodeid in self.omit]
        missing = set(self.omit) - {item.nodeid for item in omitted}
        if missing:
            raise pytest.UsageError(f"Stale static CI omissions: {sorted(missing)}")
        if omitted:
            config.hook.pytest_deselected(items=omitted)
            items[:] = [item for item in items if item.nodeid not in self.omit]
        self.selected = {item.nodeid for item in items}
        for test in self.smoke:
            matches = {
                node
                for node in self.selected
                if node == test or node.startswith(test + "[")
            }
            if not matches:
                raise pytest.UsageError(
                    f"Mandatory INT8 smoke test not collected: {test}"
                )
            self.mandatory.update(matches)

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped.add(report.nodeid)
        if report.failed:
            self.failed.add(report.nodeid)

    def pytest_runtest_logreport(self, report):
        self.started.add(report.nodeid)
        self.pytest_collectreport(report)
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.passed.add(report.nodeid)

    def report(self, lines):
        mandatory_failed = self.mandatory - (self.passed - self.skipped - self.failed)
        lines.append(
            f"Selected {len(self.selected)} tests. Started {len(self.started)}. "
            f"Mandatory smoke tests passed: {len(self.mandatory - mandatory_failed)}"
            f"/{len(self.mandatory)}. Policy omissions: {len(self.omit)}."
        )
        for label, nodes in (
            ("Mandatory smoke tests executed", self.mandatory & self.started),
            (
                "Static and mixed regression tests started",
                {
                    node
                    for node in self.started
                    if node.partition("::")[0]
                    in (_STATIC_MODULE, _PILOT_MODULE, _MIXED_MODULE)
                },
            ),
            ("Policy omissions from ordinary regression", self.omit),
            ("Selected tests never started", self.selected - self.started),
            ("Pytest skips or expected failures", self.skipped),
            ("Pytest failures", self.failed),
            ("Mandatory smoke tests without a clean pass", mandatory_failed),
        ):
            if nodes:
                lines.extend(
                    ("", f"**{label}**", "", *(f"- `{node}`" for node in sorted(nodes)))
                )
        return bool(mandatory_failed)


def run(*, basetemp=None, quiet=False):
    lines = ["## CPU regression and INT8 qualification", ""]

    def record(message):
        print(message, flush=True)
        lines.append(f"- `{message}`")

    try:
        lines.extend(("**Independent static oracle**", ""))
        compatible = probe_static(record)
        lines.append("")
        if not compatible:
            lines.extend(
                (
                    (
                        "**Documented hardware rejection detected.** "
                        "Positive static and mixed backend qualification was NOT established."
                    ),
                    "",
                    (
                        "The independent oracle ran the compact static smoke fixture. "
                        "Its positive pytest assertion is excluded below."
                    ),
                    "",
                )
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.ci_cpu_regression",
                    "--verify-rejection",
                ],
                env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
                check=True,
            )
            lines.extend(
                (
                    (
                        "The production static pilot rejected execution before input access or output. "
                        "Production mixed conversion and reload rejected execution before input access."
                    ),
                    "",
                )
            )
        regression = Regression(compatible)
        pytest_args = ["-p", "no:cacheprovider", "--durations=10"]
        if basetemp is not None:
            pytest_args.extend(("--basetemp", basetemp))
        if quiet:
            pytest_args.append("-q")
        status = pytest.main(pytest_args, plugins=[regression])
        mandatory_failed = regression.report(lines)
        if status or mandatory_failed:
            lines.extend(("", "**Unexpected regression or mandatory smoke failure.**"))
            return int(status or 1)
        lines.extend(
            (
                "",
                "**Complete backend qualification.**"
                if compatible
                else "**Documented hardware rejection.** CI policy and rejection safeguards passed.",
            )
        )
        return 0
    except Exception as error:
        lines.extend(
            (
                "",
                "**Unexpected qualification failure.**",
                "",
                str(error),
                "",
                "Regression tests were not completed.",
            )
        )
        raise
    finally:
        summary = "\n".join(lines) + "\n"
        print(summary)
        if destination := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(destination).open("a", encoding="utf-8") as stream:
                stream.write(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-rejection", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--basetemp", help="pytest temporary directory")
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="use quiet pytest output"
    )
    options = parser.parse_args()
    if options.verify_rejection:
        verify_pilot_rejection()
    else:
        sys.exit(run(basetemp=options.basetemp, quiet=options.quiet))
