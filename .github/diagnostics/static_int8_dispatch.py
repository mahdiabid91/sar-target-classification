"""Run from the f18d136 checkout with the hosted CI CPU wheels installed."""

import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

os.environ.setdefault("ONEDNN_VERBOSE", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, str(Path.cwd() / "src"))

import torch
from sar_classification.compression import static_numerics as fixture


def main():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().split("\n\n", 1)[0].splitlines():
            if line.partition(":")[0].strip() in {"model name", "flags", "Features"}:
                print(line)
    print("Host:", platform.platform(), platform.processor())
    print("Python:", platform.python_version(), "PyTorch:", torch.__version__)
    print("PyTorch CPU capability:", torch.backends.cpu.get_cpu_capability())
    print(torch.__config__.show())
    for name in ("ONEDNN_VERBOSE", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        print(f"{name}={os.environ.get(name, '<unset>')}")
    print("PyTorch threads:", torch.get_num_threads(), torch.get_num_interop_threads())
    torch.backends.quantized.engine = fixture.STATIC_BACKEND
    fixture.require_static_backend()
    print("Quantized backend:", torch.backends.quantized.engine, flush=True)

    original_check = fixture._check_output
    operators = ("Linear", "LinearReLU")
    seen = []
    failures = []

    def report(actual, expected, scale):
        # The pinned fixture runs ordinary Linear first, then fused LinearReLU.
        operator = operators[len(seen)]
        seen.append(operator)
        observed = actual.int_repr()
        expected_codes = expected.to(torch.uint8)
        differences = (observed != expected_codes).nonzero().tolist()
        print(f"{operator} expected codes: {expected_codes.tolist()}", flush=True)
        print(f"{operator} observed codes: {observed.tolist()}", flush=True)
        print(f"{operator} mismatch indices: {differences}", flush=True)
        try:
            original_check(actual, expected, scale)
        except AssertionError as error:
            failures.append(operator)
            print(f"{operator} exact check failed: {error}", flush=True)

    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode():
        with patch.object(fixture, "_check_output", report):
            fixture._check_linears()
    if tuple(seen) != operators:
        raise RuntimeError(f"Incomplete fixture run: {seen}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
