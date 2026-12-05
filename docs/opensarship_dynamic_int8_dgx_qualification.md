# OpenSARShip dynamic INT8 qualification on DGX Spark

## Platform decision

Windows oneDNN remains the approved dynamic INT8 environment. The tested DGX
Spark ARM64 CPU environment is rejected for dynamic INT8 inference. It used
Python 3.12.3, PyTorch 2.15.0+cpu, oneDNN 3.13.3 and SVE128 at repository
revision `79ae3f54d1ba2a6b9da2b5f99b2efdcc2a72d91f`. The DGX environment passed
1,406 repository tests and 84 subtests at that revision. All four dynamic INT8
candidates subsequently failed real-data predictive qualification.

| Seed-57 validation candidate | Windows macro-F1 (%) | DGX macro-F1 (%) |
| --- | ---: | ---: |
| C2-FP32 | 51.7782 | 51.7782 |
| C2-DYN-LIN | 54.6061 | 10.1494 |
| L0-FP32 | 68.2046 | 68.2046 |
| L0-DYN-LIN | 68.0286 | 10.4167 |
| L0-DYN-LSTM | 65.9073 | 10.4167 |
| L0-DYN-BOTH | 65.9073 | 12.9513 |

Both DGX FP32 baselines reproduced their Windows confusion matrices. For all
22 inspected entries, the quantized weight integer payloads, quantization
parameters and biases matched across platforms. The five trained Windows Linear
layers agreed with an independent integer reference to relative L2 errors below
`4.5e-8`. DGX errors against that reference were approximately 102–185%.
Isolated DGX LSTM inference diverged severely with fresh zero recurrent states.
Freshly packed and reused modules produced identical outputs within each tested
environment. Repeatability and archive parity therefore coexisted with large
numerical errors on DGX.

The standalone Linear probe uses `[-9, 118, -1, 0, 1, 2, 32, 64]`, weights
formed by stacking the 8×8 identity, its negative and a zero row, signed INT8
weight scale 1 and zero point 0, and a single nonzero bias of `0.375` on the
zero row. The reduced unsigned activation lattice has scale 1 and zero point 9,
so all inputs and expected outputs are exact.

```text
Expected:   [-9, 118, -1, 0, 1, 2, 32, 64, 9, -118, 1, 0, -1, -2, -32, -64, 0.375]
DGX oneDNN: [-9, 118, -1, 0, 0, -1, -2, -32, -64, -9, 118, -1, 0, 0, -1, -2, -31.625]
```

The final DGX backend control supplied with the investigation produced these
results for the same fixture.

| Backend | `reduce_range` | Max absolute error | Bias-only output |
| --- | --- | ---: | ---: |
| oneDNN | `True` | 117.0 | -31.625 |
| oneDNN | `False` | 117.0352936 | -31.4995098 |
| QNNPACK | `True` | 0.2470551 | 0.375 |
| QNNPACK | `False` | 0.2470551 | 0.375 |

QNNPACK warned that it ignores `reduce_range=True`. Its observed error fits
within the full-range activation rounding bound of `127 / (2 × 255)`, about
`0.24902`. QNNPACK remains exploratory pending independent qualification on
trained models and the registered workload.

The reproducible failure implicates the tested oneDNN dynamic execution path.
The dispatch trace records AArch64 SVE and weight reorders. The exact defective
native kernel remains unidentified. Static INT8 Conv2d numerical fidelity on
DGX requires separate verification.

## Evidence fingerprints

The backup root is
`C:/Users/mahdi/sar_experiment_backups/opensarship-dynamic-int8/seed-0057/dgx-qualification-9.2.1b.3d/`.
It contains the complete Windows `attempt-001` tree, the three supplied DGX
files, and the standalone probe with its Windows report and boundary arrays.
All 59 copied files matched their sources byte for byte by SHA-256. The backup
includes a relative-path `SHA256SUMS.txt` covering every copied file.

| Backup file | SHA-256 |
| --- | --- |
| `SHA256SUMS.txt` | `d3e51bce085404c30e1d16e0dc08c18306c59ea01fae92a0146bf6149b6d979d` |
| `windows-attempt-001/pilot.json` | `94406b1f319e7aa32c2b47908a7b8f4952ae91da1f632d836aa1f43aed85289a` |
| `dgx/dgx-pilot-seed-0057.json` | `c43b9a6cc6fb783fa857f5fa437cbcd8b33b5f4a598d82d4982b4f9c6f401d44` |
| `dgx/dgx-int8-diagnostic-report.json` | `9d68d31da643cd2cf7f02e4efbff6cece071d9600bc22cca10f62ad3cc1dd357` |
| `dgx/dgx-int8-dispatch.txt` | `ce54b33835d840dce4084b0ef54bbf51aa424b607b5aa290731d557e12f28224` |
| `seed57-probe/int8_probe.py` | `eec79cdc370f0b462b99726f127080c8830980715d8a0f445b033fb7aa384a58` |
| `seed57-probe/windows/report.json` | `c541dec7452098671951c19feaca1e504b2882661876359c9c60ffd2ac19e07d5` |
| `seed57-probe/windows/boundaries.npz` | `f06ccfc78568b006e9c17e080f90dd671bfdc7194fb73f89eefeb7fcd962934e` |

## Numerical safeguard and provenance

The predictive pilot checks the active oneDNN operators before opening experiment
inputs. The benchmark checks one and four intra-op threads in disposable
processes using the selected CPU affinity and the measurement workers' CPU
configuration. Both checks precede plan creation and model loading. The timing
workers start separately and verify the measurement plan's source and input
fingerprints. The probes preserve the CPU RNG state and use fixed synthetic
tensors. Compatibility depends on the observed arithmetic.

The Linear oracle accumulates centered activation and weight codes as integers,
then applies their scales and adds the FP32 bias. It allows zero error on the
integer lattice and the nonzero bias-only row. The asymmetric fixture includes
interior activations that round on the reduced-range lattice. It uses the
approved eager converter and allows `4e-6` absolute error to accommodate FP32
rescaling and bias addition. The qualified Windows runtime had zero error in
all three Linear comparisons.

The LSTM probe uses the approved eager converter and a separate explicit FP32
recurrence over four steps with fresh all-zero hidden and cell states. At one,
two and four intra-op threads on Windows PyTorch 2.15.0+cpu, the maximum
absolute deviation was `0.005054` for both the sequence and final hidden state
and `0.008083` for the final cell state. A `0.01` absolute tolerance covers
these legitimate activation and weight quantization errors with headroom.
Every comparison uses zero relative tolerance. The small probes are a runtime
compatibility check. Predictive qualification remains a separate experiment.

The benchmark fingerprints the LF-normalized Python source tree under
`src/sar_classification` and the registered Strategy A study and model/campaign
configurations. It also checks the benchmark file's byte-level digest and the
pilot report's source hashes. The added probe module and changed entry points
alter the measurement-source fingerprint and the pilot provenance. A benchmark
using this revision needs a pilot produced by this revision and a fresh plan.
Resume requires the original measurement-source fingerprint and the rest of the
recorded configuration to match. Historical plans with no measurement-source
fingerprint are already incompatible with the current resume mechanism.
Historical results remain valid under their original source revisions and
settings. [Historical Windows pilot and benchmark](opensarship_dynamic_int8_pilot_results.md)

## Verify the controlled rejection on DGX

Run from the root of the updated checkout in Bash on the tested DGX environment.
The inputs below are deliberately absent. Both entry points should fail with the
oneDNN numerical error before attempting to open inputs or create output. The
benchmark uses its default four eligible logical CPUs.

```bash
set -eu
dgx_python=/home/mabid/venvs/sar-cpu-probe/bin/python
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
scratch=$(mktemp -d)

expect_rejection() {
    if log=$("$@" 2>&1); then
        printf '%s\n' "$log" 'Unexpected success' >&2
        return 1
    fi
    printf '%s\n' "$log"
    printf '%s\n' "$log" | grep -Fq 'Dynamic INT8 numerical compatibility preflight failed for oneDNN'
    test ! -e "$scratch/experiment"
}

expect_rejection "$dgx_python" -m sar_classification.compression.dynamic_pilot \
    --snapshot "$scratch/missing-snapshot" --bundle "$scratch/missing-bundle" \
    --output "$scratch/experiment/pilot"

expect_rejection "$dgx_python" -m sar_classification.compression.dynamic_benchmark \
    --snapshot "$scratch/missing-snapshot" --bundle "$scratch/missing-bundle" \
    --pilot "$scratch/missing-pilot.json" --output "$scratch/experiment/benchmark"

rmdir "$scratch"
```

The direct operator regression is also expected to fail numerically on the
tested build. In the same environment, run the lattice case by itself and
confirm pytest exits with status 1 and reports mismatched elements.

```bash
status=0
log=$("$dgx_python" -m pytest -p no:cacheprovider -q \
    'tests/test_quantize_dynamic.py::test_dynamic_int8_numerical_fidelity[linear-integer-lattice]' \
    2>&1) || status=$?
printf '%s\n' "$log"
test "$status" -eq 1
printf '%s\n' "$log" | grep -Fq 'Mismatched elements'
```
