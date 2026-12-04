# OpenSARShip seed-57 dynamic INT8 pilot results

Task 9.2.1b.2 · 3 December 2026

The seed-57 development validation results select **C2-DYN-LIN** and
**L0-DYN-LIN**. Each passed all eight primary qualification checks.
Quantizing L0's LSTM reduced macro-F1 by 2.30 percentage points in both
recurrent variants, exceeding the 1.00-point limit. Selection uses the
batch-32 results and applies to this seed. The study calls for five matched
seeds before final qualification. [Compression protocol](opensarship_compression_protocol.md)

## Checkpoints and validation input

The Strategy A source is the registered
`C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting`
snapshot. The completion record ties both checkpoints to fitting revision
`544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6`. The resolver matched the independent
fitting artifact hashes, checked the selected epochs, restored finite FP32
weights and matched the parsed run configurations to their frozen templates.
[Fitting completion record](results/opensarship_final_fitting/records/fitting_completion_manifest.json) ·
[C2 config](../configs/opensarship_final_fitting_a_c2.json) ·
[L0 config](../configs/opensarship_final_fitting_a_l0.json)

| Model | Checkpoint under snapshot | Epoch | Parameters | SHA-256 |
|---|---|---:|---:|---|
| C2 | `a-c2/seed-0057/attempt-001/best_model.pt` | 13 | 3,713,091 | `0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736` |
| L0 | `a-l0/seed-0057/attempt-001/best_model.pt` | 20 | 6,168,579 | `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` |

The local bundle is `artifacts/sar_reproduction`. Its validation manifest is
`historical_archive/data/OpenSARShip/metadata/BCC_GRD_min70_torch/valid_split.txt`
under that bundle. The SHA-256 is
`d3ffebdea4bd478e579fb1fd507105e9e34eab572d2afbe4adca257a773b7ff7`.
All 135 TIFFs and 20 referenced scene XMLs matched the registered bundle
inventory. The manifest contains 25 Cargo, 84 Bulk Carrier and 26 Container
Ship rows. The ordered identifier digest is
`c10e953382fe31922363f20c10c43d24c55cbb010969dab308da8ea14573a02b`.
The ordered identifier-label digest is
`068d5fbe7a7e2598176bcc8ffbff6ced43e37e727b3ac72fef21a0e91b5a6f85`.

The historical transform selects calibrated TIFF channel index 1, applies
zero padding and the historical half-up center crop, then normalizes to
single-channel 128×128 FP32 with mean and standard deviation 0.5. All six
configurations consumed the same ordered inputs in four full batches plus
the intact seven-image tail. Singleton scoring used the same 135 rows.
L0 started every forward with fresh CPU FP32 hidden and cell states.

The scoring host was an Intel Core i7-13700H on Windows 11 build 26200,
with Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and NumPy
2.5.4. PyTorch reported AVX2 dispatch, oneDNN 3.13.3 and an active
`onednn` quantization backend. Scoring used four intra-op threads and
one inter-op thread with deterministic algorithms enabled.

## Predictive performance

Rates are percentages. Parentheses show signed differences from the
matched FP32 model in percentage points or cross-entropy units.

| Configuration | Accuracy | Balanced accuracy | Macro-F1 | Cross-entropy |
|---|---:|---:|---:|---:|
| C2-FP32 | 71.85 | 54.43 | 51.78 | 0.629113 |
| C2-DYN-LIN | 71.11 (−0.74) | 56.74 (+2.31) | 54.61 (+2.83) | 0.657551 (+0.028438) |
| L0-FP32 | 76.30 | 64.30 | 68.20 | 0.574496 |
| L0-DYN-LIN | 76.30 (0.00) | 64.30 (0.00) | 68.03 (−0.18) | 0.574879 (+0.000383) |
| L0-DYN-LSTM | 68.89 (−7.41) | 64.08 (−0.22) | 65.91 (−2.30) | 0.638570 (+0.064074) |
| L0-DYN-BOTH | 68.89 (−7.41) | 64.08 (−0.22) | 65.91 (−2.30) | 0.638708 (+0.064212) |

### Per-class scores at batch size 32

Each class cell shows precision / recall / F1 in percent, then true positives
and their signed change from matched FP32.

| Configuration | Cargo | Bulk Carrier | Container Ship |
|---|---|---|---|
| C2-FP32 | 0.00 / 0.00 / 0.00 · 0 | 72.48 / 94.05 / 81.87 · 79 | 78.26 / 69.23 / 73.47 · 18 |
| C2-DYN-LIN | 14.29 / 4.00 / 6.25 · 1 (+1) | 73.53 / 89.29 / 80.65 · 75 (−4) | 76.92 / 76.92 / 76.92 · 20 (+2) |
| L0-FP32 | 53.33 / 32.00 / 40.00 · 8 | 75.49 / 91.67 / 82.80 · 77 | 100.00 / 69.23 / 81.82 · 18 |
| L0-DYN-LIN | 50.00 / 32.00 / 39.02 · 8 (0) | 76.24 / 91.67 / 83.24 · 77 (0) | 100.00 / 69.23 / 81.82 · 18 (0) |
| L0-DYN-LSTM | 34.29 / 48.00 / 40.00 · 12 (+4) | 76.83 / 75.00 / 75.90 · 63 (−14) | 100.00 / 69.23 / 81.82 · 18 (0) |
| L0-DYN-BOTH | 34.29 / 48.00 / 40.00 · 12 (+4) | 76.83 / 75.00 / 75.90 · 63 (−14) | 100.00 / 69.23 / 81.82 · 18 (0) |

Confusion matrices use true rows and predicted columns in Cargo, Bulk
Carrier, Container Ship order.

| Configuration | Batch-32 confusion matrix |
|---|---|
| C2-FP32 | `[[0,24,1],[1,79,4],[2,6,18]]` |
| C2-DYN-LIN | `[[1,22,2],[5,75,4],[1,5,20]]` |
| L0-FP32 | `[[8,17,0],[7,77,0],[0,8,18]]` |
| L0-DYN-LIN | `[[8,17,0],[7,77,0],[1,7,18]]` |
| L0-DYN-LSTM | `[[12,13,0],[21,63,0],[2,6,18]]` |
| L0-DYN-BOTH | `[[12,13,0],[21,63,0],[2,6,18]]` |

### Singleton sensitivity

At batch size 1, each INT8 candidate had the same confusion matrix and
classification rates as its matched singleton FP32. Every C2 row had 71.85%
accuracy, 54.43% balanced accuracy and 51.78% macro-F1. Every L0 row had
76.30%, 64.30% and 68.20%, respectively. The two recurrent INT8 variants
each gained 2.30 points of macro-F1 from batch size 32 to 1.
The saved aggregates establish agreement at the confusion-matrix level.
The pilot did not retain ordered predictions for an image-by-image comparison.

| Configuration | B=1 cross-entropy | Difference from matched B=1 FP32 |
|---|---:|---:|
| C2-FP32 | 0.629113 | 0.000000 |
| C2-DYN-LIN | 0.629291 | +0.000178 |
| L0-FP32 | 0.574496 | 0.000000 |
| L0-DYN-LIN | 0.574365 | −0.000131 |
| L0-DYN-LSTM | 0.573858 | −0.000638 |
| L0-DYN-BOTH | 0.573730 | −0.000766 |

## Serialized artifacts and qualification

The FP32 sizes are the verified original parameter-only checkpoint
archives. The INT8 sizes include the restricted archive metadata and all
required tensors. The ratio is paired FP32 bytes divided by INT8 bytes.

| Configuration | Archive bytes | Bytes saved | Size reduction | Ratio | INT8 weight elements |
|---|---:|---:|---:|---:|---:|
| C2-FP32 | 14,856,530 | 0 | 0.00% | 1.0000× | 0 |
| C2-DYN-LIN | 14,364,533 | 491,997 | 3.31% | 1.0343× | 164,224 |
| L0-FP32 | 24,679,064 | 0 | 0.00% | 1.0000× | 0 |
| L0-DYN-LIN | 18,387,061 | 6,292,003 | 25.50% | 1.3422× | 2,097,536 |
| L0-DYN-LSTM | 24,476,937 | 202,127 | 0.82% | 1.0083× | 67,584 |
| L0-DYN-BOTH | 18,184,393 | 6,494,671 | 26.32% | 1.3572× | 2,165,120 |

Every INT8 archive reloaded into a fresh CPU model with `weights_only=True`
and reproduced bit-exact FP32 logits on controlled real batches of 1, 8, 32
and 7 images. The separate operator trace confirmed three FP32 convolutions
per model and the corresponding dynamic Linear or LSTM invocations. Archive
SHA-256 values, operator counts, payload estimates and signed per-class
deltas appear in `pilot.json`.

| Candidate | Macro-F1 | Balanced accuracy | Cargo F1 | Cargo TP | Container Ship F1 | Container Ship TP | Smaller | Restricted reload |
|---|---|---|---|---|---|---|---|---|
| C2-DYN-LIN | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| L0-DYN-LIN | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| L0-DYN-LSTM | Fail | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| L0-DYN-BOTH | Fail | Pass | Pass | Pass | Pass | Pass | Pass | Pass |

## CPU timing

The timer covered completed model forwards on preprocessed contiguous FP32
batches. Every process used one inter-op thread and ran 20 warm-up batches and
100 timed batches per size. Each within-process p95 uses nearest rank.
Aggregate medians summarize three processes, and speedup is the median of
the paired FP32-to-candidate median latency ratios at the same batch size and
thread count. Throughput divides timed image count by total timed seconds
within each process.

The benchmark used AC power and the Windows Balanced power plan on logical
CPUs 0, 2, 4 and 6. Windows reported a loss of AC power during the second
four-thread L0 comparison. After AC power returned, the benchmark reused 26
process records from complete matched groups, repeated the interrupted group
in full, and finished the third four-thread repetition. The original process
records are preserved. Numeric idle readings for the reused processes were
held in the interrupted runner and are unavailable. The runner had passed
its idle and power checks before starting each of those processes. The final
summary covers 36 processes, 108 timing cells and 10,800 raw samples.
System RAM utilization was reported to be high. The records contain sampled
process RSS. System memory and paging were not logged alongside the timing
samples, so the effect of memory pressure is unknown.

### Benchmark source provenance

The original benchmark source was reconstructed from the implementation
session's saved patches and formatting steps. Both snapshots match the raw
byte SHA-256 values in their process records:

| Source | SHA-256 | Records in the combined summary |
|---|---|---:|
| Original | `88c0c1b96c5b77300aa6b49baa2ec0b9b17c42e4f057a92c6722049982040bda` | 26 |
| Resumed | `efff2ecab17f5103a33a22c30bd312e448fcb72550d9ab285b49430d42ac27aa` | 10 |

The source diff shows changes to interruption recovery, power-plan matching
at resume, process-record naming and references, and a worker check that
refuses an existing output. The two versions use the same checkpoint and
artifact loading, input preparation, thread and affinity settings, batch
schedule, warm-up, inference mode, timing boundaries, RSS sampling and
aggregation formulas. They also use the same comparison order, CPU idle
check and power probes for newly measured processes. This establishes
equivalence of the measurement procedure. The missing idle readings, AC
interruption, unmeasured memory pressure and observed variability still
limit what the timings establish about host conditions. The timings are
preliminary seed-57, model-only observations.

### One intra-op thread

Latency cells show median / p95 batch latency in milliseconds. Throughput
cells show images per second.

| Configuration | B=1 ms | B=1 img/s | B=1 speedup | B=8 ms | B=8 img/s | B=8 speedup | B=32 ms | B=32 img/s | B=32 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C2-FP32 | 66.73 / 76.48 | 14.98 | 1.000× | 545.05 / 618.21 | 14.79 | 1.000× | 2237.45 / 2437.09 | 14.53 | 1.000× |
| C2-DYN-LIN | 67.53 / 81.26 | 14.27 | 1.001× | 567.11 / 632.85 | 14.06 | 0.961× | 2144.74 / 2389.69 | 16.17 | 1.057× |
| L0-FP32 | 99.04 / 112.59 | 9.83 | 1.000× | 749.69 / 825.39 | 10.63 | 1.000× | 3077.81 / 3354.00 | 10.46 | 1.000× |
| L0-DYN-LIN | 104.51 / 122.93 | 9.45 | 0.933× | 767.49 / 844.13 | 10.43 | 0.978× | 3083.29 / 3309.14 | 10.80 | 1.005× |
| L0-DYN-LSTM | 72.98 / 76.67 | 13.73 | 1.013× | 587.28 / 908.82 | 11.90 | 1.277× | 3051.63 / 3305.99 | 11.53 | 1.025× |
| L0-DYN-BOTH | 107.66 / 122.50 | 9.32 | 0.886× | 782.22 / 859.53 | 10.46 | 0.967× | 3012.55 / 3269.81 | 11.86 | 1.038× |

### Four intra-op threads

| Configuration | B=1 ms | B=1 img/s | B=1 speedup | B=8 ms | B=8 img/s | B=8 speedup | B=32 ms | B=32 img/s | B=32 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C2-FP32 | 13.82 / 16.46 | 70.15 | 1.000× | 112.93 / 127.43 | 69.56 | 1.000× | 501.69 / 558.55 | 62.23 | 1.000× |
| C2-DYN-LIN | 16.29 / 20.49 | 59.74 | 0.848× | 117.03 / 125.82 | 67.57 | 0.965× | 635.48 / 759.88 | 51.37 | 0.789× |
| L0-FP32 | 23.08 / 24.99 | 42.84 | 1.000× | 170.80 / 177.21 | 47.37 | 1.000× | 806.78 / 894.43 | 40.38 | 1.000× |
| L0-DYN-LIN | 23.13 / 25.25 | 42.53 | 0.997× | 159.65 / 183.03 | 49.00 | 0.989× | 670.97 / 775.84 | 46.63 | 1.035× |
| L0-DYN-LSTM | 25.18 / 28.99 | 38.69 | 0.917× | 177.54 / 200.67 | 44.89 | 0.934× | 686.87 / 766.40 | 45.99 | 0.984× |
| L0-DYN-BOTH | 26.39 / 29.05 | 37.29 | 0.874× | 167.87 / 203.73 | 46.44 | 0.951× | 688.02 / 758.81 | 46.10 | 1.000× |

C2-DYN-LIN took longer at batch sizes 1 and 32 in every four-thread
repetition. Its one-thread batch-32 ratios ranged from 0.975× to 1.424×.
L0-DYN-LIN was faster at batch size 32 with four threads in all three
repetitions, with ratios of 1.035×, 1.202× and 1.004×. Its four-thread
singleton result was effectively unchanged at 0.997×. These measurements
support a workload-specific latency result for L0-DYN-LIN and a size
reduction for both selected candidates.

## Reproduction

Run from the repository root in PowerShell. Use a fresh attempt path for each
reproduction. Generated JSON and INT8 archives are under the Git-ignored
`artifacts/opensarship-dynamic-int8/seed-0057/` tree.
The recorded attempt is `attempt-001`. Its `pilot.json` contains the scoring
record, `benchmark/` holds the original raw timings, and
`benchmark-resumed/benchmark.json` contains the combined summary and
references to the 36 process records. The remaining files in
`benchmark-resumed/` hold the ten new process records.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$py = '.venv/Scripts/python.exe'
$snapshot = 'C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting'
$bundle = 'artifacts/sar_reproduction'
$out = 'artifacts/opensarship-dynamic-int8/seed-0057/attempt-002'

& $py -m sar_classification.compression.dynamic_pilot --snapshot $snapshot --bundle $bundle --output $out
& $py -m sar_classification.compression.dynamic_benchmark --snapshot $snapshot --bundle $bundle --pilot "$out/pilot.json" --output "$out/benchmark" --cores 0 2 4 6
```

The model-only timer uses contiguous preprocessed FP32 validation batches
at sizes 1, 8 and 32. Its fixed cyclic schedule gives each timed batch the
requested size. Scoring uses the separate validation schedule with its real
tail. Preprocessing-inclusive timing remains outstanding. The protocol
specifies fitting rows for that workload.

For future interrupted runs, use the same benchmark source and measurement
configuration, a fresh output directory and `--resume-from` pointing to the
interrupted directory. The runner checks `benchmark-plan.json` against the
current inputs and configuration, including a content fingerprint of the
Python source under `src/sar_classification` and the registered Strategy A
study and C2/L0 configurations. Workers check the same fingerprint before
timing. Resume rejects plans with a missing or different fingerprint,
including earlier schema-2 plans that predate this field. The runner
validates the completed groups listed in `completed-groups.json` and
computes summaries from their raw timings.
It repeats the first group without a completion entry in full. The schema-1
historical directories predate the required plan and completion records and
cannot be used as inputs to the schema-2 resume command.

### Evidence backup

- Preserve the entire `attempt-001` directory. It contains `pilot.json`, the
  six candidate JSON files, all four restricted INT8 `.pt` archives, the
  original `benchmark/` and `benchmark-resumed/` directories, and
  `regression-final-junit.xml`. Keep the three excluded raw records from
  the interrupted L0 group with the original benchmark directory.
- Preserve `attempt-001-source/` alongside the attempt. It holds
  `dynamic_benchmark-original.py` and `dynamic_benchmark-resumed.py`
  with the exact bytes that match the recorded hashes.
- Keep `attempt-001-corrective-regression.xml` alongside the attempt. It
  records the separate Windows regression after the resume validation changes.
- Keep both registered source run directories,
  `a-c2/seed-0057/attempt-001` and `a-l0/seed-0057/attempt-001`, under
  the evaluated fitting snapshot. Preserve the validation bundle at
  `artifacts/sar_reproduction` with its `inventory.json`.

The historical `benchmark-resumed/benchmark.json` references the reused
records by absolute path and the ten new records relative to its own
directory. When verifying a relocated backup, map the original absolute
`benchmark/` prefix to the restored directory and resolve the relative
entries beside the summary. Preserve the archived JSON byte for byte and
apply path remapping in the verifier or in a separate working copy.

## Repository checks

The full Windows regression suite passed with 1,333 tests and 84 subtests.
One packaging test skipped because the process lacked the Windows symlink
privilege. The initial attempt hit Windows path-length errors in fixture
setup. The rerun used a short temporary root with the pytest cache provider
disabled. The final regression record is `regression-final-junit.xml` in the
pilot attempt directory. Ruff lint, Ruff formatting and Git whitespace checks
passed. All 16 original manifest SHA-256 fingerprints matched before and
after the pilot.

The pilot ran on Git base `744cb5f96ab024e2314dd36e75731fb4b651242b`.
The working tree adds this report, two compression entry points and one
focused test file.
[Validation pilot](../src/sar_classification/compression/dynamic_pilot.py) ·
[CPU benchmark](../src/sar_classification/compression/dynamic_benchmark.py) ·
[Focused tests](../tests/test_dynamic_pilot.py)
