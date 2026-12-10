# OpenSARShip selected INT8 CPU benchmark campaign

The five-seed Windows campaign completed on December 8, 2026. [Definitive CPU benchmark results](opensarship_int8_benchmark_results.md)

C2-FP32 and C2-DYN-LIN form one pair. L0-FP32 and L0-DYN-LIN form the other. The benchmark uses the registered Strategy A checkpoints and the exact predictively qualified archive bytes at seeds 57–61. The campaign timed all five seeds afresh on Windows. The seed-57 timings from the earlier pilot remain historical evidence. The protocol selects the passing candidate with the smallest mean serialized footprint and defines no minimum speedup. Report acceleration or slowdown separately and retain both predictively qualified candidates. [Frozen compression protocol](opensarship_compression_protocol.md) · [Five-seed predictive results](opensarship_int8_five_seed_results.md)

## Workloads and measurements

The full design has 120 matched pairs, 240 fresh worker processes, 720 process/batch-size measurements, 72,000 timed batches and 14,400 warmup batches. The smaller totals in the task correspond to **one** timing mode. Each mode has five seeds × two architectures × two models × two intra-op settings × three repetitions. Each worker uses B=1, 8 and 32 with 20 untimed and 100 timed batches per size, at one inter-op thread. The FP32 worker goes first in repetitions 1 and 3. The INT8 worker goes first in repetition 2. A lock with an inherited handle prevents concurrent workers across the campaign and its sibling resume attempts.

| Mode | Workload | Boundary |
| --- | --- | --- |
| Model-only | 135 ordered validation rows with verified preprocessed contiguous FP32 tensor hashes. The historical pilot schedule cycles through the rows and wraps within a batch to keep its size fixed. | Timer starts at the prepared tensor and stops when the complete forward returns logits. |
| Preprocessing-inclusive | Ordered inventory of all 538 fitting rows. Warmup and timed phases each start at row zero and repeat whole ordered passes as needed. Real tails end each full pass. | Timer starts at the batch of TIFF paths and includes every TIFF read and decode, historical channel-1 preprocessing, collation and forward through logits. |

| Nominal B | Model-only timed composition | Preprocessing-inclusive timed composition |
| ---: | --- | --- |
| 1 | 100 batches, 100 images | First 100 fitting rows, 100 images |
| 8 | 100 full batches, 800 images | One full pass, then 32 full batches from the head. 99 batches of eight and one batch of two, 794 images. |
| 32 | 100 full batches, 3,200 images | Five full passes, then 15 batches from the head. 95 batches of 32 and five batches of 26, 3,170 images. |

The preprocessing-inclusive B=8 and B=32 latency summaries cover the stated mixtures of full batches and tails. Throughput divides the actual count of processed images by the sum of the timed seconds. Each schedule records its row indices, exact batch image counts and SHA-256. The plan binds the ordered TIFF paths to the bundle inventory and the model-only inputs to the archived preprocessed validation digest.

Both workers use `eval()`, `inference_mode()` and `perf_counter_ns()`. L0 creates fresh FP32 hidden and cell states within each forward. Timed sections exclude label lookup, metrics, conversion, artifact loading, and profiling. Preprocessing-inclusive workers warm the OS file cache by reading and verifying each fitting TIFF before measurement, then decoding and transforming each warmup batch. Every timed call reads and preprocesses its TIFFs again without sample tensor caching or augmentation. Windows controls cache residency, which can vary with RAM pressure. Model-only workers materialize and verify the validation tensors before timing. Only the worker's selected model is retained for measurement, and model loading is recorded separately.

Windows `GetProcessMemoryInfo` supplies the process working-set baseline immediately before each batch-size loop and the sampled peak. Sampling occurs after each warmup and timed batch, outside the timer. The peak covers observed samples, with possible shorter peaks between calls. If any sample is unavailable, the cell marks RSS unavailable. B=8 and B=32 baselines can reflect allocations from earlier sizes in the same worker. The journal and worker records retain available physical RAM and system memory load from `GlobalMemoryStatusEx`.

## Runtime and evidence

The runner requires the uncapped Windows CPU runtime from the predictive evidence: Python 3.13.5, PyTorch 2.15.0+cpu, oneDNN 3.13.3 and deterministic settings. Each actual worker inherits `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before importing PyTorch, sets thread counts, checks the getters and recorded runtime, and passes the production dynamic arithmetic gate before accessing experiment inputs. The worker checks AC power and the planned power scheme before measurements and after each size. The parent applies the existing two-second idle guard and preserves its observed CPU utilization before each launch. Execution stops if these conditions fail.

The runner verifies that logical CPUs 0, 2, 4 and 6 are available. Windows core topology reported these CPUs on four distinct cores in processor group 0, with sibling sets (0,1), (2,3), (4,5), and (6,7), each with efficiency class 1. The plan records the full topology and runtime ISA and build provenance. The worker checks the actual pinned affinity. The runner leaves Windows power settings and unrelated applications alone.

Historical verification reads the predictive plan, seed-57 import and aggregate through pinned byte hashes and the reviewed backup inventory. It verifies historical source against the recorded Git revision, compares all ten checkpoints to the fitting registry, rebuilds completion seals and dependency links, verifies archive identities, and replays saved scores and qualification. The original absolute paths stay in the plan. For seeds 58–61 the worker opens the identical backup archive at the same relative path under the backup root. Original and backup hashes were compared before implementation review. Seed 57 uses the archived dynamic pilot files and its separate inventory. [Predictive result provenance](opensarship_int8_five_seed_results.md#evidence-and-limits)

## Windows PowerShell

Run from the checkout root with the existing Windows CPU virtual environment. The metadata preflight verifies file hashes and replays stored predictive metrics. It prints the complete proposed plan to stdout without decoding TIFFs, loading model artifacts into PyTorch, exercising predictive models or publishing anything in the benchmark output directory.

```powershell
Remove-Item Env:ONEDNN_MAX_CPU_ISA, Env:DNNL_MAX_CPU_ISA -ErrorAction SilentlyContinue
$py = '.\.venv\Scripts\python.exe'
$module = 'sar_classification.compression.benchmark_campaign'
$backup = 'C:/Users/mahdi/sar_experiment_backups'
$predictive = 'opensarship-int8-qualification/windows-five-seed-001'
$out = 'artifacts/opensarship-int8-benchmark/windows-five-seed-001'
$benchmarkArgs = @(
  '--snapshot', "$backup/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting",
  '--bundle', 'artifacts/sar_reproduction',
  '--predictive-original', "artifacts/$predictive",
  '--predictive-backup', "$backup/$predictive",
  '--backup-inventory', "$backup/$predictive-sha256.csv",
  '--dynamic', "$backup/opensarship-dynamic-int8/seed-0057/attempt-001"
)
$preflightReport = Join-Path ([System.IO.Path]::GetTempPath()) 'sar-int8-five-seed-preflight.json'
& $py -m $module preflight @benchmarkArgs --output $out |
  Set-Content -Encoding UTF8 -LiteralPath $preflightReport
```

After independent review, keep the host on AC power with a fixed power scheme and start the run.

```powershell
& $py -m $module run @benchmarkArgs --output $out
```

The console shows the pair number, model, seed, mode, thread count, repetition, pre-worker utilization and completed batch sizes. To check the confirmed-pair count from a separate PowerShell, read the journal with sharing flags that allow its atomic replacement.

```powershell
$out = 'artifacts/opensarship-int8-benchmark/windows-five-seed-001'
$journal = Join-Path $out 'completed-groups.json'
if (Test-Path -LiteralPath $journal) {
  $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
  $stream = [System.IO.File]::Open($journal, 'Open', 'Read', $share)
  $reader = [System.IO.StreamReader]::new($stream)
  try {
    $progress = $reader.ReadToEnd() | ConvertFrom-Json
    '{0}/120 matched pairs verified' -f @($progress.groups).Count
  } finally {
    $reader.Dispose()
  }
}
```

The runner publishes `benchmark-plan.json` before timing and preserves raw per-process durations in individual schema-3 JSON records. The journal only confirms a pair after both records pass verification. On interruption, use a fresh sibling directory, with the same source, inputs, runtime, affinity and power scheme. Resume keeps the interrupted evidence and reruns the incomplete pair in full. Keep earlier attempt directories available because resumed journals reference the reused worker files by absolute path. An in-flight worker retains the campaign lock until it exits.

```powershell
$resumed = 'artifacts/opensarship-int8-benchmark/windows-five-seed-001-resume-01'
& $py -m $module resume @benchmarkArgs --resume-from $out --output $resumed
& $py -m $module verify @benchmarkArgs --output $resumed
```

If an interruption occurs before the plan is published, start a fresh run in the sibling directory.

```powershell
& $py -m $module run @benchmarkArgs --output $resumed
```

For an uninterrupted run, verify the original output.

```powershell
& $py -m $module verify @benchmarkArgs --output $out
```

`verify` rereads the matched records, checks their identities and recomputes median and nearest-rank p95 latency, throughput, paired speedup and the final aggregates. Per seed, report the median of the process summaries and the median of the three paired FP32/INT8 median-latency ratios. Retain the three process results and their variability. The five-seed summaries describe those seed-level values using mean, sample SD, median, minimum and maximum. Shared inputs, host and software constrain the interpretation. The historical schema-2 pilot keeps its existing CLI and resume checks.

## Independent source review

- Check the schema-3 CLI, worker and summary calculations against the shared pilot timer, Windows controls and matched-group resume logic. [Benchmark campaign](../src/sar_classification/compression/benchmark_campaign.py) · [Shared benchmark infrastructure](../src/sar_classification/compression/dynamic_benchmark.py) · [Campaign process lock](../src/sar_classification/_campaign_lock.py)
- Check the historical reader against the original plan, archived aggregate, inventory and completion records. Verify the replay and selection against the frozen rules. [Historical reader](../src/sar_classification/compression/benchmark_evidence.py) · [Predictive campaign](../src/sar_classification/compression/predictive_campaign.py) · [Predictive replay and aggregation](../src/sar_classification/compression/campaign_results.py)
- Check the registered input and model restore paths, the preprocessing boundary and runtime gate. [Checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py) · [Development input resolver](../src/sar_classification/compression/static_pilot_inputs.py) · [Historical preprocessor](../src/sar_classification/data/preprocessing.py) · [Dynamic archive loader](../src/sar_classification/compression/quantize_dynamic.py) · [Dynamic arithmetic gate](../src/sar_classification/compression/dynamic_numerics.py)
- Review the synthetic orchestration coverage and the historical pilot regression suite. [Campaign tests](../tests/test_benchmark_campaign.py) · [Pilot tests](../tests/test_dynamic_pilot.py)
