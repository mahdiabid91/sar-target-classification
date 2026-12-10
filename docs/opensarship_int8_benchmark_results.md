# OpenSARShip definitive five-seed INT8 CPU benchmark results

Task 9.2.1e.3c · December 8, 2026 benchmark

C2-DYN-LIN and L0-DYN-LIN remain selected under the frozen predictive qualification and serialized footprint rules. Both passed all eight checks. Their complete inference archives are 3.31% and 25.50% smaller than matched FP32, respectively. Neither demonstrated substantial CPU inference acceleration. The 24 mean paired speedups span 0.942682× to 1.038888×. [Frozen compression protocol](opensarship_compression_protocol.md) · [Five-seed predictive results](opensarship_int8_five_seed_results.md)

## Execution and evidence

The Windows campaign completed in 12:02:27.9489578 with exit code 0 on revision `04ad82e3b7d39473717b6e6ed6bd3db0078fd080`. GitHub Actions run #16 passed. The campaign measured 120 matched pairs in 240 fresh worker processes, yielding 720 process/batch-size measurements, 72,000 timed batches, 14,400 warmup batches and 979,680 timed image instances. [Benchmark runbook](opensarship_int8_benchmark_campaign.md)

- The original evidence is in `artifacts/opensarship-int8-benchmark/windows-five-seed-001`.
- The verified backup is in `C:/Users/mahdi/sar_experiment_backups/opensarship-int8-benchmark/windows-five-seed-001`.

All 243 files (7,144,514 bytes) matched the backup by relative path, byte length and SHA-256. Local verification passed. Independent review matched all 240 worker fingerprints to the completion journal and reproduced the raw-derived median, nearest-rank p95, throughput, paired speedups and five-seed descriptive aggregates. The raw worker records also supplied the RSS summaries below.

| Evidence | SHA-256 |
| --- | --- |
| Canonical benchmark plan | `4107ef28b33060c8dd42d312991429e00449197f2237f8a269e20cd93a89fb5d` |
| `benchmark-plan.json` | `acbccb9cd76b9ad359562c7484719e6f45b52030096fa635b81dd6b4a55f4f05` |
| `completed-groups.json` | `274ce8760dd6c30a04e3af92265ecb5872aa81a6ff1258cb659bd7db5c1c81f6` |
| `benchmark.json` | `5b29ccb54ba957a35b5c97cff6e0a841196e2d5ea10d8a1ff76a3b8475674238` |

## Host and measurement conditions

| Item | Recorded conditions |
| --- | --- |
| Host | Inspiron14-7430, Intel Core i7-13700H, 14 physical cores, 20 logical CPUs, 16,849,256,448 bytes of physical RAM, Windows 11 build 26300 (x64) |
| Runtime | Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.5.4, imageio 2.38.2, tifffile 2026.11.16 |
| CPU backend | oneDNN 3.13.3, ATen OpenMP 2019, oneAPI MKL 2026.2. PyTorch reported AVX2, and the CPU reported AVX-VNNI support. Both oneDNN ISA environment caps were unset. |
| Threads and affinity | 1 or 4 intra-op threads, 1 inter-op thread, verified by the workers. `OMP_NUM_THREADS` and `MKL_NUM_THREADS` matched intra-op before import. Workers at both thread counts were pinned to logical CPUs 0, 2, 4 and 6 on four distinct physical cores in processor group 0, all efficiency class 1. Sibling sets were (0,1), (2,3), (4,5) and (6,7). |
| Power and pre-launch load | AC power and Windows Balanced power scheme (`381b4222-f694-41f0-9685-ff5bb260df2e`). The two-second guard required at least 90% aggregate idle before launch. Accepted utilization ranged from 0.12% to 9.78% with a median of 0.82%. Before launch, system memory load was 55–63% and available physical memory was 5,940.09–7,135.90 MiB. |

The benchmark matched each selected archive to the Strategy A FP32 checkpoint for the same architecture and seed (57–61). The paired workers ran serially. FP32 ran first in repetitions 1 and 3, and INT8 ran first in repetition 2. Each fresh worker ran B=1, 8 and 32 in order, with 20 untimed warmup batches and 100 timed batches at each size. Workers used deterministic CPU execution, `eval()`, `inference_mode()` and `perf_counter_ns()`. L0 initialized fresh FP32 hidden and cell states within each forward. Timers ended at returned logits and excluded artifact loading, conversion, profiling, label lookup and metrics. Model loading was recorded separately.

## Timing workloads and image counts

**Model-only** timing started with preprocessed, contiguous FP32 batches from the same 135 ordered validation rows. The schedule wrapped through those rows to maintain full batches, and the worker verified the materialized input tensor fingerprints.

**Preprocessing-inclusive** timing started with ordered TIFF paths from the 538 fitting rows and included TIFF reads, decoding, historical channel-1 preprocessing, collation and the forward pass. Workers read and hashed all fitting TIFFs during setup to warm the OS file cache, then decoded and transformed each warmup batch. Timed batches read and transformed their TIFFs again with sample tensor caching and augmentation disabled. Warmup and timed schedules each started at the first fitting row and preserved the actual tail when a pass ended.

| Nominal B | Model-only timed composition | Preprocessing-inclusive timed composition |
| ---: | --- | --- |
| 1 | 100 × 1 = 100 images | 100 × 1 = 100 images |
| 8 | 100 × 8 = 800 images | 99 × 8 + 1 × 2 = 794 images |
| 32 | 100 × 32 = 3,200 images | 95 × 32 + 5 × 26 = 3,170 images |

Each timing mode used 120 processes. Model-only processed 492,000 timed image instances and preprocessing-inclusive processed 487,680. Preprocessing-inclusive B=32 also had one 26-image warmup tail per process (19 × 32 + 26 = 634 warmup images). The reported batch latencies include the real tails. Each worker's throughput uses the sum of actual timed image counts divided by the sum of timed seconds.

## Paired speedup

Within each process pair, speedup is FP32 median batch latency divided by INT8 median batch latency. Values above 1 indicate shorter INT8 median latency. Each seed contributes the median of its three matched repetition ratios. The table reports the arithmetic mean, sample SD, median, minimum and maximum of those five seed-level ratios. All results are computed at recorded precision and rounded for display.

### Model-only speedup

| Architecture | Threads | B | Mean | Sample SD | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 1.024687 | 0.005487 | 1.022826 | 1.019870 | 1.032714 |
| C2 | 1 | 8 | 0.997632 | 0.005122 | 0.995490 | 0.992158 | 1.003890 |
| C2 | 1 | 32 | 0.997577 | 0.002576 | 0.996258 | 0.995626 | 1.001593 |
| C2 | 4 | 1 | 0.969808 | 0.001406 | 0.970023 | 0.967612 | 0.971111 |
| C2 | 4 | 8 | 0.985640 | 0.009426 | 0.988031 | 0.971775 | 0.994593 |
| C2 | 4 | 32 | 0.993393 | 0.012572 | 0.997202 | 0.977202 | 1.007165 |
| L0 | 1 | 1 | 0.958058 | 0.005765 | 0.956778 | 0.952762 | 0.967178 |
| L0 | 1 | 8 | 1.001210 | 0.002814 | 1.001788 | 0.996879 | 1.004083 |
| L0 | 1 | 32 | 1.008826 | 0.002196 | 1.008510 | 1.006439 | 1.012389 |
| L0 | 4 | 1 | 0.942682 | 0.007534 | 0.939922 | 0.936049 | 0.954762 |
| L0 | 4 | 8 | 0.994087 | 0.006945 | 0.991696 | 0.986034 | 1.001371 |
| L0 | 4 | 32 | 1.025176 | 0.005464 | 1.024542 | 1.017276 | 1.032087 |

### Preprocessing-inclusive speedup

| Architecture | Threads | B | Mean | Sample SD | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 0.967933 | 0.016378 | 0.966392 | 0.953837 | 0.994858 |
| C2 | 1 | 8 | 1.028251 | 0.005943 | 1.028025 | 1.022373 | 1.036660 |
| C2 | 1 | 32 | 0.997835 | 0.004715 | 0.997541 | 0.992486 | 1.003203 |
| C2 | 4 | 1 | 0.980243 | 0.005720 | 0.977886 | 0.974013 | 0.988098 |
| C2 | 4 | 8 | 0.985955 | 0.005401 | 0.983584 | 0.982465 | 0.995448 |
| C2 | 4 | 32 | 0.983022 | 0.007615 | 0.985987 | 0.969880 | 0.989183 |
| L0 | 1 | 1 | 1.001465 | 0.005758 | 1.002620 | 0.995479 | 1.008776 |
| L0 | 1 | 8 | 1.023894 | 0.005636 | 1.023360 | 1.016472 | 1.032327 |
| L0 | 1 | 32 | 1.004783 | 0.002963 | 1.003820 | 1.001499 | 1.008078 |
| L0 | 4 | 1 | 0.961425 | 0.005453 | 0.960616 | 0.953734 | 0.968114 |
| L0 | 4 | 8 | 1.036068 | 0.001944 | 1.035806 | 1.033999 | 1.039110 |
| L0 | 4 | 32 | 1.038888 | 0.011504 | 1.038524 | 1.021427 | 1.050437 |

The lowest mean was for L0 model-only at B=1 with four threads. The highest was for L0 preprocessing-inclusive at B=32 with four threads. The five seeds use the same workloads on one host. The spread describes these five matched seeds and their measured runs.

## Absolute batch latency and throughput

Within each worker, median and nearest-rank p95 summarize the 100 timed batch durations. The p95 is the 95th shortest duration. Each model and seed contributes the median of its three process-level summaries for each metric. Cells give the arithmetic mean ± sample SD across those five seed values. Latencies are in milliseconds per batch, and throughput is in images per second. The archived `benchmark.json` also records seed-level values, repetition variability and the five-seed medians and ranges for these metrics.

### Model-only latency and throughput

| Architecture | Threads | B | FP32 median | INT8 median | FP32 p95 | INT8 p95 | FP32 img/s | INT8 img/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 43.9208 ± 0.3304 | 42.6887 ± 0.0780 | 45.3780 ± 0.6934 | 43.9810 ± 0.8397 | 22.6724 ± 0.1964 | 23.2685 ± 0.1634 |
| C2 | 1 | 8 | 340.8326 ± 5.6554 | 342.9946 ± 7.2400 | 346.7144 ± 5.4496 | 350.0392 ± 11.7226 | 23.4494 ± 0.3421 | 23.2865 ± 0.5087 |
| C2 | 1 | 32 | 1405.3168 ± 4.8965 | 1418.6357 ± 24.5406 | 1436.2857 ± 4.8379 | 1455.0148 ± 42.2389 | 22.6592 ± 0.1373 | 22.4938 ± 0.3816 |
| C2 | 4 | 1 | 13.6268 ± 0.1181 | 14.0017 ± 0.1115 | 14.0133 ± 0.1875 | 14.5090 ± 0.1520 | 73.1244 ± 0.6882 | 70.6079 ± 0.3930 |
| C2 | 4 | 8 | 107.9831 ± 0.7269 | 109.5122 ± 1.1301 | 111.4908 ± 1.5822 | 111.9702 ± 0.9130 | 73.8701 ± 0.4650 | 73.1191 ± 0.7061 |
| C2 | 4 | 32 | 498.8669 ± 14.1961 | 500.6660 ± 9.0419 | 511.4964 ± 16.9603 | 514.9683 ± 11.2053 | 64.1289 ± 1.8657 | 63.9800 ± 1.4461 |
| L0 | 1 | 1 | 61.0723 ± 0.4275 | 63.6574 ± 0.3115 | 63.1116 ± 0.7177 | 66.5439 ± 1.7146 | 16.3747 ± 0.1370 | 15.6782 ± 0.0904 |
| L0 | 1 | 8 | 475.7170 ± 2.0885 | 477.2842 ± 3.7975 | 482.4101 ± 3.2242 | 486.8079 ± 11.8255 | 16.7784 ± 0.0803 | 16.7461 ± 0.1257 |
| L0 | 1 | 32 | 1936.3743 ± 14.2831 | 1923.5122 ± 14.7493 | 1958.2454 ± 23.6388 | 1964.0545 ± 17.0890 | 16.5102 ± 0.1229 | 16.6054 ± 0.1152 |
| L0 | 4 | 1 | 21.4805 ± 0.1344 | 22.7950 ± 0.2395 | 22.1329 ± 0.1967 | 23.2789 ± 0.2865 | 46.2869 ± 0.2357 | 43.7428 ± 0.4771 |
| L0 | 4 | 8 | 151.9578 ± 1.3259 | 153.0125 ± 1.1532 | 156.8289 ± 3.2187 | 158.7066 ± 5.0508 | 52.3514 ± 0.6703 | 52.0570 ± 0.4881 |
| L0 | 4 | 32 | 642.5769 ± 10.6236 | 623.9643 ± 8.2192 | 662.8732 ± 17.1701 | 644.0624 ± 15.3143 | 49.5556 ± 0.9069 | 51.0143 ± 0.7070 |

### Preprocessing-inclusive latency and throughput

| Architecture | Threads | B | FP32 median | INT8 median | FP32 p95 | INT8 p95 | FP32 img/s | INT8 img/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 45.2851 ± 0.9995 | 46.7145 ± 0.2978 | 46.7610 ± 0.9844 | 48.1576 ± 0.4385 | 22.0307 ± 0.4842 | 21.3445 ± 0.1317 |
| C2 | 1 | 8 | 359.0238 ± 4.6595 | 348.1543 ± 1.5967 | 366.7118 ± 6.1928 | 353.2601 ± 2.9913 | 22.2080 ± 0.2966 | 22.9384 ± 0.1176 |
| C2 | 1 | 32 | 1435.5607 ± 12.6170 | 1440.5727 ± 16.5004 | 1479.7012 ± 42.0448 | 1483.8704 ± 35.3987 | 22.1416 ± 0.3654 | 22.1450 ± 0.2558 |
| C2 | 4 | 1 | 15.2201 ± 0.1978 | 15.5482 ± 0.2109 | 15.8898 ± 0.2073 | 16.6012 ± 0.3607 | 65.2298 ± 0.8472 | 63.7153 ± 0.8174 |
| C2 | 4 | 8 | 117.5088 ± 1.3425 | 119.2875 ± 1.4391 | 121.0996 ± 1.1916 | 123.4808 ± 1.5920 | 67.8757 ± 0.7079 | 66.8311 ± 0.7459 |
| C2 | 4 | 32 | 525.5401 ± 14.4636 | 533.4504 ± 12.7010 | 540.6027 ± 10.7994 | 548.3794 ± 9.9062 | 60.8077 ± 1.5232 | 59.9957 ± 1.3756 |
| L0 | 1 | 1 | 65.0108 ± 0.2824 | 64.8043 ± 0.2025 | 67.1807 ± 1.3945 | 66.5695 ± 0.8543 | 15.4340 ± 0.0879 | 15.4726 ± 0.0943 |
| L0 | 1 | 8 | 495.6034 ± 2.2429 | 485.4214 ± 7.5069 | 504.4885 ± 4.8531 | 494.6046 ± 13.9664 | 16.1044 ± 0.1196 | 16.4521 ± 0.2424 |
| L0 | 1 | 32 | 1965.2630 ± 9.3564 | 1953.1120 ± 12.0246 | 2001.8237 ± 12.9912 | 1987.1892 ± 12.0810 | 16.2476 ± 0.0789 | 16.3350 ± 0.1043 |
| L0 | 4 | 1 | 22.7576 ± 0.2595 | 23.6774 ± 0.2384 | 24.0499 ± 0.4164 | 24.5471 ± 0.3219 | 43.4619 ± 0.5569 | 42.0811 ± 0.4328 |
| L0 | 4 | 8 | 167.4264 ± 1.5827 | 161.4994 ± 1.2757 | 172.6308 ± 1.9045 | 166.4588 ± 2.1304 | 47.7609 ± 0.4883 | 49.3004 ± 0.3784 |
| L0 | 4 | 32 | 687.0695 ± 8.8257 | 658.0039 ± 0.6201 | 723.7708 ± 12.5482 | 692.2110 ± 8.8312 | 46.4288 ± 0.6479 | 48.0437 ± 0.1959 |

## Historical seed-57 timing comparison

The historical pilot used the model-only boundary and the same nominal batch sizes, thread settings and affinity. It ran on Windows build 26200 and resumed after an AC power interruption. Numeric idle readings for the reused workers were unavailable, and RAM pressure was reported without system memory or paging measurements alongside the timing samples. The fresh seed-57 column uses only its three new matched repetitions. The historical measurements contribute no values to the five-seed means. The pilot has no preprocessing-inclusive timings. [Historical dynamic INT8 pilot results](opensarship_dynamic_int8_pilot_results.md#cpu-timing)

| Architecture | Threads | B | Historical seed 57 | Fresh seed 57 | Five-seed mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 1.001293 | 1.022826 | 1.024687 |
| C2 | 1 | 8 | 0.961091 | 0.995490 | 0.997632 |
| C2 | 1 | 32 | 1.057461 | 0.995690 | 0.997577 |
| C2 | 4 | 1 | 0.848222 | 0.969404 | 0.969808 |
| C2 | 4 | 8 | 0.964947 | 0.988031 | 0.985640 |
| C2 | 4 | 32 | 0.789470 | 0.977202 | 0.993393 |
| L0 | 1 | 1 | 0.932668 | 0.953882 | 0.958058 |
| L0 | 1 | 8 | 0.977983 | 1.003054 | 1.001210 |
| L0 | 1 | 32 | 1.005335 | 1.012389 | 1.008826 |
| L0 | 4 | 1 | 0.997471 | 0.936049 | 0.942682 |
| L0 | 4 | 8 | 0.989139 | 0.989997 | 0.994087 |
| L0 | 4 | 32 | 1.034814 | 1.024542 | 1.025176 |

The historical C2 four-thread B=32 slowdown was 0.789470×. Fresh seed 57 measured 0.977202×, and the five-seed mean was 0.993393×. L0 retained a modest four-thread B=32 speedup, at 1.034814× in the pilot, 1.024542× for fresh seed 57 and 1.025176× across the five fresh seeds. L0 four-thread B=1 moved from near parity in the pilot (0.997471×) to a slowdown in the fresh seed (0.936049×) and in the five-seed mean (0.942682×).

## Sampled process RSS

Windows `GetProcessMemoryInfo` provided the process `WorkingSetSize` immediately before each batch-size loop and after each warmup and timed batch, outside the timer. The sampled peak is the maximum of the baseline and those post-batch readings for that loop. All 720 worker cells provided both RSS fields. For each model and configuration, take the median across three repetitions within each seed, then the arithmetic mean of those medians across the five seeds. The table reports baseline and sampled peak separately in MiB (bytes ÷ 1,048,576).

### Model-only RSS

| Architecture | Threads | B | FP32 baseline | INT8 baseline | FP32 sampled peak | INT8 sampled peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 364.92 | 361.78 | 364.92 | 361.78 |
| C2 | 1 | 8 | 351.90 | 353.76 | 414.91 | 421.21 |
| C2 | 1 | 32 | 414.84 | 408.04 | 414.84 | 408.04 |
| C2 | 4 | 1 | 365.50 | 366.25 | 370.44 | 366.25 |
| C2 | 4 | 8 | 370.37 | 349.89 | 431.39 | 420.60 |
| C2 | 4 | 32 | 428.26 | 420.15 | 428.26 | 420.15 |
| L0 | 1 | 1 | 389.23 | 394.99 | 393.65 | 394.99 |
| L0 | 1 | 8 | 389.61 | 367.64 | 423.58 | 420.31 |
| L0 | 1 | 32 | 423.30 | 415.40 | 423.30 | 505.46 |
| L0 | 4 | 1 | 390.17 | 395.74 | 394.87 | 395.74 |
| L0 | 4 | 8 | 394.88 | 352.35 | 437.25 | 423.41 |
| L0 | 4 | 32 | 432.04 | 423.40 | 432.04 | 637.76 |

### Preprocessing-inclusive RSS

| Architecture | Threads | B | FP32 baseline | INT8 baseline | FP32 sampled peak | INT8 sampled peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 | 1 | 350.05 | 349.92 | 350.05 | 349.92 |
| C2 | 1 | 8 | 334.31 | 340.61 | 339.34 | 410.24 |
| C2 | 1 | 32 | 328.95 | 409.29 | 415.70 | 409.29 |
| C2 | 4 | 1 | 350.92 | 350.99 | 356.15 | 350.99 |
| C2 | 4 | 8 | 340.37 | 348.57 | 402.96 | 426.82 |
| C2 | 4 | 32 | 398.85 | 420.22 | 417.40 | 420.22 |
| L0 | 1 | 1 | 370.73 | 381.88 | 377.12 | 381.88 |
| L0 | 1 | 8 | 367.77 | 374.99 | 424.96 | 427.42 |
| L0 | 1 | 32 | 339.85 | 426.19 | 529.66 | 562.04 |
| L0 | 4 | 1 | 371.28 | 382.57 | 377.75 | 382.57 |
| L0 | 4 | 8 | 344.66 | 355.65 | 415.61 | 430.27 |
| L0 | 4 | 32 | 341.32 | 429.53 | 633.23 | 638.88 |

For model-only L0 at B=32, all 15 matched process pairs at each thread count had higher INT8 sampled peak RSS than FP32. Across the 15 raw pairs, the INT8-minus-FP32 increases ranged from 79.73 to 84.26 MiB with one thread and 199.58 to 212.52 MiB with four threads. The pairwise ranges use raw process peaks, while the table uses the five-seed aggregation above.

### Measurement limitations

- The working set includes resident pages for the process, such as model and input data, libraries and runtime allocations. Post-batch samples can miss transient peaks during a batch. Process-level observations provide no operator-level allocation attribution.
- B=8 and B=32 followed smaller sizes in the same process. Allocator retention and pages still resident from earlier sizes can affect both the baseline and sampled peak. These results describe the ordered workload in fresh workers.
- The OS file-cache policy warms the fitting TIFFs before preprocessing-inclusive timing. Windows controls residency as memory pressure changes. Process RSS alone cannot quantify system-wide file-cache use, and these timings describe the warm-cache procedure.
- The idle guard measured aggregate host CPU utilization immediately before launch. It did not track pinned-core activity, scheduling or competing work throughout the timed batches.

## PTQ milestone decision

The frozen rules select qualified candidates by serialized footprint. C2-DYN-LIN reduced its archive from 14,856,530 to 14,364,533 bytes, and L0-DYN-LIN reduced its archive from 24,679,064 to 18,387,061 bytes at every seed. CPU latency and sampled RSS characterize the selected artifacts under the measured conditions. The archive savings coexist with near-parity timing and higher sampled peak RSS in some configurations, especially model-only L0 at B=32. [Predictive qualification and archive sizes](opensarship_int8_five_seed_results.md#serialized-footprint-and-traced-operator-coverage)

The post-training quantization milestone is complete. Structured pruning is the next development direction.
