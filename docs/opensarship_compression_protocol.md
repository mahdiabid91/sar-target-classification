# OpenSARShip compression feasibility and experimental protocol

Task 9.2.1a · 3 December 2026

Audited revision: `31cc57a2fc7293d158d11d04ed779c55fe186b91`

## Baselines and reusable infrastructure

Use the validation-selected FP32 Strategy A checkpoints for C2 and L0. Strategy
A fits on 538 images and selects the earliest checkpoint at the minimum
unweighted cross-entropy on the reserved 135 validation images. Strategy B fits
on all 673 development images. The final-fitting results report higher accuracy
alongside lower class-balanced scores for L0-B, and sparse Cargo predictions
in some B runs. Retaining the Strategy A validation split allows compression
selection to account for minority-class performance. Use seed 57 for both
implementation pilots because it is the first registered seed. Use all five
matched seeds, 57–61, in the study.
[Final-fitting results](opensarship_final_fitting_results.md) ·
[Scientific synthesis](opensarship_scientific_synthesis.md)

| Model | Frozen architecture | Trainable parameters |
| --- | --- | ---: |
| C2-A | TraditionalCNN, convolution channels 64/128/128, kernels 12/12/12, dense widths 256/128/3 | 3,713,091 |
| L0-A | HybridCNNLSTM, convolution channels 64/64/128, kernels 18/18/18, one batch-first LSTM of width 128, dense widths 128/3 | 6,168,579 |

- Load the [C2-A config](../configs/opensarship_final_fitting_a_c2.json) or
  [L0-A config](../configs/opensarship_final_fitting_a_l0.json) through the
  existing config parser and model factory. Both models accept FP32
  **(B, 1, 128, 128)** and produce three logits per image.
  [CNN](../src/sar_classification/models/cnn.py) ·
  [CNN-LSTM](../src/sar_classification/models/cnn_lstm.py)
- The authoritative input is the local
  `C:\Users\mahdi\sar_experiment_backups\opensarship-final-fitting\evaluated-snapshot\opensarship-final-fitting`
  snapshot. Metadata-only resolution verified the FP32 selected checkpoint
  role and registered byte hash for all ten Strategy A files. The seed-57
  files are `a-c2/seed-0057/attempt-001/best_model.pt` (epoch 13, 14,856,530
  bytes) and `a-l0/seed-0057/attempt-001/best_model.pt` (epoch 20, 24,679,064
  bytes). In the pilot, pass the independently registered fitting hashes to
  `resolve_checkpoint(..., expected_mode="corrected", tensors=True, recorded_hashes=...)`.
  The resolver verifies the fitting contract and exact bytes and restores the
  FP32 model on CPU with restricted loading, strict tensor checks and finite
  weights. Use the existing completion and publication records for provenance.
  [Checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py) ·
  [Final-fitting completion](opensarship_final_fitting_completion.md)
- Reuse the ordered OpenSARShip dataset and preprocessing. Read only the
  requested development manifest during development
  (`validate_all_splits=False`). The dataset resolves labels from scene XML
  and decodes calibrated two-channel float32 TIFFs. The transform selects
  decoded channel index 1, applies the historical zero-padding and center
  crop, then normalizes with mean and standard deviation 0.5. Preserve this
  input contract for calibration, accuracy and benchmarks.
  [Dataset](../src/sar_classification/data/dataset.py) ·
  [Preprocessing](../src/sar_classification/data/preprocessing.py) ·
  [Split and labels](opensarship_labels.md)
- Preserve corrected inference in evaluation mode with fresh hidden and cell
  state per L0 invocation, using FP32 tensors of shape (1, B, 128) on CPU.
  Process every real row, including tails, in manifest order. Reuse corrected
  scoring and confusion-based metrics. The engine recognizes recurrence by
  model type and calls the hybrid's implicit reset under `independent_image`.
  Give compression adapters an explicit, tested logits interface when the
  model or LSTM class changes.
  [Execution policy](../src/sar_classification/training/engine.py) ·
  [Corrected scorer](../src/sar_classification/training/corrected_experiment.py) ·
  [Classification metrics](../src/sar_classification/training/metrics.py)

## CPU and dependency audit

| Item | Observed in the existing Windows virtual environment |
| --- | --- |
| Host | Intel Core i7-13700H, 14 physical cores (6 performance, 8 efficiency), 20 logical CPUs, Windows 11 x64 25H2 build 26200.9974 |
| Memory | 15.69 GiB physical, 1.72 GiB available at diagnostic capture |
| CPU instruction sets | PyTorch dispatch AVX2. Runtime reports SSE4.1/4.2, AVX, AVX2, FMA3, F16C, BMI/BMI2 and AVX-VNNI. AVX-512, AVX512-VNNI and AMX are absent from reported capabilities. |
| Runtime | Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.5.4 |
| Parallel libraries | ATen OpenMP backend (OpenMP 2019), oneAPI MKL 2026.2, oneDNN 3.13.3. MKLDNN available and enabled. |
| Actual threads | Default **14 intra-op / 14 inter-op** with OMP and MKL thread environment variables unset. Probe processes verified **2 intra-op / 1 inter-op** after explicit setters. |
| Quantization | Engine list `['onednn']`, current `onednn`. Eager dynamic and static APIs, FX and `torch.export` available. TorchAO absent. |

The project requires Python 3.10+ and declares torch, torchvision, NumPy,
imageio and tifffile. Hosted regression uses Ubuntu 24.04 x64 with Python 3.10
and 3.13, `torch==2.14.1+cpu` and `torchvision==0.29.1+cpu`. The workflow
sets OMP and MKL to two threads and asserts CPU wheel identity. The official
indexes list Linux x86-64 CPU wheels for both CPython versions and PyTorch
2.14 documents legacy eager and FX. The hosted regressions predate these probes.
The audit verified quantized execution on the Windows environment above. The
next task should run synthetic conversion, forward and restricted-reload
checks on both pinned Ubuntu/Python combinations. Use `onednn` first when the
build exposes it. If needed, qualify `x86` as a separate backend before use.
`fbgemm`, `x86` and `qnnpack` were unavailable locally. Record the engine per result.
[Project metadata](../pyproject.toml) ·
[CI](../.github/workflows/ci.yml) ·
[CPU constraints](../.github/ci-cpu-constraints.txt) ·
[Torch CPU wheels](https://download.pytorch.org/whl/torch/) ·
[Torchvision CPU wheels](https://download.pytorch.org/whl/torchvision/) ·
[PyTorch 2.14 quantization](https://docs.pytorch.org/docs/2.14/quantization.html)

PyTorch directs new quantization work toward TorchAO and treats eager and FX
as migration paths. TorchAO 0.18.0 declares PyTorch 2.11 as its minimum and
reports release CI pinned to 2.13. Its release files include a generic wheel
and a Linux x64 CPython 3.10+ stable-ABI wheel. These are compatibility leads
for the pinned Linux matrix. Import, kernels, serialization and the exact
2.14.1/2.15.0 combinations remain unverified. For migration experiments, pin
TorchAO in an isolated CPU environment and qualify it on both Python versions
before proposing an extra.
[TorchAO v0.18.0 release](https://github.com/pytorch/ao/releases/tag/v0.18.0) ·
[TorchAO release files](https://pypi.org/project/torchao/0.18.0/#files)

## Synthetic feasibility

Fresh models came from the frozen configurations with random weights and
synthetic inputs. Static observers saw 32 synthetic examples in four batches.
All converted paths in the table produced finite FP32 (B, 3) logits for B=1,
8 and 32. Permuting batch slots permuted logits within `atol=1e-6` and
`rtol=1e-5`, and rerunning a batch after an unrelated call reproduced its
outputs exactly. The LSTM paths used fresh zero states. The probes inspected
converted module types and unpacked weight dtypes. Table bytes are measured
`torch.save` archive lengths. Compare quantized weight counts with the original
parameter counts above, which include FP32 biases. The probes establish
functionality on one build. Classification quality and inference speed require
separate experiments. No real SAR images, saved test predictions or trained
weights were used in the probes. The audit ran no test evaluation.

| Path on oneDNN | qint8 weight elements | Serialized bytes | Restricted restore |
| --- | ---: | ---: | --- |
| C2 FP32 reference | 0 | 14,856,447 | Strict |
| C2 dynamic Linear | 164,224 | 14,365,869 | Strict |
| C2 eager static Conv–ReLU trunk | 3,548,160 | 4,221,525 | Strict |
| C2 eager static trunk and dense head | 3,712,384 | 3,739,243 | Strict |
| C2 FX static trunk and dense head through probe adapter | 3,712,384 | 3,739,179 | Strict |
| L0 FP32 reference | 0 | 24,678,969 | Strict |
| L0 dynamic Linear | 2,097,536 | 18,387,757 | Strict |
| L0 dynamic LSTM with explicit state | 67,584 | 24,476,473 | Repack |
| L0 dynamic Linear and LSTM with explicit state | 2,165,120 | 18,185,261 | Repack |
| L0 eager or FX static Conv–ReLU trunk, FP32 LSTM and head | 4,002,048 | 12,681,423 | Strict |
| L0 eager static trunk with dynamic LSTM and Linear head | 6,167,168 | 6,187,651 | Repack |

### Dynamic INT8 and restricted restoration

`torch.ao.quantization.quantize_dynamic` replaced the targeted layers with
dynamic quantized modules and signed qint8 per-tensor packed weights. The
calls accept and return FP32 tensors, with dynamic activation quantization
inside the operator. A B=1 trace of combined L0 observed three FP32 oneDNN
convolutions, one `aten::quantized_lstm` and two `quantized::linear_dynamic`
calls. With a fixed anchor at B=32, changing only peer images
changed its logits by up to 0.00217 on C2 dynamic Linear and 0.000484 on L0
dynamic Linear in this probe. L0 dynamic LSTM variants also showed peer effects.
This is consistent with shared activation quantization ranges. Recurrent
independence passed the reset and reorder checks. Treat dynamic scoring as
batch-composition dependent and freeze scoring batch order, size and
tail handling. Run singleton scoring on development data as a sensitivity
check if inference is intended for B=1.

After swapping L0's LSTM, stock implicit reset failed with
`AttributeError: 'LSTM' object has no attribute 'weight_ih_l0'`. The
production helper uses that FP32 parameter to allocate state and the quantized
module packs its weights. Supplying explicit FP32 zeros succeeded. The packed
LSTM state dict also failed `weights_only=True` with
`Unsupported global: GLOBAL torch.ScriptObject was not an allowed global by default.`
The table uses restricted-loadable archive sizes. The rejected raw LSTM
archives were 24,476,729, 18,185,325 and 6,187,971 bytes for LSTM-only,
combined dynamic and mixed, respectively.

For every recurrent variant, storing unpacked qint8 recurrent weights and FP32
biases alongside the other state entries, then calling the dynamic LSTM's
`set_weight_bias` to repack on the chosen engine, reproduced exact B=1, 8
and 32 logits. The combined variant also passed with an independently
initialized restore target. The path used `weights_only=True` with no
additional globals. The regular quantized state dicts preserved version
metadata and loaded strictly, with identical B=8 logits. The existing FP32
checkpoint helper expects one tensor per key. A compressed artifact needs
its own schema and validation for packed Linear entries, recurrent weights,
scales, dtypes, shapes, biases and backend version.
[Dynamic quantization API](https://docs.pytorch.org/docs/2.14/generated/torch.ao.quantization.quantize_dynamic.html) ·
[Serialization semantics](https://docs.pytorch.org/docs/2.14/notes/serialization.html)

### Static and mixed feasibility

- Temporary eager adapters used the same modules and matched stock FP32 logits
  exactly before conversion. Distinct ReLUs allowed Conv/ReLU fusion where
  the production model shares one ReLU. Hooks showed quint8 activations
  through each fused convolution and 4×4 max-pool, with per-channel qint8
  convolution weights. The oneDNN default observer warned about possible
  accuracy issues with its full activation range on CPUs without VNNI. Confirm
  the target CPU capability and observer behavior before freezing settings.
- Both trunks return `(B, 128, 2, 2)`. C2 flattens to 512 FP32 values in
  the tested adapters, with the full static candidate requantizing the dense
  input and dequantizing the final logits. The FX graph placed the same
  boundary around flatten. L0 dequantizes before reshaping to `(B, 128, 4)`,
  where 128 is the sequence length. It reshapes the recurrent output to 16,384
  values per image for the dense head. With a batch-first LSTM, the production
  Python path needs no explicit permutation. Keep any layout conversion outside
  the quantized trunk and check its axes and output parity. L0's LSTM and state
  use FP32 interfaces in both the static-trunk and mixed probes.
- Direct FX capture failed on both stock forwards with
  `torch.fx.proxy.TraceError: symbolically traced variables cannot be used as inputs to control flow`.
  FX cannot evaluate the Python shape guards on symbolic inputs. It converted
  the C2 probe adapter and the isolated L0 trunk successfully. Eager is the
  simpler pilot because the boundaries are explicit and both architectures
  can share a trunk approach.
- FP32 `torch.export` captured stock C2 and the isolated L0 trunk with
  dynamic batch dimensions and matched eager at all three batch sizes.
  Stock L0 with implicit state failed with
  `ValueError: batch_size must be a positive integer` because its helper
  checks the Python type of a symbolic dimension. An explicit-zero-state
  wrapper captured the full hybrid and matched FP32 logits and states exactly
  for B=1, 8 and 32. Export emitted a warning about LSTM `_flat_weights` assigned
  during capture. The resulting FP32 `.pt2` archive was 26,822,207 bytes. No PT2E conversion, operator lowering or export restore was verified.
- TorchAO v0.18's `quantize_` with `Int8DynamicActivationInt8WeightConfig`
  v2 is a documented Linear candidate with per-row activation scaling. The
  flow has no documented drop-in dynamic `nn.LSTM` counterpart. For static
  convolutions, TorchAO PT2E with `X86InductorQuantizer` is the documented x86
  route. Quantize the CNN or L0 trunk and verify real lowered kernels, format
  and reload across batches before admitting it to the study. Local imports
  returned `ModuleNotFoundError: No module named 'torchao'` and
  `ModuleNotFoundError: No module named 'torch.ao.quantization.quantize_pt2e'`
  for the old in-tree PT2E module.
  [TorchAO Linear config source](https://github.com/pytorch/ao/blob/v0.18.0/torchao/quantization/quant_api.py) ·
  [PT2E x86 workflow](https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_x86_inductor.html)

## Study protocol

### Candidates and data separation

1. Re-evaluate each selected FP32 A checkpoint on CPU for a paired baseline.
   Match the model weights, FP32 inputs, evaluator, device, thread settings,
   class order, sample IDs, batch composition and denominator within each seed
   and architecture. Report prior GPU evidence as historical context. CPU–GPU
   differences do not enter the quantization effect estimate.
2. Start with oneDNN eager dynamic Linear for both architectures and combined
   Linear/LSTM for L0 after the explicit-state and restricted-repack checks pass.
   LSTM-only is a diagnostic because it touches about 1.1% of L0 parameters.
   For the static stage, add one eager static C2 trunk plus head and one eager
   static L0 trunk with FP32 LSTM and head. Admit L0 mixed only after both L0 paths pass the seed-57 smoke checks and
   the mixed seed-57 archive is at least 10% smaller than the smaller of the
   standalone dynamic and static archives. Apply this gate before comparing
   validation scores. Limit validation to this declared set. Defer lower-bit methods, QAT
   and redesign.
3. For each static candidate and seed, calibrate once with all 538 Strategy A
   fitting samples, in manifest order at batch size 32 with the real tail of
   26. Freeze the observer config, input transform and calibration inventory
   digest. Use no augmentation. Score candidates on the separate 135
   validation samples at batch size 32 with the real tail of seven. Use the
   validation partition for selection and configuration decisions.
4. Sign off on the full development record before touching the original,
   ordered 169-sample test partition. Freeze the implementation revision, input
   and checkpoint identities, candidate per architecture, calibration recipe,
   engine, runtime, batch size, scoring and benchmark settings, and output
   schema. Then score the CPU FP32 baselines and chosen candidates with the
   same batch size 32, including the tail of nine. Use new output paths and
   link to the historical registry with a compression-specific authorization.
   The historical test partition has already been reused in reproduction and
   final fitting, and acquisition scenes overlap with training. The resulting
   estimates describe a paired comparison on this partition. Scene-disjoint
   or vessel-disjoint generalization remains unverified.
   [Final evaluation procedure](opensarship_final_evaluation.md) ·
   [Scientific limitations](opensarship_scientific_synthesis.md#g-scientific-conclusions-and-limitations)

### Validation selection and quality metrics

Apply these proposed thresholds to the five matched validation deltas for
each architecture after seed-57 implementation pilots. Mean macro-F1 and
balanced accuracy must each fall by at most 1.0 percentage point from CPU
FP32. For each minority class, Cargo and Container Ship, mean F1 may fall by
at most 2.0 points, and at every seed the decrease in true positives may be
at most one validation image per class (supports 25 and 26). Require a
strictly smaller serialized artifact and a successful restricted reload.
Among qualifying candidates select the smallest mean serialized footprint.
Break ties by higher mean macro-F1, then lower unweighted cross-entropy, then
the declared candidate order. If no candidate qualifies, retain FP32 for that
architecture. Freeze these rules before examining validation candidate scores.

Report accuracy, macro-F1, balanced accuracy, per-class precision, recall and
F1, confusion counts, class support and unweighted cross-entropy. Preserve
Cargo/Bulk Carrier/Container Ship order and the existing undefined-precision
convention when a class receives no predictions. Compute cross-entropy from
FP32 logits over all processed samples using a sample-weighted mean. Report
signed absolute-unit differences (compressed minus matched CPU FP32) in
percentage points or cross-entropy units. Show each seed and summarize the
five paired deltas by mean, sample SD and median. Expose undefined class
deltas and their valid seed counts.

### CPU efficiency and benchmarking

- Report actual bytes of the complete inference artifact under a consistent
  format, including required format metadata. Count total FP32 reference
  parameters, eligible weights and weights actually stored at INT8. Report
  weight coverage over both original parameter and eligible weight elements.
  An FP32-to-INT8 weight element saves three raw bytes before scales,
  zero points, biases and archive overhead. Report the estimated weight
  payload bytes and reduction alongside measured archive bytes and their ratio.
  Report quantized operator
  counts over original Conv2d, Linear and LSTM calls, mapping fused operators
  to their original layers. List boundary casts and confirm execution with a
  separate operator trace. A smaller artifact establishes size reduction.
  Inference acceleration requires timing the matched runtime.
- Benchmark CPU FP32 and the selected compressed artifact for each matched
  seed at B=1, 8 and 32, on the same host, with one active process. With
  model-only timing, start from preprocessed contiguous FP32 batches.
  With preprocessing-inclusive timing, start from file paths in a fixed
  fitting-data workload and include TIFF reads, transform and collation
  through logits, with sample tensor caching disabled. Record the warm OS
  file-cache policy, workload order and digest. Exclude label lookup, metrics,
  conversion and artifact loading from both timers. Record load or compile
  cost separately if relevant.
- Set one inter-op thread and measure intra-op counts of one and four in
  separate fresh processes. Set OMP and MKL variables before import and
  PyTorch thread counts before work. Record actual getter values, affinity
  and parallel config. Use AC power, a fixed power plan and an idle host,
  pinning the same core set within each comparison where available. Record
  CPU ISA, host software and engine. Alternate baseline/candidate order
  across three process repetitions and use identical batch schedules.
- Use eval and inference mode. Warm up at least 20 untimed iterations per
  configuration and batch size after any compilation, then measure at least
  100 completed batches in each process repetition with a monotonic
  high-resolution clock. Record raw samples, median and nearest-rank p95
  batch latency and throughput as processed images divided by total timed
  seconds. Report within-process summaries and variability across
  repetitions. Measure baseline and peak process RSS for the same workload
  in fresh processes where the platform exposes reliable data, with sampling
  method and interval recorded. Mark unavailable measurements explicitly.
  Keep hosted CI for functionality and use a controlled machine for timing.

## Implementation plan

- **9.2.1b** Build a small compression module and CLI around the existing model
  factory, resolver, preprocessor and metric accounting. Start with synthetic
  dynamic INT8 smoke coverage on both pinned Ubuntu/Python environments.
  Then run seed-57 C2/L0 implementation pilots on development data only.
  Add focused tests for module conversion, real batch tails, explicit zero
  state, logits and restricted artifact round trips, including repacking into
  a freshly constructed model. Isolate engine configuration per process and
  version the compressed state schema.
- **9.2.1c** Add the bounded static/mixed candidates and implement the
  calibration, matched evaluation and benchmark procedures. Produce versioned
  records with source revision and checkpoint identity, ordered input and
  preprocessing fingerprints, quantization recipe and converted coverage,
  runtime and actual threads, raw measurements, metrics and output hashes in a
  structured JSON record.
  Reuse provenance helpers and immutable source registries. Freeze the
  five-seed validation decision before authorizing a separate CPU test
  evaluation. Keep compression outputs outside all fitting and scientific
  evidence directories.
