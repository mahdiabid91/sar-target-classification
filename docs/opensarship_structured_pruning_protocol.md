# OpenSARShip structured pruning feasibility and experimental protocol

Task 9.2.2a · 10 December 2026 · Frozen after independent review

Audited clean Git revision `00fefa1262b80e485afb2b058152a1b315579f43`.
The audit used source inspection, checkpoint metadata and byte fingerprints,
and analytical calculations cross-checked with PyTorch meta tensors. The
study below is prospective.

## Evidence and registered sources

The model-selection study chose the unweighted C2 and L0 configurations.
Strategy A kept 135 development rows for checkpoint selection. The published
final-fitting results show that Strategy B's higher L0 accuracy coincided
with lower macro-F1 and balanced accuracy. The pruning study uses Strategy A
and retains minority-class safeguards. [Model-selection study](opensarship_model_selection.md) ·
[Model-selection results](opensarship_model_selection_results.md) ·
[Final-fitting protocol](opensarship_final_fitting_protocol.md) ·
[Final-fitting results](opensarship_final_fitting_results.md) ·
[Scientific synthesis](opensarship_scientific_synthesis.md)

The frozen PTQ study qualified C2-DYN-LIN and L0-DYN-LIN on all eight checks
and measured archive reductions of 3.31% and 25.50%. The 24 mean paired CPU
speedups ranged from 0.942682× to 1.038888×. L0's sampled model-only peak
RSS increased at batch size 32 at both thread counts. Physical channel
removal targets convolution work directly. [Frozen compression protocol](opensarship_compression_protocol.md) ·
[Definitive predictive results](opensarship_int8_five_seed_results.md) ·
[Definitive CPU benchmark results](opensarship_int8_benchmark_results.md)

Use the ten Strategy A FP32 `best_model.pt` files from the evaluated
final-fitting snapshot under
`C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting`.
The paths are `a-c2/seed-NNNN/attempt-001/best_model.pt` and
`a-l0/seed-NNNN/attempt-001/best_model.pt`, with four-digit seed numbers.
Metadata-only resolution verified role `validation_selected_best`,
effective configuration, selected epoch, byte count and SHA-256 against the
completion and publication records for all ten files. Checkpoint hashes also
match the published artifact registry. The source fitting revision is
`544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6` and the fitting completion seal is
`b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`.
At implementation time, resolve the same files using
`resolve_checkpoint(..., expected_mode="corrected", tensors=True, recorded_hashes=...)`
with each run's independent fitting hashes. This restores the exact,
restricted, finite FP32 CPU state. The PTQ source wrapper is seed-57-specific.
Reuse its registry checks with an explicit seed lookup. [Completion manifest](results/opensarship_final_fitting/records/fitting_completion_manifest.json) ·
[Publication provenance](results/opensarship_final_fitting/publication_provenance.json) ·
[Artifact registry](results/opensarship_final_fitting/artifact_sha256.csv) ·
[Checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py) ·
[PTQ source resolution](../src/sar_classification/compression/dynamic_pilot.py)

| Strategy A source | Selected epochs in seed order 57–61 | Registered bytes per file |
| --- | --- | ---: |
| C2-FP32 | 13, 21, 11, 29, 23 | 14,856,530 |
| L0-FP32 | 20, 19, 18, 21, 26 | 24,679,064 |

## Architecture and candidate dimensions

Both config classes accept three positive `conv_channels` and pass them to
their model constructors. The parser normalizes JSON dimension lists to
tuples. Reconstruct the existing model type with the matched Strategy A
configuration and the substituted widths below. Keep one input channel,
three output classes, all kernels and dense output widths, and L0's LSTM
hidden width and dropout probability of 0.5. Both architectures use biased,
ungrouped convolutions and biased dense layers. Neither has a normalization
layer or channel-indexed normalization buffers. [Config and model factory](../src/sar_classification/training/config.py) ·
[C2 config](../configs/opensarship_final_fitting_a_c2.json) ·
[L0 config](../configs/opensarship_final_fitting_a_l0.json) ·
[TraditionalCNN](../src/sar_classification/models/cnn.py) ·
[HybridCNNLSTM](../src/sar_classification/models/cnn_lstm.py)

| Candidate | Removed output channels per convolution | Conv widths `C1/C2/C3` | Kernels | Input width of `fc1` | Dense output widths |
| --- | ---: | --- | --- | ---: | --- |
| C2-FP32 | 0% | 64/128/128 | 12/12/12 | 512 | 256/128/3 |
| C2-P25 | 25% | 48/96/96 | 12/12/12 | 384 | 256/128/3 |
| C2-P50 | 50% | 32/64/64 | 12/12/12 | 256 | 256/128/3 |
| L0-FP32 | 0% | 64/64/128 | 18/18/18 | 16,384 | 128/3 |
| L0-P25 | 25% | 48/48/96 | 18/18/18 | 12,288 | 128/3 |
| L0-P50 | 50% | 32/32/64 | 18/18/18 | 8,192 | 128/3 |

The table below gives every forward shape for the registered and proposed
widths. `B` is the actual batch size and `C1, C2, C3` are the widths in the
preceding table. A stride-one convolution with even kernel width and symmetric
padding `k // 2` increases each spatial dimension by one. ReLU preserves
shape. Each MaxPool2d uses a 4 × 4 window and stride four, with no padding and
floor rounding.

| Stage | C2 tensor shape | L0 tensor shape |
| --- | --- | --- |
| Input | `(B, 1, 128, 128)` | `(B, 1, 128, 128)` |
| `conv1` → ReLU → pool | `(B, C1, 129, 129)` → same → `(B, C1, 32, 32)` | Same shape rule |
| `conv2` → ReLU → pool | `(B, C2, 33, 33)` → same → `(B, C2, 8, 8)` | Same shape rule |
| `conv3` → ReLU → pool | `(B, C3, 9, 9)` → same → `(B, C3, 2, 2)` | Same shape rule |
| Layout before head or recurrence | CHW flatten to `(B, 4*C3)` | Reshape to `(B, C3, 4)` |
| Recurrent output and returned state | None | Sequence `(B, C3, 128)`. Hidden and cell each `(1, B, 128)`. |
| After recurrent dropout and flatten | Already flat | `(B, C3, 128)` → `(B, 128*C3)` |
| `fc1` → ReLU | `(B, 256)` | `(B, 128)`, then dropout at the same shape |
| `fc2` | `(B, 128)`, then ReLU | `(B, 3)` raw logits |
| `fc3` | `(B, 3)` raw logits | None |

For both models the spatial offset within a pooled channel is `2*h+w`
for `h,w ∈ {0,1}`. C2 flattens channel `c` into columns
`4*c + (2*h+w)`. L0 maps the same channel to time `t=c`, with the four
spatial offsets as features of that step. L0 feeds **the full output
sequence** to its dense head, ordered by step then hidden index. The head
therefore sees 128, 96 or 64 recurrent steps of width 128. The LSTM remains a
single unidirectional layer with input width 4, hidden width 128 and no
projection. Its input gate matrix is `(512, 4)`, recurrent gate matrix
`(512, 128)`, and biases `(512,)` each at all widths.

The corrected engine's `independent_image` policy invokes L0 without a
supplied state. `init_state(B)` allocates separate zero hidden and cell
tensors of shape `(1,B,128)` using the input weight's device and dtype.
An explicit scoring adapter may call `init_state(B)` on each invocation and
discard the returned state. In both paths, recurrence proceeds within the
image's retained sequence and every batch starts fresh at its real size.
[Corrected execution policy](../src/sar_classification/training/engine.py)

## Deterministic reconstruction and structural verification

For each architecture, seed and convolution `i`, compute an FP64 CPU sum
of the absolute FP32 checkpoint coefficients for each original filter `o`.
Use `math.fsum` in original input-channel, kernel-row, kernel-column order.
The score is
`s_i(o) = sum(abs(W_i[o, a, u, v]))` over **all** original input channels
`a` and kernel coordinates `u,v`. Biases are excluded from the score. Sort
by decreasing score, with the smaller original zero-based output index first
on an exact tie. Take the first target-width indices and sort those indices
ascending for transfer and inference. Rank all three layers once from the
original source for each seed. The resulting P50 sets are subsets of the
P25 sets, and L0 preserves the original relative order of retained steps.
Treat exact score ties consistently and reject a nonfinite source or score.

Let `K_i` denote the ascending retained original indices for convolution
`i`, and `K_0=[0]`. For each convolution, copy the output and input axes
independently as a Cartesian selection, retaining every kernel coordinate.
Specifically, `W'_i[j,a,u,v] = W_i[K_i[j],K_(i-1)[a],u,v]` and
`b'_i[j] = b_i[K_i[j]]`. Build a fresh compact model and form a complete
compact state dict with detached, contiguous tensors before strict loading.
All trainable parameters remain enabled.

| Dependent layer | Exact transfer from the original checkpoint |
| --- | --- |
| C2 `fc1.weight` | Copy all 256 rows. For each `c` in `K_3` in order, gather columns `4*c+r` for `r=0,1,2,3`. |
| C2 remaining dense tensors | Copy `fc1.bias` and all of `fc2` and `fc3` verbatim. |
| L0 `lstm` | Copy `weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0` and `bias_hh_l0` verbatim. Each retained channel still supplies four spatial features. |
| L0 `fc1.weight` | Copy all 128 rows. For each `c` in `K_3` in order, gather columns `128*c+j` for `j=0,…,127`. |
| L0 remaining dense tensors | Copy `fc1.bias` and all of `fc2` verbatim. |

Run future synthetic checks on CPU and on the target DGX FP32 environment.
Use deterministic fixtures with noncontiguous retained indices, score ties,
nonzero biases and nonzero recurrent state transitions. Test both pruning
levels and both architectures, including retained-index ordering and exact
copied tensor elements. Compare the compact model before any update against
an independent original-width reference in evaluation mode with dropout
disabled.

- **C2 reference.** Zero the discarded activation channels after each
  convolution's ReLU and pooling, before the next convolution or flatten.
  This placement also suppresses discarded filters' bias contributions.
  Kept activations agree in real arithmetic because the following convolution
  receives zeros in the deleted input channels. The final flattened deleted
  blocks contribute zero to the original `fc1`, which applies its bias once.
- **L0 reference.** Use the same convolution activation masks. At each
  discarded position in the original sequence, carry hidden and cell forward
  unchanged and emit zero for the corresponding 128-wide dense-input block.
  At retained positions, evaluate the original LSTM transition on the four
  retained spatial features. Apply the original head to the scattered
  recurrent output. An explicit reference recurrence using the original gate
  weights provides an independent check of both the gathered sequence and
  the last hidden and cell outputs. Include dropped positions before,
  between and after retained steps. A zero input to the ordinary full-length
  LSTM can still change its state through recurrent weights and gate biases.
  Those state changes can propagate to every later retained step.
- **Numerical acceptance.** Require identical shapes, finite values and
  elementwise FP32 agreement using `abs(actual - expected) <= 1e-5 +
  1e-4 * abs(expected)` for the retained activations, logits, and L0's
  retained recurrent outputs and returned state. Compare on the same
  backend with TF32 disabled and report maximum absolute error. Different
  tensor dimensions can change accumulation order. Investigate failures
  against a higher-precision fixture before changing any tolerance.
- **Forward, fitting and reload.** Exercise synthetic full batches of 32 and
  actual-length synthetic tails of 26 and 7 plus a singleton. Check `(B,3)`
  logits, state shapes, dtype and device, and independent zero state after
  a prior different-size batch. Compare implicit reset with explicit zeros
  and repeat a batch after an intervening batch in eval mode. In train mode,
  run unweighted CE backward and a fresh Adam step on synthetic labels.
  Require defined finite gradients for every trainable tensor and a finite
  weight update. Check that the actual module dimensions, parameter count and
  MACs match the tables and that the on-disk state contains compact tensors.
  Save a parameter-only checkpoint, build from its compact config and
  reload with `weights_only=True`, exact keys/shapes/dtypes, finiteness and
  `strict=True`. Require exact CPU tensor round-trip and repeat eval parity
  at each tested batch size. Include a wrong-width reload rejection.
  [Checkpoint utilities](../src/sar_classification/training/checkpoint.py)

Only the synthetic references use activation masks. Each candidate executes
the compact convolution tensors, dense input and, for L0, shorter recurrent
sequence through the existing forward methods.

## Analytical parameter and MAC accounting

Counts are trainable parameters including biases, and MACs per image. The
repository counts one MAC per weight multiply-accumulate, across every
convolution output location or recurrent time step. A convolution with
`I` inputs, `O` outputs, square kernel `k` and output side `S` has
`O*(I*k*k+1)` parameters and `S*S*O*I*k*k` MACs. The sides are
129, 33 and 9 before pooling. A Linear layer with input `I` and output
`O` has `O*(I+1)` parameters and `I*O` MACs. For L0, with `H=128`,
`D=4` and `T=C3`, the LSTM has `4*H*(D+H+2) = 68,608` parameters
(two biases per gate) and `T*4*H*(D+H) = T*67,584` MACs.
Bias additions, activations, pooling, dropout, LSTM elementwise state updates
and data movement are outside the MAC convention. The table entries were
derived from these formulas and independently cross-checked layer by layer
with the existing meta-device inspector. [MAC accounting source](../src/sar_classification/analysis/model_complexity.py) ·
[Registered complexity comparison](opensarship_model_selection_results.md#architectural-complexity-and-pareto-frontiers)

Each cell gives **parameters / MACs per image**.

| C2 layer | C2-FP32 | C2-P25 | C2-P50 |
| --- | ---: | ---: | ---: |
| `conv1` | 9,280 / 153,363,456 | 6,960 / 115,022,592 | 4,640 / 76,681,728 |
| `conv2` | 1,179,776 / 1,284,636,672 | 663,648 / 722,608,128 | 294,976 / 321,159,168 |
| `conv3` | 2,359,424 / 191,102,976 | 1,327,200 / 107,495,424 | 589,888 / 47,775,744 |
| `fc1` | 131,328 / 131,072 | 98,560 / 98,304 | 65,792 / 65,536 |
| `fc2` | 32,896 / 32,768 | 32,896 / 32,768 | 32,896 / 32,768 |
| `fc3` | 387 / 384 | 387 / 384 | 387 / 384 |
| **Total** | **3,713,091 / 1,629,267,328** | **2,129,651 / 945,257,600** | **988,579 / 445,715,328** |

| L0 layer | L0-FP32 | L0-P25 | L0-P50 |
| --- | ---: | ---: | ---: |
| `conv1` | 20,800 / 345,067,776 | 15,600 / 258,800,832 | 10,400 / 172,533,888 |
| `conv2` | 1,327,168 / 1,445,216,256 | 746,544 / 812,934,144 | 331,808 / 361,304,064 |
| `conv3` | 2,654,336 / 214,990,848 | 1,493,088 / 120,932,352 | 663,616 / 53,747,712 |
| `lstm` | 68,608 / 8,650,752 | 68,608 / 6,488,064 | 68,608 / 4,325,376 |
| `fc1` | 2,097,280 / 2,097,152 | 1,572,992 / 1,572,864 | 1,048,704 / 1,048,576 |
| `fc2` | 387 / 384 | 387 / 384 | 387 / 384 |
| **Total** | **6,168,579 / 2,016,023,168** | **3,897,219 / 1,200,728,640** | **2,123,523 / 592,960,000** |

| Candidate | Parameters saved | Parameter reduction | MACs saved per image | MAC reduction | Estimated FP32 payload, bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-FP32 | 0 | 0% | 0 | 0% | 14,852,364 |
| C2-P25 | 1,583,440 | 42.64% | 684,009,728 | 41.98% | 8,518,604 |
| C2-P50 | 2,724,512 | 73.38% | 1,183,552,000 | 72.64% | 3,954,316 |
| L0-FP32 | 0 | 0% | 0 | 0% | 24,674,316 |
| L0-P25 | 2,271,360 | 36.82% | 815,294,528 | 40.44% | 15,588,876 |
| L0-P50 | 4,045,056 | 65.58% | 1,423,063,168 | 70.59% | 8,494,092 |

Payload is four bytes per trainable scalar, including biases. Serialized
archive byte counts additionally reflect tensor and archive metadata and
must be measured from the published files. The unchanged costs include
input preprocessing, the later dense layers, and L0's cost per recurrent
step and zero-state allocation size. L0 executes fewer steps. Kernel sizes
and spatial output positions are fixed, while fewer channels reduce the
number of convolution activations and pooling operations. The analytical
MAC savings quantify arithmetic for one forward image. Future timing and
memory measurements would capture kernel dispatch, batching, memory
traffic and preprocessing.

## Development-only fitting and controls

Use the registered `train` and `validation` manifests, with exactly 538
and 135 ordered rows. Verify artifact identity, split membership and order,
ordered identifier/label digests, disjoint image identifiers, and class
supports before fitting. The class order is Cargo, Bulk Carrier, Container
Ship, with fitting supports 99/335/104 and validation supports 25/84/26.
Reuse the registered inventory and manifest fingerprints from the study and
completion seal. Use phase-scoped inventory checks for referenced TIFF and
XML inputs and `validate_all_splits=False`. Access is limited to the two
development partitions. A separate final evaluation requires explicit
authorization after selection and checkpoint sealing. [Study specification](../configs/opensarship_final_fitting_study.json) ·
[Completion seal inputs](results/opensarship_final_fitting/records/fitting_completion_manifest.json) ·
[Bundle input checks](../src/sar_classification/_campaign_inputs.py)

Preserve XML-derived labels, calibrated float32 TIFF decoding, decoded
channel index 1, historical zero-padding and half-up center crop to
128 × 128, and normalization with mean and standard deviation 0.5.
Use deterministic FP32 on DGX `cuda:0`, with AMP, TF32, cuDNN benchmarking
and compilation disabled. Use two CPU threads, workers 0 and the existing
in-memory sample cache. Apply the corrected `independent_image`, `process`,
`processed_samples` and `integer_counts` policies to fitting and
validation. Both loaders preserve manifest order with batch size 32 and
no shuffling. Fitting uses sixteen full batches and one tail of 26.
Validation uses four full batches and one tail of 7. Use the run seed for
the fitting loader and `(seed + 1) % 2**32` for validation. [Preprocessing](preprocessing.md) ·
[Dataset implementation](../src/sar_classification/data/dataset.py) ·
[Labels](opensarship_labels.md) ·
[Loaders and runtime](../src/sar_classification/training/runtime.py)

Use unweighted mean CE for fitting and aggregate unweighted validation batch
CE by real sample count. Continue from each seed's selected FP32 state with a
fresh Adam optimizer over all compact parameters. Use LR `2e-5`, betas
`(0.9,0.999)`, epsilon `1e-8`, zero weight decay, and AMSGrad, fused and
foreach execution disabled. The LR matches the historical post-reduction
Strategy A rate. Eight complete epochs give each fitting row eight exposures
while keeping the warm-start budget below half of the 18-epoch median
confirmation checkpoint. Fit at the same constant LR with one update per
real batch. Reuse the corrected controller with
`max_epochs=8`, `lr_patience=10`, `lr_factor=0.2`, `stop_patience=15`,
`monitor="validation_loss"`, `checkpoint_comparison="strict"` and
`min_delta=0`. The two patience settings are beyond the run cap, so the
scheduler stays constant and the run reaches the budget barring failure.
Count completed optimizer steps directly and require 17 per epoch and 136
per completed run. Score validation in eval mode after every epoch. Select
the earliest epoch attaining the minimum unweighted validation CE over
epochs 1–8 and re-evaluate the strictly reloaded selected checkpoint. Retain
the epoch-zero predictions as evidence of the immediate pruning effect.
[Corrected fitting and scoring](../src/sar_classification/training/corrected_experiment.py) ·
[Loss controller](../src/sar_classification/training/control.py) ·
[Successful update accounting](../src/sar_classification/training/fixed_budget_experiment.py)

Use four observation points for each family and matched seed.

| Observation | Initialization and evaluation | Training runs per seed |
| --- | --- | ---: |
| Original FP32 | Registered Strategy A checkpoint, score on the common validation runtime | 0 |
| Immediately pruned | Reconstructed P25 and P50, each scored at epoch zero | 0 |
| Fine-tuned pruned | P25 and P50 independently fitted from their compact initial states | 2 |
| Unpruned fine-tuning control | Same Strategy A source, fresh optimizer, same budget and validation checkpoint rule | 1 |

Use one unpruned control per architecture and seed, shared by both pruning
levels. Pairing controls the effect of up to eight additional epochs of
optimization on the original model and keeps the comparisons within family.
Use common seeds and identical batch order. Isolate model-construction RNG
from the fitting RNG or reseed at the same pre-fit boundary in every arm.
The L0 dropout tensor shapes differ across widths, so realized masks can
differ even with the same seed. Report raw pruned minus original, fine-tuned
minus raw pruned, control minus original, and fine-tuned pruned minus control.
Also report the difference of the two optimization gains when describing
recovery. The unpruned control is diagnostic. The original FP32 checkpoint
is the qualification comparator.

### Pilot and workload

Run the synthetic implementation gate first. The six seed-57 full-budget
runs are internal feasibility pilots. Check source binding, deterministic
execution, real tail counts, finite CE and gradients, checkpoint replay,
publication integrity and elapsed time against the available DGX window.
Freeze scientific choices before the pilots. Carry valid seed-57 runs into
the definitive set under the identical frozen recipe. Use operational
checks for continuation and reserve predictive qualification for the
five-seed results. A material change requires a newly reviewed protocol and
makes the affected pilot results exploratory for that protocol.

| Phase | Unique training runs | Maximum epochs | Maximum optimizer updates |
| --- | ---: | ---: | ---: |
| Seed-57 pilot, four pruned plus two controls | 6 | 48 | 816 |
| Seeds 58–61, sixteen pruned plus eight controls | 24 | 192 | 3,264 |
| **Definitive matrix including the seed-57 pilots** | **30** | **240** | **4,080** |

Each run has at most eight epochs and 136 optimizer updates. The untouched
baseline and immediate pruning scores contribute 10 and 20 validation-only
observations respectively. The table counts the planned 30 training runs.
Allow at most two additional same-seed attempts across the study for
documented technical failures, for a hard cap of 32 attempts, 256
attempted epochs and 4,352 optimizer updates including interrupted work.
Retries use a clean reconstruction from the same registered source and a
fresh optimizer. Review any failure that would require changing the frozen
recipe or exceeding this cap.

## Prospective qualification and selection

Use the same 135 ordered identifiers and targets, preprocessing, real batch
schedule, FP32 evaluation runtime and corrected state policy for the
original, immediately pruned, fine-tuned and control observations. Re-score
the original on that runtime to establish matched deltas. Report the
per-seed confusion matrix in true-row, predicted-column order, CE, accuracy,
macro-F1, balanced accuracy and per-class precision, recall and F1. Retain
undefined precision as null. With positive support for all three classes,
compute F1 as `2*TP/(support+predicted_count)` and balanced accuracy as
mean recall. Use unrounded rates to evaluate the gates. Report the mean,
sample SD, median and range of paired differences over the five seeds.
[Metric implementation](../src/sar_classification/training/metrics.py)

For each candidate, subtract the original FP32 metric at the same seed.
All five pairs must be valid. Average paired rate deltas equally over seeds
and express them in percentage points. Apply these inclusive limits, proposed
for this pruning study from the PTQ precedents.

| Predictive check | Acceptance |
| --- | --- |
| Mean paired macro-F1 | Delta ≥ −1 pp |
| Mean paired balanced accuracy | Delta ≥ −1 pp |
| Mean paired Cargo F1 | Delta ≥ −2 pp |
| Mean paired Container Ship F1 | Delta ≥ −2 pp |
| Cargo true positives, per seed | Candidate TP − original TP ≥ −1 for every seed |
| Container Ship true positives, per seed | Candidate TP − original TP ≥ −1 for every seed |

The TP gates use net confusion counts as in PTQ. Preserve paired row-level
predictions to report lost and gained correct classifications separately.
Require strict restricted reload, verified input/metric evidence and all
structural checks. The compact model must match the declared layer dimensions
and expected counts and have strictly fewer trainable parameters and
strictly fewer analytical MACs than its own original FP32 model. Report
measured archive bytes separately.

Select one candidate per family from the fine-tuned pruned variants that
pass every gate. Sort by lowest MACs per image, then lowest trainable
parameter count, then highest mean validation macro-F1, then lowest mean
validation CE, then P25 before P50 for an otherwise exact tie. Rank the
architecture across all its seeds and retain the five selected checkpoints.
Publish all planned outcomes and failure reasons. A candidate with a missing
or invalid seed is ineligible. A missing control limits the corresponding
diagnostic comparisons and is reported. If neither candidate qualifies for
a family, retain its registered Strategy A FP32 baseline. Selection,
thresholds, retry decisions and fallback use development evidence only.

## DGX implementation, execution and provenance

Plan around the expected end of DGX access near 15 January 2027. Use the
existing validated ARM64 GPU image from `docker/Dockerfile.dgx`, based on
`nvcr.io/nvidia/pytorch:25.01-py3` with the pinned NVIDIA PyTorch
2.6.0a0 build and CUDA 12.8. The launcher
`bash scripts/dgx_run.sh gpu` uses the image ID, mounts
`/bundle` read-only and writes under `/output`, with deterministic
cuBLAS workspace configuration. Bring over only the ten source fitting
trees' fitting artifacts and sealed registry records, verify their bytes
after transfer, and expose that snapshot separately as immutable input.
Use a new pruning-only results root under `/output`. Record the current
host, image ID, CUDA, cuDNN, deterministic runtime flags and free memory and
disk before scheduling. [DGX launcher](../scripts/dgx_run.sh) ·
[Docker environment](../docker/Dockerfile.dgx) ·
[DGX setup](dgx_setup.md#run-commands-with-the-dgx-launcher) ·
[Final-fitting execution](opensarship_final_fitting_execution.md)

1. Review and freeze the recipe. Add only a deterministic compact-state
   reconstruction step, a validation-only scoring entry point, and an
   explicit warm-start path in the corrected training workflow. The stock
   trainer builds a fresh random model, and the stock corrected campaign
   requires `fresh_initialization=true`. Width overrides alone cannot
   warm-start from a full-width checkpoint. Add a dedicated, provenance-bound
   pruning initializer before optimizer creation and use the same path for
   controls with the unmodified source state. Reuse existing model classes,
   config parser, corrected engine, loss/controller, scorer, checkpoint and
   history writers, and campaign lifecycle helpers. The public corrected
   evaluation command scores the test partition, so the pruning entry point
   must call the validation scoring path directly.
   [Corrected trainer](../src/sar_classification/training/corrected_experiment.py) ·
   [Corrected campaign](../src/sar_classification/campaign_corrected.py)
2. Pass the synthetic gate locally and on the existing DGX GPU image. Check
   the run plan, ordered input identity, and locked publication and fresh
   retry with synthetic artifacts before opening the two real development
   manifests. Then run the seed-57 pilots sequentially with their fixed
   budget. Measure pilot fitting time as a planning input for the remaining
   GPU work while the access window is open.
3. Execute the frozen seeds 58–61 in sequential seed blocks, with all arms
   from one seed before moving to the next where feasible. Reuse attempt
   directories, inherited campaign locks, atomic record writes and completed
   attempt revalidation. Resume at the seed/arm boundary by revalidating and
   skipping completed attempts. The published checkpoint contains model
   parameters only. Use a new attempt directory for an authorized bounded
   retry of an interrupted run. Preserve failed attempts and avoid replaying
   completed training. Reuse the corrected campaign's explicit retry
   semantics and bind warm-start provenance into the frozen plan.
   [Campaign resumption](../src/sar_classification/campaign.py) ·
   [Campaign locking](../src/sar_classification/_campaign_lock.py) ·
   [Fitting artifact validation](../src/sar_classification/training/corrected_validation.py)
4. Seal and back up valid attempt evidence as it completes. Transfer verified
   checkpoints and metadata to Windows, with a SHA-256 inventory, before
   DGX access ends. Aggregate the frozen validation comparisons from stored
   predictions and evidence and publish the per-family selection or fallback.
   Combined conversion can follow on Windows after the GPU work.

The study record should contain the frozen protocol and code revision,
effective configs and their hashes, runtime and image fingerprints,
manifest/inventory and ordered identifier/label hashes, source completion
seal and per-run checkpoint path/role/epoch/hash/size, and algorithm ID and
per-layer retained indices in original order. Bind each initial compact
state and subsequent selected checkpoint to its own state bytes and config.
Record phase, arm, seed and attempt, actual rows, batch tails, completed
epochs and updates, LR history, durations, reasons for failures and retries,
validation histories, confusion matrices and ordered predictions, selected
epoch and reload replay, layer shapes and analytical counts, measured
archive bytes, and per-artifact SHA-256. Include the synthetic verification
report, paired deltas, all gate outcomes, control contrasts and the
published selection record. Follow the corrected campaign's completion
pattern with a pruning-specific manifest and output root.
[Completion pattern](opensarship_final_fitting_completion.md) ·
[Corrected artifact writers](../src/sar_classification/training/corrected_artifacts.py)

## Subsequent combined pruning and dynamic Linear INT8

After pruning qualification, convert only the selected compact FP32
architecture per family, across its five locked seeds, on the qualified
Windows CPU oneDNN runtime. Convert `fc1/fc2/fc3` for C2 and `fc1/fc2` for
L0. Keep the compact convolutions and L0's LSTM in FP32. Use the numerical
gate before conversion and validation, then verify expected layer types,
operator coverage, restricted reload and finite logits with fresh L0 states
and real batch tails. DGX Spark is used for FP32 GPU fitting. Its tested
ARM64 CPU oneDNN dynamic arithmetic failed the independent numerical
qualification. [Dynamic arithmetic guard](../src/sar_classification/compression/dynamic_numerics.py) ·
[DGX CPU qualification](opensarship_dynamic_int8_dgx_qualification.md)

The eager converter and tensor export/repack mechanism are reusable with a
trusted compact config. The public `quantize_dynamic_model`,
`save_dynamic_artifact` and `load_dynamic_artifact` currently resolve a
fixed candidate allowlist and validate module attributes and tensor shapes
against the original C2/L0 configurations. A compact model fails those
original architecture checks, and a new ID needs registration. A later
extension can add distinct IDs, such as `C2-P50-DYN-LIN`, with their exact
allowlisted compact configs and Linear targets. Preserve the existing IDs,
archive semantics and all restricted checks for field sets, tensor shapes
and dtypes, qparams, finite FP32 tensors, backend, and runtime version.
Rebuild from the trusted candidate specification and repack tensor-only
weights locally. Bind the compact FP32 parent SHA-256 and exact config in
provenance. [Converter and restricted archive utilities](../src/sar_classification/compression/quantize_dynamic.py)

Freeze a separate combined-stage decision before running it. Compare each
combined artifact with both its matched compact FP32 parent and its original
Strategy A FP32 ancestor on the same Windows validation runtime. As a starting
rule, require all predictive gates in both comparisons and a strictly
smaller measured archive than the compact FP32 parent at every seed.
Report the combined bytes and incremental and total changes. Retain the
qualified compact FP32 model if combined qualification fails.

## Limitations and decisions for independent review

- C2 and L0 both support physical pruning with the existing architecture
  classes. L0's recurrent sequence changes when steps are deleted.
  Preserving order and testing against a state-skipping reference establish
  structural correctness. Predictive retention depends on the data and
  optimization. Filter L1 magnitude can miss cross-layer interactions and
  sensitivity to sequence position.
- Five seeds share one development split, and that split also governs
  checkpoint selection and candidate qualification. Minority supports
  of 25 and 26 make one-image differences consequential. Report descriptive
  paired results with dispersion and per-seed values. The previous studies
  document acquisition-scene overlap, unresolved vessel-level leakage,
  and historical reuse of the test partition. Generalization to unseen
  scenes or vessels and statistical equivalence remain unestablished.
  [Study limitations](opensarship_scientific_synthesis.md)
- Analytical savings leave actual latency, throughput, sampled peak RSS and
  backend/kernel effects for later measurement. The study also leaves the
  effect of different pruning heuristics, a smaller recurrent hidden width
  and longer optimization budgets open.
- Before freezing, independently review the per-filter ranking and
  dependency maps, L0's state-skipping equivalence fixture and numeric
  tolerance, the two width levels, the eight-epoch constant-LR budget,
  internal pilot reuse and retry cap, the shared matched control, and the
  inclusive predictive thresholds, net TP definition, structural gates,
  ranking and fallback. Review the data-access boundary and artifact
  bindings before authorizing execution. Combined qualification and any
  later historical test evaluation require their own decisions.
