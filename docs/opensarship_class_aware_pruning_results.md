# OpenSARShip definitive class-aware structured pruning results

Task 9.2.3e · December 15, 2026 DGX Spark campaign

Both weighted C2 compact candidates passed all eleven frozen gates. The computational ranking selected **C2-P25-W**, which reduced analytical MACs per image by **41.98%** and achieved **59.00%** mean validation macro-F1, compared with **58.20%** for C2-FP32. Both weighted L0 compact candidates improved mean macro-F1, balanced accuracy and Cargo F1 over their unweighted counterparts. They failed seed-level minority-class safeguards, so the study retained **L0-FP32**. [Frozen protocol](opensarship_class_aware_pruning_protocol.md) · [Selection and evidence registry](results/opensarship_class_aware_pruning/selection.json)

## Motivation and experimental design

All four compact arms in the original unweighted P25/P50 study passed structural checks and failed predictive qualification. At P25, unweighted fine-tuning reduced CE from raw initialization by 0.120948 for C2 and 0.317356 for L0 while Cargo F1 fell by 13.3395 and 18.1267 percentage points (pp), respectively. Across five seeds, Cargo true positives (TP) went from 32 raw to 9 fine-tuned for C2-P25 and from 62 to 18 for L0-P25. The original FP32 totals were 20 and 35. Each total counts repeat predictions on the same 25 Cargo images. Bulk Carrier supplied 335 of 538 fitting images and 84 of 135 validation images. The follow-up tested whether emphasizing the minority classes during fitting could preserve recognition and whether a smaller width reduction could limit damage to the initialization. [Original results](opensarship_structured_pruning_results.md#minority-class-behavior) · [Preregistered motivation](opensarship_class_aware_pruning_protocol.md#historical-motivation)

The paired factorial crossed two architectures (C2 CNN and L0 CNN-LSTM), five seeds (57–61), three widths (full-width Control, 12.5% filter removal P12.5 and 25% P25), and two fitting objectives (unweighted V and weighted W). Each family and seed used its registered Strategy A FP32 warm start. Both objectives shared the same initialization within a width. The study imported all 20 Control-V and P25-V cells and fitted all 40 Control-W, P12.5-V, P12.5-W and P25-W cells. Original FP32 and raw compact scores were diagnostic observations outside the 60 fitted cells. The fixed split had 538 fitting images and 135 validation images with class supports 25 Cargo, 84 Bulk Carrier and 26 Container Ship. [Frozen design](opensarship_class_aware_pruning_protocol.md) · [Strategy A artifact registry](results/opensarship_final_fitting/artifact_sha256.csv)

V used ordinary sample-mean CE. For W, the fitting counts `n = (99, 335, 104)` gave `r_c = (max(n)/n_c)^0.4` and `w_c = r_c/Z`, where `Z = Σ(n_c/538)r_c = 1.2309707373665146`. The ordered FP32 execution weights were `1.3228667974472046`, `0.8123670220375061` and `1.2970504760742188`. The objective averaged `w[y_i] × CE_i` over the actual batch size, including the tail. Both objectives used fresh Adam over all trainable tensors at constant LR `2e-5`, betas `(0.9, 0.999)`, epsilon `1e-8`, zero weight decay, and AMSGrad, fused and foreach disabled. Each fit ran eight epochs with 17 updates per epoch (16 batches of 32 and one of 26). The selected checkpoint was the earliest minimum **unweighted validation CE** in epochs 1–8, using four batches of 32 and one of seven. Manifest order, deterministic FP32 settings, the fitting RNG reset and L0's independent recurrent-state initialization followed the frozen protocol. [Fitting and checkpoint selection](opensarship_class_aware_pruning_protocol.md#fitting-and-checkpoint-selection) · [Loss weighting and normalization](opensarship_class_aware_pruning_protocol.md#historical-class-weighting-strategy)

Reconstruction ranked the original full-width FP32 convolution filters by descending CPU binary64 L1 sum without the bias, with smaller original index breaking ties. P25 retained a subset of P12.5 in every layer. The reconstructed weight tensor gathered output filters and the preceding layer's retained inputs on separate axes in ascending original index order. C2 gathered four `fc1` columns per retained final channel. L0 preserved the surviving recurrent step order, kept all LSTM tensors and gathered 128 `fc1` columns per retained step. Strict loading, trainable compact tensors and shared V/W starting states were part of the frozen structural requirements. [Physical reconstruction and complexity](opensarship_class_aware_pruning_protocol.md#physical-reconstruction-and-complexity)

## Execution and reproducibility

| Phase | Imports | New fits | New epochs | New updates |
| --- | ---: | ---: | ---: | ---: |
| Seed-57 pilot | 4 | 8 | 64 | 1,088 |
| Seeds 58–61 | 16 | 32 | 256 | 4,352 |
| **Definitive** | **20** | **40** | **320** | **5,440** |

All 40 fits finished on attempt 1. The final aggregate had 60 complete cells, zero retries, zero missing cells and zero failures. The operational review verified the eight pilot seals and four pilot imports before authorizing continuation at `2026-12-15T01:56:09.233055Z`. It checked loss, schedule, strict reload, replay, and the time, disk and GPU capacity for the remaining fits. The authorization bound the pilot receipts and imports to the plan. The predictive scores played no role in continuing the experiment. The pilot evidence was backed up before the remaining 32 fits and carried into the definitive aggregate. [Execution and sign-off procedure](opensarship_class_aware_pruning_execution.md#pilot-continuation-and-remaining-fits) · [Evidence registry](results/opensarship_class_aware_pruning/selection.json)

The DGX Spark plan bound clean implementation revision `ebd3666b10aab15680d58d8d0143aeec51b78be7` and protocol commit `d0ae35e46642247229a014b13c86ffd0ee04a38c`. The runtime was deterministic FP32 on NVIDIA GB10 (`cuda:0`), Linux ARM64 kernel `6.14.0-1015-nvidia`, Python 3.12.3, PyTorch `2.6.0a0+ecf3bae40a.nv25.01`, CUDA 12.8 and cuDNN 9.7.0, using Docker image ID `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77`.

### Structural and replay evidence

Both CPU and DGX GPU reports covered all 12 family–width–objective arms with synthetic batch sizes 1, 7, 26 and 32. The fixtures checked nested retained indices, exact tensor transfers, shapes and complexity, finite gradients and a fresh Adam update. The independent C2 reference masked removed channels and the L0 reference also skipped the removed recurrent transitions. Reference outputs passed the frozen elementwise bound `1e-5 + 1e-4 × abs(reference)`. The largest absolute GPU reference difference was `5.602837e-06` and the largest logit difference was `8.195639e-08`, both for C2-P25. All synthetic same-backend post-reload differences were exactly zero. Restricted CPU restoration preserved checkpoint keys, dimensions, dtype and tensor values. [Structural gate](opensarship_class_aware_pruning_protocol.md#cpu-and-dgx-structural-gate) · [CPU structure report](results/opensarship_class_aware_pruning/cpu_structure.json)

Before fitting, the DGX compatibility gate bound 30 initial captures (ten original FP32, ten reconstructed P25 and ten P12.5) and 20 imported selected-checkpoint replays. The historical records and their matched replays agreed on checkpoint or initializer identity, ordered inputs, labels, predictions, confusion and derived rates. The unweighted CE comparison used relative and absolute tolerances of `1e-6`. The historical timings and selected scores retain their original provenance, including both negative P25-V qualifications. For the 40 new fits, the seals bind the selected checkpoint bytes, exact tensor fingerprint, effective configuration, inputs and saved validation records. Verified checkpoint reload evidence reproduced the selected predictions and metrics under the frozen comparison policy. The Windows offline check used restricted tensor restoration and verified the recorded replay from the saved evidence. [Historical compatibility and replay](opensarship_class_aware_pruning_protocol.md#original-raw-and-selected-evidence) · [Offline verifier](../src/sar_classification/compression/class_aware_campaign.py)

### Evidence and verification

The Windows snapshots `20261215T015652Z` (authorized pilot) and `20261215T021040Z` (definitive) were verified in separate fresh temporary extractions using `.venv/Scripts/python.exe`. Verification checked the transfer inventory, both transfer payload hashes, safe archive membership and every member byte fingerprint. All 212 pilot inventory entries matched the definitive inventory, which contains 757 files. The existing `verify-pilot` and `verify` commands rebuilt the authorized pilot and definitive reports and verified the historical imports against the pinned original archives (96 pilot files and 466 definitive files). The definitive verifier reproduced the registered aggregate and selection with zero failures. The 16 historical manifest byte fingerprints also matched their inventory. The registry includes the archive and member inventory hashes in addition to the transfer inventory hashes below. [Windows verification procedure](opensarship_class_aware_pruning_execution.md#windows-transfer-and-independent-verification) · [Historical manifest inventory](historical_manifest_inventory.json) · [Evidence registry](results/opensarship_class_aware_pruning/selection.json)

| Evidence | SHA-256 |
| --- | ---: |
| Frozen protocol, LF-normalized | `8ca848ca031991498967ad19d6ec5ce6fc2d491af24118998251ed40543d8c08` |
| Plan, canonical JSON | `63e7502bae53914b7351895e89317f9eb139625ff22cebf89a48f15d37e30b88` |
| Plan file bytes | `8bb0e02a377bb718f03c58eb55551c1495f01bac2dab65ed96ff376955cf3e25` |
| Authorized pilot aggregate, canonical JSON | `4dc103d9da8c267713f5a4df19a1dbe4085ae4d45b74793ca3c193f9396f45fa` |
| Authorized pilot aggregate file bytes | `537f36026219645d0926827e32fd49265d66c854a598f80bf50b038a8cec2dbb` |
| Definitive aggregate, canonical JSON | `935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb` |
| Definitive aggregate file bytes | `9e3a1e0518bf0e6a081a48387cfae0d5b2b71ce8b4c491da03b301af397ca5d2` |
| Continuation record file bytes | `a7703526e4519249b54f913e655b0fbb42b689433a8a505a96aea2f862bfca51` |
| GPU structure report file bytes | `781204ff87db6fd2a147356c8dd850d4e16e59fcd3ee566ea6f514dead8d067f` |
| Original pruning plan, canonical JSON | `6bdfef5903e8a83d6f1624476806c81f1dd51871b3c885001aae7678727d20b7` |
| Original pruning aggregate, canonical JSON | `95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78` |
| Pilot transfer inventory, 20261215T015652Z | `4423480fe48e7cd2c9e3e542ad5a180be524f6c3418424fef1a17636b350eca2` |
| Definitive transfer inventory, 20261215T021040Z | `c033708c4b3bd8c692b95efcee645ae1954d3a911c5a8a14b20a48821a7bbc9a` |

### Execution timing

The DGX command wall times below come from the campaign operator's timing record. Command time includes command overhead and uses a separate measurement boundary from the fitting clocks stored in the sealed records. Combined command wall time sums the two fitting invocations. It excludes the gap for pilot review and transfer, as well as the aggregate and verifier commands.

| DGX command or group | Wall time (s) | Sealed training only (s) | Sealed total fitting (s) |
| --- | ---: | ---: | ---: |
| Pilot, 8 new fits | 52.465 | 36.061 | 45.105 |
| Remaining 32 fits | 186.074 | 141.218 | 175.937 |
| Combined fitting invocations | 238.539 | 177.280 | 221.042 |
| Definitive aggregation | 8.530 | — | — |
| Definitive verification | 9.808 | — | — |

The training-only column sums the epoch training clocks. Total fitting also covers setup, epoch-zero and epoch validation, checkpoint reload and scoring, and artifact fingerprinting within the corrected trainer boundary. The registered per-fit timings retain their campaign provenance. These measurements describe execution and verification effort. Inference latency was outside this study. [Per-seed fitting records](results/opensarship_class_aware_pruning/per_seed.csv) · [Frozen timing definitions](opensarship_class_aware_pruning_protocol.md#scientific-analysis)

## Definitive validation results

Each table entry is mean ± sample SD across the five seeds. Accuracy, macro-F1 and balanced accuracy are percentages, with SD in pp. CE is the mean unweighted loss per validation image. The two raw rows per family show the compact initializers shared by V and W.

| Observation | Accuracy (%) | Macro-F1 (%) | Balanced accuracy (%) | CE |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 72.2963 ± 0.6625 | 58.1976 ± 6.6782 | 58.5873 ± 4.5398 | 0.626169 ± 0.021963 |
| C2-P12.5 raw | 73.3333 ± 1.4815 | 59.4639 ± 8.3964 | 59.5482 ± 6.1118 | 0.666515 ± 0.035233 |
| C2-P25 raw | 72.5926 ± 2.1596 | 59.9691 ± 9.6153 | 58.8691 ± 7.8474 | 0.747339 ± 0.118873 |
| C2-Control-V | 73.9259 ± 1.8444 | 60.0509 ± 6.8509 | 60.0017 ± 4.0198 | 0.637469 ± 0.031287 |
| C2-Control-W | 72.5926 ± 2.6189 | 61.3544 ± 7.6218 | 61.3170 ± 5.2699 | 0.643115 ± 0.038630 |
| C2-P12.5-V | 74.6667 ± 2.0555 | 58.3730 ± 7.3607 | 59.0772 ± 4.5176 | 0.631862 ± 0.033375 |
| C2-P12.5-W | 73.0370 ± 2.4900 | 61.3328 ± 8.5631 | 61.3780 ± 5.8479 | 0.635918 ± 0.042045 |
| C2-P25-V | 74.5185 ± 1.3456 | 57.2945 ± 5.5052 | 57.3634 ± 2.8045 | 0.626391 ± 0.028656 |
| C2-P25-W | 72.8889 ± 1.7053 | 59.0005 ± 7.5789 | 59.0921 ± 4.7718 | 0.634983 ± 0.040605 |
| L0-FP32 | 74.8148 ± 2.4003 | 64.8732 ± 6.4622 | 63.2772 ± 4.1947 | 0.577853 ± 0.017037 |
| L0-P12.5 raw | 72.7407 ± 2.3070 | 63.7860 ± 4.8474 | 61.2269 ± 4.8887 | 0.656640 ± 0.044781 |
| L0-P25 raw | 66.0741 ± 5.9352 | 55.5561 ± 5.7566 | 55.3306 ± 4.2428 | 0.867110 ± 0.167268 |
| L0-Control-V | 75.5556 ± 2.0286 | 65.0665 ± 3.5814 | 63.2686 ± 3.1855 | 0.591652 ± 0.013890 |
| L0-Control-W | 74.9630 ± 2.1849 | 67.9003 ± 2.8728 | 66.6459 ± 2.5224 | 0.579467 ± 0.013340 |
| L0-P12.5-V | 77.0370 ± 1.3858 | 64.9855 ± 5.5503 | 62.9487 ± 4.4264 | 0.568756 ± 0.019175 |
| L0-P12.5-W | 75.1111 ± 1.3456 | 67.9872 ± 2.4258 | 66.3712 ± 2.6214 | 0.561492 ± 0.013613 |
| L0-P25-V | 75.8519 ± 1.3456 | 62.0262 ± 5.3430 | 60.6486 ± 3.4280 | 0.549754 ± 0.022624 |
| L0-P25-W | 76.5926 ± 1.4440 | 68.1089 ± 2.1223 | 64.9788 ± 1.9321 | 0.546862 ± 0.023431 |

The per-seed table gives all 90 observations and includes confusion matrices in Cargo, Bulk Carrier and Container Ship order (true rows, predicted columns). The observation statistics table gives precision, recall, F1 and TP for all three classes, alongside the overall metrics and fitted-arm timing and complexity. It reports the mean, sample SD, median, range and defined count for each metric. A blank precision means the model predicted zero images of that class at that seed. Summary precision uses only defined observations, including seven undefined Cargo precision values across the 90 observations. The paired table leaves precision changes blank if any constituent precision is undefined. [Per-seed validation](results/opensarship_class_aware_pruning/per_seed.csv) · [Observation and per-class statistics](results/opensarship_class_aware_pruning/observation_statistics.csv)

### Selected epochs

Epochs are in seed order 57–61. FP32 denotes the Strategy A source epoch. Both raw compact observations were at epoch zero. Arm epochs were selected from eight completed fine-tuning epochs.

| Arm | C2 | L0 |
| --- | ---: | ---: |
| Original FP32 | 13, 21, 11, 29, 23 | 20, 19, 18, 21, 26 |
| Control-V | 1, 2, 2, 1, 1 | 2, 1, 1, 4, 2 |
| Control-W | 1, 2, 2, 1, 3 | 1, 1, 1, 1, 2 |
| P12.5-V | 1, 1, 2, 1, 1 | 1, 1, 1, 2, 2 |
| P12.5-W | 1, 2, 2, 1, 1 | 1, 1, 1, 1, 2 |
| P25-V | 1, 2, 2, 1, 2 | 2, 2, 3, 3, 3 |
| P25-W | 1, 1, 2, 1, 2 | 2, 1, 2, 3, 2 |

## Paired scientific contrasts

Each contrast was computed within family and seed before averaging. Positive rate deltas are gains in pp, negative CE deltas indicate lower loss, and TP contrasts count images. The tables below summarize the principal contrasts. The linked tables contain all 280 matched contrasts and the mean, sample SD, median, range and count for every metric, including the preregistered difference of gains `(tuned − raw) − (control − original)`. The sealed aggregate retains ordered row identifiers, predictions, and gains and losses of correct predictions for each direct comparison. [Per-seed contrasts](results/opensarship_class_aware_pruning/paired_contrasts.csv) · [Contrast statistics](results/opensarship_class_aware_pruning/contrast_statistics.csv) · [Frozen contrasts](opensarship_class_aware_pruning_protocol.md#scientific-analysis)

### Raw initialization and matched controls

Raw C2 macro-F1 rose by 1.2663 pp at P12.5 and 1.7715 pp at P25 relative to original FP32. Mean CE rose by 0.040346 and 0.121170. Raw L0 macro-F1 fell by 1.0872 pp and 9.3171 pp, respectively. At L0-P25, the raw Container Ship F1 loss was 27.4379 pp and total Container Ship TP fell from 94 to 47 across seeds. Fine-tuning lowered CE from initialization in all eight compact arms. It lowered mean Cargo F1 from initialization in all four unweighted compact arms, by 4.7489 and 13.3395 pp for C2-P12.5 and P25 and by 8.4672 and 18.1267 pp for L0-P12.5 and P25. Weighted P12.5 raised Cargo F1 relative to raw for both architectures. Weighted P25 still averaged lower Cargo F1 than raw for both, while restoring it relative to V and the original FP32 baseline.

Both weighted full-width controls improved mean macro-F1, balanced accuracy and Cargo F1 relative to both V controls and the original FP32 checkpoints. Relative to original FP32, Control-W macro-F1 rose 3.1568 pp for C2 and 3.0271 pp for L0. The matched controls show how much of the improvement can occur at full width. In particular C2-P25-W trailed C2-Control-W in macro-F1 and Cargo F1 while recording lower mean CE. L0-P25-W had the lowest mean CE of its family and a small mean macro-F1 gain against L0-Control-W, with lower balanced accuracy and Cargo F1.

| Contrast | Family | Macro-F1 (pp) | Balanced acc. (pp) | Cargo F1 (pp) | CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| P12.5-V − Control-V | C2 | -1.6779 | -0.9245 | -7.0310 | -0.005607 |
| P12.5-W − Control-W | C2 | -0.0217 | +0.0611 | -1.0310 | -0.007197 |
| P25-V − Control-V | C2 | -2.7564 | -2.6383 | -11.0869 | -0.011078 |
| P25-W − Control-W | C2 | -2.3539 | -2.2249 | -8.8297 | -0.008131 |
| P12.5-V − Control-V | L0 | -0.0810 | -0.3199 | -5.2026 | -0.022896 |
| P12.5-W − Control-W | L0 | +0.0869 | -0.2747 | -0.8967 | -0.017975 |
| P25-V − Control-V | L0 | -3.0403 | -2.6200 | -12.4365 | -0.041898 |
| P25-W − Control-W | L0 | +0.2086 | -1.6672 | -4.0295 | -0.032605 |

### Weighting, pruning intensity and interactions

Weighting improved mean macro-F1, balanced accuracy and Cargo F1 in both architectures at both compact widths. The C2 changes came with lower mean accuracy and higher unweighted CE. L0 improved CE at both widths, and P25-W also improved accuracy. For Container Ship, the mean F1 change was negative at both compact C2 widths and at L0-P12.5, and positive at L0-P25. The Cargo F1 gain therefore captures one aspect of minority-class behavior.

| Contrast | Family | Accuracy (pp) | Macro-F1 (pp) | Balanced acc. (pp) | Cargo F1 (pp) | Container Ship F1 (pp) | CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control W − V | C2 | -1.3333 | +1.3035 | +1.3153 | +6.9753 | -1.4799 | +0.005646 |
| P12.5 W − V | C2 | -1.6296 | +2.9597 | +2.3009 | +12.9753 | -2.2237 | +0.004056 |
| P25 W − V | C2 | -1.6296 | +1.7060 | +1.7287 | +9.2325 | -2.5663 | +0.008593 |
| Control W − V | L0 | -0.5926 | +2.8338 | +3.3773 | +8.9781 | +0.5607 | -0.012185 |
| P12.5 W − V | L0 | -1.9259 | +3.0016 | +3.4225 | +13.2840 | -2.0831 | -0.007264 |
| P25 W − V | L0 | +0.7407 | +6.0827 | +4.3302 | +17.3851 | +0.7615 | -0.002892 |

The larger C2 P12.5 mean weighting benefit varied considerably across seeds. Its W − V macro-F1 change ranged from −2.9140 pp at seed 57 to +14.1234 pp at seed 58, with sample SD 6.4909 pp. C2-P25-W's matched macro-F1 relative to original FP32 ranged from −0.6177 pp to +4.1230 pp (two positive and three negative changes, sample SD 2.0258 pp). L0-P25's W − V macro-F1 was positive in all five seeds and ranged from +1.4125 to +11.8504 pp. Its matched comparison with original FP32 still yielded the TP violations below.

Let `D_p = W − V` at each width and `D_0` be the full-width contrast. The within-objective P12.5 − P25 contrasts compare the two compact widths. The difference-in-differences `D_p − D_0` subtracts the weighting change observed at full width. The contrast `D_12.5 − D_25` compares the weighting change between compact widths. The mean macro-F1 interaction across the compact widths was positive for C2 and negative for L0. The difference in weighting effects had sample SD 6.1416 pp for C2 and 2.7584 pp for L0. In C2 both objectives favored P12.5 on mean macro-F1. In L0 the V objective favored P12.5 while W gave nearly equal macro-F1 at the two widths, with P25 recording lower CE and higher accuracy at the cost of lower balanced accuracy and Cargo F1.

| Contrast | Family | Macro-F1 (pp) | Balanced acc. (pp) | Cargo F1 (pp) | CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| P12.5 − P25, V | C2 | +1.0785 | +1.7138 | +4.0559 | +0.005471 |
| P12.5 − P25, W | C2 | +2.3322 | +2.2860 | +7.7987 | +0.000935 |
| D₁₂.₅ − D₀ | C2 | +1.6562 | +0.9856 | +6.0000 | -0.001590 |
| D₂₅ − D₀ | C2 | +0.4025 | +0.4134 | +2.2572 | +0.002946 |
| D₁₂.₅ − D₂₅ | C2 | +1.2537 | +0.5722 | +3.7428 | -0.004536 |
| P12.5 − P25, V | L0 | +2.9593 | +2.3001 | +7.2339 | +0.019002 |
| P12.5 − P25, W | L0 | -0.1217 | +1.3924 | +3.1328 | +0.014630 |
| D₁₂.₅ − D₀ | L0 | +0.1678 | +0.0452 | +4.3059 | +0.004921 |
| D₂₅ − D₀ | L0 | +3.2488 | +0.9529 | +8.4070 | +0.009293 |
| D₁₂.₅ − D₂₅ | L0 | -3.0810 | -0.9077 | -4.1011 | -0.004372 |

The P12.5 W − V and W P12.5 − P25 contrasts use two new fits in each pair. Full-width and P25 W − V and the V intensity contrast span the original and follow-up invocations. V pruned–control contrasts at P12.5 span invocations, while the P25-V matched control is historical. Both weighted pruned–control comparisons use new fits. `D_p − D_0` inherits the full-width comparison, and `D_12.5 − D_25` inherits the P25 comparison. Checkpoint replay established compatibility, and the cross-invocation contrasts retain possible residual invocation confounding.

## Definitive qualification and selection

The comparator for each compact arm is its own family and seed's original Strategy A FP32 checkpoint. The offline assessment applies all eleven gates jointly, with inclusive rate thresholds computed from exact confusion-derived values and TP checks applied at every seed. Full-width controls are diagnostic. [Frozen gates and ranking](opensarship_class_aware_pruning_protocol.md#predictive-qualification-and-selection) · [Machine-readable gate outcomes](results/opensarship_class_aware_pruning/selection.json)

| Gate | C2-P12.5-V | C2-P12.5-W | C2-P25-V | C2-P25-W | L0-P12.5-V | L0-P12.5-W | L0-P25-V | L0-P25-W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Five valid matched pairs | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Strict reload, input and metric replay | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Physical structure | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Fewer trainable parameters | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Fewer analytical MACs/image | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Mean macro-F1 ≥ −1 pp | Pass | Pass | Pass | Pass | Pass | Pass | **Fail** | Pass |
| Mean balanced accuracy ≥ −1 pp | Pass | Pass | **Fail** | Pass | Pass | Pass | **Fail** | Pass |
| Mean Cargo F1 ≥ −2 pp | **Fail** | Pass | **Fail** | Pass | **Fail** | Pass | **Fail** | Pass |
| Mean Container Ship F1 ≥ −2 pp | Pass | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Cargo TP ≥ −1 at each seed | **Fail** | Pass | **Fail** | Pass | **Fail** | Pass | **Fail** | **Fail** |
| Container Ship TP ≥ −1 at each seed | Pass | Pass | Pass | Pass | **Fail** | **Fail** | **Fail** | **Fail** |
| **Gates passed** | **9/11** | **11/11** | **8/11** | **11/11** | **8/11** | **10/11** | **6/11** | **9/11** |

| Compact arm | Mean macro-F1 Δ (pp) | Mean balanced acc. Δ (pp) | Mean Cargo F1 Δ (pp) | Mean Container Ship F1 Δ (pp) | Min. Cargo TP Δ | Min. Container Ship TP Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-P12.5-V | +0.1754 | +0.4899 | -3.4847 | +2.5047 | -3 | +0 |
| C2-P12.5-W | +3.1351 | +2.7907 | +9.4906 | +0.2810 | +0 | +0 |
| C2-P25-V | -0.9031 | -1.2239 | -7.5406 | +3.2175 | -5 | -1 |
| C2-P25-W | +0.8029 | +0.5048 | +1.6919 | +0.6511 | +0 | -1 |
| L0-P12.5-V | +0.1123 | -0.3284 | -5.7269 | +4.1436 | -3 | -3 |
| L0-P12.5-W | +3.1139 | +3.0940 | +7.5570 | +2.0605 | +0 | -2 |
| L0-P25-V | -2.8470 | -2.6286 | -12.9608 | +3.1507 | -6 | -2 |
| L0-P25-W | +3.2356 | +1.7016 | +4.4243 | +3.9122 | -4 | -2 |

Both weighted C2 compact arms cleared every gate. C2-P25-W ranks first with 945,257,600 MACs/image versus 1,264,204,032 for C2-P12.5-W. The prospective ranking prioritizes lower MACs, then fewer parameters, higher mean macro-F1 and lower mean unweighted CE before applying its deterministic tie order. The first criterion decides this comparison. C2-P12.5-W had higher mean macro-F1, and C2-P25-W used 318,946,432 fewer MACs/image and 736,424 fewer parameters than C2-P12.5-W. The registry binds all five selected C2-P25-W checkpoints to their epochs, byte lengths, archive hashes, tensor and configuration fingerprints, and completion seals. [Selected checkpoints](results/opensarship_class_aware_pruning/selection.json)

Both weighted L0 candidates passed all four mean-rate gates. Their failed TP gates are reproduced below with original and selected counts. Each minority class could lose at most one true positive at any seed.

| Candidate | Class | Seed | Original TP | Selected TP | Δ TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0-P12.5-W | Container Ship | 58 | 20 | 18 | -2 |
| L0-P25-W | Cargo | 61 | 11 | 7 | -4 |
| L0-P25-W | Container Ship | 58 | 20 | 18 | -2 |

The L0 result is therefore **L0-FP32**, retaining all five original Strategy A checkpoints for pruning. The original P25-V negative decisions also reproduced in both families. Full TP changes and violations for all eight candidates, including the other unweighted arms, are registered against seed order 57–61. [Gate outcome and fallback registry](results/opensarship_class_aware_pruning/selection.json)

## Complexity and compression

Counts are analytical per architecture, and archive sizes are measured on the original or selected state files. The reported size was constant across all five seeds and across objectives at a given fitted width. MAC accounting covers convolution, recurrent and dense weight multiply-accumulates and excludes activation, pooling, bias and other elementwise operations and data movement. [Analytical complexity convention](opensarship_class_aware_pruning_protocol.md#physical-reconstruction-and-complexity) · [Per-seed complexity and archive sizes](results/opensarship_class_aware_pruning/per_seed.csv)

| Family and width | Trainable parameters | Analytical MACs/image | Serialized bytes |
| --- | ---: | ---: | ---: |
| C2 FP32 | 3,713,091 | 1,629,267,328 | 14,856,530 |
| C2 P12.5 | 2,866,075 | 1,264,204,032 | 11,468,434 |
| C2 P25 | 2,129,651 | 945,257,600 | 8,522,770 |
| L0 FP32 | 6,168,579 | 2,016,023,168 | 24,679,064 |
| L0 P12.5 | 4,970,691 | 1,582,435,168 | 19,887,448 |
| L0 P25 | 3,897,219 | 1,200,728,640 | 15,593,624 |

| Selected C2 comparison | C2-FP32 | C2-P25-W | Change |
| --- | ---: | ---: | ---: |
| Trainable parameters | 3,713,091 | 2,129,651 | 42.6448% reduction |
| Analytical MACs/image | 1,629,267,328 | 945,257,600 | 41.9827% reduction |
| Serialized checkpoint bytes | 14,856,530 | 8,522,770 | 42.6328% reduction |
| Mean validation macro-F1 | 58.1976% | 59.0005% | +0.8029 pp |

The MAC change is a theoretical reduction in the specified arithmetic count. The serialized byte change measures checkpoint storage. The study establishes neither inference acceleration nor lower runtime memory use.

## Limitations and conclusion

- The five seeds reuse the same 135 validation images. The sample SD and paired deltas describe variability across training runs on one development split. Reusing the split for multiple development decisions raises the risk of validation-selection overfitting.
- Cross-campaign invocation differences may confound comparisons that involve historical imports, despite matching checkpoint and replay evidence.
- The modest C2 macro-F1 increase is descriptive. This study establishes no statistical superiority. Unweighted validation CE remained the checkpoint criterion even when fitting used class weights.
- The study performed no held-out test evaluation and establishes no inference speedup or runtime memory reduction. The historical test partition has been reused and shares acquisition scenes across partitions, limiting its value as an independent test set. [Historical evaluation limits](opensarship_final_fitting_results.md) · [Original pruning limitations](opensarship_structured_pruning_results.md#limitations-and-future-work)

The bounded structured pruning investigation is complete. It selected **C2-P25-W** and retained **L0-FP32** after the negative compact L0 qualification. The standalone dynamic Linear INT8 selections are **C2-DYN-LIN** and **L0-DYN-LIN**. A future C2-P25-W plus dynamic Linear INT8 model requires a separate frozen protocol, implementation and qualification. [Standalone INT8 qualification](opensarship_int8_five_seed_results.md#minority-classes-and-qualification) · [Combined conversion conditions](opensarship_structured_pruning_protocol.md#subsequent-combined-pruning-and-dynamic-linear-int8)
