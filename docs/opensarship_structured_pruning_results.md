# OpenSARShip definitive five-seed structured pruning results

Task 9.2.2e · December 10, 2026 DGX Spark campaign

All 30 runs completed on their first attempt. All four compact models passed structural qualification and failed definitive predictive qualification. C2-P25 came closest on mean macro-F1 at −0.9031 percentage points (pp), but failed balanced accuracy and two Cargo safeguards. The pruning study retains the original Strategy A FP32 checkpoints for both families. C2-DYN-LIN and L0-DYN-LIN remain the selections of the separate post-training quantization study. [Frozen pruning protocol](opensarship_structured_pruning_protocol.md) · [Pruning execution](opensarship_pruning_execution.md) · [INT8 qualification and selection](opensarship_int8_five_seed_results.md) · [INT8 CPU benchmarks](opensarship_int8_benchmark_results.md)

## Design and execution

The protocol was frozen at `c7d3985ada6955aea1f0bf282494c1d3d1305b74` after the feasibility audit at `00fefa1262b80e485afb2b058152a1b315579f43`. The DGX campaign used the clean implementation revision `1163eef10eadf420c5472a42b34083fd2c2660d0`. The ten warm starts were the registered Strategy A validation-selected `best_model.pt` files from fitting revision `544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6`, bound to completion seal `b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`. The source hashes below match the publication registry. [Fitting completion manifest](results/opensarship_final_fitting/records/fitting_completion_manifest.json) · [Artifact registry](results/opensarship_final_fitting/artifact_sha256.csv)

| Family | Seed | Selected source epoch | Bytes | Source checkpoint SHA-256 |
| --- | ---: | ---: | ---: | --- |
| C2 | 57 | 13 | 14,856,530 | `0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736` |
| L0 | 57 | 20 | 24,679,064 | `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` |
| C2 | 58 | 21 | 14,856,530 | `4fd6a42b53015315dbf841257df47a18e5e8f815ba20fb3ce1c0f2b4f106778d` |
| L0 | 58 | 19 | 24,679,064 | `ca90519b3ec5ab18617525f6df4906a5e7103376114dd93c7dda31ef7a5d260b` |
| C2 | 59 | 11 | 14,856,530 | `7b218897136dcef7fea5b2b9b70e961ce6a57a80e8a2fc4264e55119fde0d1f5` |
| L0 | 59 | 18 | 24,679,064 | `b451a06384079b37c8272b39a95a88c243d3899cf785e6e5514e4c495296c7ae` |
| C2 | 60 | 29 | 14,856,530 | `bc6e07e5dfcec562d81a3fcfc14814f8000b9738ab8485726df6d41c26066b16` |
| L0 | 60 | 21 | 24,679,064 | `4226c96049b0a3f610f9029fa258a474ac99c61992c0b2b177e9c97b61d5dc95` |
| C2 | 61 | 23 | 14,856,530 | `4feb8aaa74ac978374bdde91d05420854bf827e51a66490dd1664a3ab0235e82` |
| L0 | 61 | 26 | 24,679,064 | `1a37db8b58471a5d991004918f4f78204b9cad8d7293d504485f0e1441f5b783` |

Each seed (57–61) had six training arms, C2-Control, C2-P25, C2-P50, L0-Control, L0-P25 and L0-P50. P25 and P50 removed 25% and 50% of the output filters from each convolution, respectively. The four observation points were the original FP32 checkpoint rescored on the DGX, compact weights scored at epoch zero (raw), the selected compact checkpoint after fine-tuning (tuned), and the selected full-width warm-start control. The control was shared by both pruning levels within each family and seed. All ten control epoch-zero records matched their original FP32 observations, including logits. The original FP32 checkpoint was the qualification comparator.

The study accessed only the registered development partitions. The fitting and validation manifests had 538 and 135 disjoint ordered identifiers, with class supports of 99/335/104 and 25/84/26 in Cargo, Bulk Carrier and Container Ship order. Fitting used 16 batches of 32 and a tail of 26. Validation used four batches of 32 and a tail of 7. Both loaders preserved manifest order. The pipeline used XML-derived labels, calibrated float32 TIFFs, decoded channel index 1, historical zero-padding and half-up center crop to 128 × 128, and normalization with mean and SD 0.5. Augmentation was disabled. The held-out test partition was outside this evaluation. [Development data scope](opensarship_structured_pruning_protocol.md#development-only-fitting-and-controls) · [Preprocessing](preprocessing.md)

All arms used unweighted mean CE and fresh Adam over all trainable parameters, with LR `2e-5`, betas `(0.9, 0.999)`, epsilon `1e-8`, zero weight decay, and AMSGrad, fused and foreach execution disabled. Each arm ran eight complete epochs at constant LR with 17 updates per epoch and 136 updates per run. It selected the earliest epoch attaining minimum sample-weighted validation CE over epochs 1–8 and rescored the strictly reloaded checkpoint. Fitting RNG was reset at the same boundary across arms. L0 used fresh zero hidden and cell states at each real batch size. Its width-dependent dropout masks can differ even with the same seed. The seed-57 pilot contributed six runs, 48 epochs and 816 updates. Seeds 58–61 contributed 24 runs, 192 epochs and 3,264 updates. Totals were **30 runs, 240 epochs, 4,080 updates, zero failures and zero technical retries**. [Fitting and replay implementation](../src/sar_classification/compression/pruning_fit.py)

The DGX Spark ran on NVIDIA GB10 (`cuda:0`), Linux ARM64 kernel `6.14.0-1015-nvidia`, Python 3.12.3, PyTorch `2.6.0a0+ecf3bae40a.nv25.01`, CUDA 12.8 and cuDNN 9.7.0. The Docker image ID was `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77`. The recorded settings were deterministic FP32 with cuDNN deterministic mode, cuBLAS workspace `:4096:8`, two CPU threads, zero loader workers and in-memory sample caching. AMP, TF32, cuDNN benchmarking and compilation were disabled.

### Evidence and verification

The Windows evidence backups were the seed-57 pilot (`20261210T171109Z`) and the definitive campaign (`20261210T171811Z`). Both transfer digests per backup (`evidence.tar.gz` and `FILES.sha256`) and all extracted-file SHA-256 entries were verified. The archive member inventories matched the extracted inventories, covering 96 pilot files and 466 definitive files. All 96 pilot files matched their counterparts in the definitive snapshot. The definitive archive includes the original pilot and definitive aggregates along with the GPU structural report, the plan and all 30 sealed attempts.

The existing offline Windows `pruning_campaign verify` command passed against a temporary extraction of the definitive archive, reproducing the report identity and checking the published JSON and Markdown. It verified all 30 runs and reported zero failures. Both backups and the original published aggregates were preserved. All 16 historical manifest byte fingerprints matched the registered inventory. [Transfer and offline verification procedure](opensarship_pruning_execution.md#verified-evidence-transfer) · [Historical manifest inventory](historical_manifest_inventory.json)

| Evidence | SHA-256 |
| --- | --- |
| Frozen protocol (LF-normalized) | `eced443704408dbf5602e084ca428a39784c01a761d75703c5b25f2bd9a01c53` |
| `study/plan.json` (file bytes) | `3bcc0ae618bfb08ed7a42f22e16e09e8cfc733e78f0820ea514b2292f4c6c868` |
| Plan (canonical JSON) | `6bdfef5903e8a83d6f1624476806c81f1dd51871b3c885001aae7678727d20b7` |
| Definitive aggregate identity (canonical JSON) | `95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78` |
| Definitive `results.json` (file bytes) | `bd04593073a47012f9bde63017f104363004a8f32f45265bae03b3ea7e2c9c92` |
| GPU `structure.json` (file bytes) | `b98d0f7bf8f86f1d85ff9ca2a98583d3e246d9f65d041f74bf8acd91e1042b49` |

## Structural verification

Each convolution's filters were ranked once per original checkpoint by the binary64 CPU `math.fsum` of absolute weights over every original input channel and kernel position, excluding biases. Ties favored the smaller original index. P50 retained a subset of P25. The compact model gathered retained output channels and the preceding layer's retained input channels as independent axes in ascending original order. Biases followed retained outputs. C2 gathered the four flattened spatial columns per retained final channel in `fc1`. L0 preserved the original order of the surviving channel steps, copied the entire four-input, 128-hidden LSTM, and gathered 128 `fc1` columns per retained step. Both copied the other dense tensors unchanged. C2's reference masked removed activations after pooling. L0's independent reference additionally skipped state transitions at dropped steps and supplied zeros for their original head blocks. [Pruning implementation](../src/sar_classification/compression/structured_pruning.py) · [Structural reference implementation](../src/sar_classification/compression/pruning_structure.py)

All four synthetic fixtures passed on both Windows CPU and DGX GPU across batch sizes 1, 7, 26 and 32. The checks covered retained indices, exact copied tensors, dimensions and analytical counts, finite forward and backward computations, independent recurrent reset, a fresh Adam update, and exact compact checkpoint round-trip. Restricted strict reload accepted the compact model and rejected a full-width receiver. All synthetic post-reload output differences were zero. Across the 30 real runs, selected checkpoint replay verified state and input bindings and reproduced the selected epoch's predictions and CE within the registered replay comparison. The Windows CPU report was recorded in the implementation worktree based on `c7d3985ada6955aea1f0bf282494c1d3d1305b74`. The GPU report was bound into the campaign plan. [CPU report](results/opensarship_structured_pruning/cpu_structure.json) · [Campaign completion checks](../src/sar_classification/compression/pruning_campaign.py)

Each cell gives the maximum absolute difference over checked reference outputs, followed by the maximum logit difference. For L0 the overall maximum includes the retained recurrent sequence and the final hidden and cell states.

| Candidate | Windows CPU maximum / logits | DGX GPU maximum / logits |
| --- | ---: | ---: |
| C2-P25 | 2.861023e-06 / 3.725290e-08 | 5.483627e-06 / 5.215406e-08 |
| C2-P50 | 2.384186e-06 / 3.352761e-08 | 1.358986e-05 / 7.450581e-08 |
| L0-P25 | 2.622604e-06 / 7.450581e-09 | 4.768372e-07 / 1.117587e-08 |
| L0-P50 | 2.384186e-06 / 7.450581e-09 | 4.768372e-07 / 7.450581e-09 |

The frozen tolerance is elementwise `abs(actual - expected) <= 1e-5 + 1e-4 * abs(expected)` with equal shapes and finite values. The largest GPU difference occurred at the second pooled convolution output for C2-P50. Its maximum absolute error of `1.358986e-05` exceeds the absolute term alone. The fixture passed the full bound because the allowed error also scales with the magnitude of the corresponding reference value.

## Definitive validation results

Each aggregate cell gives the arithmetic mean ± sample SD across the five seeds. The aggregate supplies the FP32 cross-entropy (CE), averaged by real sample count. Rates are percentages, and TP counts are per seed. The [per-seed scores](#per-seed-validation) and [confusion matrices](#per-seed-confusion-matrices) give the underlying observations.

| Observation | Macro-F1 (%) | Balanced accuracy (%) | Accuracy (%) | CE |
| --- | ---: | ---: | ---: | ---: |
| C2 original | 58.1976 ± 6.6782 | 58.5873 ± 4.5398 | 72.2963 ± 0.6625 | 0.626169 ± 0.021963 |
| C2-P25 raw | 59.9691 ± 9.6153 | 58.8691 ± 7.8474 | 72.5926 ± 2.1596 | 0.747339 ± 0.118873 |
| C2-P25 tuned | 57.2945 ± 5.5052 | 57.3634 ± 2.8045 | 74.5185 ± 1.3456 | 0.626391 ± 0.028656 |
| C2-P50 raw | 46.0017 ± 12.7625 | 49.6127 ± 10.5837 | 60.5926 ± 9.2874 | 1.380520 ± 0.435085 |
| C2-P50 tuned | 53.3950 ± 1.3143 | 55.0855 ± 1.2823 | 74.0741 ± 1.0476 | 0.644609 ± 0.029763 |
| C2 control | 60.0509 ± 6.8509 | 60.0017 ± 4.0198 | 73.9259 ± 1.8444 | 0.637469 ± 0.031287 |
| L0 original | 64.8732 ± 6.4622 | 63.2772 ± 4.1947 | 74.8148 ± 2.4003 | 0.577853 ± 0.017037 |
| L0-P25 raw | 55.5561 ± 5.7566 | 55.3306 ± 4.2428 | 66.0741 ± 5.9352 | 0.867110 ± 0.167268 |
| L0-P25 tuned | 62.0262 ± 5.3430 | 60.6486 ± 3.4280 | 75.8519 ± 1.3456 | 0.549754 ± 0.022624 |
| L0-P50 raw | 40.9579 ± 10.4181 | 47.1619 ± 4.2361 | 54.3704 ± 10.2720 | 1.015292 ± 0.140030 |
| L0-P50 tuned | 56.9363 ± 1.9834 | 57.5643 ± 1.6278 | 76.0000 ± 1.1234 | 0.559956 ± 0.022208 |
| L0 control | 65.0665 ± 3.5814 | 63.2686 ± 3.1855 | 75.5556 ± 2.0286 | 0.591652 ± 0.013890 |

| Observation | Cargo F1 (%) | Cargo TP | Container Ship F1 (%) | Container Ship TP |
| --- | ---: | ---: | ---: | ---: |
| C2 original | 18.7625 ± 20.4933 | 4.0000 ± 4.6368 | 74.8722 ± 2.0520 | 18.2000 ± 0.8367 |
| C2-P25 raw | 24.5614 ± 23.1419 | 6.4000 ± 6.5038 | 74.0439 ± 6.1815 | 15.8000 ± 1.7889 |
| C2-P25 tuned | 11.2219 ± 15.4482 | 1.8000 ± 2.4900 | 78.0896 ± 0.9056 | 17.8000 ± 0.4472 |
| C2-P50 raw | 36.7436 ± 20.8328 | 13.4000 ± 8.0498 | 29.9229 ± 25.5091 | 5.2000 ± 5.2631 |
| C2-P50 tuned | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 77.6680 ± 3.2594 | 17.4000 ± 0.8944 |
| C2 control | 22.3088 ± 21.8594 | 4.2000 ± 4.2661 | 76.1960 ± 3.3639 | 18.6000 ± 1.1402 |
| L0 original | 34.2718 ± 15.6954 | 7.0000 ± 3.8079 | 78.5390 ± 4.5141 | 18.8000 ± 1.0954 |
| L0-P25 raw | 39.4376 ± 14.0851 | 12.4000 ± 6.0249 | 51.1011 ± 19.8352 | 9.4000 ± 4.5056 |
| L0-P25 tuned | 21.3109 ± 14.0552 | 3.6000 ± 2.5100 | 81.6897 ± 3.8123 | 18.8000 ± 1.3038 |
| L0-P50 raw | 41.9252 ± 4.8626 | 16.8000 ± 5.6745 | 15.2490 ± 24.2478 | 2.6000 ± 4.3359 |
| L0-P50 tuned | 4.5584 ± 4.1629 | 0.6000 ± 0.5477 | 82.4822 ± 2.6222 | 18.4000 ± 0.8944 |
| L0 control | 33.7474 ± 8.0891 | 6.0000 ± 2.0000 | 79.1915 ± 3.7705 | 19.4000 ± 1.1402 |

Independent recomputation from the saved labels, predictions and logits reproduced all confusion counts and classification metrics. A binary64 log-sum-exp check of all 70 archived scores, including the ten control epoch-zero duplicates, agreed with recorded FP32 CE to within `1.55e-7`. All six contrasts, descriptive statistics and gate decisions were checked from the seed-level records. The gates used exact unrounded rates from confusion counts.

### Paired contrasts

Each cell gives mean ± sample SD / median / [minimum, maximum] for five matched seed deltas. The difference of gains is (tuned − raw) − (control − original) within seed. The control contrast is shared by the two pruning levels in each family. [Aggregation implementation](../src/sar_classification/compression/pruning_results.py)

#### C2-P25

| Contrast | Macro-F1 (pp) | Balanced accuracy (pp) | Accuracy (pp) | CE |
| --- | --- | --- | --- | --- |
| Raw − original | +1.7715 ± 4.4362 / +2.6838 / [−2.9255, +8.2056] | +0.2818 ± 3.9501 / +2.3724 / [−4.3346, +4.4481] | +0.2963 ± 1.7053 / +0.0000 / [−1.4815, +2.9630] | +0.121170 ± 0.123435 / +0.054972 / [+0.044948, +0.336140] |
| Tuned − raw | −2.6747 ± 6.4302 / −3.8725 / [−11.5023, +3.6692] | −1.5057 ± 5.9208 / −4.7656 / [−6.8095, +5.1282] | +1.9259 ± 2.7014 / +2.2222 / [−2.2222, +5.1852] | −0.120948 ± 0.132264 / −0.048364 / [−0.350725, −0.041248] |
| Control − original | +1.8533 ± 1.5949 / +2.1769 / [+0.1941, +4.1862] | +1.4144 ± 0.8130 / +1.2821 / [+0.3968, +2.5641] | +1.6296 ± 1.2172 / +1.4815 / [+0.7407, +3.7037] | +0.011300 ± 0.014175 / +0.007617 / [−0.003917, +0.027986] |
| Tuned − control | −2.7564 ± 3.2766 / −1.7136 / [−7.4830, +0.4628] | −2.6383 ± 1.7257 / −2.6984 / [−4.4884, −0.4884] | +0.5926 ± 1.9876 / +0.7407 / [−1.4815, +3.7037] | −0.011078 ± 0.018113 / −0.021378 / [−0.026337, +0.016666] |
| Difference of gains | −4.5279 ± 7.6147 / −4.3974 / [−15.6886, +3.3883] | −2.9201 ± 5.5763 / −5.1624 / [−8.5910, +3.8462] | +0.2963 ± 3.2961 / +0.7407 / [−3.7037, +4.4444] | −0.132248 ± 0.132856 / −0.076349 / [−0.358342, −0.037331] |
| Tuned − original | −0.9031 ± 2.1145 / −1.1887 / [−3.2968, +1.7794] | −1.2239 ± 2.0778 / −2.3016 / [−3.4408, +1.1905] | +2.2222 ± 1.3858 / +2.2222 / [+0.7407, +4.4444] | +0.000222 ± 0.010315 / −0.001517 / [−0.014586, +0.012749] |

#### C2-P50

| Contrast | Macro-F1 (pp) | Balanced accuracy (pp) | Accuracy (pp) | CE |
| --- | --- | --- | --- | --- |
| Raw − original | −12.1959 ± 9.7237 / −11.2299 / [−24.5313, −0.9122] | −8.9746 ± 7.5470 / −7.9817 / [−17.6435, +1.2247] | −11.7037 ± 8.9258 / −8.1481 / [−27.4074, −5.1852] | +0.754351 ± 0.425296 / +0.626429 / [+0.214482, +1.295985] |
| Tuned − raw | +7.3933 ± 11.5912 / +12.6398 / [−10.1830, +18.8068] | +5.4728 ± 9.4686 / +7.7143 / [−9.3480, +16.2698] | +13.4815 ± 9.1684 / +9.6296 / [+7.4074, +29.6296] | −0.735911 ± 0.433580 / −0.609667 / [−1.295081, −0.201842] |
| Control − original | +1.8533 ± 1.5949 / +2.1769 / [+0.1941, +4.1862] | +1.4144 ± 0.8130 / +1.2821 / [+0.3968, +2.5641] | +1.6296 ± 1.2172 / +1.4815 / [+0.7407, +3.7037] | +0.011300 ± 0.014175 / +0.007617 / [−0.003917, +0.027986] |
| Tuned − control | −6.6559 ± 6.0192 / −7.4235 / [−13.2795, +1.2158] | −4.9162 ± 3.5741 / −3.9377 / [−9.1709, −0.0916] | +0.1481 ± 1.3251 / +0.0000 / [−1.4815, +1.4815] | +0.007140 ± 0.028767 / −0.006713 / [−0.015807, +0.053630] |
| Difference of gains | +5.5400 ± 12.3667 / +12.4457 / [−12.3672, +16.6299] | +4.0584 ± 9.1174 / +7.3175 / [−10.3956, +13.7057] | +11.8519 ± 9.8827 / +8.1481 / [+3.7037, +28.8889] | −0.747211 ± 0.434218 / −0.610289 / [−1.302698, −0.226032] |
| Tuned − original | −4.8026 ± 5.8302 / −3.2373 / [−11.0953, +1.4099] | −3.5018 ± 4.0071 / −1.9646 / [−8.1233, +1.1905] | +1.7778 ± 0.6625 / +2.2222 / [+0.7407, +2.2222] | +0.018440 ± 0.018447 / +0.012640 / [+0.000904, +0.049714] |

#### L0-P25

| Contrast | Macro-F1 (pp) | Balanced accuracy (pp) | Accuracy (pp) | CE |
| --- | --- | --- | --- | --- |
| Raw − original | −9.3171 ± 8.5548 / −10.6706 / [−19.4039, +3.0446] | −7.9465 ± 4.9938 / −8.2491 / [−14.1197, −1.9023] | −8.7407 ± 7.3217 / −11.1111 / [−15.5556, +2.9630] | +0.289257 ± 0.171735 / +0.333138 / [+0.089025, +0.522164] |
| Tuned − raw | +6.4701 ± 6.8716 / +9.8226 / [−3.4552, +13.4278] | +5.3179 ± 4.2174 / +6.0904 / [+0.3858, +10.8620] | +9.7778 ± 6.9763 / +14.0741 / [−0.7407, +14.8148] | −0.317356 ± 0.170589 / −0.370087 / [−0.545662, −0.114464] |
| Control − original | +0.1933 ± 3.8037 / −0.8648 / [−3.1155, +6.7076] | −0.0085 ± 1.3205 / −0.5910 / [−1.2418, +2.0867] | +0.7407 ± 2.3424 / +0.7407 / [−2.2222, +3.7037] | +0.013799 ± 0.015471 / +0.002755 / [+0.002322, +0.030980] |
| Tuned − control | −3.0403 ± 3.0420 / −3.6727 / [−7.1182, +0.0167] | −2.6200 ± 1.2356 / −3.2063 / [−3.6947, −1.0281] | +0.2963 ± 1.5360 / +0.0000 / [−1.4815, +2.2222] | −0.041898 ± 0.018429 / −0.034005 / [−0.068604, −0.025820] |
| Difference of gains | +6.2768 ± 9.7932 / +10.3434 / [−10.1628, +15.0372] | +5.3265 ± 4.7249 / +6.6813 / [−1.7009, +10.4249] | +9.0370 ± 8.0021 / +12.5926 / [−4.4444, +15.5556] | −0.331155 ± 0.175544 / −0.401067 / [−0.547984, −0.116891] |
| Tuned − original | −2.8470 ± 2.2796 / −3.1759 / [−5.9761, −0.4106] | −2.6286 ± 0.9621 / −2.2698 / [−3.9402, −1.5165] | +1.0370 ± 1.7053 / +1.4815 / [−0.7407, +2.9630] | −0.028099 ± 0.006571 / −0.025439 / [−0.038095, −0.022215] |

#### L0-P50

| Contrast | Macro-F1 (pp) | Balanced accuracy (pp) | Accuracy (pp) | CE |
| --- | --- | --- | --- | --- |
| Raw − original | −23.9153 ± 16.2420 / −30.2527 / [−39.3700, +3.1827] | −16.1153 ± 8.1353 / −17.3944 / [−26.7363, −4.0269] | −20.4444 ± 11.7426 / −23.7037 / [−32.5926, −1.4815] | +0.437438 ± 0.149009 / +0.500223 / [+0.198326, +0.562979] |
| Tuned − raw | +15.9783 ± 11.8086 / +19.2207 / [−2.0176, +28.3933] | +10.4024 ± 5.5323 / +11.2357 / [+3.3040, +18.1648] | +21.6296 ± 11.0418 / +24.4444 / [+5.1852, +34.0741] | −0.455336 ± 0.142825 / −0.529204 / [−0.563375, −0.229038] |
| Control − original | +0.1933 ± 3.8037 / −0.8648 / [−3.1155, +6.7076] | −0.0085 ± 1.3205 / −0.5910 / [−1.2418, +2.0867] | +0.7407 ± 2.3424 / +0.7407 / [−2.2222, +3.7037] | +0.013799 ± 0.015471 / +0.002755 / [+0.002322, +0.030980] |
| Tuned − control | −8.1302 ± 2.1376 / −8.3439 / [−10.8251, −5.5424] | −5.7043 ± 1.9381 / −6.1074 / [−7.8376, −2.8095] | +0.4444 ± 1.5360 / +0.0000 / [−0.7407, +2.9630] | −0.031696 ± 0.024357 / −0.033139 / [−0.059490, −0.002718] |
| Difference of gains | +15.7851 ± 14.6168 / +20.8301 / [−8.7251, +28.5449] | +10.4110 ± 6.4039 / +10.7985 / [+1.2173, +18.8987] | +20.8889 ± 11.7402 / +25.1852 / [+1.4815, +31.8519] | −0.469134 ± 0.151973 / −0.559713 / [−0.586841, −0.231465] |
| Tuned − original | −7.9370 ± 5.3475 / −10.9767 / [−11.4594, +1.1652] | −5.7128 ± 3.0117 / −6.4127 / [−8.5714, −0.7228] | +1.1852 ± 2.5979 / +1.4815 / [−1.4815, +3.7037] | −0.017897 ± 0.012955 / −0.020063 / [−0.030712, −0.000396] |

C2-P25 gained 1.7715 pp mean macro-F1 immediately, alongside a 0.121170 increase in CE. The other three raw candidates lost 9.3171 to 23.9153 pp macro-F1 and had higher CE. Fine-tuning lowered mean CE for all four candidates and recovered 6.4701 to 15.9783 pp macro-F1 for the three with immediate losses. C2-P25 lost 2.6747 pp macro-F1 during fine-tuning. All four finished below both their own original checkpoints and their matched controls on mean macro-F1 and balanced accuracy.

## Definitive qualification and selection

All gates apply jointly to each fine-tuned candidate against its own original FP32 checkpoint. Rate deltas use equal seed weights. TP gates use the net candidate-minus-original count for each seed in order 57–61. A missing or invalid seed makes a candidate ineligible. Archive bytes are reported separately from the required parameter and MAC reductions. [Frozen qualification and selection](opensarship_structured_pruning_protocol.md#prospective-qualification-and-selection)

| Frozen requirement | C2-P25 | C2-P50 | L0-P25 | L0-P50 |
| --- | --- | --- | --- | --- |
| Five valid matched candidate–original pairs | Pass | Pass | Pass | Pass |
| Strict restricted reload and verified input and metric replay | Pass | Pass | Pass | Pass |
| Declared dimensions and all structural checks | Pass | Pass | Pass | Pass |
| Strictly fewer trainable parameters than original | Pass | Pass | Pass | Pass |
| Strictly fewer analytical MACs than original | Pass | Pass | Pass | Pass |
| Mean macro-F1 Δ ≥ −1 pp | Pass (−0.9031) | Fail (−4.8026) | Fail (−2.8470) | Fail (−7.9370) |
| Mean balanced accuracy Δ ≥ −1 pp | Fail (−1.2239) | Fail (−3.5018) | Fail (−2.6286) | Fail (−5.7128) |
| Mean Cargo F1 Δ ≥ −2 pp | Fail (−7.5406) | Fail (−18.7625) | Fail (−12.9608) | Fail (−29.7134) |
| Mean Container Ship F1 Δ ≥ −2 pp | Pass (+3.2175) | Pass (+2.7958) | Pass (+3.1507) | Pass (+3.9432) |
| Every Cargo TP Δ ≥ −1 | Fail (0, −2, 0, −4, −5) | Fail (0, −2, 0, −9, −9) | Fail (−2, −1, −4, −4, −6) | Fail (−7, −1, −6, −8, −10) |
| Every Container Ship TP Δ ≥ −1 | Pass (0, −1, 0, −1, 0) | Fail (−2, −1, 0, −1, 0) | Fail (0, −2, 1, 0, 1) | Fail (0, −2, 0, 0, 0) |
| **Outcome** | **Negative** | **Negative** | **Negative** | **Negative** |

C2-P25 passed the macro-F1 criterion by 0.0969 pp and passed both Container Ship checks. It failed mean balanced accuracy (−1.2239 pp), mean Cargo F1 (−7.5406 pp) and the Cargo TP gate, with losses of 2, 4 and 5 Cargo true positives at seeds 58, 60 and 61. All three of those checks are required for qualification. The other three candidates also failed the mean macro-F1 and per-seed Container Ship TP gates, even though their mean Container Ship F1 increased.

The registered selection would rank passing candidates within each family by lowest MACs, lowest trainable parameter count, highest mean macro-F1, lowest mean CE, then P25 before P50 for an exact tie. With no passing candidate, both families fell back to the five original Strategy A FP32 checkpoints listed above. The combined pruning and dynamic INT8 stage had no qualified compact parent.

## Minority-class behavior

The validation set contains 25 Cargo images per seed. Across the five matched evaluations (125 Cargo prediction opportunities on those same 25 images), C2 went from **20** correct Cargo predictions in the original checkpoints to **32** immediately after P25 and **9** after fine-tuning. At P50 the sequence was **20 → 67 → 0**. L0 went **35 → 62 → 18** at P25 and **35 → 84 → 3** at P50. Mean Cargo F1 rose immediately for all four candidates, then fell by 13.3395, 36.7436, 18.1267 and 37.3668 pp during fine-tuning for C2-P25, C2-P50, L0-P25 and L0-P50, respectively. Their tuned balanced accuracy fell 1.2239 to 5.7128 pp relative to original FP32.

The decreases in Cargo recognition coexisted with higher mean overall accuracy relative to the original for all four tuned candidates (+1.0370 to +2.2222 pp). The two C2 candidates had slightly higher mean CE (+0.000222 and +0.018440), while both L0 candidates had lower CE (−0.028099 and −0.017897). The paired rows show the trade-off directly. For C2-P25, 11 formerly correct Cargo predictions and two Container Ship predictions were lost while 28 Bulk Carrier predictions became correct. For L0-P50, 32 Cargo predictions were lost while 43 Bulk Carrier predictions became correct and one was lost. C2-P50 finished with zero Cargo true positives in all five seeds.

The full-width C2 control went from 20 to 21 correct Cargo predictions and gained 3.5463 pp Cargo F1 and 1.4144 pp balanced accuracy. The L0 control went from 35 to 30 Cargo true positives, lost 0.5243 pp Cargo F1 and changed balanced accuracy by −0.0085 pp. The controls gained 1.6296 and 0.7407 pp overall accuracy, respectively. Mean CE increased by 0.011300 for C2 and 0.013799 for L0 relative to the original checkpoints. The minimum-CE checkpoint rule operated over epochs 1–8, excluding epoch zero.

The counts below sum lost / gained correct predictions across matched seed pairs. Each count is a seed–image occurrence. Net TP is gained minus lost within a class and is the quantity used by the frozen TP gates.

| Arm | Contrast | Cargo lost / gained | Bulk Carrier lost / gained | Container Ship lost / gained |
| --- | --- | ---: | ---: | ---: |
| C2-P25 | Tuned − raw | 23/0 | 5/31 | 1/11 |
| C2 control | Control − original | 2/3 | 6/14 | 1/3 |
| C2-P25 | Tuned − original | 11/0 | 0/28 | 2/0 |
| C2-P50 | Tuned − raw | 67/0 | 4/101 | 0/61 |
| C2-P50 | Tuned − original | 20/0 | 0/36 | 4/0 |
| L0-P25 | Tuned − raw | 44/0 | 5/68 | 0/47 |
| L0 control | Control − original | 7/2 | 9/16 | 2/5 |
| L0-P25 | Tuned − original | 17/0 | 2/26 | 2/2 |
| L0-P50 | Tuned − raw | 81/0 | 1/149 | 0/79 |
| L0-P50 | Tuned − original | 32/0 | 1/43 | 3/1 |

Bulk Carrier contributes 335 of 538 fitting samples and 84 of 135 validation samples. Unweighted CE gives every sample equal weight, so Bulk Carrier supplies most loss terms. Minimum-CE checkpoint selection can favor an epoch with lower average loss even when minority-class F1 falls. These are plausible contributors to the observed accuracy and Cargo trade-off. The experiment held the loss and checkpoint objective fixed across arms and did not isolate the causal effects of class frequency, loss weighting or checkpoint choice.

## Physical compression and fitting efficiency

The width and size table uses the verified `best_model.pt` byte lengths, identical across the five seeds within each arm. Reductions are relative to the matching original FP32 family. The full-width controls retained the same dimensions, analytical counts and byte lengths as their source family. Parameters include biases. MACs count weight multiply-accumulates per image, including L0's recurrent steps. [MAC accounting convention](opensarship_structured_pruning_protocol.md#analytical-parameter-and-mac-accounting)

| Arm | Conv widths | Trainable parameters | Parameter reduction | MACs/image | MAC reduction | Checkpoint bytes | Byte reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-Control | 64 / 128 / 128 | 3,713,091 | 0.0000% | 1,629,267,328 | 0.0000% | 14,856,530 | 0.0000% |
| C2-P25 | 48 / 96 / 96 | 2,129,651 | 42.6448% | 945,257,600 | 41.9827% | 8,522,770 | 42.6328% |
| C2-P50 | 32 / 64 / 64 | 988,579 | 73.3758% | 445,715,328 | 72.6432% | 3,958,482 | 73.3553% |
| L0-Control | 64 / 64 / 128 | 6,168,579 | 0.0000% | 2,016,023,168 | 0.0000% | 24,679,064 | 0.0000% |
| L0-P25 | 48 / 48 / 96 | 3,897,219 | 36.8214% | 1,200,728,640 | 40.4407% | 15,593,624 | 36.8144% |
| L0-P50 | 32 / 32 / 64 | 2,123,523 | 65.5752% | 592,960,000 | 70.5876% | 8,498,840 | 65.5626% |

Fitting time is `total_fitting_seconds` from all 30 original `summary.json` records. It covers each trainer run from setup through warm-start scoring, the eight epochs with validation, checkpoint reload and selected validation scoring, and artifact fingerprinting. Ratios divide the corresponding full-width control mean by the compact arm mean. Selected epochs follow seed order 57–61 and were independently checked against each run's eight validation CE records. All runs used the full budget even when an early checkpoint was selected.

| Arm | Fitting seconds (mean ± sample SD) | Control mean / arm mean | Selected epochs |
| --- | ---: | ---: | --- |
| C2-Control | 6.3160 ± 0.2413 | 1.0000× | 1, 2, 2, 1, 1 |
| C2-P25 | 5.5337 ± 0.0254 | 1.1414× | 1, 2, 2, 1, 2 |
| C2-P50 | 3.1895 ± 0.0329 | 1.9802× | 6, 6, 8, 2, 5 |
| L0-Control | 6.8815 ± 0.0449 | 1.0000× | 2, 1, 1, 4, 2 |
| L0-P25 | 4.5075 ± 0.0219 | 1.5267× | 2, 2, 3, 3, 3 |
| L0-P50 | 3.0710 ± 0.0234 | 2.2408× | 7, 6, 8, 7, 8 |

Training-only time is `training_seconds` from the same 30 verified summaries. It sums the timed training portions of the eight epochs, before each epoch's validation. The ratios divide the corresponding full-width control mean by the compact arm mean using this training-only measure.

| Arm | Training-only seconds (mean ± sample SD) | Control mean / arm mean |
| --- | ---: | ---: |
| C2-Control | 4.9248 ± 0.0556 | 1.0000× |
| C2-P25 | 4.3714 ± 0.0163 | 1.1266× |
| C2-P50 | 2.3663 ± 0.0121 | 2.0812× |
| L0-Control | 5.7859 ± 0.0216 | 1.0000× |
| L0-P25 | 3.5936 ± 0.0120 | 1.6100× |
| L0-P50 | 2.2725 ± 0.0082 | 2.5460× |

Across all 30 runs, training-only time summed to **116.573 s** and total trainer fitting time summed to **147.496 s**. The two campaign invocations took **156.088 s** of wall-clock time, comprising **33.147 s** for the six-run pilot and **122.941 s** for the remaining 24 runs. The timing ratios describe training and fitting on the DGX. Analytical MAC reductions describe forward arithmetic. Pruning inference latency, throughput and peak memory were unmeasured.

## Limitations and future work

The four negative results apply to the frozen pruning levels, warm-start budget and qualification thresholds on this development split. The five seeds share one validation set for checkpoint selection and candidate qualification. Minority supports of 25 and 26 make individual predictions consequential. The study has no held-out pruning result and establishes neither equivalence nor generalization to unseen scenes or vessels. Acquisition-scene overlap, unresolved vessel-level leakage and historical test reuse limit broader interpretation. [Study limitations](opensarship_scientific_synthesis.md)

Less aggressive physical pruning and class-aware fine-tuning are possible subjects for separately registered development investigations. The current evidence leaves open whether either would preserve Cargo recognition while meeting all frozen retention criteria. The negative findings stand under the frozen rules.

## Per-seed validation

Each row reports rates in percent, CE in original units and minority TP counts in images. All values use the same ordered 135-row validation manifest and are rounded only for display.

### C2 per-seed scores

| Observation | Seed | Macro-F1 (%) | Balanced accuracy (%) | Accuracy (%) | CE | Cargo F1 (%) / TP | Container Ship F1 (%) / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 original | 57 | 51.7782 | 54.4261 | 71.8519 | 0.629113 | 0.0000 / 0 | 73.4694 / 18 |
| C2 original | 58 | 56.7949 | 57.5812 | 72.5926 | 0.609647 | 12.9032 / 2 | 76.0000 / 19 |
| C2 original | 59 | 52.1478 | 54.4261 | 71.8519 | 0.663040 | 0.0000 / 0 | 75.0000 / 18 |
| C2 original | 60 | 66.2287 | 64.5336 | 73.3333 | 0.611599 | 40.9091 / 9 | 77.5510 / 19 |
| C2 original | 61 | 64.0386 | 61.9695 | 71.8519 | 0.617447 | 40.0000 / 9 | 72.3404 / 17 |
| C2-P25 raw | 57 | 49.8884 | 50.8852 | 71.8519 | 0.683110 | 0.0000 / 0 | 68.2927 / 14 |
| C2-P25 raw | 58 | 65.0005 | 62.0293 | 75.5556 | 0.654595 | 31.5789 / 6 | 80.0000 / 18 |
| C2-P25 raw | 59 | 49.2222 | 50.0916 | 70.3704 | 0.718012 | 0.0000 / 0 | 66.6667 / 14 |
| C2-P25 raw | 60 | 69.0122 | 66.9060 | 74.0741 | 0.727390 | 45.6140 / 13 | 79.0698 / 17 |
| C2-P25 raw | 61 | 66.7224 | 64.4335 | 71.1111 | 0.953587 | 45.6140 / 13 | 76.1905 / 16 |
| C2-P25 tuned | 57 | 53.5576 | 55.6166 | 74.0741 | 0.641862 | 0.0000 / 0 | 78.2609 / 18 |
| C2-P25 tuned | 58 | 53.4981 | 55.2198 | 73.3333 | 0.608130 | 0.0000 / 0 | 78.2609 / 18 |
| C2-P25 tuned | 59 | 52.8046 | 55.2198 | 73.3333 | 0.669648 | 0.0000 / 0 | 76.5957 / 18 |
| C2-P25 tuned | 60 | 63.7621 | 61.0928 | 75.5556 | 0.609451 | 30.3030 / 5 | 78.2609 / 18 |
| C2-P25 tuned | 61 | 62.8499 | 59.6679 | 76.2963 | 0.602862 | 25.8065 / 4 | 79.0698 / 17 |
| C2-P50 raw | 57 | 32.6330 | 36.7827 | 63.7037 | 1.207421 | 0.0000 / 0 | 20.6897 / 3 |
| C2-P50 raw | 58 | 51.6341 | 52.0611 | 64.4444 | 1.236075 | 46.6667 / 14 | 32.2581 / 5 |
| C2-P50 raw | 59 | 40.9179 | 46.4444 | 62.2222 | 1.719590 | 46.6667 / 14 | 0.0000 / 0 |
| C2-P50 raw | 60 | 65.3165 | 65.7582 | 68.1481 | 0.826080 | 50.0000 / 18 | 70.0000 / 14 |
| C2-P50 raw | 61 | 39.5073 | 47.0171 | 44.4444 | 1.913432 | 40.3846 / 21 | 26.6667 / 4 |
| C2-P50 tuned | 57 | 51.4398 | 53.0525 | 72.5926 | 0.678826 | 0.0000 / 0 | 72.7273 / 16 |
| C2-P50 tuned | 58 | 53.5576 | 55.6166 | 74.0741 | 0.626409 | 0.0000 / 0 | 78.2609 / 18 |
| C2-P50 tuned | 59 | 53.5576 | 55.6166 | 74.0741 | 0.675218 | 0.0000 / 0 | 78.2609 / 18 |
| C2-P50 tuned | 60 | 55.1334 | 56.4103 | 75.5556 | 0.624239 | 0.0000 / 0 | 81.8182 / 18 |
| C2-P50 tuned | 61 | 53.2866 | 54.7314 | 74.0741 | 0.618351 | 0.0000 / 0 | 77.2727 / 17 |
| C2 control | 57 | 53.9551 | 56.9902 | 73.3333 | 0.625196 | 0.0000 / 0 | 80.0000 / 20 |
| C2 control | 58 | 60.9811 | 59.3626 | 74.0741 | 0.610268 | 24.2424 / 4 | 76.5957 / 18 |
| C2 control | 59 | 52.3419 | 55.7082 | 72.5926 | 0.691025 | 0.0000 / 0 | 76.0000 / 19 |
| C2 control | 60 | 68.4129 | 65.5812 | 77.0370 | 0.635789 | 44.4444 / 8 | 77.5510 / 19 |
| C2 control | 61 | 64.5635 | 62.3663 | 72.5926 | 0.625064 | 42.8571 / 9 | 70.8333 / 17 |

### L0 per-seed scores

| Observation | Seed | Macro-F1 (%) | Balanced accuracy (%) | Accuracy (%) | CE | Cargo F1 (%) / TP | Container Ship F1 (%) / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 original | 57 | 68.2046 | 64.2991 | 76.2963 | 0.574496 | 40.0000 / 8 | 81.8182 / 18 |
| L0 original | 58 | 53.9683 | 57.1331 | 71.8519 | 0.599537 | 7.4074 / 1 | 74.0741 / 20 |
| L0 original | 59 | 66.1654 | 62.8230 | 77.0370 | 0.583470 | 34.2857 / 6 | 80.0000 / 18 |
| L0 original | 60 | 65.2187 | 63.2515 | 72.5926 | 0.579324 | 42.8571 / 9 | 73.4694 / 18 |
| L0 original | 61 | 70.8092 | 68.8791 | 76.2963 | 0.552439 | 46.8085 / 11 | 83.3333 / 20 |
| L0-P25 raw | 57 | 62.6652 | 60.0989 | 69.6296 | 0.728581 | 46.4286 / 13 | 63.1579 / 12 |
| L0-P25 raw | 58 | 57.0128 | 55.2308 | 74.8148 | 0.688562 | 14.2857 / 2 | 73.1707 / 15 |
| L0-P25 raw | 59 | 46.7615 | 48.7033 | 61.4815 | 1.105634 | 46.6667 / 14 | 20.6897 / 3 |
| L0-P25 raw | 60 | 54.5481 | 55.0024 | 61.4815 | 0.927196 | 45.0704 / 16 | 47.0588 / 8 |
| L0-P25 raw | 61 | 56.7931 | 57.6178 | 62.9630 | 0.885577 | 44.7368 / 17 | 51.4286 / 9 |
| L0-P25 tuned | 57 | 65.0288 | 62.0293 | 75.5556 | 0.543246 | 34.2857 / 6 | 78.2609 / 18 |
| L0-P25 tuned | 58 | 53.5576 | 55.6166 | 74.0741 | 0.574098 | 0.0000 / 0 | 78.2609 / 18 |
| L0-P25 tuned | 59 | 60.1893 | 59.5653 | 76.2963 | 0.559972 | 14.2857 / 2 | 82.6087 / 19 |
| L0-P25 tuned | 60 | 64.3707 | 61.0928 | 75.5556 | 0.557109 | 28.5714 / 5 | 81.8182 / 18 |
| L0-P25 tuned | 61 | 66.9848 | 64.9389 | 77.7778 | 0.514344 | 29.4118 / 5 | 87.5000 / 21 |
| L0-P50 raw | 57 | 45.3656 | 49.5287 | 57.7778 | 0.964362 | 45.9459 / 17 | 20.6897 / 3 |
| L0-P50 raw | 58 | 57.1510 | 53.1062 | 70.3704 | 0.797863 | 35.8974 / 7 | 55.5556 / 10 |
| L0-P50 raw | 59 | 35.9127 | 45.1746 | 51.1111 | 1.146449 | 45.2381 / 19 | 0.0000 / 0 |
| L0-P50 raw | 60 | 34.9213 | 45.8571 | 48.8889 | 1.115122 | 45.1613 / 21 | 0.0000 / 0 |
| L0-P50 raw | 61 | 31.4392 | 42.1429 | 43.7037 | 1.052662 | 37.3832 / 20 | 0.0000 / 0 |
| L0-P50 tuned | 57 | 56.7452 | 56.9499 | 74.8148 | 0.565162 | 7.4074 / 1 | 80.0000 / 18 |
| L0-P50 tuned | 58 | 55.1334 | 56.4103 | 75.5556 | 0.568825 | 0.0000 / 0 | 81.8182 / 18 |
| L0-P50 tuned | 59 | 55.1334 | 56.4103 | 75.5556 | 0.583074 | 0.0000 / 0 | 81.8182 / 18 |
| L0-P50 tuned | 60 | 57.8368 | 57.7436 | 76.2963 | 0.559261 | 7.6923 / 1 | 81.8182 / 18 |
| L0-P50 tuned | 61 | 59.8324 | 60.3077 | 77.7778 | 0.523458 | 7.6923 / 1 | 86.9565 / 20 |
| L0 control | 57 | 65.0891 | 63.0574 | 74.0741 | 0.577251 | 36.8421 / 7 | 77.5510 / 19 |
| L0 control | 58 | 60.6758 | 59.2198 | 75.5556 | 0.601964 | 20.6897 / 3 | 78.2609 / 18 |
| L0 control | 59 | 64.5561 | 63.2601 | 76.2963 | 0.585792 | 32.2581 / 5 | 78.4314 / 20 |
| L0 control | 60 | 64.3540 | 62.6606 | 73.3333 | 0.610305 | 36.8421 / 7 | 76.0000 / 19 |
| L0 control | 61 | 70.6575 | 68.1453 | 78.5185 | 0.582948 | 42.1053 / 8 | 85.7143 / 21 |

## Per-seed confusion matrices

Each cell lists the three true-label rows separated by slashes. Columns and rows both follow Cargo, Bulk Carrier and Container Ship order. Diagonal counts are TP. Per-class recall divides TP by row sum, precision divides TP by column sum, and F1 is twice TP divided by the sum of those two supports. The archived per-class metrics preserve undefined precision as null when the predicted class count is zero.

| Observation | 57 | 58 | 59 | 60 | 61 |
| --- | --- | --- | --- | --- | --- |
| C2 original | 0,24,1 / 1,79,4 / 2,6,18 | 2,22,1 / 3,77,4 / 1,6,19 | 0,25,0 / 1,79,4 / 2,6,18 | 9,16,0 / 9,71,4 / 1,6,19 | 9,16,0 / 9,71,4 / 2,7,17 |
| C2-P25 raw | 0,25,0 / 0,83,1 / 0,12,14 | 6,19,0 / 5,78,1 / 2,6,18 | 0,25,0 / 1,81,2 / 2,10,14 | 13,12,0 / 14,70,0 / 5,4,17 | 13,12,0 / 17,67,0 / 2,8,16 |
| C2-P25 tuned | 0,25,0 / 0,82,2 / 0,8,18 | 0,25,0 / 1,81,2 / 1,7,18 | 0,25,0 / 0,81,3 / 0,8,18 | 5,20,0 / 3,79,2 / 0,8,18 | 4,21,0 / 2,82,0 / 0,9,17 |
| C2-P50 raw | 0,25,0 / 1,83,0 / 0,23,3 | 14,11,0 / 16,68,0 / 5,16,5 | 14,11,0 / 14,70,0 / 7,19,0 | 18,7,0 / 24,60,0 / 5,7,14 | 21,4,0 / 49,35,0 / 9,13,4 |
| C2-P50 tuned | 0,25,0 / 0,82,2 / 0,10,16 | 0,25,0 / 0,82,2 / 0,8,18 | 0,25,0 / 0,82,2 / 0,8,18 | 0,25,0 / 0,84,0 / 0,8,18 | 0,25,0 / 0,83,1 / 0,9,17 |
| C2 control | 0,25,0 / 1,79,4 / 1,5,20 | 4,21,0 / 3,78,3 / 1,7,18 | 0,25,0 / 0,79,5 / 0,7,19 | 8,17,0 / 3,77,4 / 0,7,19 | 9,16,0 / 7,72,5 / 1,8,17 |
| L0 original | 8,17,0 / 7,77,0 / 0,8,18 | 1,23,1 / 1,76,7 / 0,6,20 | 6,19,0 / 3,80,1 / 1,7,18 | 9,16,0 / 8,71,5 / 0,8,18 | 11,14,0 / 10,72,2 / 1,5,20 |
| L0-P25 raw | 13,12,0 / 15,69,0 / 3,11,12 | 2,23,0 / 0,84,0 / 1,10,15 | 14,11,0 / 18,66,0 / 3,20,3 | 16,9,0 / 25,59,0 / 5,13,8 | 17,8,0 / 25,59,0 / 9,8,9 |
| L0-P25 tuned | 6,19,0 / 4,78,2 / 0,8,18 | 0,25,0 / 0,82,2 / 0,8,18 | 2,23,0 / 1,82,1 / 0,7,19 | 5,20,0 / 5,79,0 / 0,8,18 | 5,20,0 / 4,79,1 / 0,5,21 |
| L0-P50 raw | 17,8,0 / 26,58,0 / 6,17,3 | 7,18,0 / 6,78,0 / 1,15,10 | 19,6,0 / 34,50,0 / 6,20,0 | 21,4,0 / 39,45,0 / 8,18,0 | 20,5,0 / 45,39,0 / 17,9,0 |
| L0-P50 tuned | 1,24,0 / 1,82,1 / 0,8,18 | 0,25,0 / 0,84,0 / 0,8,18 | 0,25,0 / 0,84,0 / 0,8,18 | 1,24,0 / 0,84,0 / 0,8,18 | 1,24,0 / 0,84,0 / 0,6,20 |
| L0 control | 7,18,0 / 6,74,4 / 0,7,19 | 3,22,0 / 1,81,2 / 0,8,18 | 5,20,0 / 1,78,5 / 0,6,20 | 7,18,0 / 6,73,5 / 0,7,19 | 8,17,0 / 5,77,2 / 0,5,21 |
