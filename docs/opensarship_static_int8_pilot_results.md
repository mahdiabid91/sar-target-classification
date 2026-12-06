# OpenSARShip seed-57 static INT8 pilot results

Task 9.2.1c.3b.2 · 6 December 2026

**C2-STATIC and L0-STATIC failed preliminary seed-57 qualification on
Windows and DGX Spark.** Both hosts retained the matched FP32 checkpoint for
each architecture. Both static archives passed same-host restricted reload and
reduced size. C2 failed the macro-F1, balanced accuracy and Container Ship F1
checks. L0 failed macro-F1 and Container Ship F1. Definitive qualification
requires five matched seeds under the frozen development protocol.
[Compression protocol](opensarship_compression_protocol.md) ·
[Pilot method](opensarship_static_int8_pilot.md)

## Checkpoints and development inputs

Both experiments used the Strategy A validation-selected checkpoint from
attempt 001 and fitting revision `544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6`.
The backed-up reports agree on the checkpoint bytes, FP32 source tensor
hashes, included FP32 payload hashes and fitting completion seal
`b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`.
[Fitting completion record](results/opensarship_final_fitting/records/fitting_completion_manifest.json)

| Model | Checkpoint under each snapshot | Epoch | Parameters | SHA-256 |
| --- | --- | ---: | ---: | --- |
| C2 | `a-c2/seed-0057/attempt-001/best_model.pt` | 13 | 3,713,091 | `0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736` |
| L0 | `a-l0/seed-0057/attempt-001/best_model.pt` | 20 | 6,168,579 | `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` |

The Windows snapshot was
`C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting`.
The DGX snapshot was
`/home/mabid/sar_experiment_backups/opensarship-strategy-a-fitting`.
The hosts used the same registered bundle inventory
`3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4`
and agreed on all recorded row identities, labels and preprocessed tensor
hashes. The bundle evidence covers two manifests, 673 TIFFs and 22 scene XMLs.

| Partition | Manifest | SHA-256 | Class support | Batches |
| --- | --- | --- | --- | --- |
| Strategy A fitting | `train_split.txt` | `f531311e4624cddc473634bda6f070cba62754272ed70ee4cc1c43bc30a1db78` | 99 / 335 / 104 | 16 × 32 + 26 |
| Development validation | `valid_split.txt` | `d3ffebdea4bd478e579fb1fd507105e9e34eab572d2afbe4adca257a773b7ff7` | 25 / 84 / 26 | 4 × 32 + 7, and 135 × 1 |

Both manifests are under
`historical_archive/data/OpenSARShip/metadata/BCC_GRD_min70_torch`.
Class order is Cargo, Bulk Carrier, Container Ship. Each host calibrated
independently on the ordered 538 fitting rows. The length-prefixed ordered
calibration ID digest was
`5281ecad3f82472a3238770ff9ef72c3ba1ef76b747c8755c96ee83f1bb557c1`.
The 135 validation rows have an ordered row digest of
`66d7e496849e40e8ddf15187328d691247aa3fa711ee5374ec4a889edc12d266`.
Both partitions used channel index 1, historical zero padding and half-up
center crop to `(1, 128, 128)`, normalization with mean and standard
deviation 0.5, and zero augmentation. Strategy A used these development
validation rows for FP32 checkpoint selection.

## Runtime

| Host | OS and CPU | Python | NumPy | Report run ID |
| --- | --- | --- | --- | --- |
| Windows | Windows 11 build 26200, Intel x86-64 family 6 model 186 stepping 2, PyTorch capability AVX2 | 3.13.5 | 2.5.4 | `1c38c3b8-a979-4962-9028-0763bfb3669e` |
| DGX Spark | Linux 6.14.0-1015-nvidia, AArch64, PyTorch capability SVE128 | 3.12.3 | 2.5.5 | `40a525fa-8d16-4f47-a72a-0045f037fdc1` |

Both reports record clean revision `f18d136eb062e6a4f36086e7aefc01804ef00cb8`,
PyTorch `2.15.0+cpu` at `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`,
torchvision `0.29.2+cpu`, oneDNN 3.13.3, deterministic eager execution,
four intra-op threads, one inter-op thread and FP32 inputs. DGX was pinned
to CPUs 5–8. The Windows affinity mask covered logical CPUs 0–19.

## Primary development validation at batch size 32

Accuracy, balanced accuracy and macro-F1 are percentages. Macro-F1 deltas
use percentage points against the same host's FP32 checkpoint. CE is
sample-weighted unweighted cross-entropy over 135 rows. The metrics and
matrices were checked independently against the archived labels, predictions
and logits.

| Host | Configuration | Correct / 135 | Accuracy | Balanced accuracy | Macro-F1 | Δ macro-F1 | CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | C2-FP32 | 97 | 71.8519% | 54.4261% | 51.7782% | 0.0000 | 0.629113 |
| Windows | C2-STATIC | 40 | 29.6296% | 43.5714% | 27.8852% | −23.8930 | 1.111269 |
| Windows | L0-FP32 | 103 | 76.2963% | 64.2991% | 68.2046% | 0.0000 | 0.574496 |
| Windows | L0-STATIC | 98 | 72.5926% | 65.0220% | 65.3832% | −2.8214 | 0.636549 |
| DGX | C2-FP32 | 97 | 71.8519% | 54.4261% | 51.7782% | 0.0000 | 0.629113 |
| DGX | C2-STATIC | 43 | 31.8519% | 44.7619% | 30.3497% | −21.4285 | 1.118077 |
| DGX | L0-FP32 | 103 | 76.2963% | 64.2991% | 68.2046% | 0.0000 | 0.574496 |
| DGX | L0-STATIC | 97 | 71.8519% | 64.6252% | 64.8472% | −3.3575 | 0.638267 |

Confusion matrices use true classes as rows and predicted classes as columns
in the registered class order.

| Host | Configuration | Confusion matrix |
| --- | --- | --- |
| Both | C2-FP32 | `[[0,24,1],[1,79,4],[2,6,18]]` |
| Windows | C2-STATIC | `[[5,2,18],[7,9,68],[0,0,26]]` |
| DGX | C2-STATIC | `[[5,3,17],[5,12,67],[0,0,26]]` |
| Both | L0-FP32 | `[[8,17,0],[7,77,0],[0,8,18]]` |
| Windows | L0-STATIC | `[[9,15,1],[9,69,6],[1,5,20]]` |
| DGX | L0-STATIC | `[[9,15,1],[10,68,6],[1,5,20]]` |

### Per-class performance and qualification

Each class cell shows precision / recall / F1 in percent, followed by true
positives. C2-STATIC predicted Container Ship for 112 Windows and 110 DGX rows,
including all 26 true Container Ship rows. The extra false positives reduced
Container Ship F1 on both hosts.

| Host and configuration | Cargo | Bulk Carrier | Container Ship |
| --- | --- | --- | --- |
| Both · C2-FP32 | 0.00 / 0.00 / 0.00 · 0 | 72.48 / 94.05 / 81.87 · 79 | 78.26 / 69.23 / 73.47 · 18 |
| Windows · C2-STATIC | 41.67 / 20.00 / 27.03 · 5 | 81.82 / 10.71 / 18.95 · 9 | 23.21 / 100.00 / 37.68 · 26 |
| DGX · C2-STATIC | 50.00 / 20.00 / 28.57 · 5 | 80.00 / 14.29 / 24.24 · 12 | 23.64 / 100.00 / 38.24 · 26 |
| Both · L0-FP32 | 53.33 / 32.00 / 40.00 · 8 | 75.49 / 91.67 / 82.80 · 77 | 100.00 / 69.23 / 81.82 · 18 |
| Windows · L0-STATIC | 47.37 / 36.00 / 40.91 · 9 | 77.53 / 82.14 / 79.77 · 69 | 74.07 / 76.92 / 75.47 · 20 |
| DGX · L0-STATIC | 45.00 / 36.00 / 40.00 · 9 | 77.27 / 80.95 / 79.07 · 68 | 74.07 / 76.92 / 75.47 · 20 |

Macro-F1 and balanced accuracy each allow a loss of 1.0 point. Cargo and
Container Ship each allow a loss of 2.0 F1 points and one true positive.
Archive size must decrease and restricted reload must pass. Entries give
the decision and, for predictive checks, the delta against matched FP32.

| Check | Windows C2 | DGX C2 | Windows L0 | DGX L0 |
| --- | --- | --- | --- | --- |
| Macro-F1 (pp) | Fail −23.8930 | Fail −21.4285 | Fail −2.8214 | Fail −3.3575 |
| Balanced accuracy (pp) | Fail −10.8547 | Fail −9.6642 | Pass +0.7228 | Pass +0.3260 |
| Cargo F1 (pp) | Pass +27.0270 | Pass +28.5714 | Pass +0.9091 | Pass 0.0000 |
| Cargo true positives | Pass +5 | Pass +5 | Pass +1 | Pass +1 |
| Container Ship F1 (pp) | Fail −35.7882 | Fail −35.2341 | Fail −6.3465 | Fail −6.3465 |
| Container Ship true positives | Pass +8 | Pass +8 | Pass +2 | Pass +2 |
| Smaller archive | Pass | Pass | Pass | Pass |
| Restricted reload | Pass | Pass | Pass | Pass |
| **Checks passed** | **5/8** | **5/8** | **6/8** | **6/8** |

## Archive sizes and same-host reload

The reported byte sizes agree across hosts. C2 quantized three convolutions
and three Linear layers (3,712,384 weight elements). L0 quantized three
convolutions (4,002,048 weight elements) and kept its LSTM and Linear head
in FP32.

| Candidate | FP32 checkpoint bytes | INT8 archive bytes | Bytes saved | Reduction | Compression ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-STATIC | 14,856,530 | 3,739,847 | 11,116,683 | 74.8269% | 3.9725× |
| L0-STATIC | 24,679,064 | 12,682,451 | 11,996,613 | 48.6105% | 1.9459× |

Both hosts reloaded each locally generated schema-1 archive with
`weights_only=True`, verified its source identity and frozen qparams, and
matched the converted model's FP32 logits bit-for-bit on batches 1, 7, 8,
26 and 32. The seven-row batch was the actual validation tail. The other
batches were prefixes. Archive SHA-256 values differ by host.

## Singleton sensitivity and cross-platform comparison

Singleton scoring kept all 135 predicted labels and all classification
rates unchanged for every host and configuration. C2-STATIC logits were
identical within each host. For L0-STATIC the largest within-host singleton
logit shift was `9.537e-7` on both hosts. The maxima for C2-FP32 were
`3.815e-5` on Windows and `1.526e-5` on DGX, and for L0-FP32 were
`9.537e-7` on each host. Every singleton CE delta was below `2.66e-8`
in absolute value.

The cross-platform comparison pairs the stored predictions and logits by
validation index. Mean absolute differences use all 405 scalar logits.

| Configuration | Changed predictions at B=32 / B=1 | Max absolute logit difference at B=32 / B=1 | Mean absolute logit difference at B=32 / B=1 |
| --- | --- | --- | --- |
| C2-FP32 | 0 / 0 | `1.907e-5 / 2.956e-5` | `7.213e-7 / 7.732e-7` |
| C2-STATIC | 11 / 11 | `0.404371 / 0.404371` | `0.0738851 / 0.0738851` |
| L0-FP32 | 0 / 0 | `1.061e-5 / 1.216e-5` | `1.374e-6 / 1.397e-6` |
| L0-STATIC | 1 / 1 | `0.132166 / 0.132166` | `0.0196534 / 0.0196534` |

### Calibration qparams

All activation zero points agreed. C2 `fc3` used 86, and all other sites
used zero. Both input scales were identical at 6.9895830154. The largest
relative scale differences were at `conv2` for both candidates. The relative
column uses the Windows scale as denominator.

| Candidate | Activation site | Windows scale | DGX scale | DGX vs. Windows |
| --- | --- | ---: | ---: | ---: |
| C2-STATIC | conv1 | 2.9346072674 | 2.9346065521 | −0.0000244% |
| C2-STATIC | conv2 | 2.6456274986 | 2.6517331600 | +0.2307831% |
| C2-STATIC | conv3 | 1.6362768412 | 1.6362777948 | +0.0000583% |
| C2-STATIC | head_quant | 2.1518628597 | 2.1518614292 | −0.0000665% |
| C2-STATIC | fc1 | 1.6694176197 | 1.6694172621 | −0.0000214% |
| C2-STATIC | fc2 | 0.6539064050 | 0.6539062262 | −0.0000273% |
| C2-STATIC | fc3 | 0.4043672979 | 0.4043668807 | −0.0001032% |
| L0-STATIC | conv1 | 3.6874973774 | 3.6874983311 | +0.0000259% |
| L0-STATIC | conv2 | 8.0108423233 | 7.9874501228 | −0.2920068% |
| L0-STATIC | conv3 | 11.8261308670 | 11.8261318207 | +0.0000081% |

The comparison combines independently calibrated archives and host
execution. Frozen-archive cross-host replay would be needed to isolate the
effect of execution with identical frozen tensors and qparams.

## Source fingerprint reconciliation and backup

The reports identify the same 106 source paths. Ninety-seven raw hashes
agree. For each of the nine differing paths, the registered Git blob
converted to LF matches the DGX report hash, and the same LF bytes expanded
to CRLF match the Windows report hash. This accounts for all nine raw
discrepancies exclusively by line endings.

| Source directory under `src/sar_classification` | Files with CRLF/LF differences |
| --- | --- |
| Root | `campaign.py` |
| `analysis` | `corrected_campaign.py` |
| `data` | `dataset.py`, `manifests.py` |
| `training` | `config.py`, `corrected_artifacts.py`, `corrected_experiment.py`, `corrected_validation.py`, `runtime.py` |

The original aggregate source manifests remain
`9c1073fb27089efa7cd0f691d32aaece91ba590e52033da939beb4df797c8ea7`
on Windows and
`a699ee0b86ea6673ac17e92d40059adf753a7297268dabdde53015afbdfe7943`
on DGX. For future reports, add a versioned LF-normalized source fingerprint
alongside the raw byte fingerprints. The archived reports retain their
original raw hashes.

The backup is `C:/Users/mahdi/Documents/SAR-static-int8-seed-0057-f18d136-evidence`.
Both original inventories verified, and the four archive sizes and hashes matched their
respective `pilot.json` records. Both CI log ZIPs passed ZIP integrity checks.
The hosted diagnostic ZIP and the exact Git bytes of the diagnostic script
were added under `CI` with `SHA256SUMS.hosted-diagnostic`.

| Backup file | SHA-256 |
| --- | --- |
| `Windows/pilot.json` | `68703951630537470114009cbef2085d770de7df153f0780181a7e1dd148c477` |
| `Windows/C2-STATIC.pt` | `7d4b87525cb9dcd66ad00967f9b71ca8f9cbe749b0e3fdbe652d672f3a92e063` |
| `Windows/L0-STATIC.pt` | `0f10ae79af2d673599dbb6f340d6ff46ecd09fd726a45628cd21072a0fc9f6ec` |
| `DGX/pilot.json` | `61f7fdf2d6a6716489a42bbf16b809d26d93e6d38d5fc365de1a85a46fa92e5d` |
| `DGX/C2-STATIC.pt` | `4a59cb5659f2efea37556dae156b881c5bed649487adaeba3e77247bb98e2b00` |
| `DGX/L0-STATIC.pt` | `35d4287a727df6d68817834059909043c5b0a3826bd90de124cdb38c554fb6d1` |
| `CI/logs_128674454305.zip` | `921e48517728e5dd86eb300a17dc27e6bf371c1f435d3ac64e00122c0af30282` |
| `CI/logs_128686025422.zip` | `63e1c697174909a25ba6ce36eb0a7b82a2e32f4ce9ae41f194117150e01508d0` |
| `CI/static_int8_dispatch-d128c45.py` | `9a9d5c5e77258cb15c0f2e1a7481de7340416ad7bb2428b1a1e4ef02ba94b08c` |
| `CI/SHA256SUMS.hosted-diagnostic` | `7c1fcca7a6bf3876e14a96c0d4aefc027f112db099ccf11ac652fac3c5047ce1` |

## Hosted CI qualification

Run #10 used AMD EPYC 7763 hosts, PyTorch `2.14.1+cpu` and oneDNN 3.12.0.
All ten dynamic mandatory cases passed in both jobs. The static compact
oracle rejected ordinary Linear at index `(0, 0)`, where expected code
133 was observed as 131. Windows reproduced that discrepancy with a plain
AVX2 cap. The hosted diagnostic on branch
`diag/static-int8-dispatch-f18d136` at `d128c45` used an Intel Xeon Platinum
8573C, Python 3.13.18 and the same PyTorch and oneDNN pins without a cap.
The archived log shows AVX512 capability, the `avx512_vnni` flag and actual
`brg_matmul:avx512_core_vnni` execution. Both ordinary Linear and fused
Linear–ReLU matched all 15 codes. The Windows reproduction supports
intermediate signed INT16 saturation on a non-VNNI path as the cause.
The exact AMD instructions remain unconfirmed.

Each hosted regression job classifies the allocated backend from the
independent numerical oracle. Exact agreement requires all 11 mandatory
cases and complete regression. The documented mismatch requires exact
agreement everywhere else, including fused Linear–ReLU, and rejection by the
unmodified production pilot before experiment input access or output
creation. The job still runs dynamic INT8, general CPU regression and the
remaining static tests. Those include the registered convolution geometries,
registered Linear widths, independent input and report checks, and
fault injection for fused convolution and ordinary Linear. The exact omitted
pytest IDs are listed in the job summary. The fused Linear fault injection
requires ordinary Linear to pass first. Other omissions require the successful
production gate for conversion, CLI preflight, or archive reload. Any
additional numerical mismatch or mandatory smoke skip fails CI.
[Hosted CI policy](../scripts/ci_cpu_regression.py)

A green documented-rejection job verifies the CI policy and production
safeguards. Its summary explicitly states that positive static qualification
was not established. Full positive static regression on a numerically
qualified host is required before accepting static implementation changes or
releasing compression results.

### Repository verification

The default Windows runtime passed all 11 mandatory smoke tests, all 176
focused policy and compression tests, and the complete regression with
1,461 tests passed and 84 subtests passed. The plain AVX2 cap produced the
documented code mismatch. The fresh production pilot process reproduced it
at four intra-op threads and one inter-op thread and rejected execution
before input access or output creation. The capped regression passed all
10 mandatory dynamic cases, 1,442 tests and 84 subtests, with 19 static
cases deselected by exact ID. Both regressions skipped the existing Windows
symlink test because the process lacked symlink creation privileges.

An injected ordinary Linear code of 132 at `(0, 0)` produced the unexpected
failure outcome. The policy tests also rejected an additional fused
Linear–ReLU mismatch alongside the documented ordinary Linear mismatch.
Ruff lint, formatting and all 16 historical manifest SHA-256 checks passed.
The updated workflow was exercised locally on Windows. The new GitHub-hosted
matrix has yet to run.

## Remaining study decisions

The next task is the separately authorized seed-57 L0 mixed admission
experiment, using the registered static convolutional trunk with the dynamic
LSTM and Linear head. Both standalone paths must pass their smoke checks on
the admission host. Measure the restricted mixed archive first. It must be
at most **11,414,205 bytes**, the integer floor of 90% of the smaller
standalone archive (12,682,451 bytes), before comparing validation scores.
The standalone predictive rejection leaves this admission experiment open.

Defer frozen-archive cross-host replay and standalone static latency
characterization. Retain the declared candidates in the five-seed study
unless a methodological change is explicitly approved. This report uses
completed development evidence.
