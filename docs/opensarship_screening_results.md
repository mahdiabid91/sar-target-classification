# OpenSARShip screening results

Sixteen architectures completed 32 unweighted fits across seeds 45 and 46.
All fits completed on their first attempt. The corrected V protocol used 538
training images and 135 validation images. Metrics below are from each run's
checkpoint selected by validation cross-entropy (CE). The original DGX
screening analysis supplies the numerical records. The independently regenerated
Windows analysis agreed on the scientific records and decisions.

## Validation performance and complexity

Cells report mean ± sample SD across the two seeds. Accuracy, macro F1 and
balanced accuracy are shown as percentages, with SD in percentage points.
Parameter counts include biases. MACs are analytical estimates per image
covering convolution, dense and LSTM matrix operations.
[Frozen protocol](opensarship_model_selection_protocol.md) ·
[MAC convention](opensarship_model_selection.md#decisions-and-complexity)

| ID | CE | Accuracy (%) | Macro F1 (%) | Balanced accuracy (%) | Parameters | MACs per image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 0.62509 ± 0.02154 | 75.19 ± 0.52 | 67.36 ± 0.05 | 65.53 ± 0.28 | 10,020,931 | 4,525,450,624 |
| C1 | 0.60454 ± 0.03144 | 73.33 ± 0.00 | 64.64 ± 1.29 | 62.27 ± 0.70 | 6,472,771 | 2,896,347,520 |
| C2 | 0.61973 ± 0.06051 | 73.70 ± 0.52 | 63.62 ± 8.98 | 62.88 ± 8.19 | 3,713,091 | 1,629,267,328 |
| C3 | 0.62843 ± 0.04163 | 74.44 ± 1.57 | 57.39 ± 4.13 | 56.80 ± 2.17 | 1,741,891 | 724,210,048 |
| C4 | 0.63358 ± 0.01085 | 72.59 ± 0.00 | 56.94 ± 7.31 | 57.19 ± 4.60 | 2,794,467 | 877,306,240 |
| C5 | 0.67580 ± 0.01059 | 72.96 ± 0.52 | 52.36 ± 0.83 | 54.58 ± 0.91 | 930,851 | 445,657,792 |
| C6 | 0.67307 ± 0.00580 | 72.22 ± 1.57 | 55.14 ± 6.79 | 55.61 ± 3.49 | 436,771 | 198,092,992 |
| C7 | 0.68023 ± 0.00691 | 73.33 ± 1.05 | 52.62 ± 1.67 | 54.78 ± 2.44 | 465,731 | 261,167,712 |
| L0 | 0.56876 ± 0.00716 | 75.19 ± 1.57 | 67.10 ± 4.40 | 65.03 ± 4.12 | 6,168,579 | 2,016,023,168 |
| L1 | 0.58366 ± 0.00292 | 75.93 ± 2.62 | 67.97 ± 3.20 | 65.43 ± 0.85 | 5,328,643 | 1,595,163,008 |
| L2 | 0.57320 ± 0.00147 | 74.44 ± 0.52 | 66.70 ± 0.41 | 64.22 ± 1.01 | 3,945,219 | 901,981,568 |
| L3 | 0.58010 ± 0.01966 | 75.19 ± 1.57 | 67.33 ± 0.55 | 64.59 ± 1.73 | 2,957,059 | 406,851,968 |
| L4 | 0.58036 ± 0.01517 | 73.33 ± 0.00 | 60.21 ± 4.17 | 59.85 ± 3.90 | 3,696,867 | 880,419,200 |
| L5 | 0.56666 ± 0.00363 | 75.19 ± 0.52 | 69.18 ± 0.74 | 67.82 ± 0.87 | 1,169,827 | 446,993,088 |
| L6 | 0.63567 ± 0.04225 | 74.07 ± 0.00 | 59.95 ± 9.42 | 59.39 ± 6.59 | 675,747 | 199,428,288 |
| L7 | 0.57970 ± 0.01241 | 75.19 ± 0.52 | 60.90 ± 6.21 | 59.93 ± 2.97 | 583,299 | 261,575,360 |

C1 and C2 both lowered mean CE relative to C0, with lower mean macro F1.
L5 had the lowest mean CE and highest mean macro F1 among CNN-LSTM candidates.
Relative to L0, L5 used 81.04% fewer parameters and 77.83% fewer analytical
MACs, with mean macro F1 and balanced accuracy higher by 2.08 and 2.78
percentage points, respectively.

## Per-class validation performance

Each class column lists precision / recall / F1 as percentages with sample
SDs in percentage points. An em dash marks an undefined estimate. Precision
is undefined for seeds with zero predictions of that class. C4, C5, C6 and L6
have one defined Cargo precision each, and C7 has none. The validation class
supports are 25 Cargo, 84 Bulk Carrier and 26 Container Ship images.

| ID | Cargo P / R / F1 (%) | Bulk Carrier P / R / F1 (%) | Container Ship P / R / F1 (%) |
| --- | --- | --- | --- |
| C0 | 56.47 ± 4.99 / 36.00 ± 0.00 / 43.93 ± 1.52 | 77.37 ± 0.74 / 87.50 ± 0.84 / 82.12 ± 0.79 | 79.30 ± 4.67 / 73.08 ± 0.00 / 76.03 ± 2.15 |
| C1 | 49.42 ± 6.26 / 32.00 ± 5.66 / 38.42 ± 2.23 | 75.39 ± 0.92 / 87.50 ± 0.84 / 80.99 ± 0.17 | 83.87 ± 7.93 / 67.31 ± 2.72 / 74.51 ± 1.48 |
| C2 | 43.21 ± 4.55 / 30.00 ± 31.11 / 31.19 ± 25.26 | 75.77 ± 4.66 / 87.50 ± 9.26 / 80.93 ± 1.32 | 88.10 ± 3.37 / 71.15 ± 2.72 / 78.72 ± 3.01 |
| C3 | 80.00 ± 28.28 / 8.00 ± 5.66 / 13.85 ± 8.70 | 72.13 ± 1.53 / 97.02 ± 0.84 / 82.75 ± 1.31 | 89.72 ± 6.68 / 65.38 ± 0.00 / 75.59 ± 2.38 |
| C4 | 40.00 ± — / 12.00 ± 16.97 / 15.00 ± 21.21 | 72.97 ± 3.59 / 92.26 ± 5.89 / 81.36 ± 0.06 | 83.41 ± 2.25 / 67.31 ± 2.72 / 74.46 ± 0.77 |
| C5 | 0.00 ± — / 0.00 ± 0.00 / 0.00 ± 0.00 | 71.06 ± 0.88 / 96.43 ± 0.00 / 81.82 ± 0.58 | 85.36 ± 0.51 / 67.31 ± 2.72 / 75.25 ± 1.90 |
| C6 | 50.00 ± — / 8.00 ± 11.31 / 12.12 ± 17.14 | 71.40 ± 2.11 / 93.45 ± 0.84 / 80.94 ± 1.04 | 81.14 ± 5.46 / 65.38 ± 0.00 / 72.37 ± 2.18 |
| C7 | — / 0.00 ± 0.00 / 0.00 ± 0.00 | 70.88 ± 1.13 / 97.02 ± 0.84 / 81.91 ± 0.45 | 87.63 ± 1.79 / 67.31 ± 8.16 / 75.95 ± 4.55 |
| L0 | 50.00 ± 6.43 / 32.00 ± 11.31 / 37.94 ± 6.52 | 76.80 ± 3.60 / 88.10 ± 1.68 / 82.02 ± 1.32 | 88.92 ± 8.93 / 75.00 ± 2.72 / 81.33 ± 5.34 |
| L1 | 55.00 ± 7.07 / 32.00 ± 5.66 / 40.45 ± 6.44 | 76.13 ± 0.48 / 89.29 ± 5.05 / 82.16 ± 2.42 | 90.38 ± 13.60 / 75.00 ± 8.16 / 81.29 ± 0.74 |
| L2 | 48.68 ± 1.86 / 34.00 ± 2.83 / 39.97 ± 1.33 | 76.18 ± 0.59 / 87.50 ± 2.53 / 81.43 ± 0.76 | 88.18 ± 2.57 / 71.15 ± 2.72 / 78.71 ± 0.64 |
| L3 | 50.60 ± 10.94 / 32.00 ± 5.66 / 38.48 ± 0.91 | 76.09 ± 1.54 / 88.69 ± 5.89 / 81.83 ± 1.62 | 92.82 ± 2.71 / 73.08 ± 5.44 / 81.67 ± 2.36 |
| L4 | 47.27 ± 10.29 / 16.00 ± 11.31 / 23.33 ± 14.14 | 73.87 ± 1.97 / 90.48 ± 5.05 / 81.26 ± 0.85 | 79.89 ± 8.23 / 73.08 ± 5.44 / 76.03 ± 0.79 |
| L5 | 48.81 ± 1.68 / 42.00 ± 2.83 / 45.14 ± 2.35 | 78.89 ± 0.00 / 84.52 ± 0.00 / 81.61 ± 0.00 | 85.05 ± 3.46 / 76.92 ± 5.44 / 80.78 ± 4.56 |
| L6 | 45.00 ± — / 18.00 ± 25.46 / 20.00 ± 28.28 | 73.89 ± 4.17 / 92.86 ± 8.42 / 82.08 ± 0.72 | 92.22 ± 3.14 / 67.31 ± 2.72 / 77.77 ± 0.70 |
| L7 | 77.27 ± 32.14 / 14.00 ± 14.14 / 20.51 ± 18.13 | 73.30 ± 1.39 / 94.64 ± 2.53 / 82.60 ± 0.08 | 90.55 ± 5.92 / 71.15 ± 2.72 / 79.58 ± 0.59 |

L5's mean Cargo recall was 42%, compared with 32% for L0. C5 and C7
had zero Cargo recall in both fits.

## Fitting cost and convergence

All 32 runs stopped through early stopping. Selected checkpoints occurred at
epochs 11–40 and runs stopped at epochs 26–55, 15 epochs after selection in
each case. The runs used 1,223 fitting epochs, 20,791 derived optimizer
updates at 17 per epoch, and 657,974 processed fitting observations at 538
per epoch. Summed total fitting time was 707.49 s, including 603.13 s in
training epochs, 67.26 s in epoch validation and 1.71 s in selected-checkpoint
validation. The table reports per-run means and sample SDs.

| ID | Selected epoch | Stopping epoch | LR reductions | Total fitting time (s) |
| --- | ---: | ---: | ---: | ---: |
| C0 | 28.00 ± 0.00 | 43.00 ± 0.00 | 1.00 ± 0.00 | 59.17 ± 0.07 |
| C1 | 24.00 ± 2.83 | 39.00 ± 2.83 | 1.00 ± 0.00 | 33.54 ± 2.68 |
| C2 | 24.00 ± 2.83 | 39.00 ± 2.83 | 1.50 ± 0.71 | 27.92 ± 1.90 |
| C3 | 23.00 ± 1.41 | 38.00 ± 1.41 | 2.00 ± 0.00 | 20.67 ± 0.68 |
| C4 | 22.00 ± 4.24 | 37.00 ± 4.24 | 1.00 ± 0.00 | 12.72 ± 1.31 |
| C5 | 14.50 ± 3.54 | 29.50 ± 3.54 | 1.00 ± 0.00 | 11.02 ± 1.27 |
| C6 | 24.00 ± 1.41 | 39.00 ± 1.41 | 1.50 ± 0.71 | 12.84 ± 0.45 |
| C7 | 15.50 ± 6.36 | 30.50 ± 6.36 | 1.00 ± 0.00 | 9.80 ± 1.79 |
| L0 | 19.00 ± 1.41 | 34.00 ± 1.41 | 1.00 ± 0.00 | 27.56 ± 1.06 |
| L1 | 25.50 ± 3.54 | 40.50 ± 3.54 | 1.50 ± 0.71 | 27.59 ± 2.55 |
| L2 | 19.50 ± 0.71 | 34.50 ± 0.71 | 1.00 ± 0.00 | 22.04 ± 0.28 |
| L3 | 22.00 ± 8.49 | 37.00 ± 8.49 | 1.00 ± 0.00 | 20.40 ± 4.41 |
| L4 | 22.50 ± 0.71 | 37.50 ± 0.71 | 1.00 ± 0.00 | 16.82 ± 0.25 |
| L5 | 35.00 ± 7.07 | 50.00 ± 7.07 | 1.00 ± 0.00 | 20.59 ± 2.88 |
| L6 | 26.00 ± 4.24 | 41.00 ± 4.24 | 1.00 ± 0.00 | 15.77 ± 1.51 |
| L7 | 27.00 ± 4.24 | 42.00 ± 4.24 | 1.00 ± 0.00 | 15.29 ± 1.41 |

## Sequential promotion

The reference in each family advances automatically. The first pool excludes
the reference. The second also excludes the first promotion. Each iteration
uses an inclusive mean CE band ending 0.010 above the current pool minimum
and chooses the highest mean macro F1 in that band. Exact ties favor fewer
trainable parameters, ascending candidate ID and then unweighted fitting.
The table rounds the bounds for display. The manifest contains full precision.

| Family | Step | Minimum mean CE | CE upper bound | Eligible candidates | Promotion |
| --- | ---: | ---: | ---: | --- | --- |
| CNN | 1 | 0.604542 | 0.614542 | C1 | C1 |
| CNN | 2 | 0.619727 | 0.629727 | C2, C3 | C2 |
| CNN-LSTM | 1 | 0.566663 | 0.576663 | L2, L5 | L5 |
| CNN-LSTM | 2 | 0.573204 | 0.583204 | L2, L3, L4, L7 | L3 |

### Sensitivity

The references are retained at every tolerance. The original analysis
reported these promotions in order.

| CE tolerance | CNN | CNN-LSTM |
| ---: | --- | --- |
| 0.000 | C1 → C2 | L5 → L2 |
| 0.005 | C1 → C2 | L5 → L2 |
| 0.010 | C1 → C2 | L5 → L3 |
| 0.020 | C1 → C2 | L5 → L1 |

### Pareto frontier

Minimizing mean CE and trainable parameters while maximizing mean macro F1
gave the following nondominated candidates across each family's full
screening pool.

- CNN — C0, C1, C2, C3, C6.
- CNN-LSTM — L5, L7.

The predeclared 0.010 rule controls confirmation entry.
[Original promotion manifest](results/opensarship_model_selection/screening/promotion_manifest.json)

## Evidence and configuration freeze

The original manifest was replayed against all 16 source campaigns, and the
byte-for-byte repository copy passed a second replay. The artifact validator
verified 288 registered fitting fingerprints with zero excluded attempts and
zero explicit test-evaluation artifacts. All 410 files in the transfer hash
list were verified before and after the freeze. This artifact inventory
cannot establish historical access outside the recorded campaigns.

| Evidence | SHA-256 |
| --- | --- |
| Original manifest bytes | `08afd100eae9ec2bcfcbcc55b3e27fa00b95b13ae000d54f2b3e4e7fef42e364` |
| Canonical manifest payload | `e16e5af846c6fa37ab7b5d05cc7b2204e920ee68ab11574055f56cf3c4ec193f` |
| Canonical study | `221a00427091cdee563cb5030d2086970718f2728e556369551bc7fd2ba021ec` |
| Canonical input-file mapping | `f76d7226cc1e2258aa1d5a36acd0cc1f97b59fae3fecd9c6bb81b4bac1b08bcc` |
| Canonical registered fitting artifact records | `2718a098c7085bf4a23ee9d8b6f458e486d891b9651098c70a900d5dc3c8ced3` |
| Compressed screening archive | `21ace710b4ef0a1b32cab4e94f2e632e5d5515ad40c785006100da93b033b4af` |

### Confirmation matrix

| Family | Candidate | Promotion status | Fitting objectives | Seeds |
| --- | --- | --- | --- | --- |
| CNN | C0 | Retained reference | Unweighted, weighted | 47, 48, 49 |
| CNN | C1 | First promotion | Unweighted, weighted | 47, 48, 49 |
| CNN | C2 | Second promotion | Unweighted, weighted | 47, 48, 49 |
| CNN-LSTM | L0 | Retained reference | Unweighted, weighted | 47, 48, 49 |
| CNN-LSTM | L5 | First promotion | Unweighted, weighted | 47, 48, 49 |
| CNN-LSTM | L3 | Second promotion | Unweighted, weighted | 47, 48, 49 |

The 12 campaigns budget 36 fits, each starting from fresh initialization
with a 300-epoch cap. Valid early stops and valid epoch-cap completions are
eligible. The maximum is 10,800 fitting epochs and 183,600 derived optimizer
updates. Every campaign is sequential and training-only. Confirmation uses
the corrected V fitting and execution settings, including ordered
32-image batches, full batch processing, Adam and strict validation CE
checkpointing on deterministic FP32 CUDA with zero workers and cached
samples. Screening checkpoints are excluded from confirmation initialization.
[Frozen fitting and execution settings](opensarship_model_selection_protocol.md#inputs-and-corrected-fitting)

Unweighted fitting uses `weighting=none`. Weighted fitting uses
`inverse_frequency_power`, exponent 0.4 and `training_sample_mean`
normalization. The fitting counts are [99, 335, 104] in canonical class
order, producing normalized FP32 weights [1.3228667974472046,
0.8123670220375061, 1.2970504760742188].

**Validation CE remains unweighted for every candidate.**

### Configuration generation

1. Load `configs/opensarship_model_selection_study.json` with `load_study()`.
   Run `verify_promotion_manifest(study, original_manifest, screening_root)`
   on the DGX manifest and the original screening campaigns from the read-only
   backup. Copy its bytes to the repository path above, verify the byte
   SHA-256, and replay the repository copy against the same campaigns.
2. Iterate over `manifest["decision"]["shortlist"]` in family and promotion
   order. Check each recorded model against the validated study candidate
   with `same_record()`. For each objective in
   `manifest["decision"]["required_confirmation"]["objectives"]`, call
   `study.experiment("confirmation", candidate_id, objective)` and serialize
   that schema 2 template with `dataclasses.asdict()`. Use the objective
   record from `required_confirmation["fitting_objectives"]` for the `loss`
   section and `runs/{name}/seed-0047/attempt-001` for the output placeholder.
3. Derive `name` with `study.campaign_name("confirmation", candidate_id,
   objective)` and both file paths with `study.git_config_paths(name)`.
   Write the schema 3 campaign with the schema 2 sibling's basename as
   `training_config`, the manifest's seed list and the template's epoch cap,
   device, workers, determinism and sample caching. Set `sequential`,
   `fresh_initialization` and `training_only` to `true`.
4. Load each pair with `load_config()` and `load_campaign()`. Dry-run the
   corrected campaign CLI for every pair under the separate
   `/output/opensarship-model-selection/confirmation/` root. Each campaign
   prints three proposed commands. Commit the original manifest and all
   confirmation configuration pairs before confirmation training begins.

```text
.venv/Scripts/python.exe -m sar_classification.campaign_corrected --config configs/opensarship_model_selection_confirmation_l5_weighted_campaign.json --bundle-root /bundle --output-dir /output/opensarship-model-selection/confirmation/opensarship-model-selection-confirmation-l5-weighted --dry-run
```

## Limitations

The screening estimates describe two seeds on the shared validation images.
Confirmation uses three new seeds and the same validation images. Both
stages provide descriptive comparisons. The CE tolerance expresses a
selection preference, and inference latency remains unmeasured. The
unweighted-only screening may omit architectures that would perform well
with weighted fitting. The original split has acquisition-scene overlap and
unresolved vessel-level leakage. Independent test evaluation is outside this
freeze. Final model selection awaits confirmation, and Task 8.6.6f will
prepare the comprehensive publication figures and results.

**Neither final fitting strategy will be selected or adjusted based on its test results.**
