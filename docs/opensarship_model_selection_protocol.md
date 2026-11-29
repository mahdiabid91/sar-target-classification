# OpenSARShip production architecture selection

Task 8.6.6 compares CNN and CNN-LSTM variants on the corrected OpenSARShip
validation protocol. The aim is to select one architecture and fitting
objective per family while accounting for validation cross-entropy (CE),
macro F1 and trainable parameter count. The historical reproduction recovered
the original fitting rules. The methodological ablation tested corrections to
those rules using `train` and `validation`. This study carries forward the
corrected V methodology, uses the V models as its references, and reuses the
W fitting objective for confirmation. Predictive performance for the new
architectures remains unmeasured.
[Historical reproduction](opensarship_reproduction_results.md) ·
[Ablation protocol](corrected_ablation_protocol.md) ·
[Ablation results](opensarship_ablation_results.md)

The version 1 study record uses protocol `opensarship-8.6.6-v1` and study ID
`opensarship-model-selection`. Its canonical JSON SHA-256 is
`221a00427091cdee563cb5030d2086970718f2728e556369551bc7fd2ba021ec`.
[Study specification](../configs/opensarship_model_selection_study.json) ·
[Infrastructure and CLI guide](opensarship_model_selection.md)

## Candidate architectures

All candidates take one-channel 128 × 128 preprocessed images and produce
three logits in the class order below. Each uses the listed square kernel
size in all three convolution layers. Padding, pooling, activation and
head execution follow the existing implementations. CNN-LSTM applies
dropout at 0.5, and CNN uses a dropout-free forward path.
[CNN implementation](../src/sar_classification/models/cnn.py) ·
[CNN-LSTM implementation](../src/sar_classification/models/cnn_lstm.py)

| CNN ID | Kernel | Convolution channels | Dense widths |
| --- | ---: | --- | --- |
| C0 (reference) | 20 | 64, 128, 128 | 256, 128 |
| C1 | 16 | 64, 128, 128 | 256, 128 |
| C2 | 12 | 64, 128, 128 | 256, 128 |
| C3 | 8 | 64, 128, 128 | 256, 128 |
| C4 | 16 | 32, 64, 128 | 256, 128 |
| C5 | 12 | 32, 64, 64 | 128, 64 |
| C6 | 8 | 32, 64, 64 | 128, 64 |
| C7 | 12 | 32, 32, 64 | 64, 32 |

| CNN-LSTM ID | Kernel | Convolution channels | LSTM hidden width | Dense width |
| --- | ---: | --- | ---: | ---: |
| L0 (reference) | 18 | 64, 64, 128 | 128 | 128 |
| L1 | 16 | 64, 64, 128 | 128 | 128 |
| L2 | 12 | 64, 64, 128 | 128 | 128 |
| L3 | 8 | 64, 64, 128 | 128 | 128 |
| L4 | 16 | 32, 64, 128 | 64 | 128 |
| L5 | 12 | 32, 64, 64 | 64 | 64 |
| L6 | 8 | 32, 64, 64 | 64 | 64 |
| L7 | 12 | 32, 32, 64 | 32 | 64 |

## Model complexity

The following counts come from the existing model inspector and its
forward-path shapes. All parameters are trainable and the totals include
biases. Storage columns show theoretical parameter bytes. The INT8 estimate
uses one byte per parameter and excludes quantization metadata, padding and
serialization overhead. Actual checkpoint sizes depend on their stored
format and content. The reference includes per-layer shapes and counts,
totals by layer type, and absolute and fractional reductions from C0 or L0.
[Complexity reference](reference/opensarship_model_selection_complexity.json)

| ID | Parameters | MACs per image | FP32 bytes | FP16 bytes | Idealized INT8 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 10,020,931 | 4,525,450,624 | 40,083,724 | 20,041,862 | 10,020,931 |
| C1 | 6,472,771 | 2,896,347,520 | 25,891,084 | 12,945,542 | 6,472,771 |
| C2 | 3,713,091 | 1,629,267,328 | 14,852,364 | 7,426,182 | 3,713,091 |
| C3 | 1,741,891 | 724,210,048 | 6,967,564 | 3,483,782 | 1,741,891 |
| C4 | 2,794,467 | 877,306,240 | 11,177,868 | 5,588,934 | 2,794,467 |
| C5 | 930,851 | 445,657,792 | 3,723,404 | 1,861,702 | 930,851 |
| C6 | 436,771 | 198,092,992 | 1,747,084 | 873,542 | 436,771 |
| C7 | 465,731 | 261,167,712 | 1,862,924 | 931,462 | 465,731 |
| L0 | 6,168,579 | 2,016,023,168 | 24,674,316 | 12,337,158 | 6,168,579 |
| L1 | 5,328,643 | 1,595,163,008 | 21,314,572 | 10,657,286 | 5,328,643 |
| L2 | 3,945,219 | 901,981,568 | 15,780,876 | 7,890,438 | 3,945,219 |
| L3 | 2,957,059 | 406,851,968 | 11,828,236 | 5,914,118 | 2,957,059 |
| L4 | 3,696,867 | 880,419,200 | 14,787,468 | 7,393,734 | 3,696,867 |
| L5 | 1,169,827 | 446,993,088 | 4,679,308 | 2,339,654 | 1,169,827 |
| L6 | 675,747 | 199,428,288 | 2,702,988 | 1,351,494 | 675,747 |
| L7 | 583,299 | 261,575,360 | 2,333,196 | 1,166,598 | 583,299 |

Count one MAC per weight at each output location or step. This covers
convolution kernels, dense weights and LSTM input and recurrent gate
matrices. The estimate excludes bias additions, activations, pooling,
dropout, elementwise LSTM state updates and data movement. Actual inference
latency requires separate measurements on the intended hardware and runtime.

## Inputs and corrected fitting

Both stages use the fitting and validation inputs verified for the
methodological ablation. Class order is Cargo, Bulk Carrier, Container Ship.
The ablation fitting revision was
`ee0852c0bde98612a651e9b8d3d5ca7cc9538a69` and its analysis revision was
`255049d9862b202dfaa0a8af67b09463fd707ecd`.
[Published ablation provenance](results/opensarship_ablation/provenance.json)

| Phase | Partition | Images | Cargo | Bulk Carrier | Container Ship |
| --- | --- | ---: | ---: | ---: | ---: |
| Fitting | `train` | 538 | 99 | 335 | 104 |
| Validation | `validation` | 135 | 25 | 84 | 26 |

| Phase | Ordered identifiers SHA-256 | Ordered identifier-label pairs SHA-256 |
| --- | --- | --- |
| Fitting | `2ed5ee0e060be7c021c2b48832a720abf93c3a70e8e2fedd81cd6c2d3b9dd848` | `23671a7df87ad1b100f5be50f48ff58c8592ec996d2ee24895dd866c01504fde` |
| Validation | `c10e953382fe31922363f20c10c43d24c55cbb010969dab308da8ea14573a02b` | `068d5fbe7a7e2598176bcc8ffbff6ced43e37e727b3ac72fef21a0e91b5a6f85` |

The raw bundle `inventory.json` SHA-256 is
`3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4`.
The canonical input-file mapping SHA-256 is
`f76d7226cc1e2258aa1d5a36acd0cc1f97b59fae3fecd9c6bb81b4bac1b08bcc`.
It covers 697 path-keyed fingerprints, comprising 673 TIFF, 22 XML and
two manifest records. `record_sha256()` hashes the canonical JSON for the
mapping and study records. The bundle inventory and the individual files
in the mapping use raw file SHA-256.
[Canonical record hashing](../src/sar_classification/analysis/model_selection_spec.py)

| Setting | Frozen V methodology |
| --- | --- |
| Data order | Batch size 32, `shuffle=false` |
| Optimizer | Adam, learning rate 0.0001, betas 0.9 and 0.999, epsilon 1e-8, weight decay 0, AMSGrad disabled |
| Checkpoint | Monitor `validation_loss`, strict improvement, `min_delta=0` |
| Controllers | LR reduction factor 0.2 after 10 stale epochs, early stopping after 15 |
| Phase policies | `independent_image` recurrent state, `process` batch tails, `processed_samples` loss denominator, `integer_counts` accuracy |
| Execution | `cuda:0`, float32, deterministic, zero workers, sample caching enabled |

Each fitting epoch processes all 538 observations in 17 batches, ending
with 26 images. Each validation pass processes all 135 observations in
five batches, ending with seven images. The schema retains the corrected
test execution policy. Fitting and validation are the only partitions
accessed by either stage.
[CNN V configuration](../configs/opensarship_cnn_ablation_v.json) ·
[CNN-LSTM V configuration](../configs/opensarship_cnn_lstm_ablation_v.json)

### Fitting objectives

- **Unweighted CE** uses `weighting=none` for every screening and unweighted
  confirmation run.
- **Weighted CE** uses `inverse_frequency_power` with exponent 0.4 and
  `training_sample_mean` normalization for the corresponding confirmation
  runs. The exponent is fixed. The existing implementation derives class
  weights exclusively from the fitting labels. For counts 99, 335 and 104,
  the normalized FP32 class weights in order are `1.3228667974472046`,
  `0.8123670220375061` and `1.2970504760742188`. The fitting loss divides
  the weighted CE sum by the processed batch size.
  [Loss implementation](../src/sar_classification/training/losses.py)

**Validation CE remains unweighted for every candidate and fitting objective.**

## Stage budgets and decisions

| Stage | Architectures | Objectives | Seeds | Epoch cap per run | Runs | Maximum fitting epochs |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Screening | All 16 | Unweighted | 45, 46 | 100 | 32 | 3,200 |
| Confirmation | Reference and two promotions per family | Unweighted and weighted | 47, 48, 49 | 300 | 36 | 10,800 |
| Total | | | | | 68 | 14,000 |

Screening allows up to 54,400 derived optimizer updates at 17 per epoch.
Early stopping can reduce actual fitting cost. Every attempt starts from
fresh initialization, including all confirmation fits. Screening and
confirmation use disjoint seed sets and the same validation images.

For each eligible ranking pool, take the mean validation CE of the selected
checkpoints across the stage's seeds. Include every point whose mean CE
is at most the pool minimum plus 0.010. The boundary is inclusive, using
exact decimal arithmetic on the round-trip representations of the mean and
tolerance. Within the band, prefer the highest full-precision mean validation
macro F1. Break exact ties by fewer trainable parameters, ascending ASCII
candidate ID, and unweighted before weighted for a tie within a candidate.

Screening retains each reference automatically. For each family, rank the
seven non-reference candidates, promote the winner, remove it, then recompute
the minimum CE and eligible band to promote the second winner. Confirmation
ranks all six architecture-objective combinations in each family. Final
selection uses confirmation results exclusively.

The primary 0.010 CE tolerance expresses a practical preference. Statistical
equivalence and non-inferiority require separate evidence. Report descriptive
decisions at tolerances 0.000, 0.005, 0.010 and 0.020. Only the primary
0.010 decision governs promotion and final selection. For each stage and family,
report the Pareto frontier across all evaluated combinations, minimizing mean
validation CE and trainable parameters and maximizing mean validation macro
F1. Domination requires at least one strict improvement and no worsening on
the other measures. [Ranking implementation](../src/sar_classification/analysis/model_selection_ranking.py)

## Campaign layout and reproducibility

Campaign names use `opensarship-model-selection-{stage}-{lowercase_id}-{objective}`.
Replace hyphens with underscores for the stem under `configs/`. Each schema 3
`{stem}_campaign.json` points to the sibling schema 2 `{stem}.json` by
basename. The campaign runner supplies each attempt's seed and output path.
The 16 screening campaigns use sequential, training-only execution with fresh
initialization. [Example experiment](../configs/opensarship_model_selection_screening_c0_unweighted.json) ·
[Example campaign](../configs/opensarship_model_selection_screening_c0_unweighted_campaign.json) ·
[Corrected campaign guide](corrected_campaign.md)

Use separate stage roots. With the DGX launcher's default output mount,
`~/sar_experiments` corresponds to `/output` in the container.

```text
~/sar_experiments/opensarship-model-selection/
    screening/
        opensarship-model-selection-screening-c0-unweighted/
            seed-0045/attempt-001/
            seed-0046/attempt-001/
        ...
        opensarship-model-selection-screening-l7-unweighted/
    confirmation/
        ... future campaigns ...
```

From the repository root, validate locally using the installed Python
environment, such as `.venv/Scripts/python.exe` on Windows. The consistency
tests compare every effective experiment and campaign, check synthetic CPU
logits, regenerate the complexity JSON in memory and verify all 32 dry-run
commands. For an individual campaign, the following invocation prints its
plan with placeholder paths. [Consistency tests](../tests/test_model_selection_configs.py)

```text
python -m pytest -p no:cacheprovider --basetemp PATH_TO_FRESH_TEMP_DIR tests/test_model_selection_configs.py tests/test_model_selection.py
python -m sar_classification.campaign_corrected --config configs/opensarship_model_selection_screening_c0_unweighted_campaign.json --bundle-root PATH_TO_PLACEHOLDER_BUNDLE --output-dir PATH_TO_PLACEHOLDER_CAMPAIGN --dry-run
```

For an authorized DGX fitting run, use a clean checkout with the exact
stage configurations committed, a verified Docker image and the read-only
bundle. Substitute the campaign's config and its directory below the
appropriate stage root. [DGX launcher](../scripts/dgx_run.sh)

```bash
bash scripts/dgx_run.sh gpu \
    python -m sar_classification.campaign_corrected \
    --config configs/opensarship_model_selection_screening_c0_unweighted_campaign.json \
    --bundle-root /bundle \
    --output-dir /output/opensarship-model-selection/screening/opensarship-model-selection-screening-c0-unweighted
```

After screening, pass the `screening` directory itself as the analyzer's
`--campaign-root`. Write analysis outputs to fresh directories outside the
campaign roots. In the examples, `PATH_TO_STUDY_ROOT` denotes the common
parent of the two stage roots. [Analyzer guide](opensarship_model_selection.md#cli-and-outputs)

```text
python -m sar_classification.analysis.model_selection --stage screening --study-config configs/opensarship_model_selection_study.json --campaign-root PATH_TO_STUDY_ROOT/screening --output-dir PATH_TO_SCREENING_ANALYSIS
python -m sar_classification.analysis.model_selection --stage confirmation --study-config configs/opensarship_model_selection_study.json --campaign-root PATH_TO_STUDY_ROOT/confirmation --promotion-manifest PATH_TO_SCREENING_ANALYSIS/promotion_manifest.json --screening-campaign-root PATH_TO_STUDY_ROOT/screening --output-dir PATH_TO_CONFIRMATION_ANALYSIS
```

### Production acceptance

1. Verify every scheduled campaign has exactly one accepted completed
   attempt for each expected seed. Preserve statuses, attempt histories and
   registered artifacts. Validate the recorded fitting revision, image,
   runtime, scientific settings and frozen input fingerprints. The analyzer
   checks configuration Git blobs at the recorded fitting revision and
   verifies artifact digests, controller replay, metrics and fitting weights.
2. Require **zero explicit test-evaluation artifacts** in each stage. Review
   the analyzer's `explicit_test_evaluation_artifacts` result and the
   campaign paths listed in provenance. This audit covers the artifact record.
   Access outside that record cannot be ruled out by the audit alone.
3. Verify the screening promotion manifest against the accepted campaigns
   and replay both promotions for each family. Commit the verified manifest
   and the exact confirmation configurations before confirmation training
   begins. Keep the study specification fixed and make the manifest and
   original screening artifacts available when validating confirmation.
4. Accept the final selection after successful confirmation validation and
   application of the primary rule to confirmation results for each family.

## Scientific limitations and subsequent fitting

The image-level split has acquisition-scene overlap and unresolved
vessel-level leakage. The stage results describe the reused validation
images. Three confirmation seeds support descriptive comparisons. Because
screening fits only the unweighted objective, it may eliminate an
architecture that would hypothetically perform better with weighting.

Task 8.6.7 will specify the exact implementation of both planned final
fitting strategies. One retains the train/validation partition. The other
refits on `entire_train` using a predetermined optimization budget and
learning-rate schedule. Selection and adjustment of both strategies are
independent of their test results.
