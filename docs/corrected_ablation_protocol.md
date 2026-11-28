# Controlled corrected OpenSARShip ablation protocol

Task 8.6.5a freezes ten schema-2 experiments and ten schema-3 campaigns.
Each arm has three planned fitting runs with matched seeds 42, 43 and 44,
for 30 runs total. The epoch cap is 5000. The controller can stop a run
earlier. The ablation campaigns are pending. This study uses fitting and
validation only and prohibits test access and test-based model selection.

## Hypotheses and arm definitions

- **H (both architectures)** applies historical fitting semantics and
  non-strict training-loss control on the matched 538-image fitting
  partition. The historical final retraining campaign used the 673-image
  `entire_train` partition.
- **H → S (both)** tests whether requiring strict improvement changes
  checkpoint selection, LR reductions and stopping when the monitored loss
  repeats its best value.
- **S → I (CNN-LSTM)** tests whether initializing recurrent state
  independently for each image changes fitting and validation performance
  when historical coverage and metric accounting are held fixed.
- **I → B (CNN-LSTM)** tests complete fitting coverage and corrected
  accounting together. Processing the tail adds observations and an optimizer
  update. The revised epoch objective also feeds the training-loss controller.
- **S → V (CNN) and B → V (CNN-LSTM)** test whether using held-out validation
  CE as the control signal improves the selected checkpoint's validation
  metrics. The monitor governs checkpoint selection, LR reductions and early
  stopping together. The CNN contrast also changes training accuracy arithmetic.
- **V → W (both)** tests whether fitting class weights improve minority-class
  recall, F1 and balanced accuracy under the same unweighted validation
  criterion. Report changes in each class and overall CE and accuracy.

These are cumulative contrasts. Each intervention's effect is conditional
on the preceding settings. A full factorial design would be needed to
estimate interactions independently.

## Resolved configuration

Both models accept one-channel 128 × 128 inputs and predict three classes.
TraditionalCNN has convolution widths [64, 128, 128], three 20 × 20 kernels
and dense hidden widths [256, 128], for **10,020,931** trainable parameters.
HybridCNNLSTM has convolution widths [64, 64, 128], three 18 × 18 kernels,
LSTM input width 4, LSTM hidden and dense widths of 128, and dropout 0.5,
for **6,168,579** trainable parameters. The hybrid LSTM operates on the
pooled feature sequence within each image in every arm.

| Shared setting | Resolved value |
| --- | --- |
| Experiment schema | 2 |
| Fitting and validation partitions | train (538) and validation (135) |
| Batch size, epoch cap | 32, 5000 |
| Data order | Manifest order, with shuffle disabled and the loader retaining the tail for the phase policy |
| Optimizer | Adam, initial LR 1e-4, betas [0.9, 0.999], epsilon 1e-8, weight decay 0, AMSGrad false |
| Controller | LR factor 0.2, LR patience 10, stop patience 15, min_delta 0 |
| Execution | float32, cuda:0, workers 0, deterministic true, cache_samples true |
| Experiment seed | 42 by default |
| Campaign schema and overrides | 3, seeds [42, 43, 44] in that order, cap 5000, cuda:0, workers 0, deterministic true, cache_samples true |
| Campaign flags | sequential, fresh_initialization and training_only all true |
| Validation and declared test policy | independent_image, process, processed_samples, integer_counts |
| Validation and eventual test loss | Ordinary unweighted mean CE |

| Model | Arm | Fitting recurrent_state | Fitting batch_tail | Fitting loss_denominator | Fitting accuracy_arithmetic | Monitor | Comparison | Fitting CE | Default output directory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | H | independent_image | process | processed_samples | historical_float32 | training_loss | non_strict | Unweighted | `runs/opensarship-cnn-ablation-h` |
| CNN | S | independent_image | process | processed_samples | historical_float32 | training_loss | strict | Unweighted | `runs/opensarship-cnn-ablation-s` |
| CNN | V | independent_image | process | processed_samples | integer_counts | validation_loss | strict | Unweighted | `runs/opensarship-cnn-ablation-v` |
| CNN | W | independent_image | process | processed_samples | integer_counts | validation_loss | strict | Weighted | `runs/opensarship-cnn-ablation-w` |
| CNN-LSTM | H | batch_slot_carry | skip | partition_size | historical_float32 | training_loss | non_strict | Unweighted | `runs/opensarship-cnn-lstm-ablation-h` |
| CNN-LSTM | S | batch_slot_carry | skip | partition_size | historical_float32 | training_loss | strict | Unweighted | `runs/opensarship-cnn-lstm-ablation-s` |
| CNN-LSTM | I | independent_image | skip | partition_size | historical_float32 | training_loss | strict | Unweighted | `runs/opensarship-cnn-lstm-ablation-i` |
| CNN-LSTM | B | independent_image | process | processed_samples | integer_counts | training_loss | strict | Unweighted | `runs/opensarship-cnn-lstm-ablation-b` |
| CNN-LSTM | V | independent_image | process | processed_samples | integer_counts | validation_loss | strict | Unweighted | `runs/opensarship-cnn-lstm-ablation-v` |
| CNN-LSTM | W | independent_image | process | processed_samples | integer_counts | validation_loss | strict | Weighted | `runs/opensarship-cnn-lstm-ablation-w` |

All fitting configurations use loss name `cross_entropy`. Unweighted arms
set `loss.weighting` to `none`. W sets it to `inverse_frequency_power`,
with `loss.exponent` 0.4 and `loss.normalization` `training_sample_mean`.

| Model | Contrast | Exact changed experiment fields, excluding output directory |
| --- | --- | --- |
| CNN | H → S | `protocol.checkpoint_comparison` non_strict → strict |
| CNN | S → V | `protocol.monitor` training_loss → validation_loss, `policies.train.accuracy_arithmetic` historical_float32 → integer_counts |
| CNN | V → W | `loss.weighting` none → inverse_frequency_power, `loss.exponent` unset → 0.4, `loss.normalization` unset → training_sample_mean |
| CNN-LSTM | H → S | `protocol.checkpoint_comparison` non_strict → strict |
| CNN-LSTM | S → I | `policies.train.recurrent_state` batch_slot_carry → independent_image |
| CNN-LSTM | I → B | `policies.train.batch_tail` skip → process, `policies.train.loss_denominator` partition_size → processed_samples, `policies.train.accuracy_arithmetic` historical_float32 → integer_counts |
| CNN-LSTM | B → V | `protocol.monitor` training_loss → validation_loss |
| CNN-LSTM | V → W | `loss.weighting` none → inverse_frequency_power, `loss.exponent` unset → 0.4, `loss.normalization` unset → training_sample_mean |

Each V and W experiment matches its corresponding pilot's resolved settings
with two changes, the epoch cap (10 → 5000) and the default output directory.
The schema-3 campaigns also add seed 44. [Pilot protocol](corrected_pilot_protocol.md)

## Fitting, validation and coverage

Use the same ordered OpenSARShip `BCC_GRD_min70_torch` `train` and `validation`
manifests across all arms. They contain disjoint image identifiers. Their
class counts in model order are [99, 335, 104] for fitting and [25, 84, 26]
for validation. Shared acquisition scenes can cross partition boundaries,
and vessel-level leakage remains unresolved. Validation results describe
this image-level split. [Split protocol](reproduction_protocol.md) · [Label audit](opensarship_labels.md)

The historical CNN uses its ordinary forward, includes the incomplete batch,
and divides the sum of batch-mean losses weighted by batch size by the number
of processed observations. H and S preserve this policy and compute the
accuracy percentage with the historical float32 multiplication and division.
CNN V and W use integer correct and processed counts with Python division.
CNN S and V both use `processed_samples` and have the same batch-mean CE
objective and gradient calculation for the same model state and inputs.
Accuracy is accumulated for reporting after the optimizer update and is
unused by the controller. The change of monitor can still change the LR
schedule and the subsequent fitting trajectory. [Training engine](../src/sar_classification/training/engine.py) · [Historical CNN regression](../tests/test_training.py) · [Policy regression](../tests/test_execution_policies.py)

Hybrid H and S initialize zero hidden and cell states at each epoch boundary,
carry state by batch slot across forwards, and detach it between batches.
Hybrid I initializes fresh zero state per image and keeps the historical tail
and metric policies. Hybrid B, V and W also process the incomplete batch and
normalize the epoch objective by processed samples. In H, S and I, the
unweighted epoch objective is the batch-size-weighted CE sum divided by 538.
Diagnostic CE divides that same sum by 512. The denominator used for the
reported objective and training monitor is applied after the batch updates.
Backpropagation always uses the scalar batch mean on the observations in
that batch. [Training engine](../src/sar_classification/training/engine.py) · [Hybrid regression](../tests/test_recurrent_training.py)

| Phase and arms | Observations per pass | Batches scored | Last scored batch | Optimizer updates | Epoch objective denominator | Unweighted CE denominator | Accuracy denominator |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN fitting, all arms | 538 | 17 | 26 | 17 | 538 | 538 | 538 |
| CNN-LSTM fitting, H/S/I | 512 | 16 | 32 (26 skipped) | 16 | 538 | 512 | 512 |
| CNN-LSTM fitting, B/V/W | 538 | 17 | 26 | 17 | 538 | 538 | 538 |
| Validation, all arms | 135 | 5 | 7 | 0 | — | 135 | 135 |

Every epoch scores all 135 validation images in manifest order with
independent recurrent state, ordinary unweighted CE and integer-count
accuracy. `non_strict` selects a new checkpoint and resets patience on an
exact tie with the best monitored loss. `strict` requires a lower loss for
both actions at `min_delta = 0`. After 10 consecutive stale observations,
LR is multiplied by 0.2 at entry to the next epoch, once per plateau. A run
stops after recording its 15th consecutive stale observation or reaching
the cap. Final validation scores the restored checkpoint selected by the
configured monitor. The training-controlled H/S/I/B arms use their
training-loss-selected checkpoints. Per-epoch validation histories serve
as diagnostics. The protocol permits only the monitor-selected checkpoint.
[Stopping controller](../src/sar_classification/training/control.py) · [Controller regression](../tests/test_stopping_policy.py)

### Fitting class weights

For W, compute raw weight `r_c = (335 / N_c)^0.4` from fitting counts
`N = [99, 335, 104]`. Divide each raw weight by
`sum_c(N_c * r_c) / 538`, giving a mean weight of one over the 538 fitting
samples.

| Class | Fitting count | Validation count | W normalized fitting weight |
| --- | ---: | ---: | ---: |
| Cargo | 99 | 25 | 1.3228667966 |
| Bulk Carrier | 335 | 84 | 0.8123669959 |
| Container Ship | 104 | 26 | 1.2970504183 |

The criterion casts these weights to float32 and divides each batch's
weighted CE sum by its real sample count. All other arms use unit weights.
The fitting histories also record unweighted CE over processed observations
for comparisons across weighted and unweighted objectives.
[Loss implementation](../src/sar_classification/training/losses.py)

## Planned DGX launches

Run later on DGX Spark from a clean checkout with these configs tracked,
using the verified image and immutable bundle. The existing launcher mounts
the bundle read-only at `/bundle` and a writable results root at `/output`.
The loop launches the arms sequentially into ten distinct campaign directories.
Inside each directory, results go to `seed-0042/attempt-001/` and the
corresponding paths for 43 and 44. [Corrected campaign guide](corrected_campaign.md)

```bash
arms=(
  opensarship_cnn_ablation_h opensarship_cnn_ablation_s
  opensarship_cnn_ablation_v opensarship_cnn_ablation_w
  opensarship_cnn_lstm_ablation_h opensarship_cnn_lstm_ablation_s
  opensarship_cnn_lstm_ablation_i opensarship_cnn_lstm_ablation_b
  opensarship_cnn_lstm_ablation_v opensarship_cnn_lstm_ablation_w
)
for arm in "${arms[@]}"; do
  bash scripts/dgx_run.sh gpu python -m sar_classification.campaign_corrected \
    --config "configs/${arm}_campaign.json" --bundle-root /bundle \
    --output-dir "/output/${arm//_/-}" || break
done
```

## Offline verification and analysis

1. Preserve each completed campaign directory and its relative layout.
   Verify `campaign.json` and `status.json`, require `training_complete` and
   exactly one eligible completed attempt per registered seed, and compare
   the frozen config hashes with the study files. Across arms, confirm
   the common Git revision, image and runtime settings, fitted and scored
   partition sizes and class counts, ordered identifier and identifier-label
   fingerprints, and SHA-256 and sizes of the used manifests, TIFFs and
   XML. The campaign verifies raw inputs on DGX. Offline review compares
   the frozen records using campaign artifacts alone.
2. For each campaign, run the existing offline analyzer with a fresh output
   directory. It rejects incomplete or inconsistent campaigns, checks
   SHA-256 against registered fitting fingerprints, validates checkpoint
   metadata, replays controller decisions, and checks history accounting and
   selected validation predictions against the reports. Retain
   `per_run.json`, `validation_statistics.json` and `provenance.json`.
   The analyzer needs only CPU-side metadata and hashes and performs no
   inference or tensor deserialization. [Offline validation guide](corrected_campaign.md#offline-validation-aggregation)
3. Match seeds within each architecture for the eight adjacent contrasts in
   the matrix above. For each outcome report the three individual values
   per arm and the signed differences (later arm minus earlier arm) by seed.
   Report the defined count, mean, sample standard deviation (n − 1), median,
   minimum and maximum for each arm and each contrast. Preserve undefined
   per-class metrics and omit a paired difference when either value is
   undefined. Three seeds support an initial descriptive comparison.
   Exclude all pilots and repeat runs from estimates. Count only the
   validated completed attempt per seed. Earlier failed or interrupted
   attempts remain audit records.

```bash
python -m sar_classification.analysis.corrected_campaign \
  --campaign-dir /path/to/completed/opensarship-cnn-ablation-h \
  --output-dir /path/to/analysis/opensarship-cnn-ablation-h
```

| Comparison metrics | Source and interpretation |
| --- | --- |
| Selected validation CE, accuracy, macro F1 and balanced accuracy | Use `per_run.json` or `validation/evaluation.json` at the selected checkpoint. Report accuracy differences in percentage points and macro F1 and balanced accuracy as proportions. |
| Per-class precision, recall and F1 | Use the selected validation report for Cargo, Bulk Carrier and Container Ship. Inspect support and confusion matrices alongside changes. |
| Selected and stopping epochs, stopping reason, and LR reductions | Use `summary.json` and count and locate `lr_reduced` events in `history.csv`. |
| Equal-loss events and training dynamics | After epoch one, count exact ties between `monitored_loss` and the previous epoch's `best_loss`. Inspect checkpoint updates, patience resets, stagnation, LR and objective, diagnostic training CE and validation trajectories. Per-epoch validation is diagnostic. |
| Training, validation and total fitting time | Use summary or analyzer timings. Report the training sum, validation sum (epoch-end passes plus selected-checkpoint scoring, also shown separately), and total fitting wall time including setup and artifact work. |
| Optimizer updates and processed samples | Use `history.csv` for per-epoch counts and sum them across completed epochs. Derive updates as one per processed batch from coverage and batch size and label them as derived. Compare the epoch denominators with the expected values above. |

Validation controls selection for V and W and measures the checkpoint that
selection produced. The study therefore reports validation performance
conditional on this split and protocol. Test inputs and test scores are
outside the study.
