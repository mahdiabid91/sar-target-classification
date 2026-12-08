# OpenSARShip Windows seed-57 quantization summary

Dynamic Linear passed all eight preliminary checks on C2 and L0. The remaining candidates stay in the registered five-seed study, including LSTM-only in its diagnostic role. The table gives primary macro-F1 in percent from the archived confusion counts. Every comparison uses the same architecture's Strategy A FP32 checkpoint and ordered Windows validation batches. [Five-seed campaign and commands](opensarship_int8_predictive_campaign.md)

| Candidate | Primary macro-F1 (%) | Checks passed | Failed checks |
| --- | ---: | ---: | --- |
| C2-FP32 | 51.77822424306511 | Baseline | |
| C2-DYN-LIN | 54.6060794044665 | 8/8 | |
| C2-STATIC | 27.885184956123172 | 5/8 | Macro-F1, balanced accuracy, Container Ship F1 |
| L0-FP32 | 68.20462691430433 | Baseline | |
| L0-DYN-LIN | 68.02860510177584 | 8/8 | |
| L0-DYN-LSTM | 65.90726542533771 | 7/8 | Macro-F1 |
| L0-DYN-BOTH | 65.90726542533771 | 7/8 | Macro-F1 |
| L0-STATIC | 65.3831917164887 | 6/8 | Macro-F1, Container Ship F1 |
| L0-MIXED | 63.58929354980254 | 6/8 | Macro-F1, Container Ship F1 |

The Windows dynamic and static reports bind the epoch-13 C2 and epoch-20 L0 fitting checkpoints to the same completion seal and validation inventory. Their FP32 metrics, confusion counts and unrounded cross-entropy totals agree exactly on both schedules for both architectures. Mixed additionally reproduced the static L0 FP32 row logits exactly. Each imported candidate identifies its original baseline report. [Dynamic results](opensarship_dynamic_int8_pilot_results.md) · [Static results](opensarship_static_int8_pilot_results.md) · [Mixed results](opensarship_mixed_int8_results.md)

The importer checked the original dynamic CSV inventory and static SHA256SUMS, hashed all seven candidate archives, verified the separately reviewed mixed seals, and reconciled historical source fingerprints with their Git blobs. Dynamic has two recorded LF source hashes and a dirty base revision. Its published pilot source matches both hashes. Static records raw hashes. Mixed records raw and LF hashes. Line-ending reconciliation preserves each report's original identity. [Historical import adapter](../src/sar_classification/compression/campaign_history.py)

Dynamic retained confusion matrices, numerator and denominator for cross-entropy, ordered input digests, schedules, native traces and exact same-batch reload results. Its row predictions, logits, and per-image tensor fingerprints are unavailable. The adapter reconstructs classification metrics from the counts and cross-entropy from its recorded totals. Static and mixed additionally permit independent cross-entropy and prediction replay from stored logits. The original dynamic pilot predates the production dynamic numerical gate. The new campaign runs both production gates.

The early pilots used Windows build 26200. The reviewed mixed predictive run used build 26300. The recorded CPU identity, oneDNN and PyTorch build information available across the reports, thread counts, evaluator settings, inputs and matched FP32 evidence support this Windows comparison. The five-seed plan binds the current qualified runtime. All nine seed-57 results are available for reuse. The remaining experiments concern four new seeds.
