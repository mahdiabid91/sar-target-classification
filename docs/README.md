# Documentation index

This folder holds the protocols, execution records and results of the
OpenSARShip studies. Most documents are frozen evidence and are preserved
exactly as they were written, so they keep the machine-specific paths and
archive references of their time. Read [PRESERVATION.md](../PRESERVATION.md)
before changing anything here. For installation and a summary of the results,
start with the [top-level README](../README.md).

Documents marked **(hash-locked)** are checked by the project's verification
code, so they must not be edited at all.

## Start here

- [Scientific synthesis](opensarship_scientific_synthesis.md): how the studies
  fit together, with unified comparison tables.
- [Reproduction results](opensarship_reproduction_results.md): the headline
  comparison of historical and reproduced runs, and the scientific
  limitations.
- [CPU inference interface](inference.md): the `sar-predict` command, the
  model bundle format, the input contract and the research limitations.
- [Licence scope and attribution](../NOTICE) and
  [citation metadata](../CITATION.cff).

## Reproduction of the historical experiments

How the published CNN and CNN-LSTM experiments were recovered and reproduced.

- [Reproduction protocol](reproduction_protocol.md): split membership,
  manifests and the rules for the reproduction.
- [Label reconstruction](opensarship_labels.md): XML-derived labels and
  dataset verification.
- [Preprocessing](preprocessing.md): the historical transforms and the exact
  numerical validation.
- [CNN architecture](cnn_architecture.md) and
  [CNN-LSTM architecture](cnn_lstm_architecture.md).
- [CNN training protocol](training_protocol.md),
  [CNN-LSTM training](cnn_lstm_training_protocol.md) and
  [CNN-LSTM evaluation](cnn_lstm_evaluation_protocol.md).
- [CNN-LSTM historical reference](cnn_lstm_historical_reference.md): the
  recovered original results.
- [CNN reproduction results](cnn_reproduction_results.md) and
  [offline analysis](opensarship_offline_analysis.md): how the comparison is
  regenerated from saved outputs.

## Research methodology

The corrected protocol and the studies built on it.

- [Corrected protocol](corrected_protocol.md): independent recurrent state,
  complete batches and validation-controlled fitting.
- [Corrected ablation protocol](corrected_ablation_protocol.md) and
  [ablation results](opensarship_ablation_results.md).
- [Corrected pilot protocol](corrected_pilot_protocol.md): real-data GPU
  pilots.
- [Model selection](opensarship_model_selection.md), its
  [protocol](opensarship_model_selection_protocol.md),
  [screening results](opensarship_screening_results.md) and
  [final results](opensarship_model_selection_results.md).
- [Fixed-budget fitting](fixed_budget_fitting.md).
- [Final fitting protocol](opensarship_final_fitting_protocol.md),
  [results](opensarship_final_fitting_results.md),
  [offline analysis](opensarship_final_fitting_analysis.md) and
  [final evaluation](opensarship_final_evaluation.md).

## Compression

Structured pruning and post-training quantization.

- [Compression protocol](opensarship_compression_protocol.md)
  **(hash-locked)**: feasibility and the experimental design.
- Structured pruning: [protocol](opensarship_structured_pruning_protocol.md)
  **(hash-locked)**, [execution](opensarship_pruning_execution.md) and
  [results](opensarship_structured_pruning_results.md).
- Class-aware pruning:
  [protocol](opensarship_class_aware_pruning_protocol.md) **(hash-locked)**,
  [execution](opensarship_class_aware_pruning_execution.md) and
  [results](opensarship_class_aware_pruning_results.md).
- Static INT8: [qualification](opensarship_static_int8_qualification.md)
  **(hash-locked)**, [pilot](opensarship_static_int8_pilot.md) and
  [pilot results](opensarship_static_int8_pilot_results.md).
- Dynamic INT8: [DGX qualification](opensarship_dynamic_int8_dgx_qualification.md),
  [pilot results](opensarship_dynamic_int8_pilot_results.md) and
  [seed-57 summary](opensarship_int8_seed57_summary.md).
- INT8 predictive qualification:
  [five-seed campaign](opensarship_int8_predictive_campaign.md) and
  [results](opensarship_int8_five_seed_results.md).
- Mixed INT8 (L0-MIXED): [implementation](opensarship_mixed_int8_implementation.md),
  [admission](opensarship_mixed_int8_admission.md),
  [predictive evaluation](opensarship_mixed_int8_predictive.md) and
  [results](opensarship_mixed_int8_results.md).
- Combined pruning and dynamic INT8:
  [protocol](opensarship_combined_compression_protocol.md) **(hash-locked)**,
  [execution](opensarship_combined_compression_execution.md) and
  [results](opensarship_combined_compression_results.md).

## Efficiency

CPU and GPU benchmarks and the deployment selections.

- INT8 CPU benchmark: [campaign](opensarship_int8_benchmark_campaign.md),
  [results](opensarship_int8_benchmark_results.md) and
  [Linux power verification](opensarship_linux_benchmark.md).
- Definitive efficiency study:
  [protocol](opensarship_definitive_efficiency_protocol.md)
  **(hash-locked)**,
  [combined selections](opensarship_definitive_efficiency_results.md),
  [DGX execution](opensarship_definitive_efficiency_execution.md) and
  [DGX results](opensarship_definitive_efficiency_dgx_results.md),
  [Windows execution](opensarship_definitive_efficiency_windows_execution.md)
  and [Windows results](opensarship_definitive_efficiency_windows_results.md).

## Operational runbooks

How the campaigns were run. Their commands and paths reflect the author's
environments and need adapting.

- [DGX setup](dgx_setup.md): packaging the data bundle and the container
  launcher.
- [CNN campaign](cnn_campaign.md), [CNN-LSTM campaign](cnn_lstm_campaign.md)
  and [CNN-LSTM DGX validation](cnn_lstm_dgx_validation.md).
- [Corrected campaigns](corrected_campaign.md).
- [Final fitting execution](opensarship_final_fitting_execution.md) and
  [completion](opensarship_final_fitting_completion.md).

## Machine-readable results and records

Result tables, figures and provenance records are in
[results/](results/). They are frozen and the verification code reads many of
them.

| Folder | Contents |
| --- | --- |
| [results/opensarship_comparison/](results/opensarship_comparison/) | Historical versus reproduced runs |
| [results/opensarship_cnn/](results/opensarship_cnn/) | CNN-only reproduction statistics |
| [results/opensarship_ablation/](results/opensarship_ablation/) | Controlled ablation |
| [results/opensarship_model_selection/](results/opensarship_model_selection/) | Screening and confirmation |
| [results/opensarship_final_fitting/](results/opensarship_final_fitting/) | Final fitting and test evaluation |
| [results/opensarship_scientific_synthesis/](results/opensarship_scientific_synthesis/) | Cross-study tables and figures |
| [results/opensarship_structured_pruning/](results/opensarship_structured_pruning/), [results/opensarship_class_aware_pruning/](results/opensarship_class_aware_pruning/), [results/opensarship_combined_compression/](results/opensarship_combined_compression/) | Compression studies |
| [results/opensarship_definitive_efficiency/](results/opensarship_definitive_efficiency/) | DGX, Windows and consolidated efficiency |

Other records: [reference/](reference/) (historical reference data),
[opensarship_verification.json](opensarship_verification.json),
[preprocessing_verification.json](preprocessing_verification.json) and
[historical_manifest_inventory.json](historical_manifest_inventory.json).
