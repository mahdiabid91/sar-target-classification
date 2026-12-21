# Documentation index

This folder holds the protocols, execution records and results of the
OpenSARShip studies, organized below by research purpose. For installation, a
summary of the findings and a quick start, begin with the
[top-level README](../README.md).

## How the documents are classified

| Kind | What it is | How to read it |
| --- | --- | --- |
| **Current results and guides** | The documents that state the repository's conclusions, and the guides to use it. | Read these first. Each result states the partition (validation or test), seeds and measurement boundary it rests on. |
| **Frozen protocols and execution records** | The design of each study, frozen before execution, and the record of how it was run. | Evidence of method. Documents marked **(hash-locked)** are checked by the project's verification code and must not be edited at all. |
| **Historical evidence and earlier reports** | Recovered original results, reports from earlier stages and preliminary seed-57 studies that later five-seed studies completed. | Evidence of the path taken. Use the current results for conclusions. |
| **Operational runbooks** | How the campaigns were run on the author's machines. | Commands and paths reflect those environments and need adapting. |

Most documents are preserved exactly as they were written, so they keep the
machine-specific paths and archive references of their time. Read
[PRESERVATION.md](../PRESERVATION.md) before changing anything here.

## Introductory material

- [Scientific synthesis](opensarship_scientific_synthesis.md): how the studies
  fit together, with unified comparison tables.
- [Reproduction results](opensarship_reproduction_results.md): the headline
  comparison of historical and reproduced runs, and the scientific
  limitations.
- [CPU inference interface](inference.md): the `sar-predict` command, the
  model bundle format, the input contract and the research limitations.
- [Licence scope and attribution](../NOTICE), [citation metadata](../CITATION.cff)
  and the [preservation policy](../PRESERVATION.md).

### Current results at a glance

| Study | Evidence it rests on | Results | Machine-readable records |
| --- | --- | --- | --- |
| Reproduction of the 2024 experiments | Test, 15 historical and 15 new runs per architecture | [Reproduction results](opensarship_reproduction_results.md) | [results/opensarship_comparison/](results/opensarship_comparison/) |
| Controlled ablation | Validation, 3 seeds | [Ablation results](opensarship_ablation_results.md) | [results/opensarship_ablation/](results/opensarship_ablation/) |
| Architecture and objective selection | Validation, seeds 45–49 | [Model selection results](opensarship_model_selection_results.md) | [results/opensarship_model_selection/](results/opensarship_model_selection/) |
| Final fitting | Validation selection and test scoring, 5 seeds | [Final fitting results](opensarship_final_fitting_results.md) | [results/opensarship_final_fitting/](results/opensarship_final_fitting/) |
| Quantization | Validation, 5 seeds, then CPU benchmarks | [Five-seed results](opensarship_int8_five_seed_results.md), [CPU benchmark](opensarship_int8_benchmark_results.md) | |
| Structured pruning | Validation, 5 seeds | [Original](opensarship_structured_pruning_results.md), [class-aware](opensarship_class_aware_pruning_results.md) | [results/opensarship_structured_pruning/](results/opensarship_structured_pruning/), [results/opensarship_class_aware_pruning/](results/opensarship_class_aware_pruning/) |
| Combined pruning and INT8 | Validation, 5 seeds | [Combined results](opensarship_combined_compression_results.md) | [results/opensarship_combined_compression/](results/opensarship_combined_compression/) |
| Hardware-specific efficiency | Timing and memory on Windows CPU and DGX Spark, 5 seeds | [Combined selections](opensarship_definitive_efficiency_results.md) | [results/opensarship_definitive_efficiency/](results/opensarship_definitive_efficiency/) |

## Methodology

### Reproducing the historical experiments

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
- [Offline analysis](opensarship_offline_analysis.md): how the comparison is
  regenerated from saved outputs.

### The corrected protocol and the studies built on it

- [Corrected protocol](corrected_protocol.md): independent recurrent state,
  complete batches and validation-controlled fitting.
- Ablation: [protocol](corrected_ablation_protocol.md) and
  [results](opensarship_ablation_results.md).
- [Corrected pilot protocol](corrected_pilot_protocol.md): real-data GPU
  pilots.
- Model selection: [overview and offline analysis](opensarship_model_selection.md),
  [protocol](opensarship_model_selection_protocol.md),
  [screening results](opensarship_screening_results.md) and
  [final results](opensarship_model_selection_results.md).
- [Fixed-budget fitting](fixed_budget_fitting.md).
- Final fitting: [protocol](opensarship_final_fitting_protocol.md),
  [results](opensarship_final_fitting_results.md),
  [offline analysis](opensarship_final_fitting_analysis.md) and
  [final evaluation](opensarship_final_evaluation.md).

## Compression studies

Structured pruning and post-training quantization. All of them qualify
candidates on validation data only.

- [Compression protocol](opensarship_compression_protocol.md)
  **(hash-locked)**: feasibility and the experimental design.
- INT8 predictive qualification:
  [five-seed campaign](opensarship_int8_predictive_campaign.md) and
  [results](opensarship_int8_five_seed_results.md).
- Structured pruning (original campaign):
  [protocol](opensarship_structured_pruning_protocol.md) **(hash-locked)**,
  [execution](opensarship_pruning_execution.md) and
  [results](opensarship_structured_pruning_results.md).
- Class-aware pruning (the definitive pruning selection):
  [protocol](opensarship_class_aware_pruning_protocol.md) **(hash-locked)**,
  [execution](opensarship_class_aware_pruning_execution.md) and
  [results](opensarship_class_aware_pruning_results.md).
- Combined pruning and dynamic INT8:
  [protocol](opensarship_combined_compression_protocol.md) **(hash-locked)**,
  [execution](opensarship_combined_compression_execution.md) and
  [results](opensarship_combined_compression_results.md).

## Deployment-efficiency studies

CPU and GPU benchmarks and the deployment selections. Every ratio compares a
candidate with its own reference on its own platform. No ratio is formed across
platforms.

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

## Inference and model bundles

- [CPU inference interface](inference.md): installation, the smoke test, bundle
  verification, the input contract and limitations.
- [Model bundles](model_bundles.md): the three trained bundles and the
  original split manifests of [release v0.1.0](https://github.com/mahdiabid91/sar-target-classification/releases/tag/v0.1.0), distributed
  separately from the repository, with their digests, verification commands
  and licence scope. The
  [top-level README](../README.md#trained-model-bundles-and-split-manifests)
  summarizes their results.

## Historical evidence and earlier reports

Recovered original results, earlier reports and preliminary quantization
records. They show the path taken. Where a preliminary seed-57 record was
completed by a later five-seed study, cite the five-seed result.

- [CNN-LSTM historical reference](cnn_lstm_historical_reference.md): the
  recovered original results.
- [CNN reproduction results](cnn_reproduction_results.md): the earlier
  CNN-only report. The four-way comparison is in the
  [reproduction results](opensarship_reproduction_results.md).
- Preliminary quantization records (seed 57 and platform qualification), completed by the five-seed results:
  - Static INT8: [qualification](opensarship_static_int8_qualification.md)
    **(hash-locked)**, [pilot](opensarship_static_int8_pilot.md) and
    [pilot results](opensarship_static_int8_pilot_results.md).
  - Dynamic INT8: [DGX qualification](opensarship_dynamic_int8_dgx_qualification.md),
    [pilot results](opensarship_dynamic_int8_pilot_results.md) and
    [seed-57 summary](opensarship_int8_seed57_summary.md).
  - Mixed INT8 (L0-MIXED): [implementation](opensarship_mixed_int8_implementation.md),
    [admission](opensarship_mixed_int8_admission.md),
    [predictive evaluation](opensarship_mixed_int8_predictive.md) and
    [results](opensarship_mixed_int8_results.md).
- [Reference data](reference/): the schema-v2 historical results and the
  model-selection complexity reference.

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
- Compression and efficiency execution records, linked in their sections above:
  [pruning](opensarship_pruning_execution.md),
  [class-aware pruning](opensarship_class_aware_pruning_execution.md),
  [combined compression](opensarship_combined_compression_execution.md),
  [DGX efficiency](opensarship_definitive_efficiency_execution.md) and
  [Windows efficiency](opensarship_definitive_efficiency_windows_execution.md).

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
[preprocessing_verification.json](preprocessing_verification.json),
[preprocessing_preflight.json](preprocessing_preflight.json),
[preprocessing_preflight_historical_crop.json](preprocessing_preflight_historical_crop.json)
and [historical_manifest_inventory.json](historical_manifest_inventory.json).
