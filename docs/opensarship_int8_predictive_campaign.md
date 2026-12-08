# OpenSARShip INT8 five-seed predictive campaign

The Windows campaign imports nine reviewed seed-57 results, including the two FP32 baselines. Seeds 58–61 each require two fresh matched baselines, six standalone INT8 evaluations, and one conditional mixed evaluation. This leaves **32 unconditional and up to four mixed evaluations**, or at most 72 validation passes across the two batch schedules. There are four separate mixed admission decisions and at most twelve independent calibration passes. A rejected mixed archive has no validation metrics. [Seed-57 summary](opensarship_int8_seed57_summary.md) · [Frozen protocol](opensarship_compression_protocol.md)

| Selected Strategy A epoch | Seed 57 | 58 | 59 | 60 | 61 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 | 13 | 21 | 11 | 29 | 23 |
| L0 | 20 | 19 | 18 | 21 | 26 |

Preflight resolves the selected checkpoint role, epoch, file size, configuration and artifact hashes for every entry from the fitting registry. It verifies the development manifests, TIFF/XML inventory, identifiers, labels, class counts, and fitting/validation disjointness. It compares all four historical reports with the registered inputs and replays their available metrics. At a fresh output path, preflight reads metadata and hashes file bytes. For an existing campaign, it also verifies completed archives through restricted reload. FP32 checkpoint restoration, TIFF decoding, calibration and new scoring begin only in execution mode.

## Windows PowerShell

Run from the checkout root with the existing Windows CPU virtual environment. Set the following arguments once in the shell. The proposed output directory is fresh.

```powershell
Remove-Item Env:ONEDNN_MAX_CPU_ISA, Env:DNNL_MAX_CPU_ISA -ErrorAction SilentlyContinue
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$py = '.\.venv\Scripts\python.exe'
$module = 'sar_classification.compression.predictive_campaign'
$backup = 'C:/Users/mahdi/sar_experiment_backups'
$mixed = "$backup/opensarship-mixed-int8/seed-0057"
$campaignArgs = @(
  '--snapshot', "$backup/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting",
  '--bundle', 'artifacts/sar_reproduction',
  '--dynamic', "$backup/opensarship-dynamic-int8/seed-0057/attempt-001",
  '--static', 'C:/Users/mahdi/Documents/SAR-static-int8-seed-0057-f18d136-evidence/Windows',
  '--admission', "$mixed/windows-attempt-001",
  '--predictive', "$mixed/windows-predictive-attempt-001",
  '--output', 'artifacts/opensarship-int8-qualification/windows-five-seed-001'
)
& $py -m $module preflight @campaignArgs
```

After independent review, start the campaign in a fresh Python process.

```powershell
& $py -m $module run @campaignArgs
```

To inspect an existing campaign, use the same preflight command. To continue it, use the original arguments, checkout and runtime.

```powershell
& $py -m $module resume @campaignArgs
```

## Execution and evidence

The CLI configures eager deterministic CPU FP32 on oneDNN with four intra-op threads and one inter-op thread. It checks Windows, the uncapped runtime, and both production arithmetic gates before resolving any campaign input or output. The same-host runtime comparison covers the CPU, dispatch capability, actual thread settings, library versions and PyTorch build. Both production gates run on every invocation, including preflight and resume.

Each invocation reuses the materialized fitting and validation tensors across its pending work, checking all per-row tensor fingerprints against the verified seed-57 evidence. Each active seed/architecture restores one FP32 checkpoint. All its candidates bind the same scored FP32 baseline. Static C2, static L0 and mixed L0 independently calibrate once per conversion on the ordered 538 fitting rows, in 16 batches of 32 and a tail of 26. The registered observers and channel-1 preprocessing are fixed. Every scored model uses the 135 validation examples in the same order, with Cargo/Bulk Carrier/Container Ship supports of 25/84/26. The primary schedule is 32, 32, 32, 32, 7. Sensitivity uses 135 singleton batches.

| Task | Required completed evidence |
| --- | --- |
| C2-FP32 and L0-FP32 | Registered checkpoint for that seed and architecture |
| Dynamic Linear, dynamic LSTM, combined dynamic, standalone static | Corresponding FP32 baseline |
| L0 mixed admission | L0-FP32, L0-DYN-LIN, L0-DYN-BOTH and L0-STATIC fitting smoke for that seed and the verified reference archives |
| L0-MIXED validation | Matched L0-FP32 and sealed admission for that seed |

The frozen protocol explicitly sets the mixed size gate at seed 57. Before observing seeds 58–61, the campaign adopted an additional conservative requirement for mixed admission at each new seed, using that seed's inclusive integer ceiling `9 * min(L0-DYN-LIN bytes, L0-STATIC bytes) // 10`. If all mixed archives pass their respective gates, this additional requirement leaves the original protocol's comparison unchanged. The combined dynamic candidate contributes a recurrent smoke prerequisite. Failed required standalone smoke ends the attempt with an execution failure before validation scoring. The mixed archive must pass its own converted-versus-reloaded smoke and size checks for admission. Scoring reopens the admitted bytes, verifies their SHA-256, uses the restricted mixed loader and checks source, calibration and frozen qparams.

| Version 1 artifact | Contents and recovery |
| --- | --- |
| `plan.json` | Immutable seeds, roles and dependencies, checkpoint identities, runtime, configuration and LF-normalized source hashes, fitting and validation identities, schedules and original seed-57 evidence identities. Published before data materialization or experimental execution. |
| `seed-0057.json` | Verified import with the original measurement and matched-baseline identities, retained evidence, exact replayed deltas, and preliminary checks. The archived reports remain the source of their original evidence. |
| `seed-NNNN/TASK/UUID/` | Fresh attempt directory. Conversion publishes the archive here. A caught execution exception leaves a `failure.json`. Process interruption can leave a partial attempt. |
| `seed-NNNN/TASK/completed.json` | Atomic completion marker with canonical SHA-256, attempt ID, seed, task, plan hash, checkpoint hash and dependency seals. Its result binds archive identity, scoring evidence, native coverage, restricted reload and calibration as applicable. Mixed admission has its own marker before scoring. |
| `aggregate.json` and `summary.md` | Machine-readable per-seed results, paired descriptive statistics, per-candidate decisions, predictive preference and a short human-readable summary. Completion seals link the aggregate to verified records. |

An exclusive campaign lock prevents concurrent execution. JSON and archive publication use same-filesystem, no-overwrite operations. Resume verifies the original plan against freshly resolved identities, checks completed records and their dependency seals, hashes archive bytes, and recomputes predictions, metrics, deltas and decisions. For static and mixed archives it verifies the candidate, schema and runtime through the restricted loader and compares source state, calibration and activation qparams with the completion record. It reuses validated metadata within the invocation while rechecking archive identities. A verified completion is reused, including a negative predictive outcome or mixed size rejection. An attempt without a completion marker remains available for inspection and the next invocation uses a fresh UUID. Corrupt records or incompatible plans terminate the command. If the process stopped before the first plan was published, preserve the directory and start with a fresh output path.

## Five-seed decision

The primary decision uses unrounded, within-seed compressed-minus-FP32 changes. Mean macro-F1 and balanced accuracy must each be at least −1 pp. Mean Cargo and Container Ship F1 must each be at least −2 pp. Each minority class may lose at most one true positive **at each seed**. Each archive must be strictly smaller than its paired FP32 checkpoint and pass restricted reload. Mixed also requires admission at every seed. The report gives the mean, sample SD, median and defined observation count for paired deltas on both schedules. Undefined per-class precision deltas retain their missing values.

Only complete five-seed predictive evidence can qualify a candidate. A mixed admission rejection is a terminal outcome for that seed and prevents five-seed mixed qualification. The diagnostic L0-DYN-LSTM retains its scores and criteria but cannot be selected. Among eligible candidates in each architecture, the frozen predictive preference uses smallest mean archive bytes, then highest mean primary macro-F1, lowest mean primary unweighted cross-entropy, and declared candidate order. FP32 is the fallback. The full-campaign preference is withheld while evidence remains outstanding. Deployment selection awaits separate matched latency evidence.

## Independent source review

- Review campaign startup, input resolution, locking and publication in [predictive_campaign.py](../src/sar_classification/compression/predictive_campaign.py), historical reconciliation in [campaign_history.py](../src/sar_classification/compression/campaign_history.py), conversion and admission in [campaign_execution.py](../src/sar_classification/compression/campaign_execution.py), and metric replay and ranking in [campaign_results.py](../src/sar_classification/compression/campaign_results.py). The synthetic integration tests exercise the normal run and resume entry points. [Tests](../tests/test_predictive_campaign.py)
- Verify configuration and checkpoint identities against the [registered study](../configs/opensarship_final_fitting_study.json), the Strategy A single-run and campaign configs referenced by the [completion registry](results/opensarship_final_fitting/records/fitting_completion_manifest.json), the [checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py) and [input resolver](../src/sar_classification/compression/static_pilot_inputs.py).
- Follow the existing converters, restricted loaders, arithmetic oracles and smoke procedures from the [dynamic](opensarship_dynamic_int8_pilot_results.md), [static](opensarship_static_int8_pilot.md) and [mixed](opensarship_mixed_int8_admission.md) implementation records. Check the [corrected scorer](../src/sar_classification/training/corrected_experiment.py), [statistics](../src/sar_classification/analysis/statistics.py), [atomic publication](../src/sar_classification/final_fitting_completion.py), [campaign lock](../src/sar_classification/_campaign_lock.py) and [CI selection](../scripts/ci_cpu_regression.py).
