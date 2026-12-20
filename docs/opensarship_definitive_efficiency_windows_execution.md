# OpenSARShip definitive efficiency execution (Windows)

This runbook executes the Windows campaign of the frozen definitive efficiency protocol (Revision 3, LF SHA-256 `2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0`). It covers five variants: C2-FP32, C2-DYN-LIN, C2-P25-W, L0-FP32 and L0-DYN-LIN. These run on the registered Windows laptop for seeds 57–61, with 1 and 4 intra-op threads, one inter-op thread and affinity to logical CPUs 0, 2, 4 and 6. It also covers the sealed L0 branch decision and the conditional L0 rerun.

Task 9.2.5d implemented and qualified this path with synthetic records only. Task 9.2.5e then executed it on the registered laptop, and the definitive campaign is complete and verified offline. See [Completed Windows campaign](#completed-windows-campaign) and the [Windows results](opensarship_definitive_efficiency_windows_results.md). [Frozen protocol](opensarship_definitive_efficiency_protocol.md) · [DGX runbook](opensarship_definitive_efficiency_execution.md)

| Component | Role |
| --- | --- |
| [efficiency_windows_campaign.py](../src/sar_classification/compression/efficiency_windows_campaign.py) | CLI and orchestrator: preflight, self-check, plan, admission, pilot, authorization, continuation, the branch decision, the L0 rerun, backups, status, aggregation and verification |
| [efficiency_worker.py](../src/sar_classification/compression/efficiency_worker.py) `--platform windows` | Worker entry. Pins CPUs 0, 2, 4, 6 before importing PyTorch, then exits with a categorized status (3 runtime contract, 4 self-check, 5 source identity, 6 oracle). |
| [efficiency_windows_execution.py](../src/sar_classification/compression/efficiency_windows_execution.py) | Worker bodies for oracle probes, admission, W-MO and W-E2E timing triplets and pairs, and memory phases M0–M4 with the working-set sampler (nominal 1 ms interval) |
| [efficiency_windows_aggregate.py](../src/sar_classification/compression/efficiency_windows_aggregate.py) | Record validation, admission seal, sentinel, branch decision, aggregation, selections and offline verification |
| [efficiency_windows_import.py](../src/sar_classification/compression/efficiency_windows_import.py) | Import conditions 1–7, the schema-3 reader and the detached `04ad82e` worktree verify |
| [efficiency_windows_authorization.py](../src/sar_classification/compression/efficiency_windows_authorization.py) | Pre-launch rows, pilot review, capacity, authorization record and CSV-inventoried copy backups |
| [efficiency_windows_matrix.py](../src/sar_classification/compression/efficiency_windows_matrix.py), [efficiency_windows_runtime.py](../src/sar_classification/compression/efficiency_windows_runtime.py), [efficiency_windows_sources.py](../src/sar_classification/compression/efficiency_windows_sources.py), [efficiency_windows_admission.py](../src/sar_classification/compression/efficiency_windows_admission.py) | Frozen Windows matrix, order and budget; the four-class runtime contract; metadata-only registry; admission outcomes |

The registered inputs are the CLI defaults. Each can be overridden with `--<name>`.

| Input | Path |
| --- | --- |
| `--fitting` | `%USERPROFILE%\sar_experiment_backups\opensarship-final-fitting\evaluated-snapshot\opensarship-final-fitting` |
| `--class-aware` | `%USERPROFILE%\sar_experiment_backups\opensarship-class-aware-pruning` |
| `--bundle` | `artifacts\sar_reproduction` |
| `--predictive-backup`, `--predictive-inventory` | `%USERPROFILE%\sar_experiment_backups\opensarship-int8-qualification\windows-five-seed-001` and `…\windows-five-seed-001-sha256.csv` |
| `--predictive-original` | `artifacts\opensarship-int8-qualification\windows-five-seed-001` |
| `--dynamic` | `%USERPROFILE%\sar_experiment_backups\opensarship-dynamic-int8\seed-0057\attempt-001` |
| `--combined` | `%USERPROFILE%\sar_experiment_backups\opensarship-combined-compression\windows-five-seed-001-final` |
| `--historical`, `--historical-inventory` | `%USERPROFILE%\sar_experiment_backups\opensarship-int8-benchmark\windows-five-seed-001` and `…\windows-five-seed-001-sha256.csv` |
| `--benchmark-plan-copy` | `artifacts\opensarship-int8-benchmark\windows-five-seed-001\benchmark-plan.json` |
| Campaign root | `artifacts\opensarship-efficiency\windows-001` |
| Backup parent | `%USERPROFILE%\sar_experiment_backups\opensarship-efficiency` |

Two kinds of historical input are kept apart:

- **Mandatory runtime and registry provenance.** This is the pinned schema-3 benchmark plan, file SHA-256 `acbccb9c…`. It defines the runtime contract and the historical loader records. It is read from the historical timing root when that copy verifies. Otherwise it is read from the separate byte-identical `--benchmark-plan-copy`, which is accepted only on the same pinned SHA-256. No contract value is ever taken from the observed host. If neither copy verifies, every command stops with `RuntimeContractError` for review.
- **Optional historical timing evidence.** This is the 240 worker records, the journal, `benchmark.json` and the inventory. Losing it never blocks the campaign. It makes the affected import conditions fail or become `not_evaluated`, and it selects the full L0 rerun.

All commands run in PowerShell from the repository root. Set up the shell once:

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = (Resolve-Path src).Path
$cli = 'sar_classification.compression.efficiency_windows_campaign'
$operator = '<operator name>'
$backups = Join-Path $env:USERPROFILE 'sar_experiment_backups\opensarship-efficiency'
```

## 1. Revision, interpreter and runtime checks

```powershell
git status --porcelain            # must print nothing
$rev = (git rev-parse HEAD).Trim() # must equal the independently reviewed commit
& $py -c "import sys, torch; print(sys.version); print(torch.__version__, torch.backends.quantized.engine)"
powercfg /getactivescheme          # Balanced, 381b4222-f694-41f0-9685-ff5bb260df2e
(Get-CimInstance -ClassName BatteryStatus -Namespace root/wmi).PowerOnline   # True (AC)
```

Close other applications. The orchestrator samples idle CPU before every charge and every worker launch, and requires an idle fraction of at least 0.9.

## 2. Metadata-only preflight

```powershell
& $py -m $cli preflight
& $py -m $cli preflight --import-conditions --reviewed-revision $rev
```

`preflight` is read-only and launches no worker. It resolves every registered source metadata-only, checks the registry, the frozen budget and the host fields of the runtime contract, and checks C2-FP32 agreement across campaigns. With `--import-conditions` it also evaluates L0 import conditions 1, 2, 4 and 5 from the historical schema-3 archive. Condition 1 includes the original schema-3 `verify`, run offline from a temporary detached worktree of `04ad82e`. Condition 3 is decided only by the oracle probes of the deciding invocation. The output is informative: the binding decision is made later, in the sealed `l0-branch-decision.json`. The output field `contract_source` records which verified copy of the pinned benchmark plan supplied the runtime contract. The plan records it too.

## 3. Plan publication

```powershell
& $py -m $cli self-check --operator $operator --reviewed-revision $rev
& $py -m $cli plan --operator $operator --reviewed-revision $rev
```

`self-check` is a charged invocation. It launches the two disposable synthetic oracle probes, at 1 and 4 threads, and nothing else. `plan` is charged too: it runs its own two probes, then publishes `plan.json`. The plan binds the registry, the runtime contract, the frozen budget and order, the whole conditional L0 branch (both branches, the rerun matrix and ceilings, the sentinel) and the import conditions evaluated before the plan. No registered checkpoint is restored before `plan`.

## 4. Admission

```powershell
& $py -m $cli admit --operator $operator
& $py -m $cli status
```

Admission runs 50 workers (25 model-seeds × 1 and 4 threads), each scoring both the primary and the singleton schedule. It then seals `admission.json`, which records exact rows with the seed-57 DYN exception, cross-campaign C2-FP32 agreement, the descriptive singleton comparison and the four failure classes. A hard failure at 4 threads stops the campaign before timing. A 1-thread failure is configuration-specific: it leaves the affected 1-thread profiles undecided. If the process stops between the last admission worker and the seal, rerun `admit`. It reseals from the completed records without charging anything.

## 5. Seed-57 pilot and operational status

```powershell
& $py -m $cli pilot --operator $operator
& $py -m $cli status
& $py -m $cli verify --pilot
```

The pilot is seed 57: 12 timing blocks (36 workers), 60 memory workers and their 4 memory-group probes.

## 6. STOP: independent review and continuation authorization

**Stop here.** The operator hands the root to an independent reviewer. The reviewer must not be the operator. They review `status`, `verify --pilot` and the pilot review the authorization command prints, then authorize:

```powershell
& $py -m $cli authorize --reviewer '<reviewer name>' --available-hours <hours> --backup-parent $backups --attest-no-comparison
```

The attestation states that the reviewer did not compare candidate efficiency before authorizing. `authorize` launches nothing. It refuses if the operational review, the capacity check (hours and disk) or the pre-launch history fails.

## 7. Immutable pilot backup and verification

```powershell
$made = & $py -m $cli backup --kind pilot --parent $backups | ConvertFrom-Json
$made.transfer_sha256
$pilotCopy = $made.backup
& $py -m $cli verify-backup --backup $pilotCopy --transfer-sha256 $made.transfer_sha256 --pilot
```

The backup copies `windows-001` to `<backup parent>\<UTC stamp>\windows-001` and writes `windows-001-sha256.csv` (Path, Bytes, SHA256). The transfer digest is the SHA-256 of that CSV. `verify-backup` checks every member against the inventory and runs the full offline verification on the copy. Record the transfer digest outside the campaign root.

## 8. Definitive continuation, including the mechanical L0 branch

```powershell
& $py -m $cli continue --operator $operator --pilot-backup-transfer-sha256 <pilot transfer sha256>
& $py -m $cli status
```

Every admission worker checks AC power and the fixed power scheme immediately before and after each of its two schedules. Every memory worker does the same immediately before M0 and after the workload, once M4 has been read. These checks sit outside every phase boundary. A change is a technical failure under the existing retry caps. Offline verification requires both power rows in every record. It also requires that each memory worker's group probe is a passed probe of the same invocation, charged before the worker, for the same plan, group, threads and runtime record.

`continue` first audits the pilot copy against its receipt. It then runs the remaining seeds in the frozen order: for each seed, its 12 C2 blocks, then its 60 memory workers. Next it seals `l0-branch-decision.json`: conditions 1–7, the 36 exact sentinel comparisons and the branch. The branch is mechanical:

- **import**: every condition holds and the sentinel passes. No L0 timing worker runs.
- **rerun**: a reuse-only failure. That covers missing or corrupt historical evidence (the timing root, its inventory or any worker record), an identity or settings difference, a timed-path change, any `not_evaluated` comparison and a sentinel failure. The full 60-pair L0 rerun follows in the historical pair order. Partial reruns are not permitted.

The sentinel uses only historical records that verify. A record must match its inventory row and its journal digest, and the journal must match its pinned SHA-256. A comparison that needs an unverified record is `not_evaluated`, with the reason and no historical value. Comparisons that need only verified records are still evaluated.

Before every charged invocation, the campaign rebuilds an existing branch decision completely:

- the historical evidence identity, including the inventory digest and every missing, extra or differing file;
- conditions 1 (integrity), 2, 4 and 5, from the repository;
- the 36 sentinel comparisons;
- the original schema-3 `verify`, which is rerun and must reproduce its status, revision and return code.

A decision that verifies only with limitations blocks the invocation pending review. This happens, for example, when the historical evidence verified at decision time and no longer verifies.

If historical evidence is lost after the decision is sealed:

- **Live continuation stays blocked** until review.
- **Verification names what is unavailable.** The `decision_verification.historical_evidence` field lists every missing, extra or differing file, or the inventory error. The historical identity, conditions 1, 2, 4 and 5 and the sentinel are listed as limitations, verified only as recorded, never as reproduced.
- **Under the import branch, no imported L0 timing result is produced.** Imported timing is computed only from the original records, so `aggregate` and `verify` stop with "Imported L0 timing cannot be reproduced", and nothing is reconstructed or substituted.

A malformed inventory, or a historical-root benchmark plan that does not match its pinned SHA-256, counts as unavailable historical evidence. That is a reuse-only failure selecting the rerun. The root plan's fields are read only after it matches its pin. Condition 3 remains fatal.
- **blocked**: a condition 3 (current runtime) failure is fatal. It cannot be repaired by a rerun.

## 9. Interruption and resume

Every charge is sealed before its worker launches. After an interruption (Ctrl+C, power loss or reboot), rerun the same command:

```powershell
& $py -m $cli status
& $py -m $cli <admit|pilot|continue …same arguments…>
```

On resume, the orchestrator seals interrupted attempts as technical failures and retries them within the caps: 1 per block, pair or memory cell; 6 blocks, 6 L0 pairs and 30 memory workers in total; 3 admission launches per model-seed. Each resumed invocation runs its own two oracle probes, and a fresh group probe precedes any memory worker. The orchestrator stops as `Blocked` on an oracle, runtime-contract, self-check or source-identity failure, and as `Incomplete` when a unit exhausts its retries. Neither state can be resumed into measurement. Report it for review instead. The invocation cap is 24.

## 10. Aggregation, offline verification and definitive backup

```powershell
& $py -m $cli aggregate
& $py -m $cli verify
$final = & $py -m $cli backup --kind definitive --parent $backups | ConvertFrom-Json
& $py -m $cli verify-backup --backup $final.backup --transfer-sha256 $final.transfer_sha256
```

`verify` and `verify-backup` recompute everything from the raw records. They also rebuild the branch decision completely, as before a charged invocation, and the definitive backup does the same in place. Pass `--no-condition-recompute` only where the repository is unavailable. The recorded conditions and the recorded schema-3 outcome are then not recomputed. The output field `decision_verification` names each part that was rebuilt and lists every limitation; `complete` is `false` whenever anything was taken as recorded. The results report four Windows runtime profiles per architecture plus storage, and the direct C2-P25-W versus C2-DYN-LIN comparison. Memory decisions use the observation-phase peak working set. Under the import branch, L0 timing (imported historical pairs) and L0 memory (fresh isolated workers) are labelled as separate campaigns. No ratio is formed across them.

## Frozen Windows budget

| Quantity | Planned | Ceiling with retries |
| --- | ---: | ---: |
| Admission workers / launches | 50 | 75 (3 per model-seed) |
| C2 timing blocks / workers | 60 / 180 | 66 / 198 |
| Timed batches | 54,000 | 59,400 |
| Timing warm-up batches | 10,800 | 11,880 |
| Memory workers (warm-up + observed batches) | 300 (6,000 + 6,000) | 330 (6,600 + 6,600) |
| Admission forward batches | 7,000 | 10,500 |
| All Windows model forward batches | 83,800 | 94,980 |
| L0 rerun (only on a reuse-only failure) | 120 workers, 36,000 timed + 7,200 warm-up | 39,600 + 7,920 (47,520) |
| Oracle probes | 2 per invocation + 20 group probes | 48 + 43 = 91 |
| In-worker oracle checks | — | 405 |
| Orchestrating invocations | — | 24 |

## Local qualification (synthetic, before review)

These commands reproduce the Task 9.2.5d qualification. They run no registered model and no real worker. Use fresh pytest directories outside the repository.

```powershell
$tmp = Join-Path $env:TEMP 'sar-windows-qualification'
& $py -m ruff check src tests
& $py -m ruff format --check src tests
& $py -m pytest -q -p no:cacheprovider --basetemp "$tmp\focused" tests/test_efficiency_windows_campaign.py tests/test_efficiency_windows_execution.py tests/test_efficiency_windows_units.py
$env:SAR_WINDOWS_FULL_FLOWS = '1'   # both L0 branches end to end, about 25 minutes
& $py -m pytest -q -p no:cacheprovider --basetemp "$tmp\full" tests/test_efficiency_windows_campaign.py
Remove-Item Env:SAR_WINDOWS_FULL_FLOWS
& $py -m scripts.ci_cpu_regression --basetemp "$tmp\regression"
```

The guarded metadata-only tests in `tests/test_efficiency_windows_units.py` resolve the registered inputs above under model-construction, forward and `torch.load` guards. Set `SAR_WINDOWS_SOURCE_PATHS` to a JSON file that maps every input name (`fitting`, `class_aware`, `bundle`, `predictive_backup`, `predictive_inventory`, `predictive_original`, `dynamic`, `combined`, `historical`, `historical_inventory`, `benchmark_plan_copy`) to its absolute path.

Measurement notes:

- **Timed path.** The timer receives the historical timed callable directly, with no wrapper. The frozen protocol requires a final-logit check, which uses the timer's opt-in `final_output`. That keeps only the last timed output, stored after its duration is read, and the check runs outside the timer. The default timer loop, used by schema 3 and the DGX campaign, is unchanged. Condition 5 projects the opt-in branch out and also compares the timed callable with the historical worker's.
- **Memory sampler.** Its nominal interval is 1 ms, implemented with `time.sleep`; no 1 ms resolution is guaranteed. The measured interval was about 1.6–1.7 ms during ordinary operation and PyTorch forward passes, and coarser (about 18 ms) during Python-heavy sections.

## Completed Windows campaign

The definitive campaign ran from the independently reviewed clean revision `7bf2a40af48570435f498f68c95d59f31275a6ad` on December 19 and 20, 2026. All 410 required units completed (50 admission workers, 60 timing blocks and 300 memory workers) in seven orchestrating invocations. The sealed L0 branch decision selected **import**: all 36 drift-sentinel comparisons passed, so the 60 historical L0 matched pairs were imported and no L0 timing worker ran. The L0 memory workers (100) were measured fresh. One admission launch (C2-FP32, seed 59, 1 thread) was interrupted and re-run once. No timing block, memory worker or L0 pair needed a retry. The continuation after the pilot ran as two `continue` invocations.

| Evidence | Identity |
| --- | --- |
| Definitive backup | `20261220T141840Z`, transfer inventory SHA-256 `1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37` (2,490 members) |
| Pilot backup | `20261219T142742Z`, transfer inventory SHA-256 `b63b71fa7225641231ad73c3a5e9b9091c233887269bc6a6e6581ce749cb8ccf` (746 members) |
| Sealed aggregate | canonical SHA-256 `b394332519e8d13f99cef10451f1eb1686876d66ce7df1e3da9ceb868f7a6f88` |
| Plan | canonical SHA-256 `359f47d45ac86603e56e1f8946fdce8c9d09eb4e30829de3ca5411ee28bff6dc` |

### Offline verification

Run from a clean checkout of the reviewed revision. The command reads the transfer inventory, checks every member, replays the evidence and rebuilds the branch decision. It runs no model inference.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$parent = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-efficiency'
& .venv/Scripts/python.exe -m sar_classification.compression.efficiency_windows_campaign verify-backup `
  --backup (Join-Path $parent '20261220T141840Z') `
  --transfer-sha256 1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37
```

It exited with status 0, reported 410 of 410 units, and the stored aggregate equalled the recomputed aggregate. The decision verification was complete with no limitations. The pilot backup verifies with the same command plus `--pilot` (122 units, `incomplete` by design).

### Publication

The published tables are derived from the verified backup and the historical evidence by [opensarship_efficiency_windows_results.py](../scripts/opensarship_efficiency_windows_results.py). [opensarship_efficiency_consolidated_results.py](../scripts/opensarship_efficiency_consolidated_results.py) derives the consolidated tables and figures from the committed tables only, and [verify_efficiency_publication.py](../scripts/verify_efficiency_publication.py) recomputes the published values independently from the raw records using the standard library. The commands are in [Machine-readable results and regeneration](opensarship_definitive_efficiency_windows_results.md#machine-readable-results-and-regeneration).
