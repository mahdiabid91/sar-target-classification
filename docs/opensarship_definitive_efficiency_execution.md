# OpenSARShip definitive efficiency execution (DGX)

This runbook executes the DGX campaign of the frozen definitive efficiency protocol (Revision 3, LF SHA-256 `2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0`). It measures C2-FP32, C2-P25-W and L0-FP32 on NVIDIA GB10 (`cuda:0`) for seeds 57–61 in the registered image. The DGX campaign is complete and verified offline. [Completed DGX campaign](#completed-dgx-campaign) · [DGX results](opensarship_definitive_efficiency_dgx_results.md). The Windows campaign, including Windows memory, the historical L0 import and the drift sentinel, is complete and verified offline. [Windows runbook](opensarship_definitive_efficiency_windows_execution.md) · [Windows results](opensarship_definitive_efficiency_windows_results.md) · [Combined results](opensarship_definitive_efficiency_results.md). [Frozen protocol](opensarship_definitive_efficiency_protocol.md) · [DGX launcher](../scripts/dgx_run.sh)

## Status and prerequisites

Task 9.2.5b implemented the schema-4 DGX path and qualified it locally on Windows. Before the campaign, the CUDA worker paths had been exercised only with injected fakes and synthetic records. The DGX campaign has since completed under this runbook (see [Completed DGX campaign](#completed-dgx-campaign)). These steps were completed in order before any real measurement:

1. An independent review of the implementation, ending in a clean reviewed commit.
2. A DGX qualification run of `preflight` and the synthetic CUDA timer `self-check` in a disposable qualification root (see below).
3. A separate written authorization for real execution.

No command in this runbook restores a registered checkpoint before `plan`. `preflight` reads only metadata and the sealed archives' inventories. `self-check` runs a synthetic FP32 workload. Admission is the first command that scores validation images.

| Component | Role |
| --- | --- |
| [efficiency_campaign.py](../src/sar_classification/compression/efficiency_campaign.py) | CLI and orchestrator. Covers preflight, plan, admission, pilot, authorization, continuation, backups, status, aggregation and verification. The orchestrator never initializes CUDA. |
| [efficiency_worker.py](../src/sar_classification/compression/efficiency_worker.py) | Standard-library worker entry. Pins the selected cores before importing PyTorch and exits with a categorized status. |
| [efficiency_execution.py](../src/sar_classification/compression/efficiency_execution.py) | CUDA worker bodies: runtime contract, restore, G-DEV, G-HOST and G-E2E timing, memory phases M0–M4, admission and the self-check. |
| [efficiency_ledger.py](../src/sar_classification/compression/efficiency_ledger.py) | Append-only charges and receipts, caps, recovery of interrupted attempts, and backups with independent extraction. |
| [efficiency_aggregate.py](../src/sar_classification/compression/efficiency_aggregate.py) | Record validation, exact-rational aggregation, profiles, selections and full verification. |
| [efficiency_sources.py](../src/sar_classification/compression/efficiency_sources.py) | Metadata-only resolution of the registered Strategy A and class-aware sources. |
| [efficiency_runtime.py](../src/sar_classification/compression/efficiency_runtime.py), [efficiency_matrix.py](../src/sar_classification/compression/efficiency_matrix.py), [efficiency_memory.py](../src/sar_classification/compression/efficiency_memory.py), [efficiency_statistics.py](../src/sar_classification/compression/efficiency_statistics.py), [efficiency_selection.py](../src/sar_classification/compression/efficiency_selection.py), [efficiency_admission.py](../src/sar_classification/compression/efficiency_admission.py) | Runtime contract and D12 core selection, frozen matrix and budget, memory phases, statistics, exact selection thresholds and admission predicates. |

## Local qualification (Windows)

Run from the repository root in PowerShell with the project interpreter. Use fresh external pytest directories. The guarded source test resolves the registered roots metadata-only. It needs a JSON file with absolute `snapshot`, `class_aware` and `bundle` paths.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$tmp = Join-Path $env:TEMP ('efficiency-' + [guid]::NewGuid().ToString('N'))
& .venv/Scripts/ruff.exe check .
if ($LASTEXITCODE) { throw 'Ruff lint failed' }
& .venv/Scripts/ruff.exe format --check .
if ($LASTEXITCODE) { throw 'Ruff formatting failed' }
git diff --check
if ($LASTEXITCODE) { throw 'Whitespace check failed' }
& $py -m pytest -q --basetemp "$tmp/focused" tests/test_efficiency_core.py tests/test_efficiency_campaign.py tests/test_efficiency_sources.py tests/test_dgx_launcher.py tests/test_benchmark_campaign.py
if ($LASTEXITCODE) { throw 'Focused tests failed' }
$env:SAR_EFFICIENCY_SOURCE_PATHS = Join-Path $tmp 'paths.json'
@{
    snapshot = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting'
    class_aware = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-class-aware-pruning'
    bundle = (Resolve-Path artifacts/sar_reproduction).Path
} | ConvertTo-Json | Set-Content -Encoding utf8 $env:SAR_EFFICIENCY_SOURCE_PATHS
& $py -m pytest -q --basetemp "$tmp/sources" tests/test_efficiency_sources.py
if ($LASTEXITCODE) { throw 'Guarded source resolution failed' }
Remove-Item Env:SAR_EFFICIENCY_SOURCE_PATHS
& $py -m scripts.ci_cpu_regression --quiet --basetemp "$tmp/regression"
if ($LASTEXITCODE) { throw 'CPU regression failed' }
```

The guarded test fails if any model is constructed, any forward pass runs or `torch.load` is called. It also checks the C2-FP32 state digests against the class-aware definitive aggregate.

## DGX shell

Use one DGX shell for the whole campaign, in the checkout used by earlier campaigns. The commit is the independently reviewed implementation revision, and the checkout must stay clean. Every charged invocation compares `git rev-parse HEAD` and the measurement-source fingerprint with the plan.

```bash
cd "$HOME/code_repos/sar-target-classification"
read -r -p 'Independently reviewed implementation commit: ' revision
[[ $revision =~ ^[0-9a-f]{40}$ ]]
git fetch origin
test -z "$(git status --porcelain)"
git switch --detach "$revision"
test "$(git rev-parse HEAD)" = "$revision"
protocol_sha=$(tr -d '\r' < docs/opensarship_definitive_efficiency_protocol.md | sha256sum | cut -d' ' -f1)
test "$protocol_sha" = 2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0
export SAR_DGX_IMAGE=sar-classification:dgx-25.01
image_id=$(docker image inspect --format '{{.Id}}' "$SAR_DGX_IMAGE")
test "$image_id" = sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77
test "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" = 580.126.09
cat /etc/dgx-release
export SAR_DGX_BUNDLE="$HOME/datasets/sar_reproduction"
export SAR_DGX_FITTING="$HOME/sar_experiment_backups/opensarship-strategy-a-fitting"
export SAR_DGX_CLASS_AWARE_ARCHIVE="$HOME/sar_experiment_backups/opensarship-class-aware-pruning"
export SAR_DGX_HOST_RELEASE_FILE=/etc/dgx-release
export SAR_DGX_BACKUPS="$HOME/sar_experiment_backups/opensarship-efficiency"
export SAR_DGX_OUTPUT="$HOME/sar_experiments"
unset SAR_DGX_ORIGINAL_PRUNING
read -r -p 'Operator identity: ' operator
[[ -n $operator ]]
eff_gpu() { bash scripts/dgx_run.sh gpu python -m sar_classification.compression.efficiency_campaign "$@"; }
eff_cpu() { bash scripts/dgx_run.sh cpu python -m sar_classification.compression.efficiency_campaign "$@"; }
run() { eff_gpu "$1" --root "$root" --confirm-mains-powered "${@:2}"; }
```

`/etc/dgx-release` must report DGX OS 7.3.1 (`DGX_OTA_VERSION` or `DGX_SWBUILD_VERSION`). `--confirm-mains-powered` is your attestation that the system runs on mains power. It is used only when `/sys/class/power_supply` exposes no AC supply. Confirm mains power before the first command. The `run` function passes the flag on every invocation, so the accepted power record stays identical.

| Container path | Host source | Use |
| --- | --- | --- |
| `/workspace` | Reviewed checkout | Source and Git provenance |
| `/fitting` | `SAR_DGX_FITTING` | Read-only Strategy A checkpoints and fitting records (C2-FP32, L0-FP32) |
| `/class-aware-archive` | `SAR_DGX_CLASS_AWARE_ARCHIVE` | Read-only pinned class-aware archives `20261215T015652Z` and `20261215T021040Z` (C2-P25-W) |
| `/bundle` | `SAR_DGX_BUNDLE` | Read-only inventory, fitting TIFFs and validation partition |
| `/host-release/dgx-release` | `SAR_DGX_HOST_RELEASE_FILE` | Read-only host DGX OS release record |
| `/backups` | `SAR_DGX_BACKUPS` | Writable backup parent. The launcher refuses any overlap with the output, the checkout or a protected input. |
| `/output` | `SAR_DGX_OUTPUT` | Campaign roots |

The launcher sets `OMP_NUM_THREADS=2`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and the image ID. It removes `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` in GPU mode. `PYTORCH_CUDA_ALLOC_CONF` must be unset in the image.

## DGX qualification: preflight and synthetic self-check

Use a disposable qualification root, so that the definitive root starts from an empty ledger with the reviewed revision. `preflight` is read-only and charges nothing. `self-check` charges one invocation and one CUDA self-check in the qualification ledger only.

```bash
root=/output/opensarship-efficiency/dgx-qualification-001
eff_gpu preflight --root "$root" --confirm-mains-powered
run self-check --operator "$operator" --reviewed-revision "$revision"
eff_cpu status --root "$root"
```

Record the full `preflight` output. It must show the 15 registered sources, the registry SHA-256, the registered runtime, the D12 core selection (four selected CPUs), the GPU name, UUID and driver `580.126.09`, a GPU state with no wait condition, accepted power and the frozen budget below. The self-check runs 20 warm-up executions plus 10 synchronized and 10 unsynchronized-control executions of 16 chained 2048 × 2048 products. It passes only if the synchronized timer and the control separate as the protocol requires. A self-check failure is blocking: stop and report it. Retain the qualification root and its worker logs for review.

## Definitive campaign: plan, admission and pilot

Use a fresh definitive root. Each command below is one orchestrating invocation, at most 12 in total. Every invocation first runs a pre-launch idle, power and GPU check: up to ten 2-second samples of at least 0.90 idle, unchanged power and no GPU wait. It then runs its own CUDA self-check.

```bash
root=/output/opensarship-efficiency/dgx-001
test ! -e "$SAR_DGX_OUTPUT/opensarship-efficiency/dgx-001"
run plan --operator "$operator" --reviewed-revision "$revision"
python3 - "$SAR_DGX_OUTPUT/opensarship-efficiency/dgx-001/plan.json" <<'PY'
import hashlib, json, sys
raw = open(sys.argv[1], "rb").read()
envelope = json.loads(raw)
p = envelope["body"]
print("file", hashlib.sha256(raw).hexdigest(), "sealed", envelope["sha256"])
print(p["reviewed_revision"], p["protocol"]["lf_sha256"], p["runtime"]["core_selection"]["selected"])
print({k: len(v) for k, v in p["matrix"].items() if k != "order"}, p["budget"]["planned"])
PY
run admit --operator "$operator"
run pilot --operator "$operator"
eff_cpu status --root "$root"
```

Expect 15 admission workers, 27 pilot units (9 seed-57 timing blocks and 18 memory workers) and 108 remaining units. Admission writes `admission.json` with status `complete`, `incomplete` or `hard_failure`. Timing is permitted only after a complete admission. A hard failure stops the platform campaign before any timing. Profile-specific singleton outcomes are recorded and do not stop the campaign.

If `admit` is interrupted after its last admission worker completes but before `admission.json` is published, `status` reports `admission_seal_missing: true`. In that state, `pilot`, `aggregate` and `verify` refuse. Rerun the same `admit` command to recover. Under the campaign lock, it validates the following exactly as before a charged invocation:

- every admission record and receipt;
- the self-checks and their pre-launch evidence;
- the journal and the resume manifests.

It then publishes the seal it would have published, built from those replays. Recovery runs no idle check, self-check or worker and charges nothing, so the 12-invocation and model-forward allowances are untouched. It refuses if any of the following is present:

- any charge after the last admission worker;
- any timing or memory charge;
- an authorization or pilot backup receipt;
- a stored aggregate at or after that point.

A corrupted admission record or receipt also refuses recovery and leaves the seal unpublished. Report such a refusal and do not edit the evidence.

Do not aggregate the pilot before the authorization. The protocol requires no pilot aggregate. A pilot aggregate would show provisional comparisons between models to the operator.

## Independent operational authorization

A reviewer distinct from every operator recorded in the ledger runs this block after reading `status`. The reviewer uses the operational criteria only.

Before it measures anything, the command runs the full evidence check (see "Evidence checks before every charge" below). It then recomputes the pilot criteria:

- records present and valid, and a consistent journal;
- no hard admission failure;
- recorded idle, power and GPU observations within the rules, each reconstructed as described in "Evidence checks before every charge";
- complete durations and memory phases;
- no remaining-phase charge.

It then recomputes capacity with exact rational arithmetic. Hours are exact fractions such as `9/2`. The available hours and the reserved backup and transfer hours must both be positive. The access expiry must state its UTC offset (for example `2027-01-31T18:00:00Z`) and must lie after the authorization time. Capacity requires all of the following:

- **Hours.** 4 × the measured pilot wall time × 5/4 must fit within the available hours.
- **Expiry.** The same projection plus the reserved backup and transfer hours must end before access expiry.
- **Output filesystem.** It must hold four further pilots: four times the pilot evidence bytes, plus one 4096-byte allocation block per file.
- **Backup filesystem** (the `--backup-parent` mount). It must hold the pilot archive and the definitive archive. It must also hold the temporary extraction of the projected final root, which the backup command writes under the same parent. Each archive is bounded as the uncompressed bytes + 0.1 % + 1536 bytes per member + 1 MiB.
- **Shared filesystem.** When both paths share one filesystem (the same device number), the two requirements are summed and checked against that filesystem's free space.

The record stores the inputs, the measured inventory, both filesystems (path, device and free bytes) and each comparison. An offline verifier can therefore reconstruct every number from the record.

```bash
read -r -p 'Independent reviewer identity: ' reviewer
read -r -p 'Available DGX hours: ' hours
read -r -p 'DGX access expiry (UTC, ISO 8601 with offset): ' expiry
read -r -p 'Hours reserved for backups and transfer: ' reserve
eff_cpu authorize --root "$root" --reviewer "$reviewer" --available-hours "$hours" \
  --access-expiry-utc "$expiry" --backup-transfer-hours "$reserve" \
  --backup-parent /backups --attest-no-comparison
```

`--attest-no-comparison` records this attestation: no speedup, ratio, memory difference, predictive outcome or other comparison between models influenced the decision, and absolute durations were used only to project capacity.

Authorization refuses each of the following before it publishes anything:

- a reviewer who matches an operator;
- a missing attestation;
- a failed criterion or capacity check;
- a missing backup parent;
- a backup parent that overlaps the campaign root or a protected input.

It seals `authorization.json`, which binds the plan, the admission identity, the pilot receipts, the evidence inventory, the reviewer, the time, the registered backup parent and the capacity. The reviewer may not later act as an operator: every charged command refuses that operator name, and `verify` rejects a ledger where it happened.

## Verified pilot backup

```bash
eff_cpu backup --root "$root" --kind pilot --parent /backups
```

The pilot backup requires the sealed authorization, and `--parent` must equal the backup parent that the authorization registered.

1. The command verifies the live root with `verify --pilot`.
2. It writes `<stamp>/evidence.tar.gz`, `FILES.sha256` and `TRANSFER.sha256` under `SAR_DGX_BACKUPS`.
3. It extracts the backup independently into a private `.verify-*` directory under the same parent. This is the temporary extraction that the capacity check reserved.
4. It checks the extraction by relative path, byte length and SHA-256, and requires the extraction to verify identically.
5. It seals `backups/pilot.json` in the root. The receipt records:
   - the registered parent and the backup directory name;
   - the transfer digest;
   - both archive digests and the member inventory;
   - the pilot evidence inventory.

Record the printed `backup` and `transfer_sha256`, then check the backup again from the host and in a separate container:

```bash
stamp=<printed backup directory name>
transfer=<printed transfer_sha256>
(cd "$SAR_DGX_BACKUPS/$stamp" && sha256sum -c TRANSFER.sha256)
test "$(sha256sum "$SAR_DGX_BACKUPS/$stamp/TRANSFER.sha256" | cut -d' ' -f1)" = "$transfer"
(cd "$SAR_DGX_OUTPUT/opensarship-efficiency" && sha256sum --quiet -c "$SAR_DGX_BACKUPS/$stamp/FILES.sha256")
eff_cpu verify-backup --backup "/backups/$stamp" --transfer-sha256 "$transfer" --pilot
```

Transfer the pilot backup to Windows and verify it there (see below) before continuing. Pilot evidence is immutable from this point. `continue` and `verify` reject any change to a file in the pilot inventory.

## Continuation, aggregation and verification

```bash
run continue --operator "$operator" --pilot-backup-transfer-sha256 "$transfer"
eff_cpu status --root "$root"
eff_cpu aggregate --root "$root"
eff_cpu verify --root "$root"
```

`continue` requires the sealed authorization and the matching pilot backup receipt. Before the idle check, the self-check or any charge, it performs these checks:

- the receipt names the registered backup parent;
- the operator-supplied transfer digest equals the receipt's;
- the actual backup at `<parent>/<backup>` matches the sealed receipt:
  1. all three files are present;
  2. `TRANSFER.sha256` has the sealed digest and names the sealed archive digests;
  3. `evidence.tar.gz` and `FILES.sha256` match `TRANSFER.sha256`;
  4. `FILES.sha256` equals the sealed member inventory;
  5. the archive is streamed member by member (without extraction), and every name, type, length and SHA-256 must match that inventory.

A missing, truncated or corrupt backup, or a forged inventory, refuses continuation and charges nothing. Restore the backup from the Windows copy and rerun.

`continue` then runs the 108 remaining units in the frozen order. `aggregate` publishes `aggregates/<canonical sha256>/results.json` at the current ledger sequence. The record gives the campaign state (`complete`, `incomplete` or `failed`), timing and memory tables, seed-level statistics, exact-rational profiles and selections. `verify` re-reads every record and recomputes all of it. It checks every stored aggregate at its own ledger sequence and requires `current_aggregate_stored: true` before the definitive backup.

Missing evidence is reported as missing, never as a negative result. The C2 runtime decision is `no_decision` until all of these are present at every seed:

- the reference G-DEV timing;
- the reference G-E2E timing;
- the reference G-DEV memory.

This holds whether a candidate is eligible or not, because an ineligible candidate still needs the complete reference row.

The L0 decision is `no_decision` until admission is complete and its reference measurements are present. The original-qualification predicate requires every recorded Boolean gate to be `true` at every seed. An empty or malformed gate set does not qualify.

Each memory record stores the raw sampler log: phase open and close transitions, phase-tagged samples and sampler errors. `verify` rejects each of the following:

- a sample outside an open phase;
- a sample attributed to an earlier phase after a transition;
- stored maxima or counts that differ from the reconstruction;
- a sampler interval that differs from the frozen schedule;
- batch and image counts that differ from the frozen schedule (20 warm-up and 20 observed batches).

M4 is read while the last observed output is still referenced, and that output is released only afterwards. Allocator, host RSS and system quantities remain separate fields. The primary DGX metric is unchanged: the observation-phase peak allocated bytes.

## Verified definitive backup

```bash
eff_cpu backup --root "$root" --kind definitive --parent /backups
stamp=<printed backup directory name>
transfer=<printed transfer_sha256>
(cd "$SAR_DGX_BACKUPS/$stamp" && sha256sum -c TRANSFER.sha256)
test "$(sha256sum "$SAR_DGX_BACKUPS/$stamp/TRANSFER.sha256" | cut -d' ' -f1)" = "$transfer"
eff_cpu verify-backup --backup "/backups/$stamp" --transfer-sha256 "$transfer"
```

An incomplete or failed campaign is still aggregated, verified and backed up with its recorded reasons.

## Windows transfer and independent verification

Run this block once for the pilot backup (`$pilot = $true`) and once for the definitive backup, before DGX access ends. Use a fresh local directory.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'src'
$dgxSsh = Read-Host 'DGX SSH alias'
$stamp = Read-Host 'Backup directory name'
$transfer = Read-Host 'TRANSFER.sha256 file digest'
$pilot = (Read-Host 'Pilot backup? (y/n)') -eq 'y'
if ($stamp -notmatch '^\d{8}T\d{6}Z$' -or $transfer -notmatch '^[0-9a-f]{64}$') { throw 'Invalid backup receipt' }
$backup = Join-Path $env:USERPROFILE "sar_experiment_backups/opensarship-efficiency/$stamp"
New-Item -ItemType Directory -Path $backup -ErrorAction Stop | Out-Null
foreach ($file in 'evidence.tar.gz','FILES.sha256','TRANSFER.sha256') {
    scp "${dgxSsh}:sar_experiment_backups/opensarship-efficiency/$stamp/$file" $backup
    if ($LASTEXITCODE) { throw "Transfer failed for $file" }
}
if ((Get-FileHash -Algorithm SHA256 (Join-Path $backup 'TRANSFER.sha256')).Hash.ToLower() -ne $transfer) { throw 'Transfer inventory digest differs' }
$mode = if ($pilot) { @('--pilot') } else { @() }
& $py -m sar_classification.compression.efficiency_campaign verify-backup --backup $backup --transfer-sha256 $transfer @mode
if ($LASTEXITCODE) { throw 'Offline verification failed' }
```

`verify-backup` checks both archive digests against `TRANSFER.sha256` and every member against `FILES.sha256`. It extracts into a fresh temporary directory and runs the full verification there. A reviewer also reconstructs the statistics with separate standard-library code, using the protocol's acceptance tolerances.

## Stops, failures and resume

To resume, rerun the same command in the same DGX shell, with the same root, mounts and reviewed revision. Interrupted attempts are recovered first and charged as technical failures. Their directories are kept, and the retry uses a fresh sibling attempt directory. Completed units are referenced, never repeated.

### Evidence checks before every charge

Once a plan exists, every charged command (`admit`, `pilot`, `continue`, `self-check`), and also `authorize`, `backup` and `verify`, reconstructs the evidence before the pre-launch check and before any charge. The check covers:

- **Journal.** Invocations are numbered consecutively. Each self-check directly follows its invocation. A unit is charged only after a passed self-check, by the command and phase that own it, in matrix order, and after every earlier unit has completed. Nothing is charged after a blocking failure, an exhausted retry or an unresolved attempt. The plan is bound to the self-check of its own invocation.
- **Resume manifests.** Each charged invocation writes `invocations/NNN/invocation.json`. The manifest records:
  - the command;
  - the plan and measurement-source digests;
  - the runtime contract digest, CPU affinity and power observation;
  - the passed self-check;
  - the attempt and receipt of every previously completed unit it relies on.

  The references must equal those reconstructed from the ledger at that invocation's sequence.
- **Admission receipts.** These must match the sealed admission record.
- **Authorization.** The record must reconstruct exactly from the ledger as it stood when it was sealed, including the criteria, the capacity arithmetic, the attestation and the evidence inventory. The reviewer must be independent of every operator.
- **Pilot receipt.** It must be bound to the authorization and ledger, cover the authorized evidence, and the pilot evidence must be unchanged.
- **Completed units.** Every completed unit's sealed record is checked before it is reused.
- **Pre-launch observations.** For every completed unit and self-check, the stored `satisfied` result is never trusted. Each recorded observation is re-evaluated from the plan's frozen rule:
  - idle fraction within [0.90, 1];
  - `ac_online`, `power_policy` and `ac_unavailable_reason` equal to the plan's;
  - no GPU wait.

  The GPU wait is itself rebuilt from the recorded hardware-slowdown flags and compute-process list: an `Active` flag or a reported process blocks. Unavailable telemetry is listed and does not block. The stored Boolean, wait, reasons and unavailable list must all agree with the reconstruction. Each series must:
  - hold at most ten observations;
  - end at its first satisfied observation;
  - be in time order;
  - match the launches: one series for a self-check or a single worker, and one per timing member, the first observed before the charge and later ones after it.

Any mismatch raises a refusal with no charge.

Some failures block the platform campaign and are never retried:

- runtime-contract and source-identity differences, in a self-check or a unit record;
- exceptions from checkpoint resolution, state digests, runtime records, numerics or thread configuration;
- an affinity failure in the worker.

These are sealed as blocking failures. Only crashes, out-of-memory errors and corrupt records remain technical.

| Outcome | Exit | Meaning | Action |
| --- | --- | --- | --- |
| `Stop` | 1 | Pre-launch idle, power or GPU conditions not met in ten samples (uncharged), a technical self-check failure or an unresolved attempt | Resume later with the same command |
| `Blocked` | 1 | Runtime contract, self-check or source-identity failure, or a hard admission failure | Stop the platform campaign and report. Nothing further is charged. |
| `Incomplete` | 1 | A frozen cap is exhausted | Aggregate, verify and back up the incomplete campaign |
| `RuntimeContractError` | 1 | Bound runtime fields differ (driver, DGX OS, environment, matmul precision, GPU UUID, cores) | Stop and report. Do not change the protocol. |
| Python traceback | 1 | Identity or argument refusal before any charge, such as a dirty checkout, a changed source fingerprint, a mount mismatch or a repeated plan | Correct the invocation and rerun |
| `ValueError` refusal | 1 | Evidence check failed before any charge, for example a forged journal, a changed completed record, a missing or corrupt pilot backup, failed capacity or a reviewer acting as operator | Do not edit evidence. Restore it from a verified backup or report. |

A technical worker failure is retried once immediately in a fresh sibling attempt directory, within the same invocation. Technical failures are:

- a crash;
- an out-of-memory error;
- a pre-launch rule broken inside a charged block;
- a corrupt record.

Worker exit statuses 3, 4 and 5 are the blocking categories runtime contract, self-check and source identity. A record whose contract or source fields differ is classified the same way, even if the worker exited 0. All failed evidence is retained.

## Frozen DGX budget

| Quantity | Planned | Ceiling |
| --- | --- | --- |
| Admission workers / launches | 15 (30 passes, 2,100 forward batches) | 30 launches, 4,200 batches |
| Timing blocks / workers / cells | 45 / 135 / 405 | 5 block retries, at most 1 per block |
| Timed batches / warm-up batches | 40,500 / 8,100 | 45,000 / 9,000 |
| Memory workers, warm-up / observed batches | 90, 1,800 / 1,800 | 9 retries (1 per cell); 1,980 / 1,980 |
| Model forward batches | 54,300 | 62,160 |
| Orchestrating invocations | 4 (`plan`, `admit`, `pilot`, `continue`) | 12 |
| CUDA self-checks / executions | 4 / 160 | 12 / 480 |

The synthetic end-to-end test reached exactly the planned totals. That run had five invocations and 200 self-check executions, because it included a standalone `self-check` before `plan`. `status` reports the live totals against the ceilings. `preflight`, `status`, `aggregate`, `verify`, `authorize`, `backup` and `verify-backup` launch no worker, probe or self-check and consume no allowance. Only `preflight`, `status`, `verify` and `verify-backup` are read-only.

## Remaining DGX qualification gates

Mock-based tests do not qualify the CUDA path. The DGX qualification run must confirm:

- `nvidia-smi` in the container reports the GPU name, UUID, driver and the queried wait flags. A missing value is recorded, and it blocks only where the protocol requires.
- GB10 topology exposes `cpu_capacity` and physical-core identity, so that the D12 rule selects four CPUs and their evidence verifies on every invocation.
- `/etc/dgx-release` parses to DGX OS 7.3.1, and the driver and kernel match the registered evidence.
- The synthetic CUDA self-check passes with the synchronized timer and the unsynchronized control separated.
- The first real worker of each kind (admission, timing, memory) produces schema-valid records. This happens during the campaign under the charged retry rules, not during qualification.

The completed campaign confirmed each gate. Preflight recorded the GPU name, UUID and driver and the queried wait flags. The D12 rule selected logical CPUs 15, 16, 17 and 19 from `cpu_capacity`. `/etc/dgx-release` parsed to DGX OS 7.3.1. All four campaign self-checks passed with the synchronized timer separated from the control. The first admission, timing and memory workers produced schema-valid records that `verify` accepted.

## Completed DGX campaign

The campaign ran on December 18, 2026 in root `dgx-001`, from the clean reviewed revision `264a333c922d0d4ae5f22d91c5f5a2a0054978b9` and the frozen protocol (LF SHA-256 `2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0`), in the order of this runbook:

1. `plan`, `admit` and `pilot` (seed 57), then an independent authorization by a reviewer distinct from the operator.
2. A verified pilot backup, then `continue` for seeds 58–61.
3. `aggregate`, `verify` and a verified definitive backup.

It used 4 of 12 invocations, completed all 150 units (15 admission workers, 45 timing blocks and 90 memory workers) and charged 54,300 model forward batches against a ceiling of 62,160. There were zero technical retries, blocking failures, hard admission failures or exhausted units. The sealed aggregate has state `complete`. The definitive selections are C2-P25-W for the C2 single-image profile, C2-FP32 for C2 batch throughput and C2 storage, and L0-FP32 in all three L0 profiles. [Results and interpretation](opensarship_definitive_efficiency_dgx_results.md) · [Machine-readable results](results/opensarship_definitive_efficiency/dgx/manifest.json)

| Evidence | Value |
| --- | --- |
| Plan, canonical SHA-256 | `5074749a61e968f5007870fe63bef48d88426416e11b50a2bf61a0b422152653` |
| Definitive aggregate, canonical SHA-256 | `9c4f076cc03114db593a48f0dfa24814e1c20938a6cffe4a8438fc7cda035637` |
| Definitive aggregate, file SHA-256 | `2d2da2e22539b14fa005b4b826cbe1cf16dfd7456ce61c58222883b5398b287d` |
| Definitive backup | `%USERPROFILE%/sar_experiment_backups/opensarship-efficiency/20261218T212039Z` (964 members) |
| Definitive transfer inventory, SHA-256 | `8730f50aebf4947c48e5acc1d950c956fd4571e09b915b5103b4f1e4631b98ce` |
| Pilot backup | `%USERPROFILE%/sar_experiment_backups/opensarship-efficiency/20261218T205431Z` (271 members) |
| Pilot transfer inventory, SHA-256 | `72698f3b7c2a55444899e99e6209b803eb40eacdff85403a2c6a8b1e1b7896dd` |

Operator-measured command wall times: `plan` 11.139 s, `admit` 85.530 s, `pilot` 298.935 s and `continue` 1,167.253 s, for a total of 1,562.857 s. The pilot backup took 2.901 s and the definitive backup 5.024 s. The total excludes the separately executed reviews, backups, transfer, aggregation and verification commands. These durations include each command's internal checks and are **not inference latency measurements**.

The separate DGX qualification root had two successful synthetic self-checks after an SSH disconnection. Its 80 synthetic executions are outside the definitive campaign budget.

### Offline verification of both backups

Both backups were transferred to Windows and verified there with the explicit project interpreter and a fresh temporary extraction directory for each. The command reads the backup only and runs no model inference, conversion or fitting. It does not modify the backup.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'src'
$backups = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-efficiency'
& $py -m sar_classification.compression.efficiency_campaign verify-backup --backup (Join-Path $backups '20261218T205431Z') --transfer-sha256 72698f3b7c2a55444899e99e6209b803eb40eacdff85403a2c6a8b1e1b7896dd --pilot
& $py -m sar_classification.compression.efficiency_campaign verify-backup --backup (Join-Path $backups '20261218T212039Z') --transfer-sha256 8730f50aebf4947c48e5acc1d950c956fd4571e09b915b5103b4f1e4631b98ce
```

| Backup | Verification result |
| --- | --- |
| Pilot | Exit code 0. Plan `5074749a…`, state `incomplete` by design, 42 of 150 units verified (15 admission and 27 pilot), no stored aggregate, every selection `no_decision`. |
| Definitive | Exit code 0. Plan `5074749a…`, state `complete`, 150 of 150 units verified, aggregate `9c4f076c…` verified and equal to the current aggregate (`current_aggregate_stored: true`), no blocking failure, hard admission failure or exhausted unit. |

All 271 files of the pilot inventory are byte-identical in the definitive inventory, so the pilot evidence stayed immutable.

### Independent reconstruction

An independent reviewer reconstructed the definitive evidence with standard-library Python, without importing the project's aggregation or selection implementations. The reconstruction matched these totals: 964 archive members, 158 ledger entries, 150 completed units, 15 admission workers and 30 validation passes, 135 timing workers and 405 timing cells, 40,500 timed batches and 551,880 timed images, 8,100 timing warm-up batches, 90 memory workers with 1,800 warm-up and 1,800 observed batches, 54,300 model forward batches, 44,259 raw memory sampler readings, and four CUDA self-checks with 160 synthetic executions. All primary validation predictions, confusion matrices and recorded primary CE matched the registered records exactly, and primary and singleton predictions were identical for every model and seed. C2-P25-W passed all 11 original singleton gates. For the results documentation, every published value was recomputed again from the raw records and matched the sealed aggregate.

### Remaining work

The Windows campaign was executed under the [Windows runbook](opensarship_definitive_efficiency_windows_execution.md#completed-windows-campaign) and is reported in the [Windows results](opensarship_definitive_efficiency_windows_results.md). The [combined results](opensarship_definitive_efficiency_results.md) consolidate the selections of both platforms. DGX measurements never substitute for Windows measurements, and no cross-platform ratio is formed.
