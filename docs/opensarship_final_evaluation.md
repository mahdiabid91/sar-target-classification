# Authorized OpenSARShip final evaluation

The final-study gate applies to the four frozen campaigns in order
**A:C2, A:L0, B:C2, B:L0**. Each production campaign has seeds
**57, 58, 59, 60, 61** in that order. Strategy A scores the registered
validation-selected `best_model.pt`. Strategy B scores the registered
`terminal_model.pt`. The gate covers all 20 checkpoints and 150 registered
fitting artifacts. The frozen study defines the scientific settings.
[Final fitting protocol](opensarship_final_fitting_protocol.md)

## Authorization

`authorize` verifies the frozen study and authoritative model-selection evidence,
reads the independent fitting preflight and immutable fitting completion
manifest, and independently validates the fitting-only study. It compares all
campaign specifications, status records, fitting hashes and original run
identities with the manifest, rejects unexpected evaluation paths (including
under failed fitting attempts), and replays restricted CPU tensor validation
for every eligible checkpoint. Production authorization verifies the recorded
completion-validator source hashes against the corresponding committed Git
blobs. It accepts the established LF and CRLF source representations.

The evaluator must match the study's runtime requirements before the first
test manifest, TIFF or XML is opened. Production requires a clean committed
checkout, the frozen `cuda:0` runtime and Docker image, float32, deterministic
algorithms, deterministic cuDNN, disabled cuDNN benchmarking, AMP, TF32 and
compilation, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and two CPU threads. The
evaluation authorization records the actual Python executable, evaluator Git
revision, LF-normalized source fingerprints, framework and dependency versions,
OS, resolved device, CUDA, cuDNN, flags and image identity. A worker checks its
own identity and runtime before scoring. The output independently records its
runtime again. Synthetic execution requires the explicit synthetic study opt-in
and uses the CPU runtime supplied by its independent fitting evidence.

The input verifier opens only the original test manifest and the TIFF and
scene XML files it references. It verifies the original bundle inventory hash
from fitting. Every used file must match its inventory size, type and raw
SHA-256. It parses the exact manifest and XML bytes it hashes, resolves an
unambiguous XML label for each manifest identifier, and preserves the original
identifier order. The production study expects 169 samples with supports
31, 105 and 33 in Cargo, Bulk Carrier, Container Ship order. It expects
one manifest, 169 TIFFs and 22 XMLs. The ordered identifier digest is frozen.
The ordered identifier-label digest is derived independently during
production authorization.

The version 1 `evaluation_authorization.json` binds the study, preflight
canonical and file identities, completion canonical seal and raw file
SHA-256, ordered eligible attempts and checkpoint identities, and each
original fitting artifact map through its canonical digest and the complete
manifest. It includes the original bundle, dataset and archive paths,
inventory identity, manifest and path-keyed input file identities, ordered
identifiers and integer labels, class order and supports, exact scoring
policy, evaluator identity and UTC publication time. Its
`authorization_sha256` hashes the remaining object with the repository's
canonical JSON convention. It is staged next to the destination and
published by an exclusive hard link after rechecking fitting, evaluator and
input evidence. An existing authorization is retained. Authorization itself
performs no inference and creates no evaluation progress registry.

## Running and recovering evaluations

`run` obtains a nonblocking, exclusive lock next to the first campaign's
verified original location. Copies of the authorization and campaigns still
contend for this lock. The current Python interpreter launches one scorer at a
time in the frozen order. Each scorer inherits the lock. The surviving child
keeps it held if the supervisor exits unexpectedly. Competing supervisors
must wait for the child to exit before inspecting or reconciling mutable
progress. Keep the original lock location accessible for live execution and
use one physical copy of the fitting campaigns for execution.

The version 1 `evaluation_status.json` binds the authorization's actual file
SHA-256 and canonical seal. It covers the exact ordered run matrix, each
original fitting attempt and checkpoint, and a separate evaluation attempt
history. A run with an empty history is pending. Attempts record their start
and end, state, return code, failure information, and relative stdout, stderr
and staging paths beneath the original attempts directory. Registry updates
use atomic replacement. An attempt runs once and ends completed, failed or
interrupted. Explicit retry appends a new attempt to the first incomplete run
after a failed or interrupted attempt with no publication intent. A completed
run remains complete after resume.

The scorer restores only the authorized checkpoint using the registered
fitting hashes. It uses the existing corrected scoring path with test data
in manifest order, batch size 32 in production, no shuffle, no dropped
tail, independent recurrent state per image, eval mode and disabled gradients.
The loader seed is `(fitting_seed + 2) % 2**32`. The shared engine scores
unweighted cross-entropy over processed samples and computes accuracy from
integer counts.

Scoring writes only to the current attempt's staging directory. The supervisor
checks a zero subprocess exit, validates the fitting and evaluation metadata
and the entire ordered prediction CSV, compares every identifier and target
to independently authorized input evidence, reconstructs the classification
metrics, checks CE arithmetic and finite durations, then rechecks the fitting
artifacts and input bytes. Before publication it records a **publication
intent** containing the validation timestamp and both expected evaluation
file hashes. It moves the two-file directory atomically into
`eligible-fitting-run/evaluation/` with no replacement. Windows uses a
no-replacement directory rename. Linux uses `renameat2(RENAME_NOREPLACE)`.
It checks the published files against the intent before recording completion.
Strategy A retains corrected schema v1 and its external binding to the fitting
hashes. Strategy B retains fixed-budget schema v2 and its internal fitting
hashes as well.

After an interrupted supervisor releases the lock, `run` marks a stale running
attempt interrupted. Use `--retry STRATEGY:CANDIDATE:SEED` if there is no
publication intent. This includes interruptions before or during scoring, or
after staged output was written but prior to recording independent validation.
Previous logs and staged bytes stay in their attempt directories. If there is
an intent, use `--recover STRATEGY:CANDIDATE:SEED`. Recovery validates staged
bytes and publishes them if the destination is absent. If publication already
succeeded, recovery revalidates the existing two-file directory against the
previously recorded intent. Only that attempt can be completed through
recovery. A missing or mismatched stage, invalid canonical directory or
unregistered output blocks the workflow. Preserve the evidence and restore
a separately verified backup before resuming. The workflow never overwrites
or deletes a canonical evaluation to make a retry succeed.

## Commands and Python API

Run from the original evaluator checkout. On production DGX, use the existing
`scripts/dgx_run.sh gpu` launcher with the frozen image and the read-only bundle
mount. Use the same evidence paths and original bundle for authorization and
execution. Below is a Bash example with host paths as seen from the container.
The Git checkout must include the recorded source and configuration commits.

```bash
common=(
  --study configs/opensarship_final_fitting_study.json
  --preflight /output/final/preflight.json
  --manifest /output/final/fitting_completion_manifest.json
  --authorization /output/final/evaluation_authorization.json
  --campaign A:C2=/output/final/a-c2
  --campaign A:L0=/output/final/a-l0
  --campaign B:C2=/output/final/b-c2
  --campaign B:L0=/output/final/b-l0
  --git-root /workspace
)
bash scripts/dgx_run.sh gpu python -m sar_classification.final_fitting_evaluation \
  authorize "${common[@]}" --bundle-root /bundle
bash scripts/dgx_run.sh gpu python -m sar_classification.final_fitting_evaluation \
  run "${common[@]}" --bundle-root /bundle \
  --status /output/final/evaluation_status.json --attempts-dir /output/final/attempts
```

Append `--retry A:C2:57` or `--recover A:C2:57` to the `run` command as
indicated by the registry. Use `status` with the common arguments and
`--status` for offline progress. Use `verify` with those arguments to validate
a complete study offline. Adding `--bundle-root` to `verify` additionally
checks the live bundle and the original evaluator runtime, so it requires the
authorized execution environment.

The public Python API takes an `EvaluationStudy` with the independent
evidence paths and local campaign mapping. Its `authorize`, `run`, `status`
and `verify` functions have the same behavior as their CLI counterparts.
For a synthetic fixture on Windows, use the explicit CPU virtual environment
and the independently specified runtime. For example, with the synthetic
integration fixture's two-thread CPU environment set:

```python
from sar_classification.final_fitting_evaluation import (
    EvaluationStudy,
    authorize,
    run,
    verify,
)

spec = EvaluationStudy(
    study_path,
    campaign_dirs,
    preflight_path,
    manifest_path,
    authorization_path,
    git_root=configuration_blob_repository,
    allow_synthetic=True,
)
authorize(spec, synthetic_bundle)
run(spec, synthetic_bundle, status_path, attempts_directory)
verified = verify(spec, status_path)
```

The equivalent CLI opt-in is `--synthetic`. The repository test
`test_authorized_execution_and_portable_offline_analysis` uses both fitting
strategies, both architectures, ordered seeds 59 and 57, and 169 generated
test samples per evaluation.

## Offline production reporting

Back up the study, preflight, completion manifest, evaluation authorization,
registry, campaigns and Git revisions together. A relocated copy can be
verified with `verify` or analyzed using
`python -m sar_classification.analysis.final_fitting --scope authorized`
with the same common arguments plus `--status` and `--output-dir`. Pass the
local backup paths for the four `--campaign` arguments. The equivalent API is
`analysis.final_fitting.analyze(..., scope="authorized", manifest_path=...,
authorization_path=..., status_path=...)`.

This verifies all fitting and evaluation fingerprints, ordered targets and
predictions, authorization and registry bindings, checkpoint metadata and
recorded execution provenance. The generated analysis provenance contains the
authorization and registry fingerprints and the hashes of all registered
evaluation artifacts. A partial study cannot generate a final report.
Portable offline verification uses original execution identities and local
artifact bytes. It does not open the original dataset, initialize CUDA or
deserialize tensors. The generic `fitting_only` and `post_evaluation` validators
retain their original scope. Production final reporting requires `authorized`.

## Operational requirements and integrity limits

Use quiescent completed fitting campaigns, a read-only production bundle, a
clean committed evaluator checkout, and the same original evidence and work
paths for execution and recovery. Use an output filesystem that supports
hard links, exclusive inherited locking and atomic no-replacement directory
rename. Keep staging and the canonical campaign destinations on the same
filesystem. Run a single supervisor against the study and avoid other writers
to the evidence, code or campaign directories while it runs. The publication
protocol covers supervisor and child process interruption. Power-loss
durability depends on the destination filesystem.

The verifier rehashes the original test files before and after each scoring
attempt, including files whose size and modification time did not change.
The scorer reopens the data for decoding. A transient mutation restored
between verification and decoding can escape the byte checks. The production
bundle must therefore remain read-only throughout the workflow. The gate
governs this workflow and does not provide operating-system access control
over arbitrary Python programs. Hashes and seals detect changes relative to
the trusted independent authorization and registry. They do not authenticate
the writer or prove that inference generated the predictions. Exact CE cannot
be reconstructed from predicted class indices. The verifier checks the
recorded finite numerator, denominator and quotient.
