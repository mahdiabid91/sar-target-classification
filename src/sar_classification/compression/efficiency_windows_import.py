"""Historical Windows L0 import: conditions 1-7, the drift sentinel and the branch.

The frozen protocol permits importing the 60 historical schema-3 L0 pairs only if
conditions 1-7 hold and the 36-comparison drift sentinel passes. Conditions 1-5
are evaluated before the Windows plan is published, from metadata and
recomputation only; conditions 6 and 7 are rules of use enforced by aggregation.

* Condition 1 (integrity): every one of the 243 backup files (7,144,514 bytes)
  matches its inventory by relative path, byte length and SHA-256, and the
  original schema-3 ``verify``, run offline from a detached worktree of
  ``04ad82e``, reproduces ``benchmark.json`` from the raw records.
* Condition 2 (identity): every imported record binds the registry's checkpoint
  and archive SHA-256 and byte length.
* Condition 3 (host and runtime): the current host and full runtime record match
  the historical plan. A failure is a fatal platform incompatibility, never a
  reuse-only failure.
* Condition 4 (settings): threads, environment, inter-op threads, affinity, power,
  idle threshold, warm-up, timed and repetition counts, batch-size order, timer,
  both ordered-row digests and all six schedule digests.
* Condition 5 (timed code path): the registered functions are compared as Python
  ASTs at ``04ad82e`` and at the reviewed revision, docstrings excluded.
  ``_measure_batches`` is compared on its CPU path (the ``synchronize is None``
  branch; the CUDA option added in 9.2.5b is removed by projection, and so is
  the opt-in ``final_output`` capture of 9.2.5d, whose default keeps the loop
  unchanged and which, when requested, stores only the last timed output after
  its duration is read: the frozen protocol's final-logit check) and
  ``DynamicInt8Model.forward`` on its recurrent branch (the statements through the
  ``HybridCNNLSTM`` block), as the protocol audit specifies. The timed callable
  itself is compared too (``timed_callable``): the statements that build
  ``forward`` in ``benchmark_campaign._worker`` at ``04ad82e`` against those of
  ``efficiency_windows_execution.boundary_forward``, which the Windows timer
  receives directly with no wrapper.
  ``load_dynamic_artifact`` is compared on the L0-DYN-LIN path: the raise-only guard
  for the compact combined candidate (``85028ad``), never taken for L0, is removed
  by projection. The protocol audit at the starting revision already covered it.

The sentinel compares the fresh C2-FP32 and C2-DYN-LIN results with the historical
schema-3 C2 results in each of the 12 workload, thread and batch-size cells, in
exact rational arithmetic from integer nanoseconds: the five-seed mean of the
seed-level median latency within +/-5% of the historical mean for each model (24
comparisons) and the five-seed mean C2-DYN-LIN/C2-FP32 speedup within +/-0.03 (12
comparisons). Inclusive limits. A comparison that cannot be computed because
historical evidence is missing or corrupt is ``not_evaluated`` with its reason and
no value, which selects the rerun branch mechanically.

Sentinel inputs respect evidence verification (``verified_records``): a historical
worker record enters only if the inventory is readable, the matched-pair journal
matches its pinned fingerprint and its inventory row, and the record matches its
inventory row and its journal digest, identity and raw-duration checks. The
registered benchmark-plan metadata (group identities) comes from the historical
root or, where that copy is missing or differs, from the separate byte-identical
copy, accepted only on the pinned fingerprint. Comparisons that need an
unverified record are ``not_evaluated`` individually, with reasons; the others are
evaluated. No historical value is fabricated and none is taken from the host.
"""

import ast
import csv
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .._campaign_artifacts import fingerprint, record_sha256
from . import efficiency_matrix as matrix
from . import efficiency_statistics as stats
from . import efficiency_windows_matrix as windows

REVISION = "04ad82e3b7d39473717b6e6ed6bd3db0078fd080"
CANONICAL_PLAN = "4107ef28b33060c8dd42d312991429e00449197f2237f8a269e20cd93a89fb5d"
FILES = {
    "benchmark-plan.json": "acbccb9cd76b9ad359562c7484719e6f45b52030096fa635b81dd6b4a55f4f05",
    "completed-groups.json": "274ce8760dd6c30a04e3af92265ecb5872aa81a6ff1258cb659bd7db5c1c81f6",
    "benchmark.json": "5b29ccb54ba957a35b5c97cff6e0a841196e2d5ea10d8a1ff76a3b8475674238",
}
FILE_COUNT = 243
TOTAL_BYTES = 7_144_514
MODES = {"W-MO": "model_only", "W-E2E": "preprocessing_inclusive"}
LATENCY_TOLERANCE = Fraction(1, 20)
SPEEDUP_TOLERANCE = Fraction(3, 100)
SENTINEL_MODELS = ("C2-FP32", "C2-DYN-LIN")
NOT_EVALUATED = "not_evaluated"
TIMED_PATH = (
    (
        "src/sar_classification/compression/dynamic_benchmark.py",
        "_measure_batches",
        "cpu",
    ),
    (
        "src/sar_classification/compression/dynamic_benchmark.py",
        "latency_summary",
        None,
    ),
    ("src/sar_classification/compression/dynamic_benchmark.py", "_rss_bytes", None),
    (
        "src/sar_classification/compression/benchmark_campaign.py",
        "_prepare_batches",
        None,
    ),
    ("src/sar_classification/compression/dynamic_pilot.py", "logits_forward", None),
    ("src/sar_classification/compression/dynamic_pilot.py", "configure_cpu", None),
    ("src/sar_classification/data/preprocessing.py", "preprocess_image", None),
    (
        "src/sar_classification/training/checkpoint_resolution.py",
        "resolve_checkpoint",
        None,
    ),
    (
        "src/sar_classification/compression/quantize_dynamic.py",
        "load_dynamic_artifact",
        "l0_candidate",
    ),
    (
        "src/sar_classification/compression/quantize_dynamic.py",
        "DynamicInt8Model.forward",
        "recurrent",
    ),
)
OPTIONAL_TIMER_KEYWORDS = ("synchronize", "final_output")
TIMED_CALLABLE = (
    ("src/sar_classification/compression/benchmark_campaign.py", "_worker"),
    (
        "src/sar_classification/compression/efficiency_windows_execution.py",
        "boundary_forward",
    ),
)
MODEL_FILES = (
    "src/sar_classification/models/__init__.py",
    "src/sar_classification/models/cnn.py",
    "src/sar_classification/models/cnn_lstm.py",
)
SETTINGS_CODE = (
    ("src/sar_classification/compression/dynamic_benchmark.py", "_require_idle", None),
    ("src/sar_classification/compression/dynamic_benchmark.py", "_power", None),
    (
        "src/sar_classification/compression/dynamic_benchmark.py",
        "_worker_environment",
        None,
    ),
)


class HistoricalUnavailable(ValueError):
    """Historical evidence is missing, unreadable or corrupt (reuse-only failure)."""


def _need(condition, message):
    if not condition:
        raise HistoricalUnavailable(message)


# ------------------------------------------------------------------ condition 1


INVENTORY_FIELDS = ["Path", "Bytes", "SHA256"]
HEX = frozenset("0123456789abcdef")


def read_inventory(path):
    """The Windows CSV inventory (Path, Bytes, SHA256), as relative POSIX names.

    The header and every row field are validated before conversion; any
    malformed content raises ``HistoricalUnavailable`` (unavailable evidence).
    """
    data = Path(path).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HistoricalUnavailable(f"Inventory is not UTF-8: {exc}") from exc
    reader = csv.DictReader(text.splitlines())
    _need(reader.fieldnames == INVENTORY_FIELDS, "Inventory header differs")
    rows = {}
    for number, row in enumerate(reader, start=2):
        values = [row.get(k) for k in INVENTORY_FIELDS]
        _need(
            None not in row
            and all(isinstance(v, str) and v for v in values)
            and values[1].isascii()
            and values[1].isdigit()
            and len(values[2]) == 64
            and set(values[2].lower()) <= HEX,
            f"Malformed inventory row {number}",
        )
        raw = PureWindowsPath(values[0])
        name = raw.as_posix()
        _need(
            not raw.anchor and ".." not in raw.parts and name not in rows,
            f"Unsafe or duplicate inventory entry: {name}",
        )
        rows[name] = (int(values[1]), values[2].lower())
    return rows, hashlib.sha256(data).hexdigest()


def integrity(root, inventory_path):
    """Every backup file matches its inventory; returns the evidence or a failure.

    A failure lists every missing, extra and differing file, so the record (and
    the decision identity built from it) changes whenever the evidence does.
    """
    root = Path(root)
    try:
        rows, digest = read_inventory(inventory_path)
        _need(root.is_dir(), f"Historical timing root is missing: {root}")
        present = {
            p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
        }
        differs = sorted(
            name
            for name in set(rows) & present
            if (root / name).stat().st_size != rows[name][0]
            or fingerprint(root / name) != rows[name][1]
        )
        missing, extra = sorted(set(rows) - present), sorted(present - set(rows))
        if missing or extra or differs:
            return {
                "status": "failed",
                "reason": "Backup files differ from their inventory",
                "inventory_sha256": digest,
                "missing": missing,
                "extra": extra,
                "differs": differs,
            }
        _need(len(rows) == FILE_COUNT, "Historical backup file count differs")
        _need(
            sum(s for s, _ in rows.values()) == TOTAL_BYTES,
            "Historical backup byte total differs",
        )
        for name, sha in FILES.items():
            _need(rows[name][1] == sha, f"Historical {name} differs")
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "passed",
        "files": len(rows),
        "bytes": TOTAL_BYTES,
        "inventory_sha256": digest,
        "key_files": FILES,
    }


def git(repo, *args):
    # UTF-8 explicitly: sources hold non-ASCII text and the locale code page
    # (cp1252 on Windows) would decode it differently from the working tree.
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout


CHECKOUT_CONFIG = ("-c", "core.autocrlf=false", "-c", "core.eol=lf")


@contextmanager
def detached_worktree(repo, revision=REVISION, parent=None):
    """A temporary detached worktree of the historical revision, removed afterwards.

    The checkout is byte-exact (no end-of-line conversion): schema-3 ``verify``
    binds the raw-byte digest of ``benchmark_campaign.py``, recorded from an LF
    working copy, so a ``core.autocrlf=true`` checkout would fail on CRLF bytes.
    """
    with TemporaryDirectory(dir=parent, prefix="sar-schema3-") as scratch:
        tree = Path(scratch) / "worktree"
        git(repo, *CHECKOUT_CONFIG, "worktree", "add", "--detach", str(tree), revision)
        try:
            yield tree
        finally:
            git(repo, "worktree", "remove", "--force", str(tree))


# Pins the main thread of the verify process to the registered CPUs before the
# historical module is imported, then runs it unchanged as ``python -m``. Schema-3
# ``verify`` rebuilds the plan with ``torch.cpu.get_capabilities()``, whose L1d and
# L2 cache sizes are those of the core the importing thread runs on: on this
# hybrid CPU an efficiency core reports 32 KiB / 2 MiB, the registered performance
# cores (CPUs 0, 2, 4, 6, the plan's ``affinity``) 48 KiB / 1.25 MiB, as stored.
# The plan also stores the process affinity (all 20 CPUs, unpinned), so only the
# thread is pinned: the process mask stays unchanged.
PINNED_MODULE = """
import ctypes, runpy, sys
kernel = ctypes.windll.kernel32
kernel.GetCurrentThread.restype = ctypes.c_void_p
kernel.SetThreadAffinityMask.restype = ctypes.c_size_t
thread = ctypes.c_void_p(kernel.GetCurrentThread())
mask = sum(1 << int(c) for c in sys.argv[1].split(","))
if not (
    kernel.SetThreadAffinityMask(thread, ctypes.c_size_t(mask))
    and kernel.SetThreadAffinityMask(thread, ctypes.c_size_t(mask)) == mask
):
    raise OSError("schema-3 verify could not pin its thread to CPUs " + sys.argv[1])
sys.argv = sys.argv[2:]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
"""


def schema3_verify(
    repo, roots, python, *, run=subprocess.run, parent=None, pin=os.name == "nt"
):
    """Run the original schema-3 ``verify`` from a detached ``04ad82e`` worktree.

    The command replays stored scores and performs no model inference. ``roots``
    carries the historical argument values (``benchmark-plan.json`` records them).
    On Windows its main thread is pinned to the registered CPUs before the
    historical module loads (``PINNED_MODULE``); the historical code runs
    unchanged and the process affinity mask is left as it is.
    """
    with detached_worktree(repo, parent=parent) as tree:
        head = git(tree, "rev-parse", "HEAD").strip()
        module = "sar_classification.compression.benchmark_campaign"
        affinity = ",".join(map(str, windows.AFFINITY))
        launcher = ["-c", PINNED_MODULE, affinity, module] if pin else ["-m", module]
        command = [
            str(python),
            *launcher,
            "verify",
            "--snapshot",
            roots["snapshot"],
            "--bundle",
            roots["bundle"],
            "--predictive-original",
            roots["predictive_original"],
            "--predictive-backup",
            roots["predictive_backup"],
            "--backup-inventory",
            roots["backup_inventory"],
            "--dynamic",
            roots["dynamic"],
            "--output",
            roots["output"],
        ]
        environment = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "PYTHONPATH")
        }
        environment["PYTHONPATH"] = str(tree / "src")
        result = run(
            command,
            cwd=tree,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    stdout = result.stdout.strip().splitlines()
    return {
        "status": "passed"
        if result.returncode == 0
        and any("Verified 120 matched pairs" in line for line in stdout)
        else "failed",
        "revision": head,
        "returncode": result.returncode,
        "stdout_tail": stdout[-5:],
        "stderr_tail": result.stderr.strip().splitlines()[-10:],
        "command": ["python", "-m", module, *command[len(launcher) + 1 :]],
        "main_thread_affinity": list(windows.AFFINITY) if pin else None,
        "checkout": "byte-exact detached worktree (core.autocrlf=false)",
        "inference": "none: verify replays stored scores",
    }


def root_plan(root):
    """The historical root's benchmark plan, read only if it matches its pin."""
    path = Path(root) / "benchmark-plan.json"
    try:
        digest = fingerprint(path)
    except OSError as exc:
        raise HistoricalUnavailable(
            f"Historical root benchmark plan unavailable: {type(exc).__name__}"
        ) from exc
    _need(
        digest == FILES["benchmark-plan.json"],
        "Historical root benchmark plan differs from its pinned SHA-256",
    )
    return json.loads(path.read_bytes().decode("utf-8"))


def schema3_roots(plan, root, inventory_path):
    """The schema-3 argument values recorded in the historical plan."""
    predictive = plan["predictive"]
    return {
        "snapshot": plan["snapshot"],
        "bundle": plan["bundle"],
        "predictive_original": predictive["original"],
        "predictive_backup": predictive["backup"],
        "backup_inventory": predictive["backup_inventory"],
        "dynamic": predictive["seed_57_dynamic"],
        "output": str(root),
        "historical_inventory": str(inventory_path),
    }


# ------------------------------------------------------------------ records


def load(root):
    """Historical plan, journal, result and the 240 worker records, digest-checked."""
    root = Path(root)
    try:
        for name, sha in FILES.items():
            _need(fingerprint(root / name) == sha, f"Historical {name} differs")
        plan = json.loads((root / "benchmark-plan.json").read_text(encoding="utf-8"))
        journal = json.loads(
            (root / "completed-groups.json").read_text(encoding="utf-8")
        )
        result = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
        groups = plan["groups"]
        _need(
            len(groups) == len(journal["groups"]) == 120,
            "Historical matched-pair journal is incomplete",
        )
        records = {}
        for group, entries in zip(groups, journal["groups"], strict=True):
            for identity, entry in zip(group, entries, strict=True):
                path = root / entry["record"]
                _need(
                    fingerprint(path) == entry["record_sha256"],
                    f"Historical record differs from its journal: {entry['record']}",
                )
                record = json.loads(path.read_text(encoding="utf-8"))
                _need(
                    [
                        record[k]
                        for k in ("seed", "mode", "candidate", "threads", "repetition")
                    ]
                    == identity
                    and record["status"] == "completed",
                    f"Historical record identity differs: {entry['record']}",
                )
                records[tuple(identity)] = {
                    "file": entry["record"],
                    "sha256": entry["record_sha256"],
                    "record": record,
                }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HistoricalUnavailable(f"{type(exc).__name__}: {exc}") from exc
    return plan, result, records


def exact_cells(records):
    """Exact per-worker summaries of every historical cell from raw durations."""
    cells = {}
    for (seed, mode, candidate, threads, rep), row in records.items():
        record = row["record"]
        for size, cell in record[mode].items():
            try:
                stats.check_raw(cell["raw_duration_ns"], matrix.TIMED)
                summary = stats.exact_summary(
                    cell["raw_duration_ns"], cell["processed_images"]
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise HistoricalUnavailable(
                    f"Historical raw durations invalid in {row['file']}: {exc}"
                ) from exc
            cells[(seed, mode, candidate, threads, size, rep)] = summary
    return cells


def _plan_metadata(root, plan_copy):
    """The registered benchmark-plan metadata from a fingerprint-verified copy."""
    pinned = FILES["benchmark-plan.json"]
    candidates = [Path(root) / "benchmark-plan.json"]
    if plan_copy is not None:
        candidates.append(Path(plan_copy))
    for path in candidates:
        try:
            if fingerprint(path) == pinned:
                return json.loads(path.read_bytes().decode("utf-8"))
        except OSError:
            continue
    raise HistoricalUnavailable(
        f"No copy of the historical benchmark plan verifies against {pinned[:8]}…"
    )


def verified_records(root, inventory_path, plan_copy=None):
    """Exact cells of the historical records that verify, and why the others do not.

    Returns ``(cells, failures)``: ``cells`` as ``exact_cells`` for verified records
    only; ``failures["global"]`` is the reason no record can be verified (inventory,
    plan metadata or journal unavailable), else None, and ``failures["records"]``
    maps each unverified record identity to its reason.
    """
    root = Path(root)
    try:
        rows, _ = read_inventory(inventory_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = f"historical inventory unavailable: {type(exc).__name__}: {exc}"
        return {}, {"global": reason, "records": {}}
    try:
        plan = _plan_metadata(root, plan_copy)
        journal_path = root / "completed-groups.json"
        pinned = FILES["completed-groups.json"]
        _need(
            fingerprint(journal_path) == pinned
            and rows.get("completed-groups.json")
            == (journal_path.stat().st_size, pinned),
            "Historical matched-pair journal differs from its pin or inventory",
        )
        journal = json.loads(journal_path.read_bytes().decode("utf-8"))
        _need(
            len(plan["groups"]) == len(journal["groups"]) == 120,
            "Historical matched-pair journal is incomplete",
        )
        pairs = [
            (tuple(identity), entry)
            for group, entries in zip(plan["groups"], journal["groups"], strict=True)
            for identity, entry in zip(group, entries, strict=True)
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = f"historical journal unavailable: {type(exc).__name__}: {exc}"
        return {}, {"global": reason, "records": {}}
    cells, failures = {}, {}
    for key, entry in pairs:
        name = str(entry.get("record"))
        try:
            path = root / name
            row = rows.get(PureWindowsPath(name).as_posix())
            _need(row is not None, f"{name} is not in the inventory")
            _need(path.is_file(), f"{name} is missing")
            _need(
                path.stat().st_size == row[0]
                and fingerprint(path) == row[1] == entry["record_sha256"],
                f"{name} differs from its inventory or journal",
            )
            record = json.loads(path.read_bytes().decode("utf-8"))
            _need(
                [
                    record[k]
                    for k in ("seed", "mode", "candidate", "threads", "repetition")
                ]
                == list(key)
                and record["status"] == "completed",
                f"{name} identity differs",
            )
            seed, mode, candidate, threads, rep = key
            own = {}
            for size, cell in record[mode].items():
                stats.check_raw(cell["raw_duration_ns"], matrix.TIMED)
                own[(seed, mode, candidate, threads, size, rep)] = stats.exact_summary(
                    cell["raw_duration_ns"], cell["processed_images"]
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures[key] = (
                str(exc)
                if isinstance(exc, HistoricalUnavailable)
                else f"{name}: {type(exc).__name__}: {exc}"
            )
            continue
        cells.update(own)
    return cells, {"global": None, "records": failures}


def historical_blocks(cells, family):
    """Historical matched-pair ratios (candidate over FP32) per seed and cell."""
    reference, candidate = f"{family}-FP32", f"{family}-DYN-LIN"
    blocks = {}
    for (seed, mode, model, threads, size, rep), summary in cells.items():
        if model != candidate:
            continue
        base = cells[(seed, mode, reference, threads, size, rep)]
        blocks.setdefault((seed, mode, threads, size), {})[rep] = stats.block_ratios(
            summary, base
        )
    return blocks


def historical_seed_levels(cells, family):
    """Seed-level absolute summaries and ratios of one family (exact)."""
    absolute = {}
    for (seed, mode, model, threads, size, rep), summary in cells.items():
        if model.startswith(family):
            absolute.setdefault((seed, mode, model, threads, size), {})[rep] = summary
    seed_absolute = {
        k: stats.seed_levels([v[r] for r in sorted(v)]) for k, v in absolute.items()
    }
    seed_ratios = {
        k: stats.seed_levels([v[r] for r in sorted(v)])
        for k, v in historical_blocks(cells, family).items()
    }
    return seed_absolute, seed_ratios


def cross_check(result, cells):
    """Exact historical C2 means agree with ``benchmark.json`` within typed tolerance."""
    seed_absolute, seed_ratios = historical_seed_levels(cells, "C2")
    disagreements = []
    for boundary, mode in MODES.items():
        for threads in windows.THREADS:
            for size in map(str, matrix.BATCH_SIZES):
                across = result[mode]["C2"]["across_seed_descriptive_statistics"]
                for role, model in (("fp32", "C2-FP32"), ("int8", "C2-DYN-LIN")):
                    exact = stats.exact_mean(
                        seed_absolute[(s, mode, model, threads, size)]["median_ms"]
                        for s in matrix.SEEDS
                    )
                    stored = across[role][str(threads)][size]["median_ms"]["mean"]
                    if not stats.close(float(exact), stored):
                        disagreements.append((boundary, threads, size, model))
                exact = stats.exact_mean(
                    seed_ratios[(s, mode, threads, size)]["latency_speedup"]
                    for s in matrix.SEEDS
                )
                stored = across["int8"][str(threads)][size]["median_paired_speedup"][
                    "mean"
                ]
                if not stats.close(float(exact), stored):
                    disagreements.append((boundary, threads, size, "speedup"))
    return disagreements


# ------------------------------------------------------------------ conditions 2, 4


def identity_condition(plan, records, registry):
    """Condition 2: every historical L0 record binds the registry identities."""
    failures = []
    for (seed, mode, candidate, threads, rep), row in records.items():
        if not candidate.startswith("L0"):
            continue
        entry = registry["sources"][f"{candidate}/{matrix.seed_key(seed)}"]
        record = row["record"]
        checkpoint = entry["checkpoint"]
        archive = entry["archive"] or {
            "sha256": checkpoint["sha256"],
            "bytes": checkpoint["serialized_size_bytes"],
        }
        ok = (
            record["checkpoint"]["sha256"] == checkpoint["sha256"]
            and record["checkpoint"]["serialized_size_bytes"]
            == checkpoint["serialized_size_bytes"]
            and record["archive"]["sha256"] == archive["sha256"]
            and record["archive"]["bytes"] == archive["bytes"]
            and record["archive"]["bytes"] == entry["bytes"]
        )
        if not ok:
            failures.append(row["file"])
    for seed in matrix.SEEDS:
        for name in ("L0-DYN-LIN",):
            entry = registry["sources"][f"{name}/{matrix.seed_key(seed)}"]
            if (
                plan["archives"][str(seed)][name]["sha256"]
                != entry["archive"]["sha256"]
            ):
                failures.append(f"plan archive {name} seed {seed}")
    return {
        "status": "passed" if not failures else "failed",
        "records_checked": sum(1 for k in records if k[2].startswith("L0")),
        "failures": failures,
    }


def settings_condition(plan, result, registry, code):
    """Condition 4: settings, counts, timer, row digests and schedule digests."""
    workloads = registry["workloads"]
    checks = {
        "intra_op_threads": plan["intra_op_threads"] == list(windows.THREADS),
        "thread_environment": all(
            r["record"]["thread_environment"]
            == {
                "OMP_NUM_THREADS": str(r["record"]["threads"]),
                "MKL_NUM_THREADS": str(r["record"]["threads"]),
            }
            for r in code["records"].values()
        ),
        "inter_op_threads": plan["inter_op_threads"] == windows.INTEROP_THREADS,
        "affinity": plan["affinity"] == list(windows.AFFINITY),
        "power": plan["power"]["ac_online"] is True
        and "381b4222-f694-41f0-9685-ff5bb260df2e" in plan["power"]["power_policy"],
        "idle_threshold": code["idle_threshold_unchanged"],
        "warmup": plan["warmup_batches"] == matrix.WARMUP,
        "timed": plan["timed_batches"] == matrix.TIMED,
        "repetitions": plan["repetitions"] == matrix.REPETITIONS,
        "batch_size_order": plan["batch_sizes"] == list(matrix.BATCH_SIZES),
        "timer": result["clock"] == "perf_counter_ns",
        "ordered_rows": all(
            plan["workloads"][m]["ordered_rows_sha256"]
            == workloads[m]["ordered_rows_sha256"]
            for m in MODES.values()
        ),
        "schedules": all(
            plan["workloads"][m]["schedules"][s]["schedule_sha256"]
            == workloads[m]["schedules"][s]["schedule_sha256"]
            for m in MODES.values()
            for s in map(str, matrix.BATCH_SIZES)
        ),
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
    }


# ------------------------------------------------------------------ condition 5


def _strip_docstring(body):
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _find(tree, qualname):
    node = tree
    for part in qualname.split("."):
        node = next(
            n
            for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part
        )
    return node


def _project(node, projection):
    node = ast.parse(ast.unparse(node)).body[0]
    node.body = _strip_docstring(node.body)
    if projection == "cpu":
        # Remove the optional keywords (synchronize: CUDA, 9.2.5b; final_output:
        # opt-in capture of the last timed output, 9.2.5d) and keep the default
        # branch of each, which is the historical CPU loop.
        kept = [
            (a, d)
            for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
            if a.arg not in OPTIONAL_TIMER_KEYWORDS
        ]
        node.args.kwonlyargs = [a for a, _ in kept]
        node.args.kw_defaults = [d for _, d in kept]

        class CpuBranch(ast.NodeTransformer):
            def visit_If(self, item):
                test = item.test
                if (
                    isinstance(test, ast.Compare)
                    and isinstance(test.left, ast.Name)
                    and test.left.id in OPTIONAL_TIMER_KEYWORDS
                    and isinstance(test.ops[0], ast.Is)
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value is None
                ):
                    kept = []
                    for statement in item.body:
                        visited = self.visit(statement)
                        kept += visited if isinstance(visited, list) else [visited]
                    return kept
                return self.generic_visit(item)

        node = CpuBranch().visit(node)
    elif projection == "l0_candidate":
        # Drop raise-only guards taken only for the compact combined candidate
        # (added by 85028ad; never taken for L0-DYN-LIN).
        class CompactGuard(ast.NodeTransformer):
            def visit_If(self, item):
                test = ast.unparse(item.test)
                if (
                    test.endswith("== COMPACT_CANDIDATE")
                    and not item.orelse
                    and all(isinstance(s, ast.Raise) for s in item.body)
                ):
                    return None
                return self.generic_visit(item)

        node = CompactGuard().visit(node)
    elif projection == "recurrent":
        body = []
        for statement in node.body:
            body.append(statement)
            if isinstance(statement, ast.If) and "HybridCNNLSTM" in ast.unparse(
                statement.test
            ):
                break
        node.body = body
    return ast.dump(ast.fix_missing_locations(node), include_attributes=False)


def _source(repo, revision, path):
    return git(repo, "show", f"{revision}:{path}")


def compare_function(repo, path, name, projection, historical, reviewed):
    try:
        old = _project(
            _find(ast.parse(_source(repo, historical, path)), name), projection
        )
        new = _project(
            _find(ast.parse(_source(repo, reviewed, path)), name), projection
        )
    except (StopIteration, subprocess.CalledProcessError, SyntaxError) as exc:
        return {"path": path, "name": name, "equal": False, "error": repr(exc)}
    return {
        "path": path,
        "name": name,
        "projection": projection or "whole function, docstring excluded",
        "historical_sha256": hashlib.sha256(old.encode()).hexdigest(),
        "reviewed_sha256": hashlib.sha256(new.encode()).hexdigest(),
        "equal": old == new,
    }


def _callable_statements(node):
    """The statements that build the timed ``forward`` callable.

    ``forward = logits_forward(model)`` and the ``if collate is not None:`` block
    that follows it (the preprocessing-inclusive wrapper).
    """
    body = node.body
    for index, statement in enumerate(body[:-1]):
        following = body[index + 1]
        if (
            isinstance(statement, ast.Assign)
            and ast.unparse(statement) == "forward = logits_forward(model)"
            and isinstance(following, ast.If)
            and ast.unparse(following.test) == "collate is not None"
        ):
            return ast.dump(
                ast.Module(body=[statement, following], type_ignores=[]),
                include_attributes=False,
            )
    raise LookupError("timed callable statements not found")


def timed_callable_condition(repo, reviewed, historical=REVISION):
    """The Windows timed callable against the historical worker's (AST)."""
    (old_path, old_name), (new_path, new_name) = TIMED_CALLABLE
    row = {"path": new_path, "name": new_name, "projection": "timed_callable"}
    try:
        old = _callable_statements(
            _find(ast.parse(_source(repo, historical, old_path)), old_name)
        )
        new = _callable_statements(
            _find(ast.parse(_source(repo, reviewed, new_path)), new_name)
        )
    except (
        LookupError,
        StopIteration,
        subprocess.CalledProcessError,
        SyntaxError,
    ) as exc:
        return {**row, "equal": False, "error": repr(exc)}
    return {
        **row,
        "historical": f"{old_path}:{old_name}",
        "historical_sha256": hashlib.sha256(old.encode()).hexdigest(),
        "reviewed_sha256": hashlib.sha256(new.encode()).hexdigest(),
        "equal": old == new,
    }


def timed_path_condition(repo, reviewed, historical=REVISION):
    functions = [
        compare_function(repo, p, n, proj, historical, reviewed)
        for p, n, proj in TIMED_PATH
    ]
    functions.append(timed_callable_condition(repo, reviewed, historical))
    models = []
    for path in MODEL_FILES:
        try:
            old = ast.dump(ast.parse(_source(repo, historical, path)))
            new = ast.dump(ast.parse(_source(repo, reviewed, path)))
            models.append({"path": path, "equal": old == new})
        except (subprocess.CalledProcessError, SyntaxError) as exc:
            models.append({"path": path, "equal": False, "error": repr(exc)})
    settings = [
        compare_function(repo, p, n, proj, historical, reviewed)
        for p, n, proj in SETTINGS_CODE
    ]
    ok = all(f["equal"] for f in functions) and all(m["equal"] for m in models)
    return {
        "status": "passed" if ok else "failed",
        "historical_revision": historical,
        "reviewed_revision": reviewed,
        "functions": functions,
        "model_files": models,
        "settings_code": settings,
        "note": "AST comparison of the registered timed-path functions and of the "
        "timed callable the Windows timer receives directly; the timer's opt-in "
        "final_output capture (last timed output only, stored after its duration "
        "is read, checked outside the timer) is removed by projection; helpers "
        "called from them are audited at implementation review",
    }


# ------------------------------------------------------------------ evaluation


def evaluate_conditions(root, inventory_path, registry, repo, reviewed, verify):
    """Conditions 1, 2, 4 and 5 (metadata and recomputation; condition 3 separate).

    ``verify`` is the recorded schema-3 verify evidence. Returns the outcomes and
    the reason historical evidence is unavailable, if it is.
    """
    outcome = {
        "1": {"integrity": integrity(root, inventory_path), "schema3_verify": verify}
    }
    outcome["1"]["status"] = (
        "passed"
        if outcome["1"]["integrity"]["status"] == "passed"
        and verify["status"] == "passed"
        else "failed"
    )
    unavailable = None
    try:
        plan, result, records = load(root)
        cells = exact_cells(records)
        disagreements = cross_check(result, cells)
        _need(
            not disagreements,
            f"Exact historical C2 means disagree with benchmark.json: {disagreements}",
        )
    except HistoricalUnavailable as exc:
        unavailable = str(exc)
    if unavailable is None:
        outcome["2"] = identity_condition(plan, records, registry)
        timed = timed_path_condition(repo, reviewed)
        idle = next(f for f in timed["settings_code"] if f["name"] == "_require_idle")[
            "equal"
        ]
        outcome["4"] = settings_condition(
            plan,
            result,
            registry,
            {"records": records, "idle_threshold_unchanged": idle},
        )
        outcome["5"] = timed
    else:
        for key in ("2", "4"):
            outcome[key] = {"status": NOT_EVALUATED, "reason": unavailable}
        outcome["5"] = timed_path_condition(repo, reviewed)
    outcome["6"] = {
        "status": "rule_of_use",
        "rule": "Imported records are compared only with records of the same "
        "historical matched blocks; no imported record is paired with a fresh one",
    }
    outcome["7"] = {
        "status": "rule_of_use",
        "rule": "Historical sampled working set stays descriptive; definitive L0 "
        "memory comes from fresh isolated workers",
    }
    return outcome, unavailable


def fresh_sentinel_inputs(seed_absolute, seed_ratios):
    """Fresh five-seed means per cell from the 60 C2 triplet blocks (exact)."""
    values = {}
    for boundary in windows.BOUNDARIES:
        for threads in windows.THREADS:
            for size in map(str, matrix.BATCH_SIZES):
                cell = (boundary, threads, size)
                for model in SENTINEL_MODELS:
                    rows = [
                        seed_absolute.get((s, boundary, threads, size, model))
                        for s in matrix.SEEDS
                    ]
                    if any(r is None for r in rows):
                        raise ValueError("Fresh C2 blocks are incomplete")
                    values[(*cell, model)] = stats.exact_mean(
                        r["median_ms"] for r in rows
                    )
                rows = [
                    seed_ratios.get((s, boundary, threads, size, "C2-DYN-LIN"))
                    for s in matrix.SEEDS
                ]
                if any(r is None for r in rows):
                    raise ValueError("Fresh C2 blocks are incomplete")
                values[(*cell, "speedup")] = stats.exact_mean(
                    r["latency_speedup"] for r in rows
                )
    return values


def verified_sentinel_inputs(cells, failures):
    """Per-comparison historical values from verified records only.

    Each of the 36 keys maps to an exact value, or to a ``str`` reason when a
    required record is unverified (the comparison is then ``not_evaluated``).
    """
    values = {}
    for boundary, mode in MODES.items():
        for threads in windows.THREADS:
            for size in map(str, matrix.BATCH_SIZES):
                for quantity in (*SENTINEL_MODELS, "speedup"):
                    key = (boundary, threads, size, quantity)
                    if failures["global"] is not None:
                        values[key] = failures["global"]
                        continue
                    models = SENTINEL_MODELS if quantity == "speedup" else (quantity,)
                    needed = [
                        (s, mode, m, threads, size, r)
                        for s in matrix.SEEDS
                        for m in models
                        for r in range(1, matrix.REPETITIONS + 1)
                    ]
                    absent = [k for k in needed if k not in cells]
                    if absent:
                        reasons = sorted(
                            {
                                failures["records"].get(
                                    (k[0], k[1], k[2], k[3], k[5]),
                                    f"record seed {k[0]} {k[2]} threads {k[3]} "
                                    f"repetition {k[5]} batch size {k[4]} absent",
                                )
                                for k in absent
                            }
                        )
                        values[key] = (
                            f"{len(absent)} required historical cells unverified: "
                            + "; ".join(reasons[:3])
                            + ("; …" if len(reasons) > 3 else "")
                        )
                        continue
                    reps = range(1, matrix.REPETITIONS + 1)
                    if quantity == "speedup":
                        # As ``historical_seed_levels``: per-repetition ratios of
                        # the matched pair, then seed levels, then the mean.
                        values[key] = stats.exact_mean(
                            stats.seed_levels(
                                [
                                    stats.block_ratios(
                                        cells[
                                            (s, mode, "C2-DYN-LIN", threads, size, r)
                                        ],
                                        cells[(s, mode, "C2-FP32", threads, size, r)],
                                    )
                                    for r in reps
                                ]
                            )["latency_speedup"]
                            for s in matrix.SEEDS
                        )
                    else:
                        values[key] = stats.exact_mean(
                            stats.seed_levels(
                                [
                                    cells[(s, mode, quantity, threads, size, r)]
                                    for r in reps
                                ]
                            )["median_ms"]
                            for s in matrix.SEEDS
                        )
    return values


def historical_sentinel_inputs(cells):
    seed_absolute, seed_ratios = historical_seed_levels(cells, "C2")
    values = {}
    for boundary, mode in MODES.items():
        for threads in windows.THREADS:
            for size in map(str, matrix.BATCH_SIZES):
                for model in SENTINEL_MODELS:
                    values[(boundary, threads, size, model)] = stats.exact_mean(
                        seed_absolute[(s, mode, model, threads, size)]["median_ms"]
                        for s in matrix.SEEDS
                    )
                values[(boundary, threads, size, "speedup")] = stats.exact_mean(
                    seed_ratios[(s, mode, threads, size)]["latency_speedup"]
                    for s in matrix.SEEDS
                )
    return values


def sentinel(fresh, historical, unavailable=None):
    """The 36 comparisons.

    ``historical`` is None when no comparison can be computed (all
    ``not_evaluated`` with ``unavailable``); otherwise a per-key value, where a
    ``str`` is the reason that comparison is ``not_evaluated``.
    """
    rows = []
    for boundary in windows.BOUNDARIES:
        for threads in windows.THREADS:
            for size in map(str, matrix.BATCH_SIZES):
                for quantity in (*SENTINEL_MODELS, "speedup"):
                    key = (boundary, threads, size, quantity)
                    row = {
                        "workload": boundary,
                        "threads": threads,
                        "batch_size": int(size),
                        "quantity": "mean_seed_median_latency_ms"
                        if quantity != "speedup"
                        else "mean_C2-DYN-LIN_over_C2-FP32_latency_speedup",
                        "model": quantity if quantity != "speedup" else None,
                        "fresh": stats.as_text(fresh[key]),
                    }
                    missing = unavailable if historical is None else historical[key]
                    if historical is None or isinstance(missing, str):
                        row.update(
                            status=NOT_EVALUATED,
                            reason=missing,
                            historical=None,
                            passed=None,
                        )
                    else:
                        h, f = historical[key], fresh[key]
                        if quantity == "speedup":
                            limit = SPEEDUP_TOLERANCE
                            lower, upper = h - limit, h + limit
                            rule = "|fresh - historical| <= 3/100"
                        else:
                            limit = LATENCY_TOLERANCE
                            lower, upper = h * (1 - limit), h * (1 + limit)
                            rule = "|fresh - historical| <= historical x 1/20"
                        row.update(
                            status="evaluated",
                            historical=stats.as_text(h),
                            lower=stats.as_text(lower),
                            upper=stats.as_text(upper),
                            rule=rule,
                            fresh_float=float(f),
                            historical_float=float(h),
                            passed=lower <= f <= upper,
                        )
                    rows.append(row)
    return rows


def decide(conditions, comparisons):
    """Mechanical branch: import only if conditions 1-5 pass and all 36 pass."""
    failed = [
        k for k in ("1", "2", "3", "4", "5") if conditions[k]["status"] != "passed"
    ]
    if conditions["3"]["status"] != "passed":
        return {
            "branch": None,
            "classification": "fatal_platform_runtime_incompatibility",
            "reasons": ["condition 3 failed"],
        }
    reasons = [f"condition {k} {conditions[k]['status']}" for k in failed]
    unevaluated = [c for c in comparisons if c["status"] == NOT_EVALUATED]
    failing = [c for c in comparisons if c["status"] == "evaluated" and not c["passed"]]
    if unevaluated:
        reasons.append(f"{len(unevaluated)} sentinel comparisons not evaluated")
    if failing:
        reasons.append(f"{len(failing)} sentinel comparisons failed")
    if len(comparisons) != 36:
        reasons.append("sentinel does not hold 36 comparisons")
    if reasons:
        return {
            "branch": "rerun",
            "classification": "reuse_only_failure",
            "reasons": reasons,
        }
    return {
        "branch": "import",
        "classification": "import",
        "reasons": ["all conditions hold and all 36 sentinel comparisons pass"],
    }


def decision_body(
    plan_sha,
    c2_receipts,
    historical_identity,
    conditions,
    comparisons,
    sequence,
):
    outcome = decide(conditions, comparisons)
    return {
        "schema_version": matrix.SCHEMA,
        "kind": "l0-branch-decision",
        "platform": windows.PLATFORM,
        "plan_sha256": plan_sha,
        "c2_blocks": c2_receipts,
        "historical": historical_identity,
        "conditions": conditions,
        "sentinel": {
            "definition": {
                "latency": "five-seed mean of seed-level median latency within "
                "+/-1/20 of the historical mean, per model (24)",
                "speedup": "five-seed mean C2-DYN-LIN/C2-FP32 latency speedup "
                "within +/-3/100 of the historical mean (12)",
                "arithmetic": "exact rationals from integer nanoseconds; inclusive",
                "nature": "operational drift checks, not equivalence tests",
            },
            "comparisons": comparisons,
            "passed": all(c["passed"] is True for c in comparisons),
        },
        **outcome,
        "activated_budget": windows.activated_budget(outcome["branch"])
        if outcome["branch"]
        else None,
        "sealed_after_sequence": sequence,
    }


def historical_identity(root, inventory_path):
    """Digests and verification state of the historical evidence the decision binds.

    Rebuilt independently by offline verification: the inventory digest and the
    full integrity outcome (every missing, extra or differing file) change
    whenever the historical evidence does.
    """
    identity = {"revision": REVISION, "canonical_plan": CANONICAL_PLAN, "files": FILES}
    try:
        identity["inventory_sha256"] = hashlib.sha256(
            Path(inventory_path).read_bytes()
        ).hexdigest()
    except OSError as exc:
        identity["inventory_sha256"] = None
        identity["inventory_error"] = type(exc).__name__
    identity["root"] = str(root)
    identity["inventory"] = str(inventory_path)
    identity["integrity"] = integrity(root, inventory_path)
    return identity


def imported_l0(root):
    """Seed-level imported L0 timing (exact) under the import branch."""
    _, _, records = load(root)
    cells = exact_cells(records)
    seed_absolute, seed_ratios = historical_seed_levels(cells, "L0")
    used = {
        row["file"]: row["sha256"]
        for (s, m, c, t, r), row in records.items()
        if c.startswith("L0")
    }
    return seed_absolute, seed_ratios, dict(sorted(used.items())), record_sha256(used)
