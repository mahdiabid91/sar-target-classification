"""Operate the frozen OpenSARShip combined compression study on verified evidence."""

import argparse
import errno
import json
import shutil
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import TensorDataset

from .._campaign_artifacts import fingerprint, record_sha256
from .._campaign_lock import campaign_lock
from ..training.checkpoint_resolution import resolve_checkpoint
from ..training.corrected_artifacts import require, same_record
from . import combined_ledger as ledger
from .campaign_results import SCHEDULES
from .combined_artifact import BATCHES, CANDIDATE, CONFIG, round_trip
from .combined_results import (
    aggregate,
    compatibility,
    parent_binding,
    verify_result,
)
from .combined_runtime import qualify_runtime, synthetic_structure
from .combined_sources import (
    ANCESTOR,
    PARENT,
    PROTOCOL_SHA,
    Sources,
    git,
    verified_sources,
)
from .predictive_campaign import _publish
from .quantize_dynamic import _C2
from .static_pilot import _score_with_logits
from .structured_pruning import REPO, SEEDS, state_digest

FIXTURE = "docs/results/opensarship_combined_compression/synthetic_structure.json"
EXECUTION = ("pilot", "remaining", "resume", "retry")
MODES = (
    "preflight",
    "synthetic",
    "plan",
    *EXECUTION,
    "status",
    "recover",
    "authorize",
    "interruption",
    "aggregate",
    "verify",
    "backup-pilot",
    "backup-final",
    "verify-backup",
)


def disjoint(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def validate_paths(output, paths):
    require(
        disjoint(output, REPO)
        and all(disjoint(output, p.resolve()) for p in asdict(paths).values()),
        "Campaign output overlaps source or evidence",
    )
    require(
        disjoint(output, paths.class_aware.parent)
        and disjoint(output, paths.static.parent),
        "Campaign output overlaps a registered backup",
    )
    require(
        not any(
            (p / "plan.json").is_file() or (p / "study/plan.json").is_file()
            for p in output.parents
        ),
        "Output nested inside campaign evidence",
    )


_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT


def unsafe_entry(path):
    """Reject links, junctions and any other reparse point without following them.

    ``Path.is_junction`` exists only from Python 3.12, so the Windows reparse
    attribute is read from ``lstat`` instead. It covers junctions and all other
    reparse points on every supported interpreter.
    """
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if is_junction is not None and is_junction():
        return True
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return bool(attributes & _REPARSE_POINT)


def inventory(root):
    result = {}
    for p in root.rglob("*"):
        require(
            p == p.resolve() and not unsafe_entry(p),
            "Unsafe evidence path",
        )
        if p.is_file() and p != root / "campaign.lock":
            result[p.relative_to(root).as_posix()] = {
                "bytes": p.stat().st_size,
                "sha256": fingerprint(p),
            }
    return result


def revision(expected):
    require(
        expected
        and git("rev-parse", "HEAD").decode().strip() == expected
        and not git("status", "--porcelain").strip(),
        "Clean independently reviewed implementation revision required",
    )
    return expected


def plan_body(args, evidence, runtime, commit):
    fixture = json.loads(git("cat-file", "blob", commit + ":" + FIXTURE))
    require(
        same_record(
            runtime,
            {
                "current": evidence["runtime"],
                "historical": evidence["runtime"],
                "differences": {},
                "implementation_revision": commit,
                "predictive_revision": evidence["predictive_revision"],
                "default_device": "cpu",
                "deterministic_warn_only": False,
                "production_dynamic_oracle": "passed",
            },
        ),
        "Runtime differs from the approved environment",
    )
    return {
        "schema_version": 1,
        "study": "opensarship-combined-compression",
        "candidate": CANDIDATE,
        "protocol_sha256": PROTOCOL_SHA,
        "implementation_revision": commit,
        "implementation_tree": git("rev-parse", commit + "^{tree}").decode().strip(),
        "evidence": evidence,
        "runtime": runtime,
        "fixture": fixture,
        "budget": ledger.BUDGET,
        "schedules": SCHEDULES,
        "parity": {
            "sizes": list(BATCHES),
            "synthetic_offsets": [0] * 6,
            "validation_offsets": [0, 128, 0, 0, 0, 0],
        },
        "thresholds": {
            "macro_f1_pp": -1,
            "balanced_accuracy_pp": -1,
            "minority_f1_pp": -2,
            "each_minority_tp": -1,
            "minimum_bytes_saved": 1,
        },
        "output": str(args.output),
        "source_paths": {k: str(v) for k, v in asdict(args.paths).items()},
    }


def publish_plan(root, plan):
    root.parent.mkdir(parents=True, exist_ok=True)
    require(not root.exists(), "Immutable campaign root already exists")
    with TemporaryDirectory(dir=root.parent) as stage:
        folder = Path(stage) / "study"
        (folder / "ledger").mkdir(parents=True)
        (folder / "attempts").mkdir()
        ledger.publish(folder / "plan.json", plan)
        folder.rename(root)


def restore(directory, record, model):
    hashes = record["artifact_sha256" if model == PARENT else "fitting_artifact_sha256"]
    source = resolve_checkpoint(
        directory, expected_mode="corrected", recorded_hashes=hashes
    )
    require(
        source.dtype == torch.float32
        and source.epoch == record["epoch"]
        and source.role == "validation_selected_best"
        and source.sha256
        == record["checkpoint_sha256" if model == PARENT else "sha256"]
        and source.serialized_size_bytes == record["serialized_size_bytes"]
        and source.config.model == (CONFIG if model == PARENT else _C2)
        and state_digest(source.model.state_dict()) == record["tensor_state_sha256"],
        "Restored FP32 checkpoint differs from registered identity",
    )
    return source.model.eval()


def score(model, receiver, inputs, entry, run):
    dataset = TensorDataset(
        inputs.images, torch.tensor(inputs.labels, dtype=torch.long)
    )
    captures = {}
    for size in ("32", "1"):
        ledger.charge(run, entry, f"{model}-{size}")
        metrics, predictions = _score_with_logits(
            receiver, dataset, inputs.labels, int(size)
        )
        captures[size] = {
            "metrics": metrics,
            "identifiers": [r.identifier for r in inputs.samples],
            "targets": list(inputs.labels),
            "ordered_rows_sha256": inputs.record["ordered_rows_sha256"],
            "batch_sizes": predictions.pop("batch_schedule"),
            **predictions,
        }
    return captures


def execute(entry, run, root, plan, context, inputs):
    _, directories, historical, _, _, _, rows = context
    seed = str(entry["seed"])
    sources = plan["evidence"]["sources"][seed]
    observations, checks = {}, {}
    try:
        with torch.inference_mode(), torch.autocast("cpu", enabled=False):
            for name in (ANCESTOR, PARENT):
                model = restore(directories[seed][name], sources[name], name)
                observations[name] = score(name, model, inputs, entry, run)
                checks[name] = compatibility(
                    observations[name]["32"], historical[seed][name]
                )
            ledger.charge(run, entry, "convert")
            restored, structure = round_trip(
                model,
                parent_binding(sources[PARENT]),
                run / "compact.pt",
                inputs.images,
            )
            observations[CANDIDATE] = score(CANDIDATE, restored, inputs, entry, run)
        result = {
            "schema_version": 1,
            "reservation_sha256": record_sha256(entry),
            "runtime_sha256": record_sha256(plan["runtime"]),
            "sources": sources,
            "numerical_oracle": True,
            "observations": observations,
            "compatibility": checks,
            "structure": structure,
        }
        verify_result(result, entry, plan, run, historical, rows)
        pointer = ledger.publish(run / "completion.json", result)
    except BaseException as exc:
        if not (run / "completion.json").exists():
            category = (
                "external_interruption"
                if isinstance(exc, KeyboardInterrupt)
                else "recoverable_io"
                if isinstance(exc, OSError)
                and (
                    exc.errno in {errno.ENOSPC, errno.EIO, errno.EBUSY, errno.ETIMEDOUT}
                    or getattr(exc, "winerror", None) in {32, 33, 112}
                )
                else "invalid"
            )
            ledger.publish(
                run / "failure.json",
                {
                    "category": category,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "entry_sha256": record_sha256(entry),
                },
            )
        raise
    ledger.publish(root / "ledger" / f"{entry['number']:03}.sealed", pointer)


def pilot_review(root, plan, done):
    require("57" in done, "A sealed pilot is required")
    review = ledger.read(root / "review.json")
    pilot = done["57"]
    n = next(
        e["number"]
        for p in sorted((root / "ledger").glob("*.json"))
        if record_sha256(e := ledger.read(p)) == pilot["reservation_sha256"]
    )
    require(
        review["plan"] == ledger.identity(root / "plan.json")
        and review["runtime_sha256"] == record_sha256(plan["runtime"])
        and review["pilot_receipt"]
        == ledger.identity(root / "ledger" / f"{n:03}.sealed")
        and review["operator"]
        == ledger.read(root / "ledger" / f"{n:03}.json")["operator"]
        and review["reviewer"].strip()
        and review["reviewer"].strip().casefold()
        != review["operator"].strip().casefold()
        and review["date"]
        and review["reason"].strip()
        and review["available_bytes"] >= 4 * pilot["structure"]["archive"]["bytes"],
        "Independent pilot review differs",
    )
    return ledger.identity(root / "review.json")


def report_for(root, plan, context, *, recover=False):
    _, _, historical, standalone, _, _, rows = context
    done, attempts, failures = ledger.scan(
        root, plan, historical, rows, recover=recover
    )
    try:
        if (root / "review.json").exists():
            pilot_review(root, plan, done)
        if (root / "release.json").exists():
            release = ledger.read(root / "release.json")
            manifest = release["pilot_inventory"]
            require(
                release["review"] == pilot_review(root, plan, done)
                and release["plan"] == ledger.identity(root / "plan.json")
                and manifest["kind"] == "pilot"
                and release["inventory"]
                == {
                    "canonical_sha256": record_sha256(manifest),
                    "file_sha256": sha256(ledger.wire(manifest)).hexdigest(),
                },
                "Invalid pilot release",
            )
            # This copy of the verified pilot inventory travels in the final backup.
            current = inventory(root)
            require(
                all(current.get(k) == v for k, v in manifest["files"].items())
                and {"plan.json", "review.json"} <= manifest["files"].keys(),
                "Pilot evidence changed after review",
            )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        failures["pilot_review"] = {"category": "invalid", "reason": str(exc)}
    return (
        done,
        attempts,
        failures,
        aggregate(plan, done, attempts, failures, historical, standalone),
    )


def verify_backup(destination, plan, context, kind=None):
    record = ledger.read(destination / "inventory.json")
    root = destination / "study"
    require(
        record["kind"] in ("pilot", "final")
        and (kind is None or record["kind"] == kind)
        and same_record(inventory(root), record["files"])
        and same_record(ledger.read(root / "plan.json"), plan),
        "Backup inventory or plan differs",
    )
    done, _, failures, result = report_for(root, plan, context)
    if record["kind"] == "pilot":
        require(set(done) == {"57"} and not failures, "Pilot backup has invalid scope")
        pilot_review(root, plan, done)
    else:
        verify_aggregate(root, result)
    require(
        record_sha256(result) == record["aggregate_sha256"],
        "Independent backup replay differs",
    )
    return ledger.identity(destination / "inventory.json")


def make_backup(root, backup, plan, context, result, kind):
    backup.parent.mkdir(parents=True, exist_ok=True)
    require(not backup.exists(), "Fresh backup destination required")
    before = inventory(root)
    with TemporaryDirectory(dir=backup.parent) as staging:
        stage = Path(staging) / "verified"
        dest = stage / "study"
        dest.mkdir(parents=True)
        (dest / "ledger").mkdir()
        (dest / "attempts").mkdir()
        for relative in before:
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        require(same_record(before, inventory(root)), "Campaign changed during backup")
        ledger.publish(
            stage / "inventory.json",
            {"kind": kind, "files": before, "aggregate_sha256": record_sha256(result)},
        )
        verify_backup(stage, plan, context, kind)
        stage.rename(backup)
    return verify_backup(backup, plan, context, kind)


def summary(result):
    return (
        f"# Combined compression validation\n\nStatus: {result['status']}. "
        f"Retained candidate: {result['selection']}.\n\n"
        f"Sealed seeds: {', '.join(result['seeds']) or 'none'}. "
        f"Charged attempts: {result['charged_attempts']}.\n"
    )


def verify_aggregate(root, result):
    folder = root / "aggregates" / record_sha256(result)
    require(
        same_record(ledger.read(folder / "results.json"), result)
        and (folder / "summary.md").read_bytes() == summary(result).encode()
        and ledger.read(folder / "receipt.json")
        == ledger.identity(folder / "results.json"),
        "Published aggregate differs",
    )


def operate(args, plan, context):
    root, mode = args.output, args.mode
    done, attempts, failures, result = report_for(
        root, plan, context, recover=mode in (*EXECUTION, "recover")
    )
    if mode in ("status", "recover"):
        return {
            k: result[k]
            for k in ("status", "pending", "attempts", "failures", "charged_passes")
        }
    if mode == "authorize":
        require(set(done) == {"57"} and not failures, "Valid pilot required for review")
        e = attempts[-1]["entry"]
        record = ledger.approval(
            root,
            plan,
            args.reason,
            e["operator"],
            args.reviewer,
            {
                "pilot_receipt": ledger.identity(
                    root / "ledger" / f"{e['number']:03}.sealed"
                ),
                "available_bytes": shutil.disk_usage(root).free,
            },
        )
        require(
            record["available_bytes"]
            >= 4 * done["57"]["structure"]["archive"]["bytes"],
            "Insufficient remaining disk capacity",
        )
        ledger.publish(root / "review.json", record)
        return pilot_review(root, plan, done)
    if mode in ("backup-pilot", "backup-final"):
        kind = mode.split("-")[1]
        if kind == "pilot":
            require(set(done) == {"57"} and not failures, "Valid pilot required")
            review = pilot_review(root, plan, done)
        else:
            verify_aggregate(root, result)
        if args.backup.exists():
            pointer = verify_backup(args.backup, plan, context, kind)
            saved = ledger.read(args.backup / "inventory.json")
            require(
                saved["aggregate_sha256"] == record_sha256(result),
                "Existing backup belongs to a different campaign state",
            )
            current = inventory(root)
            if kind == "pilot":
                current.pop("release.json", None)
            require(
                same_record(current, saved["files"]),
                "Existing backup inventory differs from source",
            )
        else:
            pointer = make_backup(root, args.backup, plan, context, result, kind)
        if kind == "pilot":
            release = {
                "review": review,
                "backup": str(args.backup),
                "inventory": pointer,
                "pilot_inventory": ledger.read(args.backup / "inventory.json"),
                "plan": ledger.identity(root / "plan.json"),
            }
            if (root / "release.json").exists():
                require(
                    same_record(ledger.read(root / "release.json"), release),
                    "Pilot release differs",
                )
            else:
                ledger.publish(root / "release.json", release)
        return pointer
    if mode in ("aggregate", "verify"):
        folder = root / "aggregates" / record_sha256(result)
        if mode == "aggregate" and not folder.exists():
            folder.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=folder.parent) as temp:
                stage = Path(temp) / "aggregate"
                stage.mkdir()
                pointer = ledger.publish(stage / "results.json", result)
                (stage / "summary.md").write_bytes(summary(result).encode())
                ledger.publish(stage / "receipt.json", pointer)
                stage.rename(folder)
        verify_aggregate(root, result)
        return {
            "aggregate": str(folder),
            "status": result["status"],
            "sha256": record_sha256(result),
        }
    if mode == "interruption":
        require(
            attempts
            and failures.get(str(args.seed), {}).get("category") == "unclassified"
            and args.seed == attempts[-1]["entry"]["seed"],
            "Only an unsealed external interruption can be documented",
        )
        entry = attempts[-1]["entry"]
        details = ledger.approval(
            root, plan, args.reason, entry["operator"], args.reviewer, {}
        )
        run = ledger.run_dir(root, entry["number"])
        run.mkdir(exist_ok=True)
        return ledger.publish(
            run / "failure.json",
            {
                "category": "external_interruption",
                "reason": args.reason,
                "entry_sha256": record_sha256(entry),
                "authorization": details,
            },
        )
    require(mode in EXECUTION and args.operator.strip(), "Execution operator required")
    if len(done) == len(SEEDS):
        require(not failures, "Campaign integrity failure blocks execution")
        return {"completed": list(done)}
    seed = next(s for s in SEEDS if str(s) not in done)
    require(
        not failures or mode == "retry",
        "Existing failure requires independent technical retry review",
    )
    if mode == "retry":
        require(
            seed == args.seed
            and failures.get(str(seed), {}).get("category") in ledger.TECHNICAL,
            "Seed is ineligible for retry",
        )
    require(mode != "pilot" or seed == 57, "Pilot already sealed")
    require(mode != "remaining" or seed > 57, "Pilot must precede remaining seeds")
    continuation = None
    if seed > 57:
        release = ledger.read(root / "release.json")
        require(
            release["inventory"]
            == verify_backup(Path(release["backup"]), plan, context, "pilot"),
            "Verified pilot backup required",
        )
        continuation = ledger.identity(root / "release.json")
    retry = (
        ledger.approval(
            root,
            plan,
            args.reason,
            args.operator,
            args.reviewer,
            {"failure": failures[str(seed)]},
        )
        if mode == "retry"
        else None
    )
    _, _, _, _, part, verify, rows = context
    inputs = part.materialize(verify)
    require(
        same_record(inputs.record["rows"], rows),
        "Preprocessed validation fingerprints differ",
    )
    seeds = [seed] if seed == 57 or mode == "retry" else range(seed, 62)
    for seed in seeds:
        if seed > 57 and seed != seeds[0]:
            require(
                release["inventory"]
                == verify_backup(Path(release["backup"]), plan, context, "pilot"),
                "Pilot backup changed before reservation",
            )
        entry, run = ledger.reserve(
            root,
            plan,
            attempts,
            done,
            failures,
            seed,
            args.operator,
            continuation,
            retry,
        )
        execute(entry, run, root, plan, context, inputs)
        done, attempts, failures, _ = report_for(root, plan, context)
        require(
            str(seed) in done and not failures,
            "Newly published seed failed independent replay",
        )
    return {"completed": list(done)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    for field in fields(Sources):
        parser.add_argument("--" + field.name.replace("_", "-"), type=Path)
    for name in ("output", "backup", "report"):
        parser.add_argument("--" + name, type=Path)
    for name in ("reason", "reviewer", "operator", "reviewed-revision"):
        parser.add_argument("--" + name, default="")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args(argv)
    if args.mode == "synthetic":
        require(
            args.predictive and args.report,
            "Supply predictive evidence and a fresh report path",
        )
        runtime = qualify_runtime(args.predictive.resolve())
        report = args.report.resolve()
        require(
            disjoint(report, REPO) and disjoint(report, args.predictive.resolve()),
            "Choose an external report path",
        )
        _publish(report, synthetic_structure())
        return {
            "report": str(report),
            "sha256": fingerprint(report),
            "runtime": runtime,
        }
    require(
        all(getattr(args, f.name) is not None for f in fields(Sources)),
        "Supply all immutable evidence roots",
    )
    args.paths = Sources(
        **{f.name: getattr(args, f.name).resolve() for f in fields(Sources)}
    )
    if args.mode != "preflight":
        require(args.output is not None, "Supply campaign --output")
        args.output = args.output.resolve()
        validate_paths(args.output, args.paths)
    if args.mode.startswith("backup-") or args.mode == "verify-backup":
        require(args.backup is not None, "Supply separate --backup")
        args.backup = args.backup.resolve()
        validate_paths(args.backup, args.paths)
        require(
            disjoint(args.backup, args.output), "Overlapping campaign and backup roots"
        )
    runtime = (
        qualify_runtime(args.paths.predictive)
        if args.mode in (*EXECUTION, "plan")
        else None
    )
    with verified_sources(args.paths) as context:
        evidence = context[0]
        if args.mode == "preflight":
            if args.report:
                validate_paths(args.report.resolve(), args.paths)
                _publish(args.report.resolve(), evidence)
            return evidence
        if args.mode == "plan":
            plan = plan_body(args, evidence, runtime, revision(args.reviewed_revision))
            publish_plan(args.output, plan)
            return ledger.identity(args.output / "plan.json")
        planroot = (
            args.backup / "study" if args.mode == "verify-backup" else args.output
        )
        plan = ledger.read(planroot / "plan.json")
        expected = plan_body(
            args, evidence, plan["runtime"], plan["implementation_revision"]
        )
        require(same_record(plan, expected), "Immutable plan or evidence differs")
        if runtime:
            revision(plan["implementation_revision"])
            require(
                same_record(runtime, plan["runtime"]),
                "Planned execution runtime differs",
            )
        if args.mode == "verify-backup":
            return verify_backup(args.backup, plan, context)
        with campaign_lock(args.output / "campaign.lock"):
            return operate(args, plan, context)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
