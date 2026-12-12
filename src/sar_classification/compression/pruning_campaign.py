"""Plan, execute, resume and independently replay the bounded pruning campaign."""

import argparse
import csv
import json
import os
import pickle
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .._campaign_artifacts import fingerprint, record_sha256
from .._campaign_lock import campaign_lock
from ..analysis.model_selection_spec import effective_template
from ..campaign import _attempt_paths, _timestamp
from ..training.checkpoint import new_directory
from ..training.checkpoint_resolution import resolve_checkpoint
from ..training.corrected_artifacts import (
    read_record,
    require,
    required_file,
    same_record,
)
from ..training.corrected_experiment import train_corrected_experiment
from .predictive_campaign import _publish, _restore, _same_or_publish
from .pruning_fit import (
    TRAIN_BATCHES,
    PruningWarmStart,
    compare_capture,
    observation_binding,
    replay,
)
from .pruning_plan import (
    BUDGET,
    build_plan,
    development,
    gpu_runtime,
    key,
    preflight,
    validate_plan,
)
from .pruning_results import aggregate, summary
from .structured_pruning import COUNTS, REPO, SEEDS, arm_config, state_digest

TECHNICAL = ("interrupted", "io", "resource")
INVALID_EVIDENCE = (
    ValueError,
    TypeError,
    OSError,
    LookupError,
    RuntimeError,
    EOFError,
    pickle.UnpicklingError,
    OverflowError,
)


def ledger(root, plan, *, budget=BUDGET, allowed=None):
    require((root / "ledger").is_dir(), "Missing reservation ledger")
    entries = []
    counts = Counter()
    digest = record_sha256(plan)
    for i, path in enumerate(sorted((root / "ledger").glob("*.json")), 1):
        entry = read_record(path)
        k = key(entry["arm"], entry["seed"])
        counts[k] += 1
        require(
            i <= budget["max_attempts"]
            and path.name == f"{i:03}.json"
            and entry["number"] == i
            and k in plan["runs"]
            and (allowed is None or k in allowed)
            and entry["attempt"] == counts[k]
            and entry["plan_sha256"] == digest
            and entry["reservation"] == [8, 136]
            and (
                entry["retry"] is None
                if counts[k] == 1
                else entry["retry"]["category"] in TECHNICAL
                and entry["retry"]["reason"].strip()
            ),
            "Invalid or noncontiguous attempt ledger",
        )
        entries.append(entry)
    require(len(entries) - len(counts) <= 2, "Study retry limit exceeded")
    registered = {directory(root, e) for e in entries}
    require(
        all(p in registered for p in (root / "runs").glob("*/*/attempt-*")),
        "Unreserved attempt directory",
    )
    receipts = {receipt_path(root, entry) for entry in entries}
    require(
        all(p in receipts for p in (root / "ledger").glob("*.sealed")),
        "Unreserved completion receipt",
    )
    return entries


def directory(root, entry):
    path = (
        root / "runs" / entry["arm"] / _attempt_paths(entry["seed"], entry["attempt"])
    )
    require(path == path.resolve(), "Unsafe attempt directory")
    return path


def receipt_path(root, entry):
    return root / "ledger" / f"{entry['number']:03}.sealed"


def reserve(
    root,
    plan,
    entries,
    arm,
    seed,
    retry,
    *,
    budget=BUDGET,
    allowed=None,
    continuation_sha256=None,
):
    require(allowed is None or key(arm, seed) in allowed, "Unregistered fitting cell")
    count = sum((e["arm"], e["seed"]) == (arm, seed) for e in entries)
    n = len(entries) + 1
    extra = n - len({(e["arm"], e["seed"]) for e in entries} | {(arm, seed)})
    require(
        n <= budget["max_attempts"]
        and n * 8 <= budget["max_epochs"]
        and n * 136 <= budget["max_updates"]
        and extra <= 2,
        "Study attempt/epoch/update budget exhausted",
    )
    require(
        (count == 0 and retry is None)
        or (
            count > 0
            and retry
            and retry["category"] in TECHNICAL
            and retry["reason"].strip()
        ),
        "Explicit documented technical retry required",
    )
    entry = {
        "number": n,
        "arm": arm,
        "seed": seed,
        "attempt": count + 1,
        "plan_sha256": record_sha256(plan),
        "reservation": [8, 136],
        "retry": retry,
        "started_utc": _timestamp(),
        **({"continuation_sha256": continuation_sha256} if continuation_sha256 else {}),
    }
    _publish(root / "ledger" / f"{n:03}.json", entry)
    entries.append(entry)
    return entry


def original_path(root, family, seed):
    return root / "originals" / f"{family}-seed-{seed:04}.json"


def original(root, plan, family, seed):
    spec = plan["runs"][key(f"{family}-Control", seed)]
    binding = observation_binding(
        record_sha256(plan), spec, spec["initial_state_sha256"], 0
    )
    return replay(
        read_record(original_path(root, family, seed)),
        plan["inputs"]["phases"]["validation"],
        binding,
    )


def completion(root, plan, entry, *, canonical=None, archived_state=None):
    run = directory(root, entry)
    arm, seed = entry["arm"], entry["seed"]
    spec = plan["runs"][key(arm, seed)]
    phase = plan["inputs"]["phases"]["validation"]
    baseline = (
        canonical
        if canonical is not None
        else original(root, plan, arm.split("-")[0], seed)
    )
    summary = read_record(run / "summary.json")
    resolved = resolve_checkpoint(
        run, expected_mode="corrected", tensors=archived_state is None
    )
    require(
        resolved.role == "validation_selected_best"
        and resolved.config.execution.seed == seed
        and same_record(effective_template(resolved.config), spec["config"])
        and summary["completed_epochs"] == 8
        and summary["stopping_reason"] == "max_epochs",
        "Completed run differs from planned recipe",
    )
    env = read_record(run / "environment.json")
    inputs = env.pop("inputs")
    require(
        same_record(env, {**plan["runtime"], "seed": seed}),
        "Completed runtime differs from plan",
    )
    for p, identity in plan["inputs"]["phases"].items():
        require(
            all(
                inputs[p][k] == identity[k]
                for k in (
                    "partition",
                    "samples",
                    "ordered_identifiers_sha256",
                    "ordered_identifier_labels_sha256",
                )
            ),
            f"Recorded {p} phase differs",
        )
    updates = read_record(run / "updates.json")
    require(
        updates == {"epochs": 8, "successful_batch_sizes": TRAIN_BATCHES * 8},
        "Incomplete successful updates",
    )
    state = (
        archived_state
        if archived_state is not None
        else state_digest(resolved.model.state_dict())
    )
    digest = record_sha256(plan)
    raw = replay(
        read_record(run / "epoch_zero.json"),
        phase,
        observation_binding(digest, spec, spec["initial_state_sha256"], 0),
    )
    tuned = replay(
        read_record(run / "selected.json"),
        phase,
        observation_binding(digest, spec, state, resolved.epoch),
    )
    if canonical is not None:
        compare_capture(raw, canonical)
        loss = read_record(run / "resolved_loss.json")
        require(
            same_record(
                {k: loss[k] for k in spec["resolved_loss"]}, spec["resolved_loss"]
            ),
            "Planned loss differs",
        )
    elif arm.endswith("-Control"):
        require(
            same_record(raw, baseline), "Control differs from original at epoch zero"
        )
    report = read_record(run / "validation/evaluation.json")
    require(
        all(same_record(v, report[k]) for k, v in tuned["metrics"].items()),
        "Reload score disagrees with trainer",
    )
    with (run / "validation/predictions.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = [
            (r["identifier"], int(r["target"]), int(r["prediction"]))
            for r in csv.DictReader(file)
        ]
    require(
        rows
        == list(
            zip(
                tuned["identifiers"],
                tuned["targets"],
                tuned["predictions"],
                strict=True,
            )
        ),
        "Selected row-level predictions disagree",
    )
    hashes = {
        **resolved.fitting_artifact_sha256,
        **{
            name: fingerprint(required_file(run, name))
            for name in ("updates.json", "selected.json", "epoch_zero.json")
        },
    }
    if canonical is not None:
        hashes["progress.json"] = fingerprint(required_file(run, "progress.json"))
        require(
            read_record(run / "progress.json") == {"successful_updates": 136},
            "Incomplete progress record",
        )
        hashes["resources.json"] = fingerprint(required_file(run, "resources.json"))
        memory = read_record(run / "resources.json")["peak_reserved_gpu_bytes"]
        require(type(memory) is int and memory > 0, "Invalid measured GPU peak")
    pointer = {
        "path": (run / "best_model.pt").relative_to(root).as_posix(),
        "sha256": resolved.sha256,
        "state_sha256": state,
        "bytes": resolved.serialized_size_bytes,
        "config_sha256": spec["config_sha256"],
        "epoch": resolved.epoch,
    }
    seal = {
        "schema_version": 1 if canonical is None else 2,
        "reservation_sha256": record_sha256(entry),
        "plan_sha256": digest,
        "original_record_sha256": record_sha256(baseline),
        "artifact_sha256": hashes,
        "checkpoint": pointer,
        "successful_updates": 136,
        "epochs": 8,
        "phase": "pilot" if seed == 57 else "definitive",
    }
    return seal, {
        "raw": raw,
        "tuned": tuned,
        "checkpoint": pointer,
        "training_seconds": summary["training_seconds"],
        **(
            {"total_fitting_seconds": summary["total_fitting_seconds"]}
            if canonical is not None
            else {}
        ),
    }


def _failed(run):
    failure = run / "failure.json"
    if failure.exists():
        record = read_record(failure)
        require(
            record.keys() == {"category", "reason"}
            and record["category"] in (*TECHNICAL, "invalid")
            and isinstance(record["reason"], str)
            and record["reason"].strip(),
            "Malformed failure record",
        )
        return {
            "status": "interrupted" if record["category"] in TECHNICAL else "invalid",
            **record,
        }
    path = run / "summary.json"
    if path.exists():
        status = read_record(path)
        require(
            status["status"] in ("running", "failed"), "Unrecognized trainer status"
        )
        if status["status"] == "failed":
            error = status.get("error", "")
            category = (
                "interrupted" if error.startswith("KeyboardInterrupt") else "invalid"
            )
            return {
                "status": "interrupted" if category == "interrupted" else "invalid",
                "category": category,
                "reason": error,
            }
    return {
        "status": "interrupted",
        "category": "interrupted",
        "reason": "Reserved attempt has no completed trainer summary",
    }


def scan(root, plan, entries, *, recover=False, canonical_records=None):
    completed, failures, originals, history = {}, {}, {}, []
    for family in ("C2", "L0") if canonical_records is None else ():
        for seed in SEEDS:
            path = original_path(root, family, seed)
            if path.exists():
                try:
                    originals[key(family, seed)] = original(root, plan, family, seed)
                except INVALID_EVIDENCE as exc:
                    failures[key(family, seed)] = {
                        "status": "invalid",
                        "reason": str(exc),
                    }
    for entry in entries:
        k = key(entry["arm"], entry["seed"])
        run = directory(root, entry)
        marker = run / "completion.json"
        receipt = receipt_path(root, entry)
        previous = failures.pop(k, None)
        try:
            require(
                k not in completed
                and (
                    not entry["retry"]
                    or previous
                    and previous.get("category") in TECHNICAL
                    and entry["retry"]["category"] == previous["category"]
                ),
                "Retry history disagrees with previous attempt",
            )
            require(
                not receipt.exists() or marker.is_file(),
                "Sealed attempt lost its completion evidence",
            )
            if marker.exists() or (
                (run / "summary.json").exists()
                and read_record(run / "summary.json")["status"] == "completed"
            ):
                canonical = None if canonical_records is None else canonical_records[k]
                seal, item = completion(root, plan, entry, canonical=canonical)
                if marker.exists():
                    _same_or_publish(marker, seal, False)
                if receipt.exists() or recover:
                    if not marker.exists():
                        _publish(marker, seal)
                    _same_or_publish(
                        receipt, {"completion_sha256": record_sha256(seal)}, recover
                    )
                    completed[k] = item
                else:
                    failures[k] = {
                        "status": "incomplete",
                        "reason": "Verified trainer output awaits resume to seal it",
                    }
            else:
                failures[k] = _failed(run)
        except INVALID_EVIDENCE as exc:
            completed.pop(k, None)
            failures[k] = {"status": "invalid", "reason": str(exc)}
        history.append({**entry, **failures.get(k, {"status": "completed"})})
    return originals, completed, failures, history


def partial_observations(root, plan, entries, completed, failures):
    raw = {}
    for entry in entries:
        k = key(entry["arm"], entry["seed"])
        path = directory(root, entry) / "epoch_zero.json"
        if k in completed or not path.is_file():
            continue
        spec = plan["runs"][k]
        binding = observation_binding(
            record_sha256(plan), spec, spec["initial_state_sha256"], 0
        )
        try:
            data = replay(
                read_record(path), plan["inputs"]["phases"]["validation"], binding
            )
            require(
                k not in raw or same_record(raw[k], data),
                "Epoch-zero evidence differs across retries",
            )
            raw[k] = data
        except INVALID_EVIDENCE as exc:
            failures[k] = {"status": "invalid", "reason": str(exc)}
    return raw


def train(root, plan, entry, bundle, *, canonical=None):
    arm, seed = entry["arm"], entry["seed"]
    family = arm.split("-")[0]
    run = directory(root, entry)
    require(not run.exists(), "Attempt already exists")
    try:
        source = _restore(plan["sources"][key(family, seed)])
        if canonical is None:
            warm = PruningWarmStart(
                source,
                plan["runs"][key(arm, seed)],
                plan["runs"][key(f"{family}-Control", seed)],
                plan["inputs"]["phases"],
                record_sha256(plan),
                original_path(root, family, seed),
            )
        else:
            from .pruning_fit import SharedWarmStart

            warm = SharedWarmStart(
                source,
                plan["runs"][key(arm, seed)],
                None,
                plan["inputs"]["phases"],
                record_sha256(plan),
                canonical,
            )
            torch.cuda.reset_peak_memory_stats()
        with (
            torch.autocast("cuda", enabled=False),
            torch.autocast("cpu", enabled=False),
        ):
            train_corrected_experiment(
                arm_config(arm, seed, run),
                bundle / "OpenSARShip",
                bundle / "historical_archive",
                warm_start=warm,
            )
        seal, _ = completion(root, plan, entry, canonical=canonical)
        _publish(run / "completion.json", seal)
        _publish(receipt_path(root, entry), {"completion_sha256": record_sha256(seal)})
    except BaseException as exc:
        category = (
            "interrupted"
            if isinstance(exc, KeyboardInterrupt)
            else "resource"
            if isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError))
            else "io"
            if isinstance(exc, OSError)
            else "invalid"
        )
        run.mkdir(exist_ok=True, parents=True)
        _publish(
            run / "failure.json",
            {"category": category, "reason": f"{type(exc).__name__}: {exc}"},
        )
        raise


def schedule(root, plan, mode, entries, bundle, retry_arm, retry_seed, reason):
    _, completed, failures, _ = scan(root, plan, entries, recover=True)
    if mode == "retry":
        k = key(retry_arm, retry_seed)
        previous = failures.get(k, {})
        require(
            previous.get("category") in TECHNICAL and reason and reason.strip(),
            "Retry requires an interrupted technical attempt and operator reason",
        )
        todo = [
            (
                retry_arm,
                retry_seed,
                {
                    "category": previous["category"],
                    "reason": reason,
                    "previous_failure": previous,
                },
            )
        ]
    else:
        pilot = mode == "pilot" or (
            mode == "resume" and not any(entry["seed"] > 57 for entry in entries)
        )
        seeds = (57,) if pilot else range(58, 62)
        if not pilot:
            require(
                all(key(a, 57) in completed for a in COUNTS),
                "Six sealed seed-57 pilots required",
            )
        todo = [
            (a, s, None)
            for s in seeds
            for a in COUNTS
            if key(a, s) not in completed and key(a, s) not in failures
        ]
    for arm, seed, retry in todo:
        family = arm.split("-")[0]
        if not original_path(root, family, seed).exists():
            require(
                not any(
                    e["seed"] == seed
                    and e["arm"].startswith(family + "-")
                    and (
                        receipt_path(root, e).exists()
                        or (directory(root, e) / "completion.json").exists()
                    )
                    for e in entries
                ),
                "Previously published original observation is missing",
            )
        entry = reserve(root, plan, entries, arm, seed, retry)
        print(f"Starting {key(arm, seed)} attempt {entry['attempt']}", flush=True)
        train(root, plan, entry, bundle)
    return {
        "new_attempts": len(todo),
        "unresolved": {
            k: v
            for k, v in failures.items()
            if not (mode == "retry" and k == key(retry_arm, retry_seed))
        },
    }


def _publish_summary(path, content):
    if path.exists():
        require(
            path.read_text(encoding="utf-8") == content, "Published summary changed"
        )
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(content.encode("utf-8"))
    try:
        os.link(temp.name, path)
    finally:
        Path(temp.name).unlink()


def run(args):
    if args.mode == "preflight":
        sources, _, _ = preflight(args.snapshot.resolve())
        return {
            k: {
                field: s[field]
                for field in (
                    "path",
                    "epoch",
                    "role",
                    "sha256",
                    "serialized_size_bytes",
                )
            }
            for k, s in sources.items()
        }
    root = args.output.resolve()
    if args.mode == "plan":
        snapshot, bundle = args.snapshot.resolve(), args.bundle.resolve()
        require(not root.exists(), "Campaign output already exists")
        require(
            not any(
                root.is_relative_to(p) or p.is_relative_to(root)
                for p in (snapshot, bundle, REPO)
            ),
            "Choose a separate pruning output root",
        )
        report = read_record(args.structure.resolve())
        root.parent.mkdir(parents=True, exist_ok=True)
        plan = build_plan(snapshot, bundle, report, root.parent)
        validate_plan(plan)
        new_directory(root, snapshot, bundle)
        (root / "ledger").mkdir()
        (root / "originals").mkdir()
        _publish(root / "plan.json", {"plan": plan, "sha256": record_sha256(plan)})
        return {"plan_sha256": record_sha256(plan), "runs": len(plan["runs"])}
    record = read_record(root / "plan.json")
    plan = record["plan"]
    require(record_sha256(plan) == record["sha256"], "Plan fingerprint differs")
    if args.mode == "status":
        entries = ledger(root, plan)
        attempts = []
        for entry in entries:
            run_dir = directory(root, entry)
            progress = run_dir / "updates.json"
            updates = read_record(progress) if progress.is_file() else {}
            failure = run_dir / "failure.json"
            attempts.append(
                {
                    **entry,
                    "sealed": receipt_path(root, entry).is_file(),
                    "finished_epochs": updates.get("epochs", 0),
                    "updates_in_finished_epochs": len(
                        updates.get("successful_batch_sizes", [])
                    ),
                    "failure": read_record(failure) if failure.is_file() else None,
                }
            )
        return {
            "attempts_reserved": len(entries),
            "epochs_charged": 8 * len(entries),
            "updates_charged": 136 * len(entries),
            "attempts": attempts,
        }
    with campaign_lock(root / "campaign.lock"):
        validate_plan(plan)
        entries = ledger(root, plan)
        if args.mode in ("aggregate", "verify"):
            originals, completed, failures, history = scan(root, plan, entries)
            raw = partial_observations(root, plan, entries, completed, failures)
            results = aggregate(plan, originals, completed, failures, history, raw)
            results["plan_sha256"] = record["sha256"]
            digest = record_sha256(results)
            dest = root / "aggregates" / digest
            if args.mode == "aggregate":
                dest.mkdir(parents=True, exist_ok=True)
                _same_or_publish(dest / "results.json", results, True)
                _publish_summary(dest / "summary.md", summary(results))
            else:
                _same_or_publish(dest / "results.json", results, False)
                require(
                    (dest / "summary.md").read_text(encoding="utf-8")
                    == summary(results),
                    "Summary differs",
                )
                require(
                    len(completed) == 30 and not failures,
                    "Study incomplete or invalid; inspect aggregate",
                )
            return {
                "report": str(dest),
                "verified_runs": len(completed),
                "failures": failures,
                "selection": {
                    f: r["candidate"] for f, r in results["selection"].items()
                },
            }
        require(
            same_record(gpu_runtime(), plan["runtime"]),
            "GPU execution environment changed",
        )
        snapshot, bundle = args.snapshot.resolve(), args.bundle.resolve()
        sources, fitting, study = preflight(snapshot)
        require(
            same_record(sources, plan["sources"])
            and same_record(development(bundle, fitting, study), plan["inputs"]),
            "Source or development identity changed",
        )
        return schedule(
            root, plan, args.mode, entries, bundle, args.arm, args.seed, args.reason
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "preflight",
            "plan",
            "pilot",
            "remaining",
            "resume",
            "retry",
            "status",
            "verify",
            "aggregate",
        ),
    )
    parser.add_argument("--snapshot", type=Path, default=Path("/fitting"))
    parser.add_argument("--bundle", type=Path, default=Path("/bundle"))
    parser.add_argument("--output", type=Path, default=Path("/output/study"))
    parser.add_argument(
        "--structure", type=Path, default=Path("/output/structure.json")
    )
    parser.add_argument("--arm", choices=tuple(COUNTS))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--reason")
    args = parser.parse_args(argv)
    if (args.mode == "retry" and not all((args.arm, args.seed, args.reason))) or (
        args.mode != "retry" and any((args.arm, args.seed, args.reason))
    ):
        parser.error("--arm, --seed and --reason belong together on an explicit retry")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
