"""Operate the frozen class-aware OpenSARShip pruning campaign."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .._campaign_artifacts import fingerprint, record_sha256
from .._campaign_lock import campaign_lock
from ..campaign import _timestamp
from ..training.corrected_artifacts import read_record, require, same_record
from . import class_aware_plan as protocol
from . import pruning_campaign as campaign
from .class_aware_history import audit, historical_copy
from .class_aware_plan import BUDGET, ORDER, STUDY
from .class_aware_results import aggregate
from .predictive_campaign import _publish, _same_or_publish
from .pruning_plan import development, gpu_runtime, key, preflight
from .structured_pruning import FOLLOWUP, REPO, SEEDS

PILOT = ORDER[:8]


def check_order(entries):
    first = [key(e["arm"], e["seed"]) for e in entries if e["attempt"] == 1]
    require(
        first == ORDER[: len(first)], "Fitting reservations depart from frozen order"
    )


def pilot_evidence(root, entries, completed):
    require(all(k in completed for k in PILOT), "Eight sealed pilots required")
    result = {}
    for entry in entries:
        k = key(entry["arm"], entry["seed"])
        if k in PILOT and campaign.receipt_path(root, entry).is_file():
            run = campaign.directory(root, entry)
            result[k] = {
                "receipt": read_record(campaign.receipt_path(root, entry)),
                "total_fitting_seconds": completed[k]["total_fitting_seconds"],
                "peak_reserved_gpu_bytes": read_record(run / "resources.json")[
                    "peak_reserved_gpu_bytes"
                ],
                "attempt_bytes": sum(
                    p.stat().st_size for p in run.rglob("*") if p.is_file()
                ),
            }
    require(result.keys() == set(PILOT), "Missing pilot receipt")
    return result


def authorization(root, plan, pilots, *, operator=None, hours=None):
    target = root / "continuation.json"
    expected = {
        "plan_sha256": record_sha256(plan),
        "pilots": pilots,
        "imports": {
            k: v for k, v in plan["imports"].items() if k.endswith("/seed-0057")
        },
    }
    require(len(expected["imports"]) == 4, "Four pilot imports required")
    if target.exists() or operator is None:
        record = read_record(target)
    else:
        record = {
            **expected,
            "operator": operator,
            "authorized_utc": _timestamp(),
            "available_seconds": 3600 * hours,
            "free_disk_bytes": shutil.disk_usage(root).free,
            "free_gpu_bytes": torch.cuda.mem_get_info()[0],
        }
    require(
        all(same_record(v, record[k]) for k, v in expected.items())
        and record["operator"].strip()
        and record["authorized_utc"]
        and math.isfinite(record["available_seconds"])
        and record["available_seconds"]
        >= 4 * sum(p["total_fitting_seconds"] for p in pilots.values())
        and record["free_gpu_bytes"]
        >= max(p["peak_reserved_gpu_bytes"] for p in pilots.values())
        and record["free_disk_bytes"]
        >= 4 * sum(p["attempt_bytes"] for p in pilots.values()),
        "Operational continuation identity or capacity differs",
    )
    if not target.exists():
        _publish(target, record)
    return record


def execute(root, plan, canonical, entries, done, failures, args):
    mode = args.mode
    authorized = (root / "continuation.json").exists()
    signoff = None
    if authorized or mode in ("authorize", "remaining"):
        pilots = pilot_evidence(root, entries, done)
        if mode == "authorize":
            require(not failures, "Unresolved attempt during pilot review")
            return authorization(
                root, plan, pilots, operator=args.operator, hours=args.available_hours
            )
        signoff = record_sha256(authorization(root, plan, pilots))
        require(
            all(
                e.get("continuation_sha256") == (signoff if e["seed"] > 57 else None)
                for e in entries
            ),
            "Reservation continuation binding differs",
        )
    require(
        not any(e["seed"] > 57 for e in entries) or authorized,
        "Missing continuation authorization",
    )
    if mode == "retry":
        k = key(args.arm, args.seed)
        failed = failures.get(k, {})
        require(
            failed.get("category") in campaign.TECHNICAL
            and args.reason.strip()
            and (args.seed == 57 or authorized),
            "Explicit technical retry required",
        )
        todo = [k]
        retry = {
            "category": failed["category"],
            "reason": args.reason,
            "previous_failure": failed,
        }
    else:
        require(
            not failures, "Resolve interrupted or invalid attempts before continuing"
        )
        retry = None
        order = (
            ORDER[8:]
            if mode == "remaining" or (mode == "resume" and authorized)
            else PILOT
        )
        todo = [k for k in order if k not in done]
    for k in todo:
        spec = plan["runs"][k]
        entry = campaign.reserve(
            root,
            plan,
            entries,
            spec["arm"],
            spec["seed"],
            retry,
            budget=BUDGET,
            allowed=ORDER,
            continuation_sha256=signoff if spec["seed"] > 57 else None,
        )
        campaign.train(root, plan, entry, args.bundle.resolve(), canonical=canonical[k])
    return {
        "new_attempts": len(todo),
        "charged_epochs": len(entries) * 8,
        "charged_updates": len(entries) * 136,
    }


def isolated(root, args):
    protected = [
        REPO,
        args.backups.resolve(),
        args.snapshot.resolve(),
        args.bundle.resolve(),
    ]
    require(
        not any(root.is_relative_to(p) or p.is_relative_to(root) for p in protected),
        "Follow-up output overlaps a protected input",
    )


def _run(args):
    torch.set_num_threads(2)
    require(
        protocol._lf_sha256(REPO / protocol.PROTOCOL) == protocol.PROTOCOL_HASH,
        "Frozen follow-up protocol differs",
    )
    root = args.output.resolve()
    isolated(root, args)
    sources = fitting = study = None
    offline = args.mode in ("aggregate", "verify", "verify-pilot", "status")
    if not offline:
        sources, fitting, study = preflight(args.snapshot.resolve())
    if args.mode == "plan":
        require(not root.exists(), "Campaign already published")
        require(
            not any(
                (p / "plan.json").exists() or (p / "study/plan.json").exists()
                for p in root.parents
            ),
            "Choose a new output root outside existing campaign evidence",
        )
    elif args.mode != "preflight":
        require(
            read_record(root / "plan.json")["plan"]["study"] == STUDY,
            "Expected dedicated follow-up output",
        )
    with historical_copy(args.backups.resolve()) as old_root:
        if offline:
            sources = read_record(root / "plan.json")["plan"]["sources"]
        old, imports = audit(old_root, sources)
        if args.mode == "preflight":
            return {
                "original_plan_sha256": protocol.PLAN,
                "original_aggregate_sha256": protocol.RESULT,
                "source_epochs": {k: v["epoch"] for k, v in sources.items()},
                "imported_epochs": {
                    k: v["checkpoint"]["epoch"] for k, v in imports.items()
                },
                "original_runtime": old["runtime"],
                "replay_status": "pending DGX replay",
            }
        if args.mode == "plan":
            root.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root.parent) as stage:
                staged = Path(stage) / STUDY
                (staged / "ledger").mkdir(parents=True)
                (staged / "records").mkdir()
                plan = protocol.build(
                    staged,
                    old_root,
                    old,
                    imports,
                    sources,
                    fitting,
                    study,
                    args.bundle.resolve(),
                    read_record(args.cpu_structure),
                    read_record(args.structure),
                    args.reviewed_revision,
                )
                protocol.validate(staged, plan, old, imports)
                digest = record_sha256(plan)
                _publish(staged / "plan.json", {"plan": plan, "sha256": digest})
                _publish(
                    staged / "plan-file.json",
                    {
                        "file_sha256": fingerprint(staged / "plan.json"),
                        "plan_sha256": digest,
                    },
                )
                staged.rename(root)
            return {
                "plan_sha256": digest,
                "file_sha256": fingerprint(root / "plan.json"),
                "imports": len(imports),
                "replays": 50,
            }
        with campaign_lock(root / "campaign.lock"):
            wrapper = read_record(root / "plan.json")
            plan, digest = wrapper["plan"], wrapper["sha256"]
            require(
                record_sha256(plan) == digest
                and read_record(root / "plan-file.json")
                == {
                    "file_sha256": fingerprint(root / "plan.json"),
                    "plan_sha256": digest,
                },
                "Published plan changed",
            )
            canonical = protocol.validate(root, plan, old, imports)
            if args.mode in ("verify", "verify-pilot"):
                for archive in imports.values():
                    protocol.selected_checkpoint(old_root, archive)
            if not offline:
                require(
                    same_record(gpu_runtime(), plan["runtime"])
                    and same_record(sources, plan["sources"])
                    and same_record(
                        development(args.bundle.resolve(), fitting, study),
                        plan["inputs"],
                    ),
                    "Current inputs or runtime differ",
                )
            entries = campaign.ledger(root, plan, budget=BUDGET, allowed=ORDER)
            check_order(entries)
            _, done, failures, attempts = campaign.scan(
                root, plan, entries, recover=not offline, canonical_records=canonical
            )
            for e, attempt in zip(entries, attempts, strict=True):
                k = key(e["arm"], e["seed"])
                receipt = campaign.receipt_path(root, e)
                progress = campaign.directory(root, e) / "progress.json"
                if progress.is_file():
                    try:
                        count = read_record(progress)["successful_updates"]
                        require(
                            type(count) is int and 0 <= count <= 136,
                            "Invalid successful update count",
                        )
                        attempt["recorded_successful_updates"] = count
                    except campaign.INVALID_EVIDENCE as exc:
                        failures[k] = {"status": "invalid", "reason": str(exc)}
                        attempt.update(failures[k])
                        done.pop(k, None)
                else:
                    attempt["recorded_successful_updates"] = 0
                if k in done and receipt.is_file():
                    done[k].update(read_record(receipt))
            if args.mode == "status":
                return {
                    "plan_sha256": digest,
                    "imports": len(imports),
                    "completed": len(done),
                    "attempts": attempts,
                    "charged_epochs": 8 * len(entries),
                    "charged_updates": 136 * len(entries),
                    "failures": failures,
                }
            if args.mode in ("aggregate", "verify", "verify-pilot"):
                continuation = None
                if (root / "continuation.json").exists() or any(
                    e["seed"] > 57 for e in entries
                ):
                    try:
                        continuation = authorization(
                            root, plan, pilot_evidence(root, entries, done)
                        )
                        require(
                            all(
                                e.get("continuation_sha256")
                                == (
                                    record_sha256(continuation)
                                    if e["seed"] > 57
                                    else None
                                )
                                for e in entries
                            ),
                            "Reservation continuation binding differs",
                        )
                    except campaign.INVALID_EVIDENCE as exc:
                        failures["continuation"] = {
                            "status": "invalid",
                            "reason": str(exc),
                        }
                result = aggregate(plan, canonical, imports, done, failures, attempts)
                result["continuation"] = continuation
                result["plan_sha256"] = digest
                report = record_sha256(result)
                path = root / "aggregates" / report / "results.json"
                if args.mode == "aggregate":
                    path.parent.mkdir(parents=True, exist_ok=True)
                _same_or_publish(path, result, args.mode == "aggregate")
                if args.mode == "verify":
                    require(result["complete"], "Incomplete or invalid campaign")
                if args.mode == "verify-pilot":
                    require(
                        set(done) == set(PILOT)
                        and not failures
                        and continuation is not None,
                        "Pilot verification requires eight sealed fits and operational sign-off",
                    )
                return {
                    "report_sha256": report,
                    "path": str(path),
                    "complete": result["complete"],
                    "missing": result["pending"],
                    "failures": failures,
                    "selection": result["selection"],
                }
            return execute(root, plan, canonical, entries, done, failures, args)


def run(args):
    try:
        return _run(args)
    except campaign.INVALID_EVIDENCE as exc:
        if args.mode != "aggregate":
            raise
        root = args.output.resolve()
        isolated(root, args)
        # A terminal diagnostic can be published only within an identified follow-up.
        wrapper = read_record(root / "plan.json")
        require(
            wrapper["plan"]["study"] == STUDY
            and record_sha256(wrapper["plan"]) == wrapper["sha256"],
            "Cannot publish a report under an unidentified plan",
        )
        with campaign_lock(root / "campaign.lock"):
            result = {
                "schema_version": 2,
                "study": STUDY,
                "complete": False,
                "plan_sha256": wrapper["sha256"],
                "failures": {
                    "verification": {
                        "status": "invalid",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                },
            }
            digest = record_sha256(result)
            path = root / "aggregates" / digest / "results.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            _same_or_publish(path, result, True)
            return {**result, "report_sha256": digest, "path": str(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "preflight",
            "plan",
            "pilot",
            "authorize",
            "remaining",
            "status",
            "retry",
            "resume",
            "aggregate",
            "verify",
            "verify-pilot",
        ),
    )
    parser.add_argument("--snapshot", type=Path, default=Path("/fitting"))
    parser.add_argument("--bundle", type=Path, default=Path("/bundle"))
    parser.add_argument("--backups", type=Path, default=Path("/original-pruning"))
    parser.add_argument("--output", type=Path, default=Path("/output/study"))
    parser.add_argument(
        "--cpu-structure", type=Path, default=Path("/output/cpu_structure.json")
    )
    parser.add_argument(
        "--structure", type=Path, default=Path("/output/structure.json")
    )
    parser.add_argument("--reviewed-revision")
    parser.add_argument("--operator")
    parser.add_argument("--available-hours", type=float)
    parser.add_argument(
        "--arm", choices=[a for a, spec in FOLLOWUP.items() if not spec.imported]
    )
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--reason")
    args = parser.parse_args(argv)
    for mode, fields in (
        ("plan", [args.reviewed_revision]),
        ("authorize", [args.operator, args.available_hours]),
        ("retry", [args.arm, args.seed, args.reason]),
    ):
        if (args.mode == mode and not all(fields)) or (
            args.mode != mode and any(x is not None for x in fields)
        ):
            parser.error(f"Check the required options for {mode}")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
