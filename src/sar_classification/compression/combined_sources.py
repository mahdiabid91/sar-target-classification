"""Read-only verification of registered pruning, fitting and INT8 evidence."""

import csv
import json
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.checkpoint_resolution import verify_fitting_identity
from ..training.corrected_artifacts import (
    read_record,
    require,
    required_file,
    same_record,
)
from . import benchmark_evidence as predictive
from . import class_aware_campaign as aware
from . import class_aware_history as history
from . import class_aware_plan, pruning_plan
from . import pruning_campaign as pruning
from .class_aware_results import aggregate
from .static_pilot_inputs import _resolve_partitions
from .structured_pruning import REPO, SEEDS

FREEZE = "59f1cdbdd5694972747eca57660b003b797bfe1c"
PROTOCOL = "docs/opensarship_combined_compression_protocol.md"
PROTOCOL_SHA = "d09ef4500df4de99b77fadf7d64c99fb028c61c81f4a98897af76b6ac2ad93d6"
REGISTRY = "docs/results/opensarship_class_aware_pruning/selection.json"
REGISTRY_BLOB = "5e944e8ce3ca8e4b4fb4744cceb8022d60650e85"
ROWS_SHA = "66d7e496849e40e8ddf15187328d691247aa3fa711ee5374ec4a889edc12d266"
PARENT = "C2-P25-W"
ANCESTOR = "C2-FP32"


@dataclass(frozen=True)
class Sources:
    snapshot: Path
    pruning: Path
    class_aware: Path
    predictive: Path
    predictive_inventory: Path
    predictive_original: Path
    dynamic: Path
    static: Path
    bundle: Path


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def frozen_registry():
    for data in (
        git("cat-file", "blob", f"{FREEZE}:{PROTOCOL}"),
        (REPO / PROTOCOL).read_bytes(),
    ):
        require(
            sha256(data.replace(b"\r\n", b"\n")).hexdigest() == PROTOCOL_SHA,
            "Frozen protocol differs",
        )
    require(
        git("rev-parse", f"{FREEZE}:{REGISTRY}").decode().strip() == REGISTRY_BLOB,
        "Selection registry blob differs",
    )
    data = git("cat-file", "blob", REGISTRY_BLOB)
    require(
        (REPO / REGISTRY).read_bytes().replace(b"\r\n", b"\n") == data,
        "Selection registry differs",
    )
    return json.loads(data)


def validation_evidence(paths):
    plan, reports, archived, imported, inventory, fitting, study = (
        predictive.predictive_sources(
            paths.snapshot, paths.predictive, paths.predictive_inventory
        )
    )
    parts, bundle_hash, _, verify = _resolve_partitions(
        paths.bundle, fitting, study, ("validation",)
    )
    partition = parts["validation"]
    static_hash = plan["historical_evidence"]["report_sha256"]["static"]
    inventory_path = required_file(paths.static.parent, "SHA256SUMS")
    require(
        fingerprint(inventory_path)
        == plan["historical_evidence"]["inventories"]["static_sha256sums"]
        and history.inventory(inventory_path)["Windows/pilot.json"] == static_hash
        and fingerprint(required_file(paths.static, "pilot.json")) == static_hash,
        "Historical static pilot differs",
    )
    report = read_record(paths.static / "pilot.json")
    saved = report["input"]["validation"]
    rows = saved["rows"]
    require(
        all(same_record(saved[k], v) for k, v in partition.record.items())
        and plan["inputs"]["bundle_inventory_sha256"] == bundle_hash
        and study["manifests"]["validation"]["sha256"]
        == "d3ffebdea4bd478e579fb1fd507105e9e34eab572d2afbe4adca257a773b7ff7"
        and all(
            report["input"]["preprocessing"][k] == v
            for k, v in plan["inputs"]["preprocessing"].items()
        )
        and [(r["identifier"], r["label"], r["tiff"], r["xml"]) for r in rows]
        == [
            (s.identifier, s.label, s.tiff.as_posix(), s.xml.as_posix())
            for s in partition.samples
        ]
        and record_sha256(rows)
        == saved["ordered_rows_sha256"]
        == ROWS_SHA
        == plan["historical_evidence"]["ordered_rows_sha256"]["validation"],
        "Registered validation rows differ",
    )
    _, standalone, _ = predictive.replay_predictive(
        plan,
        reports,
        archived,
        imported,
        inventory,
        paths.predictive_original,
        paths.predictive,
        paths.dynamic,
        tuple(s.label for s in partition.samples),
    )
    return (
        plan,
        partition,
        verify,
        rows,
        {str(s): standalone[s, "C2-DYN-LIN"] for s in SEEDS},
    )


def _class_aware(root, old, imports, registry):
    plan_path = root / "plan.json"
    wrapper = read_record(plan_path)
    plan, digest = wrapper["plan"], wrapper["sha256"]
    require(
        fingerprint(plan_path) == registry["plan_file_sha256"]
        and record_sha256(plan) == digest == registry["plan_canonical_sha256"]
        and plan["source_revision"] == registry["implementation_revision"]
        and plan["protocol_lf_sha256"] == registry["protocol_lf_sha256"]
        and read_record(root / "plan-file.json")
        == {"file_sha256": fingerprint(plan_path), "plan_sha256": digest},
        "Class-aware plan differs",
    )
    require(
        sha256(
            git(
                "cat-file",
                "blob",
                registry["frozen_protocol_commit"] + ":" + plan["protocol"],
            )
        ).hexdigest()
        == registry["protocol_lf_sha256"]
        and fingerprint(root.parent / "structure.json")
        == registry["gpu_structure_file_sha256"]
        and same_record(
            read_record(root.parent / "structure.json"), plan["structural_verification"]
        )
        and plan["structural_verification"]["results_sha256"]
        == registry["gpu_structure_canonical_results_sha256"],
        "Historical protocol or GPU structure differs",
    )
    canonical = class_aware_plan.validate(root, plan, old, imports)
    entries = pruning.ledger(
        root, plan, budget=class_aware_plan.BUDGET, allowed=class_aware_plan.ORDER
    )
    aware.check_order(entries)
    done, attempts, seals = {}, [], {}
    for entry in entries:
        run = pruning.directory(root, entry)
        k = pruning_plan.key(entry["arm"], entry["seed"])
        seal = read_record(run / "completion.json")
        rebuilt, item = pruning.completion(
            root,
            plan,
            entry,
            canonical=canonical[k],
            archived_state=seal["checkpoint"]["state_sha256"],
        )
        receipt = read_record(pruning.receipt_path(root, entry))
        require(
            same_record(rebuilt, seal)
            and receipt == {"completion_sha256": record_sha256(seal)},
            "Class-aware completion differs",
        )
        done[k] = {**item, **receipt}
        seals[k] = (run, entry, seal)
        attempts.append(
            {**entry, "status": "completed", "recorded_successful_updates": 136}
        )
    continuation = aware.authorization(
        root, plan, aware.pilot_evidence(root, entries, done)
    )
    require(
        fingerprint(root / "continuation.json") == registry["continuation_file_sha256"]
        and all(
            e.get("continuation_sha256")
            == (record_sha256(continuation) if e["seed"] > 57 else None)
            for e in entries
        ),
        "Continuation differs",
    )
    for prefix, selected in (
        ("authorized_pilot", set(aware.PILOT)),
        ("definitive", set(done)),
    ):
        result = aggregate(
            plan,
            canonical,
            imports,
            {k: v for k, v in done.items() if k in selected},
            {},
            [e for e in attempts if pruning_plan.key(e["arm"], e["seed"]) in selected],
        )
        result.update(continuation=continuation, plan_sha256=digest)
        expected = registry[prefix + "_aggregate_canonical_sha256"]
        published = root / "aggregates" / expected / "results.json"
        require(
            record_sha256(result) == expected
            and fingerprint(published) == registry[prefix + "_aggregate_file_sha256"]
            and same_record(result, read_record(published)),
            f"Rebuilt {prefix} aggregate differs",
        )
    require(
        result["complete"]
        and result["selection"]["C2"]["candidate"] == PARENT
        and result["candidates"][PARENT]["checks"]
        == registry["gates"][PARENT]["checks"]
        and list(result["candidates"][PARENT]["checks"].values()) == [True] * 11,
        "Selected pruning result differs",
    )
    return plan, result, seals


@contextmanager
def verified_sources(paths):
    registry = frozen_registry()
    src, _, _ = pruning_plan.preflight(paths.snapshot)
    with (pruning_plan.REGISTRY / "artifact_sha256.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        registered_files = {
            (int(r["seed"]), r["artifact"]): r["sha256"]
            for r in csv.DictReader(stream)
            if r["candidate_id"] == "C2"
            and r["strategy"] == "A"
            and r["kind"] == "fitting"
        }
    predictive_plan, partition, verify, rows, standalone = validation_evidence(paths)
    with (
        TemporaryDirectory() as private,
        history.historical_copy(paths.pruning) as old_root,
    ):
        old, imports = history.audit(old_root, src)
        snapshot = registry["snapshots"]["definitive"]
        copy = Path(private) / "verified"
        history.expand_backup(paths.class_aware, copy, snapshot["transfer_sha256"])
        transfer = history.inventory(paths.class_aware / "TRANSFER.sha256")
        require(
            transfer
            == {
                "evidence.tar.gz": snapshot["archive_sha256"],
                "FILES.sha256": snapshot["member_inventory_sha256"],
            }
            and len(history.inventory(paths.class_aware / "FILES.sha256"))
            == snapshot["verified_members"]
            == 757,
            "Class-aware archive inventory differs",
        )
        pilot = registry["snapshots"]["pilot"]
        pilot_path = paths.class_aware.parent / pilot["timestamp_utc"]
        history.expand_backup(
            pilot_path, Path(private) / "pilot", pilot["transfer_sha256"]
        )
        pilot_files = history.inventory(pilot_path / "FILES.sha256")
        require(
            history.inventory(pilot_path / "TRANSFER.sha256")
            == {
                "evidence.tar.gz": pilot["archive_sha256"],
                "FILES.sha256": pilot["member_inventory_sha256"],
            }
            and len(pilot_files) == pilot["verified_members"]
            and pilot_files.items()
            <= history.inventory(paths.class_aware / "FILES.sha256").items(),
            "Class-aware pilot archive differs from definitive evidence",
        )
        root = copy / "study"
        plan, result, seals = _class_aware(root, old, imports, registry)
        parents = registry["pruning_selection"]["C2"]["checkpoints"]
        require(
            [p["seed"] for p in parents] == list(SEEDS), "Parent seed coverage differs"
        )
        sources, directories, historical = {}, {}, {}
        for p in parents:
            s, k = p["seed"], p["run"]
            group = pruning_plan.key("C2", s)
            run, entry, seal = seals[k]
            ancestor = src[group]
            hashes = ancestor["fitting_artifact_sha256"]
            require(
                hashes
                == {
                    name: digest
                    for (seed, name), digest in registered_files.items()
                    if seed == s
                },
                "Public ancestor fitting registry differs",
            )
            verify_fitting_identity(Path(ancestor["path"]).parent, hashes)
            selected = result["observations"][group]["P25-W"]["record"]
            original = pruning.original(old_root, old, "C2", s)
            cp = seal["checkpoint"]
            require(
                k == pruning_plan.key(PARENT, s)
                and entry["attempt"] == p["attempt"]
                and (run / "best_model.pt").relative_to(copy).as_posix()
                == p["checkpoint_path"]
                and pruning.receipt_path(root, entry).relative_to(copy).as_posix()
                == p["completion_receipt_path"]
                and fingerprint(run / "completion.json") == p["completion_file_sha256"]
                and record_sha256(seal) == p["completion_canonical_sha256"]
                and cp["config_sha256"] == p["config_canonical_sha256"]
                and seal["artifact_sha256"]["config.json"] == p["config_file_sha256"]
                and cp["sha256"] == p["checkpoint_sha256"]
                and cp["bytes"] == p["serialized_size_bytes"]
                and selected["binding"]["state_sha256"]
                == cp["state_sha256"]
                == p["tensor_state_sha256"]
                and selected["binding"]["epoch"] == cp["epoch"] == p["epoch"]
                and same_record(ancestor, predictive_plan["checkpoints"][str(s)]["C2"])
                and original["binding"]["epoch"] == 0
                and original["binding"]["source_sha256"]
                == selected["binding"]["source_sha256"]
                == ancestor["sha256"]
                and same_record(
                    original, result["observations"][group]["original"]["record"]
                )
                and all(
                    record["identifiers"] == list(partition.identifiers)
                    and record["targets"] == [r["label"] for r in rows]
                    for record in (original, selected)
                ),
                f"Registered source or scoring identity differs for seed {s}",
            )
            sources[str(s)] = {
                PARENT: {
                    **p,
                    "artifact_sha256": {
                        key: val
                        for key, val in seal["artifact_sha256"].items()
                        if key in ancestor["fitting_artifact_sha256"]
                    },
                },
                ANCESTOR: {
                    **ancestor,
                    "tensor_state_sha256": original["binding"]["state_sha256"],
                    "scoring_epoch": 0,
                },
            }
            directories[str(s)] = {PARENT: run, ANCESTOR: Path(ancestor["path"]).parent}
            historical[str(s)] = {PARENT: selected, ANCESTOR: original}
        require(
            [p["epoch"] for p in parents] == [1, 1, 2, 1, 2]
            and [sources[str(s)][ANCESTOR]["epoch"] for s in SEEDS]
            == [13, 21, 11, 29, 23],
            "Frozen checkpoint selection epochs differ",
        )
        report = {
            "schema_version": 1,
            "protocol_sha256": PROTOCOL_SHA,
            "selection_blob": REGISTRY_BLOB,
            "registry_sha256": record_sha256(registry),
            "source_registry": registry,
            "original_aggregate_sha256": history.RESULT,
            "original_plan_sha256": history.PLAN,
            "class_aware_aggregate_sha256": record_sha256(result),
            "class_aware_plan_sha256": record_sha256(plan),
            "fitting_seal": pruning_plan.SEAL,
            "predictive_plan_sha256": record_sha256(predictive_plan),
            "predictive_revision": predictive_plan["source_revision"],
            "predictive_files": predictive.REPORT_SHA256,
            "runtime": predictive_plan["runtime"],
            "historical_evidence": predictive_plan["historical_evidence"],
            "validation_rows_sha256": record_sha256(rows),
            "inputs": partition.record,
            "sources": sources,
            "historical_observations_sha256": record_sha256(historical),
            "standalone_sha256": record_sha256(standalone),
        }
        yield report, directories, historical, standalone, partition, verify, rows
