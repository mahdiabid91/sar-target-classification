"""Verify the sealed predictive campaign as historical input to CPU timing."""

import csv
from hashlib import sha256
from pathlib import PureWindowsPath
from uuid import UUID

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import (
    decode_record,
    require,
    required_file,
    same_record,
)
from .campaign_history import _report, _source_identity
from .campaign_results import (
    ADMISSION,
    GROUPS,
    REFERENCES,
    SCHEDULES,
    SEEDS,
    aggregate,
    dependencies,
    replay_metrics,
    summary,
)
from .dynamic_pilot import registered_inputs
from .mixed_admission import _gate
from .predictive_campaign import TASKS, _checkpoint, _envelope
from .static_pilot_inputs import resolve_development

PREDICTIVE_REVISION = "a7621a66b0612ad1fee16cc8f12ab418942c2ab3"
PLAN_SHA256 = "069add54c5987d9be26768f212e8a07d51c79a6208be1ed2cc670b1847d841a6"
REPORT_SHA256 = {
    "plan.json": "923d0589854d1cb29c68021186c560bc582cb2a8993c049f67d93e098260ee35",
    "seed-0057.json": "71490b7e97a76aef3a9f417d3d25991eba4b35eadaabde7cb33354638534ff1c",
    "aggregate.json": "df42fa9dcfc0cbbda46d5368e8ff9466d2b035e7733ad133083b3692f0d79982",
    "summary.md": "e0bf86cfcc8de5b2e4e625be23accea2aeb867a6db36b7d5bd9760c05890eb4f",
}
BACKUP_SHA256 = "338e735119d2003656e31e2941ca2bc168020b30d54f630739aba6b6e8756912"
SELECTED = {arch: f"{arch}-DYN-LIN" for arch in GROUPS}


def _inventory(path, digest, column):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"Unexpected backup inventory: {path}")
    rows = {}
    for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        raw = PureWindowsPath(row[column])
        name = raw.as_posix()
        require(
            not raw.anchor and ".." not in raw.parts and name not in rows,
            f"Unsafe or duplicate inventory entry: {name}",
        )
        rows[name] = (int(row["Bytes"]), row["SHA256"].lower())
    return rows


def _checked_bytes(root, relative, inventory):
    data = required_file(root, relative).read_bytes()
    require(
        inventory[relative] == (len(data), sha256(data).hexdigest()),
        f"Backup inventory and file differ: {relative}",
    )
    return data


def _original_identity(plan):
    sources = plan["source_lf"]
    require(
        plan["source_revision"] == PREDICTIVE_REVISION
        and sources["version"] == 1
        and record_sha256(sources["files_sha256"]) == sources["manifest_sha256"],
        "Unexpected historical predictive source",
    )
    # Resolve historical Git blobs at the predictive revision. The benchmark
    # working tree is deliberately allowed to differ.
    verified = _source_identity(
        {
            "environment": {"git": {"commit": PREDICTIVE_REVISION}},
            "source_files_sha256": sources["files_sha256"],
            "source_files_manifest_sha256": sources["manifest_sha256"],
        },
        "static",
    )
    require(
        verified["lf_manifest_sha256"] == sources["manifest_sha256"],
        "Historical predictive Git blobs differ",
    )


def _registered_checkpoints(snapshot, plan, seal, fitting):
    require(
        seal == plan["fitting_completion_manifest_sha256"], "Unexpected fitting seal"
    )
    for arch in GROUPS:
        (campaign,) = (
            c
            for c in fitting["campaigns"]
            if (c["strategy"], c["candidate_id"]) == ("A", arch)
        )
        require([r["seed"] for r in campaign["runs"]] == list(SEEDS), "Seed mismatch")
        for config in campaign["configuration_blobs"].values():
            require(
                plan["source_lf"]["files_sha256"][config["path"]]
                == config["git_blob_sha256"],
                "Historical predictive configuration differs from the registry",
            )
        for run in campaign["runs"]:
            require(
                same_record(
                    _checkpoint(snapshot, fitting, campaign, run),
                    plan["checkpoints"][str(run["seed"])][arch],
                ),
                f"Unexpected registered checkpoint: {arch}/{run['seed']}",
            )


def _completion_records(plan, original, backup, inventory, archived_seals):
    markers, locations, used = {}, {}, set(REPORT_SHA256)
    for seed in SEEDS[1:]:
        for name in TASKS:
            relative = f"seed-{seed:04d}/{name}/completed.json"
            saved = decode_record(
                _checked_bytes(backup, relative, inventory).decode("utf-8")
            )
            attempt_id = saved["attempt"]
            require(str(UUID(attempt_id)) == attempt_id, "Invalid historical attempt")
            checkpoint = plan["checkpoints"][str(seed)][name[:2]]
            row = saved["result"]
            expected = _envelope(
                PLAN_SHA256,
                seed,
                name,
                attempt_id,
                checkpoint,
                {n: markers[seed, n] for n in dependencies(name)},
                row,
            )
            require(
                same_record(saved, expected)
                and saved["record_sha256"] == archived_seals[f"{seed}/{name}"],
                f"Historical completion seal or dependencies differ: {seed}/{name}",
            )
            markers[seed, name] = saved
            used.add(relative)
            artifact = row["artifact"]
            if name in REFERENCES or name == ADMISSION:
                smoke = row["smoke" if name == ADMISSION else "standalone_smoke"]
                require(
                    "checks" in smoke and "failure" not in smoke,
                    f"Missing smoke: {name}",
                )
            if name == ADMISSION:
                refs = {n: markers[seed, n]["result"]["artifact"] for n in REFERENCES}
                require(
                    same_record(row["references"], refs), "Mixed references changed"
                )
                require(
                    row["status"] == "admitted", "Historical mixed admission differs"
                )
                archive_name = "L0-MIXED"
            else:
                archive_name = name
            if name.endswith("-FP32"):
                require(
                    artifact
                    == {
                        "path": checkpoint["path"],
                        "sha256": checkpoint["sha256"],
                        "bytes": checkpoint["serialized_size_bytes"],
                    },
                    f"Historical baseline differs: {seed}/{name}",
                )
            elif name == "L0-MIXED":
                require(
                    same_record(
                        artifact, markers[seed, ADMISSION]["result"]["artifact"]
                    ),
                    "Mixed predictive archive differs from admission",
                )
            else:
                relative = f"seed-{seed:04d}/{name}/{attempt_id}/{archive_name}.pt"
                path = required_file(backup, relative)
                require(
                    artifact["path"] == str(original / relative)
                    and inventory[relative]
                    == (artifact["bytes"], artifact["sha256"])
                    == (path.stat().st_size, fingerprint(path)),
                    f"Historical archive or backup mapping differs: {seed}/{name}",
                )
                used.add(relative)
                locations[seed, name] = {**artifact, "read_path": str(path)}
    require(
        inventory.keys() == used, "Unexpected or missing historical inventory entries"
    )
    require(
        archived_seals
        == {f"{s}/{n}": r["record_sha256"] for (s, n), r in markers.items()},
        "Unexpected aggregate completion seals",
    )
    return markers, locations


def _seed57_archives(dynamic, imported, plan):
    history = plan["historical_evidence"]
    require(
        record_sha256(imported) == history["import_sha256"],
        "Unexpected seed-57 import seal",
    )
    report = _report(dynamic, "dynamic")
    require(
        fingerprint(dynamic / "pilot.json") == history["report_sha256"]["dynamic"],
        "Seed-57 dynamic report differs from the campaign",
    )
    inventory = _inventory(
        dynamic.parents[1] / "seed-0057-sha256.csv",
        history["inventories"]["dynamic_csv"],
        "RelativePath",
    )
    locations = {}
    for arch, name in SELECTED.items():
        candidate = next(r for r in report["groups"][arch] if r["candidate"] == name)
        row = imported[name]
        source = plan["checkpoints"]["57"][arch]
        artifact = row["artifact"]
        path = required_file(dynamic, f"{name}.pt")
        require(
            source["sha256"]
            == row["checkpoint_sha256"]
            == candidate["source"]["sha256"]
            and row["metrics"] == candidate["metrics"]
            and artifact["path"] == str(path)
            and inventory[f"{dynamic.name}/{path.name}"]
            == (artifact["bytes"], artifact["sha256"])
            == (candidate["artifact"]["bytes"], candidate["artifact"]["sha256"])
            == (path.stat().st_size, fingerprint(path)),
            f"Seed-57 selected archive differs: {name}",
        )
        locations[57, name] = {**artifact, "read_path": str(path)}
    return locations


def _replay(plan, imported, markers, labels):
    rows = {(57, n): row for n, row in imported.items()}
    for (seed, name), record in markers.items():
        if name == ADMISSION:
            continue
        row = record["result"]
        if name == "L0-MIXED":
            admission = markers[seed, ADMISSION]["result"]
            row = {
                **row,
                "admitted": admission["status"] == "admitted",
                "admission_seal": record["dependencies"][ADMISSION],
                "admission_gate": admission["gate"],
                "failed_prerequisites": [],
            }
        rows[seed, name] = row
    require(
        rows.keys()
        == {(s, n) for s in SEEDS for group in GROUPS.values() for n in group},
        "Unexpected set of predictive rows",
    )
    for (seed, name), row in rows.items():
        require(
            row["status"] == "evaluated"
            and row["metrics"].keys() == SCHEDULES.keys()
            and (
                seed != 57
                or row["checkpoint_sha256"]
                == plan["checkpoints"]["57"][name[:2]]["sha256"]
            ),
            f"Unexpected predictive evaluation: {seed}/{name}",
        )
        for size in SCHEDULES:
            predictions = row.get("predictions", {}).get(size)
            require(
                predictions is not None or (seed == 57 and "-DYN-" in name),
                f"Missing stored logits: {seed}/{name}/{size}",
            )
            if predictions is not None and (
                seed != 57 or "ordered_predictions_sha256" in predictions
            ):
                require(
                    predictions["ordered_predictions_sha256"]
                    == record_sha256(predictions["predictions"]),
                    f"Changed predictions: {seed}/{name}/{size}",
                )
            replay_metrics(row["metrics"][size], labels, size, predictions)
    for seed in SEEDS:
        row = rows[seed, "L0-MIXED"]
        gate = _gate(
            row["artifact"]["bytes"],
            {n: rows[seed, n]["artifact"] for n in REFERENCES},
            numerics=True,
            standalone=True,
            mixed=True,
        )
        require(
            same_record(gate, row["admission_gate"]) and gate["admitted"],
            f"Changed mixed gate: {seed}",
        )
    return rows


def predictive_sources(snapshot, backup, inventory_path):
    inventory = _inventory(inventory_path, BACKUP_SHA256, "Path")
    reports = {}
    for name, digest in REPORT_SHA256.items():
        require(inventory[name][1] == digest, f"Unreviewed report: {name}")
        reports[name] = _checked_bytes(backup, name, inventory).decode("utf-8")
    plan = decode_record(reports["plan.json"])
    require(record_sha256(plan) == PLAN_SHA256, "Unreviewed canonical plan")
    _original_identity(plan)
    archived = decode_record(reports["aggregate.json"])
    imported = decode_record(reports["seed-0057.json"])
    seal, fitting, study = registered_inputs()
    _registered_checkpoints(snapshot, plan, seal, fitting)
    return plan, reports, archived, imported, inventory, fitting, study


def verify_evidence(snapshot, bundle, original, backup, inventory_path, dynamic):
    """Verify bytes, replay saved scores and return only the selected timing inputs."""
    plan, reports, archived, imported, inventory, fitting, study = predictive_sources(
        snapshot, backup, inventory_path
    )
    fit, val, inputs, _ = resolve_development(bundle, fitting, study)
    require(
        all(plan["inputs"][k] == v for k, v in inputs.items())
        and {k: study["phases"][k] for k in ("fitting", "validation")}
        == plan["inputs"]["partitions"],
        "Development inputs differ from historical evidence",
    )
    replayed, rows, locations = replay_predictive(
        plan,
        reports,
        archived,
        imported,
        inventory,
        original,
        backup,
        dynamic,
        tuple(r.label for r in val.samples),
    )
    return plan, replayed, rows, locations, (fit, val)


def replay_predictive(
    plan, reports, archived, imported, inventory, original, backup, dynamic, labels
):
    markers, locations = _completion_records(
        plan, original, backup, inventory, archived["completion_seals"]
    )
    locations.update(_seed57_archives(dynamic, imported, plan))
    rows = _replay(plan, imported, markers, labels)
    replayed = {
        **aggregate(rows),
        "plan_sha256": PLAN_SHA256,
        "completion_seals": archived["completion_seals"],
    }
    require(
        same_record(replayed, archived)
        and summary(replayed) == reports["summary.md"]
        and replayed["predictive_preference"] == SELECTED
        and all(
            all(replayed["candidates"][n]["qualification"].values())
            for n in SELECTED.values()
        ),
        "Replayed predictive qualification or selection differs",
    )
    return replayed, rows, locations
