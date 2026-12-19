"""Windows continuation authorization, pre-launch evidence and copy backups.

Extends the DGX authorization (``efficiency_authorization``) for the Windows host:

* **Pre-launch rule.** Each launch (oracle probe, admission worker, timing member,
  memory worker) is preceded by a series of at most 10 two-second observations
  taken until the first satisfies the rule: idle fraction within [0.9, 1], AC power
  online and the plan's power scheme. Windows has no GPU-state condition. The
  stored ``satisfied`` Boolean is never trusted; it is reconstructed.
* **Capacity.** Only hours and disk apply on Windows (no access expiry): four
  further pilots (4 x measured pilot wall time x 5/4) must fit within the available
  hours, and free disk must cover four further pilots plus both backups.
* **Backups.** Windows backups use the inventory pattern of the INT8 benchmark: a
  directory copy of the campaign root beside a ``Path,Bytes,SHA256`` CSV inventory,
  verified in place by relative path, byte length and SHA-256. The verification of
  a copy needs no extraction, so the backup filesystem holds the pilot copy and the
  definitive copy of the projected final root.

The reviewer attestation and the independence rule are those of the DGX record.
"""

import csv
import hashlib
import io
import math
import shutil
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath

from .._campaign_artifacts import fingerprint
from ..training.corrected_artifacts import require, same_record
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_windows_matrix as windows
from . import efficiency_windows_runtime as contract
from .combined_ledger import identity, read
from .efficiency_authorization import (
    ATTESTATION,
    BLOCK_BYTES,
    CAPACITY_FACTOR,
    FURTHER_PILOTS,
    _independent,
    allocation,
    check_inventory,
    exact_seconds,
    parse_utc,
    root_inventory,
    utc_text,
)
from .efficiency_statistics import as_text, from_text

ROW_KEYS = {"utc", "idle_fraction", "power", "satisfied"}
CSV_ROW_BYTES = 256  # upper bound on one inventory line (path, bytes, digest)
RULES = {
    "hours": "4 x measured pilot wall time x 5/4 <= available hours",
    "disk": "output: 4 further pilots; backup: pilot copy + definitive copy of the "
    "projected final root, each with its CSV inventory (verified in place, no "
    "extraction); summed when both share one filesystem",
}

__all__ = [
    "ATTESTATION",
    "RULES",
    "build",
    "capacity",
    "check",
    "check_all_prelaunch",
    "check_prelaunch",
    "copy_backup",
    "operator_inputs",
    "pilot_review",
    "prelaunch_satisfied",
    "root_inventory",
    "verify_copy",
]


# ------------------------------------------------------------------ pre-launch rule


def prelaunch_satisfied(plan, row):
    """Reconstruct one observation's result and require the stored Boolean to agree."""
    require(
        isinstance(row, dict) and set(row) == ROW_KEYS,
        "Pre-launch observation is malformed",
    )
    idle = row["idle_fraction"]
    require(
        type(idle) in (int, float) and math.isfinite(idle),
        "Pre-launch idle fraction is invalid",
    )
    require(isinstance(row["power"], dict), "Pre-launch power observation is malformed")
    require(type(row["satisfied"]) is bool, "Pre-launch result is not a Boolean")
    parse_utc(row["utc"])
    satisfied = (
        plan["idle"]["threshold"] <= idle <= 1
        and row["power"].get("ac_online") is True
        and contract.power_matches(plan["runtime"], row["power"])
    )
    require(
        row["satisfied"] is satisfied,
        "Stored pre-launch result differs from its reconstruction",
    )
    return satisfied


def check_prelaunch_series(plan, rows, *, before=None, after=None):
    """One series: valid observations, ending at the first satisfied one, in order."""
    require(
        plan["idle"] == windows.IDLE,
        "Plan pre-launch rule differs from the frozen protocol",
    )
    require(
        isinstance(rows, list) and 1 <= len(rows) <= plan["idle"]["samples"],
        "Pre-launch observation series length is invalid",
    )
    results = [prelaunch_satisfied(plan, row) for row in rows]
    require(
        results[-1] and not any(results[:-1]),
        "Pre-launch series does not end at its first satisfied observation",
    )
    times = [parse_utc(row["utc"]) for row in rows]
    require(
        times == sorted(times)
        and (before is None or times[-1] <= before)
        and (after is None or times[0] >= after),
        "Pre-launch observations are out of order with their charge",
    )


def launches(charge):
    if charge["kind"] == "probe":
        return 1
    unit = windows.units()[charge["unit"]]
    return len(unit["members"]) if unit["kind"] == "timing" else 1


def check_prelaunch(plan, charge, body):
    """Every pre-launch series of one completed probe or unit.

    A probe or a single-worker unit carries one series observed before its charge;
    a timing block carries one series per member: the first before its charge,
    every later member's after it.
    """
    series = body.get("prelaunch")
    require(
        isinstance(series, list) and len(series) == launches(charge),
        "Pre-launch observation series do not match the launches",
    )
    charged = parse_utc(charge["utc"])
    for index, rows in enumerate(series):
        check_prelaunch_series(
            plan,
            rows,
            before=charged if index == 0 else None,
            after=charged if index else None,
        )


def check_all_prelaunch(plan, scan):
    """Reconstruct the pre-launch evidence of every completed probe and unit."""
    for item in scan["probes"]:
        if item["status"] == "completed":
            check_prelaunch(plan, item["charge"], item["body"])
    for attempts in scan["units"].values():
        if attempts and attempts[-1]["status"] == "completed":
            check_prelaunch(plan, attempts[-1]["charge"], attempts[-1]["body"])


def _prelaunch_recorded(plan, attempt):
    try:
        check_prelaunch(plan, attempt["charge"], attempt["body"])
    except (ValueError, KeyError, TypeError):
        return False
    return True


# ------------------------------------------------------------------ review


def pilot_probes(view):
    """Group probes charged for seed-57 memory groups (the pilot's 4 group probes)."""
    groups = {g["id"] for g in windows.memory_groups((matrix.PILOT_SEED,))}
    return [p for p in view["probes"] if p["charge"]["group"] in groups]


def pilot_review(root, view, admission, completed, inventory):
    """Operational continuation criteria and absolute pilot measurements."""
    units = windows.units()
    pilot = windows.phase_units("pilot")
    charges = [c for c in view["charges"] if c.get("phase") == "pilot"]
    remaining = [
        c for c in view["charges"] if c.get("phase") in ("remaining", "l0-rerun")
    ]
    plan = read(root / "plan.json")
    attempts = {u: view["units"][u][-1] for u in pilot if u in completed}
    probes = pilot_probes(view)
    groups = {g["id"] for g in windows.memory_groups((matrix.PILOT_SEED,))}
    passed_groups = {p["charge"]["group"] for p in probes if p["status"] == "completed"}
    criteria = {
        "pilot_records_present_valid_and_fingerprinted": all(
            u in completed for u in pilot
        ),
        # Established by aggregate.check_evidence, which raises on any
        # inconsistency before this review is built or reconstructed.
        "journal_consistent": True,
        "no_hard_admission_failure": admission is not None
        and admission["status"] == "complete",
        "idle_power_observations_recorded_within_rules": bool(attempts)
        and all(_prelaunch_recorded(plan, a) for a in attempts.values())
        and all(
            _prelaunch_recorded(plan, p) for p in probes if p["status"] == "completed"
        ),
        "raw_durations_positive_and_complete": all(
            u in completed for u in pilot if units[u]["kind"] == "timing"
        ),
        "memory_phases_complete": all(
            u in completed for u in pilot if units[u]["kind"] == "memory"
        ),
        "memory_group_probes_passed": passed_groups == groups,
        "no_remaining_phase_charge": not remaining,
    }
    timed = charges + [p["charge"] for p in probes]
    prefixes = tuple(
        ledger.attempt_dir(root, c).relative_to(root).as_posix() + "/" for c in timed
    )
    pilot_entries = [
        e for rel, e in inventory.items() if prefixes and rel.startswith(prefixes)
    ]
    bodies = [a["body"] for a in attempts.values()] + [
        p["body"] for p in probes if p["status"] == "completed"
    ]
    if charges and bodies:
        start = min(parse_utc(c["utc"]) for c in timed)
        end = max(parse_utc(b["completed_utc"]) for b in bodies)
        wall = exact_seconds(end - start)
        span = {"start_utc": utc_text(start), "end_utc": utc_text(end)}
    else:
        wall, span = Fraction(0), {"start_utc": None, "end_utc": None}
    measurement = {
        "wall_seconds": as_text(wall),
        "wall_seconds_float": float(wall),
        **span,
        "pilot_bytes": sum(e["bytes"] for e in pilot_entries),
        "pilot_files": len(pilot_entries),
        "root_bytes": sum(e["bytes"] for e in inventory.values()),
        "root_files": len(inventory),
    }
    return criteria, measurement


def copy_bound(size, files):
    """Upper bound on one verified directory copy with its CSV inventory."""
    return allocation(size, files) + files * CSV_ROW_BYTES + BLOCK_BYTES


def capacity(measurement, inputs, filesystems):
    """Exact Windows capacity arithmetic: available hours and free disk only."""
    hours = from_text(inputs["available_hours"])
    require(hours > 0, "Available Windows hours must be positive")
    wall = from_text(measurement["wall_seconds"])
    projected = FURTHER_PILOTS * wall * CAPACITY_FACTOR
    available = hours * 3600
    pilot_b, pilot_f = measurement["pilot_bytes"], measurement["pilot_files"]
    root_b, root_f = measurement["root_bytes"], measurement["root_files"]
    final_b = root_b + FURTHER_PILOTS * pilot_b
    final_f = root_f + FURTHER_PILOTS * pilot_f
    output_required = FURTHER_PILOTS * allocation(pilot_b, pilot_f)
    pilot_copy = copy_bound(root_b, root_f)
    final_copy = copy_bound(final_b, final_f)
    backup_required = pilot_copy + final_copy
    output, backup = filesystems["output"], filesystems["backup"]
    shared = output["device"] == backup["device"]
    if shared:
        checks = {
            "shared": {
                "required_bytes": output_required + backup_required,
                "free_bytes": min(output["free_bytes"], backup["free_bytes"]),
            }
        }
    else:
        checks = {
            "output": {
                "required_bytes": output_required,
                "free_bytes": output["free_bytes"],
            },
            "backup": {
                "required_bytes": backup_required,
                "free_bytes": backup["free_bytes"],
            },
        }
    for row in checks.values():
        row["fits"] = row["free_bytes"] >= row["required_bytes"]
    return {
        "projected_remaining_seconds": as_text(projected),
        "projected_remaining_seconds_float": float(projected),
        "available_seconds": as_text(available),
        "fits_available_hours": projected <= available,
        "disk": {
            "shared_filesystem": shared,
            "output_further_pilots_bytes": output_required,
            "pilot_backup_copy_bytes": pilot_copy,
            "definitive_backup_copy_bytes": final_copy,
            "checks": checks,
        },
        "fits_free_disk": all(r["fits"] for r in checks.values()),
        "rules": RULES,
        "note": "Windows has no access expiry; the L0 rerun branch, if activated, "
        "is bounded by its own frozen ceilings",
    }


def operator_inputs(available_hours):
    """Validated, lossless operator input as recorded in the authorization."""
    return {"available_hours": as_text(Fraction(available_hours))}


def build(
    root,
    plan_sha,
    view,
    admission,
    completed,
    *,
    reviewer,
    inputs,
    filesystems,
    backup_parent,
    inventory,
    now,
):
    """The sealed Windows authorization body; refuses when any criterion fails."""
    require(
        isinstance(reviewer, str) and reviewer == reviewer.strip() and reviewer,
        "Reviewer identity required",
    )
    operators = sorted({c["operator"].strip() for c in view["invocations"]})
    require(
        _independent(reviewer, operators),
        "The reviewer must be independent of every operator",
    )
    criteria, measurement = pilot_review(root, view, admission, completed, inventory)
    fits = capacity(measurement, inputs, filesystems)
    criteria.update(
        capacity_hours=fits["fits_available_hours"],
        capacity_disk=fits["fits_free_disk"],
    )
    failed = [k for k, ok in criteria.items() if ok is not True]
    require(not failed, f"Continuation criteria not met: {failed}")
    return {
        "schema_version": matrix.SCHEMA,
        "platform": windows.PLATFORM,
        "plan_sha256": plan_sha,
        "admission": identity(root / "admission.json"),
        "pilot_receipts": {
            uid: identity(
                ledger.receipt_path(root, view["units"][uid][-1]["charge"]["sequence"])
            )
            for uid in windows.phase_units("pilot")
        },
        "pilot_group_probes": {
            p["charge"]["group"]: identity(
                ledger.receipt_path(root, p["charge"]["sequence"])
            )
            for p in pilot_probes(view)
            if p["status"] == "completed"
        },
        "operators": operators,
        "reviewer": reviewer,
        "utc": utc_text(now),
        "inputs": inputs,
        "backup_parent": backup_parent,
        "filesystems": filesystems,
        "root_inventory": inventory,
        "pilot": measurement,
        "capacity": fits,
        "criteria": criteria,
        "attestation": ATTESTATION,
        "ledger_sequence": len(view["charges"]),
    }


def check(root, body, plan_sha, view, admission, completed, all_operators):
    """Rebuild the sealed authorization and require the identical record."""
    require(
        body.get("schema_version") == matrix.SCHEMA
        and body.get("platform") == windows.PLATFORM
        and body.get("ledger_sequence") == len(view["charges"])
        and body.get("attestation") == ATTESTATION,
        "Authorization schema, platform, ledger sequence or attestation differs",
    )
    check_inventory(root, body["root_inventory"])
    expected = build(
        root,
        plan_sha,
        view,
        admission,
        completed,
        reviewer=body["reviewer"],
        inputs=body["inputs"],
        filesystems=body["filesystems"],
        backup_parent=body["backup_parent"],
        inventory=body["root_inventory"],
        now=parse_utc(body["utc"]),
    )
    require(
        same_record(body, expected),
        "Continuation authorization does not reconstruct from the ledger",
    )
    require(
        _independent(body["reviewer"], [o.strip() for o in all_operators]),
        "The reviewer later acted as an operator",
    )
    return body


# ------------------------------------------------------------------ copy backups


def _csv_text(root, files):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n", quoting=csv.QUOTE_ALL)
    writer.writerow(["Path", "Bytes", "SHA256"])
    rows = sorted(
        (
            str(PureWindowsPath(*path.relative_to(root).parts)),
            path.stat().st_size,
            fingerprint(path).upper(),
        )
        for path in files
    )
    for row in rows:
        writer.writerow(row)
    return out.getvalue()


def read_csv_inventory(path):
    """``Path,Bytes,SHA256`` rows as relative POSIX names -> (bytes, sha256)."""
    data = Path(path).read_bytes()
    rows = {}
    for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        raw = PureWindowsPath(row["Path"])
        name = raw.as_posix()
        require(
            not raw.anchor and ".." not in raw.parts and name not in rows,
            f"Unsafe or duplicate inventory entry: {name}",
        )
        rows[name] = (int(row["Bytes"]), row["SHA256"].lower())
    return rows, hashlib.sha256(data).hexdigest()


def copy_backup(root, destination):
    """Copy the campaign root beside a CSV inventory (INT8 benchmark pattern).

    ``destination`` is a fresh directory outside the root; it receives the copy
    ``<root name>/`` and ``<root name>-sha256.csv``. The copy is verified against
    the inventory before the receipt is returned.
    """
    root = Path(root)
    destination = Path(destination).resolve()
    require(
        not destination.exists()
        and not destination.is_relative_to(root.resolve())
        and not root.resolve().is_relative_to(destination),
        "Backups need a fresh destination outside the campaign root",
    )
    destination.mkdir(parents=True)
    files = ledger.evidence_files(root)
    text = _csv_text(root, files)
    copy = destination / root.name
    for path in files:
        target = copy.joinpath(*path.relative_to(root).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    csv_path = destination / f"{root.name}-sha256.csv"
    csv_path.write_text(text, encoding="utf-8", newline="")
    receipt = verify_copy(destination, root.name, fingerprint(csv_path))
    require(
        receipt["members"] == len(files)
        and all(
            receipt["evidence"][path.relative_to(root).as_posix()] == fingerprint(path)
            for path in files
        ),
        "Evidence changed while the backup was written",
    )
    return receipt


def verify_copy(location, root_name, transfer_sha256):
    """Verify a copy backup in place by relative path, byte length and SHA-256."""
    location = Path(location)
    csv_path = location / f"{root_name}-sha256.csv"
    copy = location / root_name
    require(
        csv_path.is_file() and copy.is_dir(),
        f"Backup copy or inventory is missing at {location}",
    )
    require(
        fingerprint(csv_path) == transfer_sha256,
        "Backup inventory differs from the supplied transfer digest",
    )
    rows, _ = read_csv_inventory(csv_path)
    present = {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()}
    require(present == set(rows), "Backup files differ from their inventory")
    for name, (size, sha) in rows.items():
        path = copy.joinpath(*PurePosixPath(name).parts)
        require(
            not path.is_symlink()
            and path.stat().st_size == size
            and fingerprint(path) == sha,
            f"Backup file differs from its inventory: {name}",
        )
    evidence = {name: sha for name, (_, sha) in sorted(rows.items())}
    return {
        "location": str(location),
        "root_name": root_name,
        "copy": str(copy),
        "transfer_sha256": transfer_sha256,
        "members": len(rows),
        "bytes": sum(size for size, _ in rows.values()),
        "evidence": evidence,
    }
