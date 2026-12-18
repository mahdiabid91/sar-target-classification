"""Independent continuation authorization: operational pilot review and capacity.

``authorize`` seals the record built here. Continuation and offline verification
rebuild it from the ledger view at its own sequence, the authorized evidence
inventory and the recorded operator inputs and filesystem observations, and
require the identical record. Only operational quantities are read: presence and
validity of records, pre-launch observations, absolute durations and byte sizes.
No comparison between models is formed.

Capacity follows the frozen rule: four further pilots (4 x the measured pilot
wall time x 1.25) must fit within the available hours and leave the reserved
backup and transfer time before access expiry, and free disk must cover four
further pilots plus both backups. Byte requirements are conservative upper bounds
on the uncompressed evidence:

* output filesystem: 4 further pilots, each file rounded up to a 4 KiB block;
* backup filesystem: the pilot archive, the definitive archive of the projected
  final root and the temporary independent extraction of that root, which
  ``backup`` performs under the backup parent;
* when both lie on one filesystem the two requirements are summed against it.
"""

import math
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import PurePosixPath

from .._campaign_artifacts import fingerprint
from ..training.corrected_artifacts import require, same_record
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_runtime as runtime
from .combined_ledger import identity, read
from .efficiency_statistics import as_text, from_text

ATTESTATION = (
    "No speedup, ratio, memory difference, predictive outcome or other comparison "
    "between models influenced this operational decision; absolute durations were "
    "used only to project capacity."
)
FURTHER_PILOTS = 4
CAPACITY_FACTOR = Fraction(5, 4)
BLOCK_BYTES = 4096
ARCHIVE_PER_FILE_BYTES = 1536  # tar header, padding and inventory line per member
ARCHIVE_FIXED_BYTES = 2**20  # end-of-archive records, gzip framing, small files
RULES = {
    "hours": "4 x measured pilot wall time x 5/4 <= available hours",
    "expiry": "4 x measured pilot wall time x 5/4 + reserved backup and transfer "
    "time <= time until DGX access expiry",
    "disk": "output: 4 further pilots; backup: pilot archive + definitive archive "
    "of the projected final root + its temporary extraction; summed when both "
    "share one filesystem",
}
UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def utc_text(value):
    return value.astimezone(timezone.utc).strftime(UTC_FORMAT)


def parse_utc(text):
    return datetime.strptime(text, UTC_FORMAT).replace(tzinfo=timezone.utc)


def parse_expiry(text):
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid DGX access expiry: {text!r}") from exc
    require(
        value.utcoffset() is not None,
        "DGX access expiry must state its UTC offset (for example 2027-01-15T00:00:00Z)",
    )
    return value.astimezone(timezone.utc)


def exact_seconds(delta):
    microseconds = (delta.days * 86_400 + delta.seconds) * 10**6 + delta.microseconds
    return Fraction(microseconds, 10**6)


def allocation(size, files):
    """Upper bound on disk use of ``files`` regular files totalling ``size`` bytes."""
    return size + files * BLOCK_BYTES


def archive_bound(size, files):
    """Upper bound on a gzip tar backup (with inventories) of the given evidence."""
    return size + size // 1000 + files * ARCHIVE_PER_FILE_BYTES + ARCHIVE_FIXED_BYTES


def root_inventory(root):
    """Relative path, byte length and SHA-256 of every evidence file in the root."""
    return {
        path.relative_to(root).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": fingerprint(path),
        }
        for path in ledger.evidence_files(root)
    }


def check_inventory(root, entries):
    for relative, entry in entries.items():
        path = root.joinpath(*PurePosixPath(relative).parts)
        require(
            path.is_file()
            and path.stat().st_size == entry["bytes"]
            and fingerprint(path) == entry["sha256"],
            f"Authorized evidence changed or is missing: {relative}",
        )


# ------------------------------------------------------------------ pre-launch rule
#
# Each launch is preceded by a series of at most ``samples`` observations taken
# until the first one satisfies the rule: idle fraction within [threshold, 1],
# the bound power fields equal to the plan's, and no reported GPU wait
# condition. A GPU wait is an "Active" hardware slowdown flag or a reported
# compute process; unavailable telemetry is recorded and does not block. The
# stored ``satisfied`` Boolean and the stored GPU summary are never trusted:
# both are reconstructed from the recorded underlying values.

FROZEN_IDLE = {"threshold": 0.9, "samples": 10, "sample_seconds": 2}
POWER_KEYS = ("ac_online", "power_policy", "ac_unavailable_reason")
ROW_KEYS = {"utc", "idle_fraction", "power", "gpu_state", "satisfied"}
GPU_KEYS = {
    "throttle_flags",
    "compute_processes",
    "wait",
    "wait_reasons",
    "unavailable",
}


def gpu_wait(state):
    """Reconstruct the GPU wait decision from the recorded flags and processes."""
    require(
        isinstance(state, dict) and set(state) == GPU_KEYS,
        "Pre-launch GPU state is malformed",
    )
    flags, processes = state["throttle_flags"], state["compute_processes"]
    require(
        isinstance(flags, dict)
        and set(flags) == set(runtime.GPU_BLOCKING)
        and all(v is None or isinstance(v, str) for v in flags.values()),
        "Pre-launch GPU blocking flags are malformed",
    )
    require(
        processes is None
        or (isinstance(processes, list) and all(isinstance(p, str) for p in processes)),
        "Pre-launch GPU compute processes are malformed",
    )
    active = [
        k
        for k in runtime.GPU_BLOCKING
        if flags[k] is not None and flags[k].lower() == "active"
    ]
    reasons = active + (["compute_processes"] if processes else [])
    unavailable = sorted(
        [k for k in runtime.GPU_BLOCKING if flags[k] is None]
        + (["compute_processes"] if processes is None else [])
    )
    wait = bool(reasons)
    require(
        state["wait"] is wait
        and state["wait_reasons"] == reasons
        and state["unavailable"] == unavailable,
        "Stored GPU wait conditions differ from the recorded flags and processes",
    )
    return wait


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
    bound = plan["power"]["observed"]
    satisfied = (
        plan["idle"]["threshold"] <= idle <= 1
        and all(row["power"].get(k) == bound.get(k) for k in POWER_KEYS)
        and not gpu_wait(row["gpu_state"])
    )
    require(
        row["satisfied"] is satisfied,
        "Stored pre-launch result differs from its reconstruction",
    )
    return satisfied


def check_prelaunch_series(plan, rows, *, before=None, after=None):
    """One series: valid observations, ending at the first satisfied one, in order."""
    require(
        plan["idle"] == FROZEN_IDLE,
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


def check_prelaunch(plan, charge, body):
    """Every pre-launch series of one completed unit or self-check receipt.

    A self-check carries its invocation's series, observed before the charge; a
    unit carries one series per launched worker: the first before its charge,
    every later timing member's after it.
    """
    if charge["kind"] == "self-check":
        launches = 1
    else:
        unit = matrix.dgx_units()[charge["unit"]]
        launches = len(unit["members"]) if unit["kind"] == "timing" else 1
    series = body.get("prelaunch")
    require(
        isinstance(series, list) and len(series) == launches,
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
    """Reconstruct the pre-launch evidence of every completed unit and self-check."""
    for item in scan["self_checks"]:
        if item["status"] == "completed":
            check_prelaunch(plan, item["charge"], item["body"])
    for attempts in scan["units"].values():
        if attempts and attempts[-1]["status"] == "completed":
            check_prelaunch(plan, attempts[-1]["charge"], attempts[-1]["body"])


def _prelaunch_recorded(plan, attempt):
    """The criterion: every series of a completed pilot unit reconstructs."""
    try:
        check_prelaunch(plan, attempt["charge"], attempt["body"])
    except (ValueError, KeyError, TypeError):
        return False
    return True


def pilot_review(root, view, admission, completed, inventory):
    """Operational continuation criteria and absolute pilot measurements."""
    units = matrix.dgx_units()
    pilot = matrix.phase_units("pilot")
    charges = [c for c in view["charges"] if c.get("phase") == "pilot"]
    remaining = [c for c in view["charges"] if c.get("phase") == "remaining"]
    plan = read(root / "plan.json")
    attempts = {u: view["units"][u][-1] for u in pilot if u in completed}
    bodies = {u: a["body"] for u, a in attempts.items()}
    criteria = {
        "pilot_records_present_valid_and_fingerprinted": all(
            u in completed for u in pilot
        ),
        # Established by aggregate.check_evidence, which raises on any
        # inconsistency before this review is built or reconstructed.
        "journal_consistent": True,
        "no_hard_admission_failure": admission is not None
        and admission["status"] == "complete",
        "idle_power_gpu_observations_recorded_within_rules": bool(bodies)
        and all(_prelaunch_recorded(plan, a) for a in attempts.values()),
        "raw_durations_positive_and_complete": all(
            u in completed for u in pilot if units[u]["kind"] == "timing"
        ),
        "memory_phases_complete": all(
            u in completed for u in pilot if units[u]["kind"] == "memory"
        ),
        "no_remaining_phase_charge": not remaining,
    }
    prefixes = tuple(
        ledger.attempt_dir(root, c).relative_to(root).as_posix() + "/" for c in charges
    )
    pilot_entries = [
        e for rel, e in inventory.items() if prefixes and rel.startswith(prefixes)
    ]
    if charges and bodies:
        start = min(parse_utc(c["utc"]) for c in charges)
        end = max(parse_utc(b["completed_utc"]) for b in bodies.values())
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


def capacity(measurement, inputs, filesystems, now):
    """Exact capacity arithmetic from the recorded inputs and observations."""
    hours = from_text(inputs["available_hours"])
    reserve_hours = from_text(inputs["backup_transfer_hours"])
    expiry = parse_expiry(inputs["access_expiry_utc"])
    require(hours > 0, "Available DGX hours must be positive")
    require(reserve_hours > 0, "Reserved backup and transfer hours must be positive")
    require(expiry > now, "DGX access expiry must lie after the authorization time")
    wall = from_text(measurement["wall_seconds"])
    projected = FURTHER_PILOTS * wall * CAPACITY_FACTOR
    available = hours * 3600
    reserve = reserve_hours * 3600
    until = exact_seconds(expiry - now)
    pilot_b, pilot_f = measurement["pilot_bytes"], measurement["pilot_files"]
    root_b, root_f = measurement["root_bytes"], measurement["root_files"]
    final_b = root_b + FURTHER_PILOTS * pilot_b
    final_f = root_f + FURTHER_PILOTS * pilot_f
    output_required = FURTHER_PILOTS * allocation(pilot_b, pilot_f)
    pilot_archive = archive_bound(root_b, root_f)
    final_archive = archive_bound(final_b, final_f)
    extraction = allocation(final_b, final_f)
    backup_required = pilot_archive + final_archive + extraction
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
    for check in checks.values():
        check["fits"] = check["free_bytes"] >= check["required_bytes"]
    return {
        "projected_remaining_seconds": as_text(projected),
        "projected_remaining_seconds_float": float(projected),
        "available_seconds": as_text(available),
        "reserved_backup_transfer_seconds": as_text(reserve),
        "seconds_until_expiry": as_text(until),
        "fits_available_hours": projected <= available,
        "fits_before_access_expiry": projected + reserve <= until,
        "disk": {
            "shared_filesystem": shared,
            "output_further_pilots_bytes": output_required,
            "pilot_backup_archive_bytes": pilot_archive,
            "definitive_backup_archive_bytes": final_archive,
            "temporary_extraction_bytes": extraction,
            "checks": checks,
        },
        "fits_free_disk": all(c["fits"] for c in checks.values()),
        "rules": RULES,
    }


def _independent(reviewer, operators):
    return bool(reviewer) and reviewer.casefold() not in {
        o.casefold() for o in operators
    }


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
    """The sealed authorization body; refuses when any criterion fails."""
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
    fits = capacity(measurement, inputs, filesystems, now)
    criteria.update(
        capacity_hours=fits["fits_available_hours"],
        capacity_before_expiry=fits["fits_before_access_expiry"],
        capacity_disk=fits["fits_free_disk"],
    )
    failed = [k for k, ok in criteria.items() if ok is not True]
    require(not failed, f"Continuation criteria not met: {failed}")
    return {
        "schema_version": matrix.SCHEMA,
        "plan_sha256": plan_sha,
        "admission": identity(root / "admission.json"),
        "pilot_receipts": {
            uid: identity(
                ledger.receipt_path(root, view["units"][uid][-1]["charge"]["sequence"])
            )
            for uid in matrix.phase_units("pilot")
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


def operator_inputs(available_hours, access_expiry_utc, backup_transfer_hours):
    """Validated, lossless operator inputs as recorded in the authorization."""
    hours, reserve = Fraction(available_hours), Fraction(backup_transfer_hours)
    parse_expiry(access_expiry_utc)
    return {
        "available_hours": as_text(hours),
        "access_expiry_utc": access_expiry_utc,
        "backup_transfer_hours": as_text(reserve),
    }


def check(root, body, plan_sha, view, admission, completed, all_operators):
    """Rebuild the sealed authorization and require the identical record."""
    require(
        body.get("schema_version") == matrix.SCHEMA
        and body.get("ledger_sequence") == len(view["charges"])
        and body.get("attestation") == ATTESTATION,
        "Authorization schema, ledger sequence or attestation differs",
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
