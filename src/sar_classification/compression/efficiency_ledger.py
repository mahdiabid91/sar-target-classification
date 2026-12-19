"""Append-only sealed ledger: charges before execution, caps, recovery and backups.

Every execution-capable invocation, synthetic probe and unit launch is charged by
publishing a sealed, sequentially numbered record *before* it executes. A charge is
never removed. Each unit attempt runs in a fresh sibling directory under its
invocation, so an interrupted attempt keeps its evidence and its retry starts clean.
Read-only status and offline verification never write a charge.
"""

import hashlib
import os
import shutil
import tarfile
import zlib
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path, PurePosixPath

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import require
from . import efficiency_matrix as matrix
from . import efficiency_windows_matrix as windows
from .class_aware_history import expand_backup, inventory, safe_name
from .combined_ledger import identity, publish, read

KINDS = ("invocation", "self-check", "probe", "admission", "timing", "memory")
UNIT_KINDS = ("admission", "timing", "memory")
TECHNICAL = ("technical", "interrupted")
# ``oracle`` is the Windows production dynamic numerical oracle; DGX never uses it.
BLOCKING = ("runtime_contract", "self_check", "source_identity", "oracle")
FAILURE_CATEGORIES = TECHNICAL + BLOCKING
EXECUTION_COMMANDS = ("self-check", "plan", "admit", "pilot", "continue")
PREPLAN_COMMANDS = ("self-check", "plan")
LOCK = "campaign.lock"


class CapExceeded(RuntimeError):
    """A frozen ceiling would be exceeded; the campaign ends as incomplete."""


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def ledger_dir(root):
    return root / "ledger"


def charge_path(root, sequence):
    return ledger_dir(root) / f"{sequence:06d}.json"


def receipt_path(root, sequence):
    return ledger_dir(root) / f"{sequence:06d}.sealed"


def attempt_dir(root, charge):
    path = PurePosixPath("invocations", f"{charge['invocation']:03d}")
    if charge["kind"] == "self-check":
        path = path / "self-check"
    elif charge["kind"] == "probe":
        path = path.joinpath("probes", *charge["probe"].split("/"))
    else:
        path = path / charge["unit"] / f"attempt-{charge['attempt']}"
    return root.joinpath(*path.parts)


def read_charges(root):
    paths = sorted(ledger_dir(root).glob("*.json"))
    charges = []
    for n, path in enumerate(paths, 1):
        require(path.name == f"{n:06d}.json", "Ledger numbering has a gap")
        body = read(path)
        require(
            body.get("schema_version") == matrix.SCHEMA
            and body.get("sequence") == n
            and body.get("kind") in KINDS,
            f"Invalid charge {path.name}",
        )
        charges.append(body)
    receipts = {p.stem for p in ledger_dir(root).glob("*.sealed")}
    require(receipts <= {p.stem for p in paths}, "Receipt without a charge")
    return charges


def _totals(charges, units):
    totals = dict.fromkeys(
        (
            "execution_invocations",
            "cuda_self_checks",
            "admission_launches",
            "timing_block_retries",
            "memory_worker_retries",
            "timed_batches",
            "timing_warmup_batches",
            "memory_warmup_batches",
            "memory_observed_batches",
            "admission_forward_batches",
        ),
        0,
    )
    for c in charges:
        kind = c["kind"]
        if kind == "invocation":
            totals["execution_invocations"] += 1
        elif kind == "self-check":
            totals["cuda_self_checks"] += 1
        else:
            if kind == "admission":
                totals["admission_launches"] += 1
            elif c["attempt"] > 1:
                totals[
                    "timing_block_retries"
                    if kind == "timing"
                    else "memory_worker_retries"
                ] += 1
            for key, value in matrix.unit_forward_batches(units[c["unit"]]).items():
                totals[key] += value
    totals["cuda_self_check_executions"] = totals["cuda_self_checks"] * (
        matrix.SELF_CHECK["warmup_executions"]
        + 2 * matrix.SELF_CHECK["measured_executions_per_mode"]
    )
    totals["model_forward_batches"] = sum(
        totals[k]
        for k in (
            "timed_batches",
            "timing_warmup_batches",
            "memory_warmup_batches",
            "memory_observed_batches",
            "admission_forward_batches",
        )
    )
    return totals


def platform_of(charges):
    """``windows`` when the charges carry the Windows platform field, else ``dgx``.

    DGX charges carry no platform field, so the DGX ledger is unchanged. A
    ledger mixing the two is invalid.
    """
    platforms = {c.get("platform", matrix.DGX_PLATFORM) for c in charges}
    require(len(platforms) <= 1, "Ledger mixes platform campaigns")
    return next(iter(platforms), matrix.DGX_PLATFORM)


def totals(charges):
    if platform_of(charges) == windows.PLATFORM:
        return windows_totals(charges)
    return _totals(charges, matrix.dgx_units())


PER_ITEM_CEILINGS = (
    "timing_block_retries_per_block",
    "l0_pair_retries_per_pair",
    "memory_worker_retries_per_cell",
    "admission_launches_per_model_seed",
    "invocation_probes_per_invocation",
)


def windows_totals(charges):
    """Windows usage against the frozen ceilings (protocol: matrix and budget)."""
    units = windows.units()
    ceilings = windows.EXPECTED_WINDOWS_BUDGET["ceilings"]
    totals = {k: 0 for k in ceilings if k not in PER_ITEM_CEILINGS}
    for c in charges:
        kind = c["kind"]
        if kind == "invocation":
            totals["execution_invocations"] += 1
        elif kind == "probe":
            totals["probes"] += 1
            name = "memory_group_probes" if c["group"] else "invocation_probes"
            totals[name] += 1
        elif kind in UNIT_KINDS:
            unit = units[c["unit"]]
            if kind == "admission":
                totals["admission_launches"] += 1
            elif c["attempt"] > 1:
                if kind == "memory":
                    totals["memory_worker_retries"] += 1
                elif unit["family"] == "L0":
                    totals["l0_pair_retries"] += 1
                else:
                    totals["timing_block_retries"] += 1
            totals["in_worker_oracle_checks"] += windows.unit_oracle_checks(unit)
            for key, value in windows.unit_forward_batches(unit).items():
                totals[key] += value
        else:
            raise ValueError(f"Charge kind {kind} is not part of the Windows campaign")
    totals["model_forward_batches"] = sum(
        totals[k]
        for k in (
            "timed_batches",
            "timing_warmup_batches",
            "memory_warmup_batches",
            "memory_observed_batches",
            "admission_forward_batches",
        )
    )
    totals["l0_model_forward_batches"] = (
        totals["l0_timed_batches"] + totals["l0_timing_warmup_batches"]
    )
    return totals


def check_windows_caps(charges):
    used = windows_totals(charges)
    ceilings = windows.EXPECTED_WINDOWS_BUDGET["ceilings"]
    over = {k: (v, ceilings[k]) for k, v in used.items() if v > ceilings[k]}
    if over:
        raise CapExceeded(f"Frozen ceiling exceeded: {over}")
    per_unit, per_model_seed, probes, groups = {}, {}, {}, {}
    units = windows.units()
    for c in charges:
        if c["kind"] in UNIT_KINDS:
            per_unit[c["unit"]] = per_unit.get(c["unit"], 0) + 1
            if c["kind"] == "admission":
                unit = units[c["unit"]]
                key = (unit["model"], unit["seed"])
                per_model_seed[key] = per_model_seed.get(key, 0) + 1
        elif c["kind"] == "probe":
            if c["group"]:
                key = (c["invocation"], c["group"])
                groups[key] = groups.get(key, 0) + 1
            else:
                probes.setdefault(c["invocation"], []).append(c["threads"])
    if any(n > 2 for n in per_unit.values()):
        raise CapExceeded("A unit exceeded its single technical retry")
    if any(
        n > ceilings["admission_launches_per_model_seed"]
        for n in per_model_seed.values()
    ):
        raise CapExceeded(
            "A model-seed exceeded its single technical admission retry, shared "
            "across its thread workers"
        )
    if any(
        len(t) > ceilings["invocation_probes_per_invocation"] or len(set(t)) != len(t)
        for t in probes.values()
    ):
        raise CapExceeded(
            "More than one oracle probe per thread count in an invocation"
        )
    if any(n > 1 for n in groups.values()):
        raise CapExceeded("More than one memory-group probe per group in an invocation")
    return used


def check_caps(charges):
    if platform_of(charges) == windows.PLATFORM:
        return check_windows_caps(charges)
    used = totals(charges)
    ceilings = matrix.EXPECTED_DGX_BUDGET["ceilings"]
    over = {k: (v, ceilings[k]) for k, v in used.items() if v > ceilings[k]}
    if over:
        raise CapExceeded(f"Frozen ceiling exceeded: {over}")
    per_unit = {}
    for c in charges:
        if c["kind"] in UNIT_KINDS:
            per_unit[c["unit"]] = per_unit.get(c["unit"], 0) + 1
    if any(n > 2 for n in per_unit.values()):
        raise CapExceeded("A unit exceeded its single technical retry")
    invocations = {}
    for c in charges:
        if c["kind"] == "self-check":
            invocations[c["invocation"]] = invocations.get(c["invocation"], 0) + 1
    if any(n > 1 for n in invocations.values()):
        raise CapExceeded("More than one CUDA self-check in one invocation")
    return used


def _publish_charge(root, body):
    charges = read_charges(root)
    body = {"schema_version": matrix.SCHEMA, "sequence": len(charges) + 1, **body}
    check_caps([*charges, body])
    publish(charge_path(root, body["sequence"]), body)
    return body


def _platform(body, platform):
    """Windows charges carry their platform; DGX charges stay byte-identical."""
    if platform is not None:
        require(platform == windows.PLATFORM, f"Unknown platform {platform}")
        body["platform"] = platform
    return body


def charge_invocation(root, command, operator, plan, platform=None):
    require(command in EXECUTION_COMMANDS, f"{command} is not execution-capable")
    require(
        isinstance(operator, str) and operator.strip(), "Operator identity required"
    )
    charges = read_charges(root)
    count = sum(c["kind"] == "invocation" for c in charges)
    body = _publish_charge(
        root,
        _platform(
            {
                "kind": "invocation",
                "invocation": count + 1,
                "command": command,
                "operator": operator,
                "plan": plan,
                "utc": utc_now(),
            },
            platform,
        ),
    )
    return body


def charge_probe(root, invocation, plan, probe, threads, group=None):
    """Charge one disposable Windows oracle probe before it is launched."""
    body = _publish_charge(
        root,
        _platform(
            {
                "kind": "probe",
                "probe": probe,
                "threads": threads,
                "group": group,
                "invocation": invocation["invocation"],
                "plan": plan,
                "utc": utc_now(),
            },
            windows.PLATFORM,
        ),
    )
    attempt_dir(root, body).mkdir(parents=True)
    return body


def charge_self_check(root, invocation, plan):
    body = _publish_charge(
        root,
        {
            "kind": "self-check",
            "invocation": invocation["invocation"],
            "plan": plan,
            "utc": utc_now(),
        },
    )
    attempt_dir(root, body).mkdir(parents=True)
    return body


def charge_unit(root, invocation, plan, unit, phase, retry_of=None, platform=None):
    charges = read_charges(root)
    prior = [c for c in charges if c.get("unit") == unit["id"]]
    require(
        (not prior and retry_of is None) or (len(prior) == 1 and retry_of is not None),
        "A unit may be retried once, after a sealed technical failure",
    )
    body = _publish_charge(
        root,
        _platform(
            {
                "kind": unit["kind"],
                "unit": unit["id"],
                "attempt": len(prior) + 1,
                "phase": phase,
                "invocation": invocation["invocation"],
                "plan": plan,
                "retry_of": retry_of,
                "utc": utc_now(),
            },
            platform,
        ),
    )
    attempt_dir(root, body).mkdir(parents=True)
    return body


def seal_completion(root, charge, body):
    path = attempt_dir(root, charge) / "completion.json"
    publish(path, {"charge_sha256": record_sha256(charge), **body})
    pointer = identity(path)
    publish(receipt_path(root, charge["sequence"]), pointer)
    return pointer


def seal_failure(root, charge, category, reason, evidence=None):
    require(category in FAILURE_CATEGORIES, f"Unknown failure category {category}")
    path = attempt_dir(root, charge) / "failure.json"
    publish(
        path,
        {
            "charge_sha256": record_sha256(charge),
            "category": category,
            "reason": reason,
            "evidence": evidence,
            "utc": utc_now(),
        },
    )
    return identity(path)


def attempt_status(root, charge, *, recover=False):
    """Completed, failed (typed) or interrupted; recovery only seals what is proven."""
    directory = attempt_dir(root, charge)
    completion = directory / "completion.json"
    failure = directory / "failure.json"
    receipt = receipt_path(root, charge["sequence"])
    if completion.exists():
        body = read(completion)
        require(
            body["charge_sha256"] == record_sha256(charge) and not failure.exists(),
            "Completion is bound to a different charge or conflicts with a failure",
        )
        pointer = identity(completion)
        if not receipt.exists() and recover:
            publish(receipt, pointer)
        if receipt.exists():
            require(read(receipt) == pointer, "Completion receipt differs")
            return {"status": "completed", "completion": pointer, "body": body}
        return {"status": "awaiting_receipt", "completion": pointer}
    require(not receipt.exists(), "Receipt without sealed completion")
    if failure.exists():
        body = read(failure)
        require(
            body["charge_sha256"] == record_sha256(charge)
            and body["category"] in FAILURE_CATEGORIES,
            "Invalid failure record",
        )
        return {
            "status": "failed",
            "category": body["category"],
            "failure": identity(failure),
        }
    if recover:
        directory.mkdir(parents=True, exist_ok=True)
        pointer = seal_failure(
            root,
            charge,
            "interrupted",
            "Reservation found without completion or failure by a later invocation",
        )
        return {"status": "failed", "category": "interrupted", "failure": pointer}
    return {"status": "interrupted"}


def scan(root, *, recover=False):
    """Per-unit attempt history, invocations and totals from the sealed ledger."""
    charges = read_charges(root)
    used = check_caps(charges)
    units, invocations, self_checks, probes = {}, [], [], []
    for c in charges:
        if c["kind"] == "invocation":
            invocations.append(c)
        elif c["kind"] == "self-check":
            self_checks.append(
                {"charge": c, **attempt_status(root, c, recover=recover)}
            )
        elif c["kind"] == "probe":
            probes.append({"charge": c, **attempt_status(root, c, recover=recover)})
        else:
            units.setdefault(c["unit"], []).append(
                {"charge": c, **attempt_status(root, c, recover=recover)}
            )
    for unit, attempts in units.items():
        for earlier, later in pairwise(attempts):
            require(
                earlier["status"] == "failed"
                and earlier["category"] in TECHNICAL
                and later["charge"]["retry_of"] == earlier["failure"],
                f"Retry of {unit} is not bound to a sealed technical failure",
            )
    result = {
        "charges": charges,
        "invocations": invocations,
        "self_checks": self_checks,
        "units": units,
        "totals": used,
    }
    # DGX scans keep their historical shape; Windows scans add the probes.
    if probes or platform_of(charges) == windows.PLATFORM:
        result["probes"] = probes
    return result


def unit_state(attempts):
    """Return completed, pending, retry, exhausted or blocked for one unit."""
    if not attempts:
        return "pending"
    last = attempts[-1]
    if last["status"] == "completed":
        return "completed"
    if last["status"] in ("interrupted", "awaiting_receipt"):
        return "unresolved"
    if last["category"] not in TECHNICAL:
        return "blocked"
    return "retry" if len(attempts) < 2 else "exhausted"


# --------------------------------------------------------------------- backups


def evidence_files(root):
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != LOCK:
            require(not path.is_symlink(), f"Linked evidence file {path}")
            files.append(path)
    return files


def _inventory_text(root, files):
    lines = []
    for path in files:
        name = PurePosixPath(root.name, path.relative_to(root).as_posix())
        lines.append(f"{fingerprint(path)}  {name}")
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    return "\n".join(lines) + "\n"


def make_backup(root, destination):
    """Tar the campaign root with FILES.sha256 and TRANSFER.sha256 inventories."""
    destination = destination.resolve()
    require(
        not destination.exists()
        and not destination.is_relative_to(root)
        and not root.is_relative_to(destination),
        "Backups need a fresh destination outside the campaign root",
    )
    destination.mkdir(parents=True)
    files = evidence_files(root)
    text = _inventory_text(root, files)
    (destination / "FILES.sha256").write_text(text, encoding="ascii", newline="\n")
    with tarfile.open(destination / "evidence.tar.gz", "x:gz") as tar:
        for path in files:
            tar.add(
                path,
                arcname=PurePosixPath(
                    root.name, path.relative_to(root).as_posix()
                ).as_posix(),
                recursive=False,
            )
    archive = fingerprint(destination / "evidence.tar.gz")
    files_sha = fingerprint(destination / "FILES.sha256")
    (destination / "TRANSFER.sha256").write_text(
        f"{archive}  evidence.tar.gz\n{files_sha}  FILES.sha256\n",
        encoding="ascii",
        newline="\n",
    )
    members = inventory(destination / "FILES.sha256")
    require(
        len(members) == len(files)
        and all(
            fingerprint(path)
            == members[f"{root.name}/{path.relative_to(root).as_posix()}"]
            for path in files
        ),
        "Evidence changed while the backup was written",
    )
    return {
        "destination": str(destination),
        "root_name": root.name,
        "transfer_sha256": fingerprint(destination / "TRANSFER.sha256"),
        "archive_sha256": archive,
        "files_sha256": files_sha,
        "members": len(files),
        "evidence_inventory_sha256": record_sha256(members),
    }


def extract_backup(backup, scratch, transfer_sha256, root_name):
    """Independent verified extraction; returns the extracted campaign root."""
    Path(scratch).mkdir(parents=True, exist_ok=True)
    destination = Path(scratch) / "extracted"
    expand_backup(Path(backup), destination, transfer_sha256)
    root = destination / root_name
    require(root.is_dir(), "Backup does not contain the campaign root")
    return root


def stream_members(archive, files):
    """Hash every archive member without extracting it; members must equal ``files``.

    Checks member names, types, byte lengths and SHA-256 against the inventory and
    requires every inventory member to be present exactly once.
    """
    dirs = {
        str(p) for name in files for p in PurePosixPath(name).parents if str(p) != "."
    }
    seen, hashed = set(), set()
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = safe_name(member.name)
                require(name.casefold() not in seen, "Duplicate archive member")
                seen.add(name.casefold())
                if member.isdir():
                    require(name in dirs, "Unexpected archive directory")
                    continue
                require(
                    member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    and name in files,
                    f"Unexpected archive member or type: {name}",
                )
                digest, size = hashlib.sha256(), 0
                with tar.extractfile(member) as source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        size += len(chunk)
                require(
                    size == member.size and digest.hexdigest() == files[name],
                    f"Archive member differs from its inventory: {name}",
                )
                hashed.add(name)
    except (tarfile.TarError, zlib.error, EOFError, OSError) as exc:
        raise ValueError(f"Backup archive is unreadable: {exc}") from exc
    require(hashed == files.keys(), "Backup archive lacks an inventory member")


def audit_backup(location, receipt, transfer_sha256):
    """Re-verify a backup in place against its sealed receipt (no extraction).

    The location must hold the transfer inventory whose digest the operator
    supplied and the receipt sealed; the transfer inventory must name exactly the
    receipt's archive and member-inventory digests, which the files must have; the
    member inventory must equal the receipt's evidence inventory; and every archive
    member must hash to its inventory entry.
    """
    location = Path(location)
    require(location.is_dir(), f"Backup location is missing: {location}")
    names = ("evidence.tar.gz", "FILES.sha256", "TRANSFER.sha256")
    missing = [n for n in names if not (location / n).is_file()]
    require(not missing, f"Backup files are missing: {missing}")
    require(
        transfer_sha256 == receipt["transfer_sha256"]
        and fingerprint(location / "TRANSFER.sha256") == transfer_sha256,
        "Backup transfer inventory differs from the sealed receipt",
    )
    transfer = inventory(location / "TRANSFER.sha256")
    require(
        transfer
        == {
            "evidence.tar.gz": receipt["archive_sha256"],
            "FILES.sha256": receipt["files_sha256"],
        },
        "Backup transfer inventory names different archive digests",
    )
    for name, digest in transfer.items():
        require(
            fingerprint(location / name) == digest,
            f"Backup {name} differs from its transfer inventory",
        )
    files = inventory(location / "FILES.sha256")
    require(
        files == receipt["evidence"]
        and record_sha256(files) == receipt["evidence_inventory_sha256"]
        and len(files) == receipt["members"],
        "Backup member inventory differs from the sealed receipt",
    )
    stream_members(location / "evidence.tar.gz", files)
    return {
        "location": str(location),
        "transfer_sha256": transfer_sha256,
        "members": len(files),
    }


def free_disk(root):
    return shutil.disk_usage(root).free


def filesystem(path):
    """Identity of the filesystem holding ``path`` (device number)."""
    return os.stat(path).st_dev


def tree_bytes(paths):
    return sum(p.stat().st_size for p in paths)


def disjoint(a, b):
    a, b = Path(os.path.abspath(a)), Path(os.path.abspath(b))
    return not (a.is_relative_to(b) or b.is_relative_to(a))
