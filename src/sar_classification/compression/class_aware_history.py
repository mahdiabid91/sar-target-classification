"""Byte-verified historical import from the two frozen pruning snapshots."""

import argparse
import hashlib
import os
import re
import tarfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import read_record, require, same_record
from . import pruning_campaign as campaign
from .pruning_plan import key, validate_plan
from .pruning_results import aggregate, summary
from .structured_pruning import FOLLOWUP, SEEDS

REVISION = "1163eef10eadf420c5472a42b34083fd2c2660d0"
PLAN_FILE = "3bcc0ae618bfb08ed7a42f22e16e09e8cfc733e78f0820ea514b2292f4c6c868"
PLAN = "6bdfef5903e8a83d6f1624476806c81f1dd51871b3c885001aae7678727d20b7"
RESULT = "95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78"
RESULT_FILE = "bd04593073a47012f9bde63017f104363004a8f32f45265bae03b3ea7e2c9c92"
PILOT = "20261210T171109Z"
DEFINITIVE = "20261210T171811Z"
SNAPSHOTS = {
    PILOT: [
        "e757496464fd7dfae5200fcb98a18152647c3f0128aacf314af6a0cb626188cc",
        "7ae0b4d32af866862296b3901c6d8a2ad9399d1d39e12fed798dbd034a12d050",
        96,
    ],
    DEFINITIVE: [
        "56ec6d7f4bd3633ec4a472ff3c7299492ae60266d47199480e83985dda9a3e22",
        "81192d1ce7855d447053c965e58f1a99ffed1f54dcf8ec473416fa6fa7eb34f0",
        466,
    ],
}
IMPORTS = {key(a, s) for a, arm in FOLLOWUP.items() if arm.imported for s in SEEDS}
WINDOWS_DEVICES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)),
}


def safe_name(name):
    parts = name.split("/")
    require(
        all(
            re.fullmatch(r"[A-Za-z0-9_.-]+", p)
            and p not in (".", "..")
            and not p.endswith(".")
            and not (
                os.path.isreserved(p)
                if os.name == "nt" and hasattr(os.path, "isreserved")
                else p.split(".", 1)[0].upper() in WINDOWS_DEVICES
            )
            for p in parts
        ),
        f"Unsafe archive member {name!r}",
    )
    return name


def inventory(path):
    result = {}
    seen = set()
    for line in path.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match, "Malformed SHA-256 inventory")
        digest, name = match.groups()
        safe_name(name)
        require(name.casefold() not in seen, "Duplicate inventory member")
        result[name] = digest
        seen.add(name.casefold())
    require(result, "Empty inventory")
    return result


def extract(archive, files, dest):
    """Stream regular files into a fresh private directory, verifying before use."""
    dest.mkdir(exist_ok=False)
    dirs = {
        str(p) for name in files for p in PurePosixPath(name).parents if str(p) != "."
    }
    seen, extracted = set(), set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = safe_name(member.name)
            require(name.casefold() not in seen, "Duplicate archive member")
            seen.add(name.casefold())
            if member.isdir():
                require(name in dirs, "Unexpected archive directory")
                continue
            require(
                member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and name in files,
                "Unexpected archive member or type",
            )
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with tar.extractfile(member) as source, target.open("xb") as out:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
            require(
                target.stat().st_size == member.size
                and digest.hexdigest() == files[name]
                and fingerprint(target) == files[name],
                f"Extracted file differs: {name}",
            )
            extracted.add(name)
    require(extracted == files.keys(), "Missing archive member")


@contextmanager
def historical_copy(backups):
    with TemporaryDirectory() as working:
        inventories = {}
        for stamp, (archive_hash, files_hash, count) in SNAPSHOTS.items():
            src = backups / stamp
            files, archive = src / "FILES.sha256", src / "evidence.tar.gz"
            require(
                inventory(src / "TRANSFER.sha256")
                == {"evidence.tar.gz": archive_hash, "FILES.sha256": files_hash}
                and fingerprint(files) == files_hash
                and fingerprint(archive) == archive_hash,
                "Historical transfer identity differs",
            )
            inventories[stamp] = inventory(files)
            require(len(inventories[stamp]) == count, "Historical file count differs")
            extract(archive, inventories[stamp], Path(working) / stamp)
        require(
            inventories[PILOT].items() <= inventories[DEFINITIVE].items(),
            "Historical pilot differs",
        )
        yield Path(working) / DEFINITIVE / "study"


def historical_attempt(root, plan, entry):
    run = campaign.directory(root, entry)
    seal = read_record(run / "completion.json")
    receipt = read_record(campaign.receipt_path(root, entry))
    require(
        receipt == {"completion_sha256": record_sha256(seal)},
        "Historical completion receipt differs",
    )
    rebuilt, item = campaign.completion(
        root, plan, entry, archived_state=seal["checkpoint"]["state_sha256"]
    )
    require(same_record(rebuilt, seal), "Historical completion seal differs")
    return seal, receipt, item


def audit(root, sources):
    """Verify the original report with sealed state pointers, without loading tensors."""
    wrapper = read_record(root / "plan.json")
    plan = wrapper["plan"]
    require(
        fingerprint(root / "plan.json") == PLAN_FILE
        and record_sha256(plan) == wrapper["sha256"] == PLAN
        and plan["source_revision"] == REVISION,
        "Historical plan differs",
    )
    validate_plan(plan)
    require(
        sources.keys() == plan["sources"].keys(), "Historical source coverage differs"
    )
    for k, source in sources.items():
        historical = plan["sources"][k]
        require(
            same_record({**source, "path": historical["path"]}, historical),
            "Historical source identity differs",
        )
    published = root / "aggregates" / RESULT
    result = read_record(published / "results.json")
    require(
        record_sha256(result) == RESULT
        and fingerprint(published / "results.json") == RESULT_FILE,
        "Historical aggregate differs",
    )
    entries = campaign.ledger(root, plan)
    require(
        len(entries) == 30
        and {key(e["arm"], e["seed"]) for e in entries} == plan["runs"].keys()
        and all(e["attempt"] == 1 for e in entries),
        "Historical matrix differs",
    )
    originals = {
        key(f, s): campaign.original(root, plan, f, s)
        for f in ("C2", "L0")
        for s in SEEDS
    }
    done, imports = {}, {}
    for entry in entries:
        arm, seed = entry["arm"], entry["seed"]
        k = key(arm, seed)
        run = campaign.directory(root, entry)
        seal, receipt, item = historical_attempt(root, plan, entry)
        done[k] = item
        mapped = key(arm + "-V", seed)
        if mapped in IMPORTS:
            imports[mapped] = {
                "campaign": plan["study"],
                "revision": REVISION,
                "run": k,
                "directory": run.relative_to(root).as_posix(),
                "reservation": entry,
                "completion": seal,
                "receipt": receipt,
                "receipt_sha256": record_sha256(receipt),
                "ledger_file_sha256": fingerprint(
                    root / "ledger" / f"{entry['number']:03}.json"
                ),
                "completion_file_sha256": fingerprint(run / "completion.json"),
                "receipt_file_sha256": fingerprint(campaign.receipt_path(root, entry)),
                "source": plan["sources"][key(FOLLOWUP[arm + "-V"].family, seed)],
                "original_plan_sha256": PLAN,
                "original_aggregate_sha256": RESULT,
                "original_qualification": (
                    {
                        field: result["candidates"][arm][field]
                        for field in ("status", "checks")
                    }
                    if arm in result["candidates"]
                    else None
                ),
                "backups": SNAPSHOTS,
                "initialization": plan["runs"][k],
                "resolved_loss": read_record(run / "resolved_loss.json"),
                "environment": read_record(run / "environment.json"),
                "summary": read_record(run / "summary.json"),
                **item,
            }
    rebuilt = aggregate(
        plan, originals, done, {}, [{**e, "status": "completed"} for e in entries]
    )
    rebuilt["plan_sha256"] = PLAN
    require(
        imports.keys() == IMPORTS
        and record_sha256(rebuilt) == RESULT
        and (published / "summary.md").read_text(encoding="utf-8") == summary(rebuilt),
        "Historical report reconstruction differs",
    )
    return plan, imports


def expand_backup(backup, destination, transfer_sha256):
    """Verify a transferred follow-up snapshot and extract a fresh working copy."""
    backup, destination = backup.resolve(), destination.resolve()
    require(
        not destination.is_relative_to(backup)
        and not backup.is_relative_to(destination),
        "Choose a working directory separate from the backup",
    )
    transfer = backup / "TRANSFER.sha256"
    require(
        fingerprint(transfer) == transfer_sha256,
        "Transferred inventory differs from the DGX receipt",
    )
    hashes = inventory(transfer)
    require(
        hashes.keys() == {"evidence.tar.gz", "FILES.sha256"}
        and all(
            fingerprint(backup / name) == digest for name, digest in hashes.items()
        ),
        "Snapshot transfer differs",
    )
    extract(backup / "evidence.tar.gz", inventory(backup / "FILES.sha256"), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=expand_backup.__doc__)
    parser.add_argument("backup", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("transfer_sha256")
    args = parser.parse_args()
    expand_backup(args.backup, args.destination, args.transfer_sha256)
