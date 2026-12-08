"""Read-only adapter for the four independently reviewed Windows seed-57 reports."""

import csv
import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import decode_record, require, same_record
from ..training.runtime_records import match_fields
from .campaign_execution import _native_counts
from .campaign_results import GROUPS, SCHEDULES, baseline_name, paired, replay_metrics
from .dynamic_pilot import _PROTOCOL, _REPO, _lf_sha256
from .mixed_admission import (
    _CPU_SETTINGS,
    _NUMERICS,
    _REPORTS,
    _calibration,
    _read_bytes,
    _verify_record,
)
from .mixed_admission_smoke import operator_counts
from .mixed_predictive import _ADMISSION_SHA256, _MIXED_SHA256, _source_reconciliation
from .static_pilot import _PREPROCESSING

REPORTS = {
    **_REPORTS,
    "admission": _ADMISSION_SHA256,
    "predictive": "c13b1774cd95c9d73bae256b37507a0c62ee931b58ad1ff20c0e8304994920cd",
}
SEALS = {
    "admission": "c7ff3e5803d89f6fdf97e3a2c8f425ff63521c2a1fd3f2562619abd5dec59d63",
    "predictive": "05f01bb162d27fca97f8db351788a03947a49ab182d5c0b6beaa2f1189a0cd61",
}


def _report(directory, kind):
    filename = "pilot" if kind in _REPORTS else kind
    data, identity = _read_bytes(directory / f"{filename}.json")
    require(
        identity["sha256"] == REPORTS[kind], f"Wrong reviewed Windows {kind} report"
    )
    record = decode_record(data.decode("utf-8"))
    if kind in SEALS:
        require(
            record["record_sha256"]
            == SEALS[kind]
            == record_sha256({k: v for k, v in record.items() if k != "record_sha256"}),
            f"Invalid {kind} seal",
        )
    return record


def _source_identity(record, kind):
    """Reconcile the archived representation with historical Git bytes, including CRLF."""
    revision = record["environment"]["git"]["commit"]
    if kind == "dynamic":
        # Working-tree pilot later published in this commit. Its two recorded LF hashes
        # independently identify the files even though its recorded base predates them.
        revision = "6c0eeb1ded70069d1b00e22005c83cc181788876"
        lf = {
            "src/sar_classification/compression/" + k: v
            for k, v in record["source_sha256_lf"].items()
        }
        raw = {}
    elif kind == "static":
        raw, lf = record["source_files_sha256"], {}
        require(
            record_sha256(raw) == record["source_files_manifest_sha256"],
            "Invalid static source inventory",
        )
    else:
        inventories = record["source_fingerprints"]
        raw, lf = (inventories[k]["files_sha256"] for k in ("raw", "lf_normalized"))
        require(
            raw.keys() == lf.keys()
            and inventories["lf_normalized"]["version"] == 1
            and all(
                v["manifest_sha256"] == record_sha256(v["files_sha256"])
                for v in inventories.values()
            ),
            "Invalid mixed source inventory",
        )
    paths = sorted(raw.keys() | lf.keys())
    query = "".join(f"{revision}:{path}\n" for path in paths)
    stream = BytesIO(
        subprocess.run(
            ["git", "cat-file", "--batch"],
            input=query.encode(),
            cwd=_REPO,
            capture_output=True,
            check=True,
        ).stdout
    )
    normalized = {}
    for path in paths:
        header = stream.readline().split()
        require(
            len(header) == 3 and header[1] == b"blob",
            f"Missing historical source {path}",
        )
        data = stream.read(int(header[2])).replace(b"\r\n", b"\n")
        require(stream.read(1) == b"\n", "Incomplete historical Git blob")
        digest = sha256(data).hexdigest()
        require(
            path not in lf or lf[path] == digest,
            f"Historical LF source differs at {path}",
        )
        require(
            path not in raw
            or raw[path] in (digest, sha256(data.replace(b"\n", b"\r\n")).hexdigest()),
            f"Historical raw source differs at {path}",
        )
        normalized[path] = digest
    return {
        "recorded_git": record["environment"]["git"],
        "verified_git": revision,
        "raw_manifest_sha256": record_sha256(raw) if raw else None,
        "lf_manifest_sha256": record_sha256(normalized),
    }


def _inventories(paths):
    dynamic = paths["dynamic"].parents[1] / "seed-0057-sha256.csv"
    with dynamic.open(encoding="utf-8-sig", newline="") as stream:
        entries = {
            PureWindowsPath(r["RelativePath"]).as_posix(): (
                int(r["Bytes"]),
                r["SHA256"].lower(),
            )
            for r in csv.DictReader(stream)
        }
    static = paths["static"].parent / "SHA256SUMS"
    hashes = {
        path: digest
        for digest, path in (line.split() for line in static.read_text().splitlines())
    }
    for kind in _REPORTS:
        directory = paths[kind]
        # Only the Windows predictive inputs enter the import.
        names = ["pilot.json"] + [
            n + ".pt"
            for group in GROUPS.values()
            for n in group
            if ("-DYN-" in n if kind == "dynamic" else n.endswith("-STATIC"))
        ]
        if kind == "dynamic":
            names += [
                n + ".json"
                for group in GROUPS.values()
                for n in group
                if "-DYN-" in n or n.endswith("-FP32")
            ]
        for name in names:
            path = directory / name
            digest = fingerprint(path)
            if kind == "dynamic":
                require(
                    entries["attempt-001/" + name] == (path.stat().st_size, digest),
                    f"Dynamic inventory differs: {name}",
                )
            else:
                require(
                    hashes["Windows/" + name] == digest,
                    f"Static inventory differs: {name}",
                )
    return {
        "dynamic_csv": fingerprint(dynamic),
        "static_sha256sums": fingerprint(static),
    }


def import_history(
    paths, seal, fitting, study, checkpoints, fit, val, inputs, environment
):
    reports = {k: _report(paths[k], k) for k in REPORTS}
    dynamic, static, admission, predictive = (reports[k] for k in REPORTS)
    inventories = _inventories(paths)
    sources = {}
    for kind, report in reports.items():
        match_fields(
            report,
            {
                "schema_version": 1,
                "seed": 57,
                "status": "completed",
                "fitting_completion_manifest_sha256": seal,
            },
            "historical identity",
        )
        runtime = report["environment"]
        # Windows was updated between the original pilots and reviewed mixed run.
        # The latter supplies the qualified current OS build and a fresh FP32 bridge.
        require(runtime["os"].startswith("Windows-11-"), "Wrong historical OS family")
        excluded = {"git", "python_executable", "cpu_affinity"} | (
            {"os"} if kind in _REPORTS else set()
        )
        match_fields(
            environment,
            {k: v for k, v in runtime.items() if k not in excluded},
            "paired Windows runtime",
        )
        sources[kind] = _source_identity(report, kind)
        sources[kind]["os"] = runtime["os"]
    match_fields(environment, _CPU_SETTINGS, "qualified CPU settings")
    _verify_record(admission, seal, fitting, study)
    require(
        _source_reconciliation(admission, predictive["source_fingerprints"])
        == predictive["source_reconciliation"],
        "Invalid historical source reconciliation",
    )
    match_fields(
        predictive["admission"],
        {
            "record_sha256": SEALS["admission"],
            "gate": admission["gate"],
            "reload_evidence": admission["mixed"]["smoke"],
            "calibration": admission["mixed"]["calibration"],
            "activation_qparams": admission["mixed"]["activation_qparams"],
        },
        "mixed predictive admission",
    )
    require(
        admission["gate"]["admitted"] and predictive["numerics"] == _NUMERICS,
        "Missing mixed prerequisites",
    )
    require(
        dynamic["protocol_sha256_lf"] == _lf_sha256(_PROTOCOL)
        and dynamic["batch_schedule"] == SCHEDULES,
        "Dynamic protocol or schedules differ",
    )
    labels = tuple(sample.label for sample in val.samples)
    historical = static["input"]
    for part, key in ((fit, "calibration"), (val, "validation")):
        stored = historical[key]
        match_fields(stored, part.record, "historical partition")
        require(
            stored["ordered_rows_sha256"] == record_sha256(stored["rows"])
            and [(r["identifier"], r["label"]) for r in stored["rows"]]
            == [(r.identifier, r.label) for r in part.samples],
            "Historical row ordering differs",
        )
    match_fields(
        historical,
        {k: v for k, v in inputs.items() if k != "bundle"},
        "historical inputs",
    )
    require(
        predictive["input"]["validation"] == historical["validation"]
        and admission["fitting_input"]["rows"] == historical["calibration"]["rows"]
        and historical["calibration"]["batch_schedule"] == [32] * 16 + [26],
        "Static and mixed inputs differ",
    )
    match_fields(
        dynamic["input"],
        {
            **study["phases"]["validation"],
            "class_order": study["class_order"],
            "manifest_sha256": study["manifests"]["validation"]["sha256"],
            "bundle_inventory_sha256": inputs["bundle_inventory_sha256"],
            "verified_input_files_sha256": val.record["input_files_sha256"],
        },
        "dynamic validation",
    )
    match_fields(
        historical["preprocessing"],
        {**dynamic["input"]["preprocessing"], **_PREPROCESSING},
        "historical preprocessing",
    )
    require(
        historical["preprocessing"] == predictive["input"]["preprocessing"],
        "Mixed preprocessing differs",
    )
    rows = {}
    for arch, names in GROUPS.items():
        source = checkpoints["57"][arch]
        baseline = names[0]
        reference = static["groups"][arch][0]
        require(
            dynamic["groups"][arch][0]["metrics"] == reference["metrics"],
            "Incompatible dynamic FP32 baseline",
        )
        for kind in ("static", "dynamic"):
            for item in reports[kind]["groups"][arch]:
                name = item["candidate"]
                match_fields(
                    item["source"],
                    {k: v for k, v in source.items() if k != "path"},
                    "historical checkpoint",
                )
                if kind == "dynamic":
                    extra = decode_record(
                        (paths[kind] / (name + ".json")).read_text(encoding="utf-8")
                    )
                    require(
                        same_record(extra, {"input": dynamic["input"], **item}),
                        "Dynamic candidate copy differs",
                    )
                archive = (
                    Path(source["path"])
                    if name == baseline
                    else paths[kind] / (name + ".pt")
                )
                row = _historical_row(item, archive, labels, kind, name)
                require(
                    operator_counts(item["coverage"]["traced_operators"])
                    == _native_counts(name),
                    "Historical native coverage differs",
                )
                row["checkpoint_sha256"] = source["sha256"]
                if name == baseline and name in rows:
                    continue
                rows[name] = row
                if name != baseline:
                    original = reports[kind]["groups"][arch][0]
                    row["matched_baseline"] = {
                        "report_sha256": REPORTS[kind],
                        "candidate": baseline,
                        "metrics_sha256": record_sha256(original["metrics"]),
                    }
                    comparison = paired(row, rows[baseline])
                    require(
                        comparison["deltas_vs_matched_fp32"]
                        == item["deltas_vs_matched_fp32"]
                        and comparison["checks"] == item["qualification"],
                        "Historical paired decision differs",
                    )
                    row.update(comparison)
        if arch == "L0":
            previous = predictive["candidates"][baseline]
            require(
                previous["predictions"] == reference["predictions"]
                and previous["metrics"] == reference["metrics"]
                and predictive["checkpoint"] == admission["checkpoint"],
                "Fresh and static FP32 evidence differs",
            )
    name = "L0-MIXED"
    item = predictive["candidates"][name]
    archive = paths["admission"] / (name + ".pt")
    require(
        fingerprint(archive)
        == _MIXED_SHA256
        == predictive["admission"]["archive"]["sha256"]
        and archive.stat().st_size == admission["mixed"]["artifact"]["bytes"],
        "Mixed archive differs",
    )
    row = _historical_row(
        {
            **item,
            "artifact": admission["mixed"]["artifact"],
            "reload_parity": {
                "bit_exact": admission["mixed"]["smoke"][
                    "converted_vs_reloaded_bit_exact"
                ]
            },
        },
        archive,
        labels,
        "predictive",
        name,
    )
    row.update(
        paired(row, rows[baseline_name(name)]),
        admission_seal=SEALS["admission"],
        admitted=True,
        admission_gate=admission["gate"],
    )
    row.update(
        checkpoint_sha256=predictive["checkpoint"]["sha256"],
        calibration=admission["mixed"]["calibration"],
        activation_qparams=admission["mixed"]["activation_qparams"],
        source_tensor_identity=admission["mixed"]["source"],
        matched_baseline={
            "report_sha256": REPORTS["predictive"],
            "candidate": "L0-FP32",
            "metrics_sha256": record_sha256(
                predictive["candidates"]["L0-FP32"]["metrics"]
            ),
        },
    )
    require(
        row["checks"] == predictive["qualification"]["checks"]
        and row["deltas_vs_matched_fp32"] == item["deltas_vs_matched_fp32"],
        "Mixed paired decision differs",
    )
    rows[name] = row
    require(
        set(rows) == {n for group in GROUPS.values() for n in group},
        "Missing seed-57 candidates",
    )
    return (
        rows,
        {
            "report_sha256": REPORTS,
            "seals": SEALS,
            "inventories": inventories,
            "sources": sources,
            "import_sha256": record_sha256(rows),
            "ordered_rows_sha256": {
                k: historical[k]["ordered_rows_sha256"]
                for k in ("calibration", "validation")
            },
            "limitations": [
                "Dynamic reports retain confusion counts and CE totals only and predate the production dynamic oracle."
            ],
        },
        historical["calibration"]["rows"],
    )


def _historical_row(item, archive, labels, kind, name):
    artifact = item["artifact"]
    require(
        artifact["sha256"] == fingerprint(archive)
        and artifact["bytes"] == archive.stat().st_size,
        f"Historical archive differs: {name}",
    )
    for size in SCHEDULES:
        predictions = None if kind == "dynamic" else item["predictions"][size]
        replay_metrics(item["metrics"][size], labels, size, predictions)
    parity = item.get("reload_parity") or {}
    if kind == "dynamic" and "-DYN-" in name:
        require(
            parity["weights_only"] is True
            and parity["bit_exact"] is True
            and parity["batch_sizes"] == [1, 8, 32, 7],
            "Dynamic restricted reload differs",
        )
    if name.endswith("-STATIC"):
        require(
            item["calibration"] == _calibration()
            and parity["weights_only"]
            and item["artifact_metadata"]["candidate"] == name,
            "Static recipe differs",
        )
    return {
        "candidate": name,
        "status": "evaluated",
        "historical_report": kind,
        "artifact": {
            "path": str(archive),
            "bytes": artifact["bytes"],
            "sha256": artifact["sha256"],
        },
        "metrics": item["metrics"],
        "reload_exact": parity.get("bit_exact", False),
        **{
            k: item[k]
            for k in (
                "coverage",
                "predictions",
                "reload_parity",
                "calibration",
                "activation_qparams",
                "source_tensor_identity",
                "artifact_metadata",
            )
            if k in item
        },
    }
