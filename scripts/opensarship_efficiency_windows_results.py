"""Publish the definitive Windows efficiency results (Task 9.2.5f).

Reads the verified Windows definitive backup, checks its transfer inventory and
the sealed aggregate, and writes machine-readable projections to
``docs/results/opensarship_definitive_efficiency/windows``. It runs no model,
launches no measurement and modifies no evidence.

Tables are projections of the sealed aggregate (exact rationals are kept as
``n/d`` strings) plus the per-worker records for the repetition, memory,
admission and footprint tables. ``memory_workers.csv`` is a per-worker summary
(phase peaks, point values, sampled maxima and reading counts), not the complete
raw phase records, which stay in the verified backup. The imported L0 matched blocks are recomputed
from the historical schema-3 worker records after checking each file against the
hash bound in the aggregate. The separate standard-library verifier
``scripts/verify_efficiency_publication.py`` recomputes everything from the raw
records and compares it with these files.

Usage (from the repository root)::

    python scripts/opensarship_efficiency_windows_results.py \
        --backup %USERPROFILE%/sar_experiment_backups/opensarship-efficiency/20261220T141840Z \
        --transfer-sha256 1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT_NAME = "windows-001"
AGGREGATE_SHA256 = "b394332519e8d13f99cef10451f1eb1686876d66ce7df1e3da9ceb868f7a6f88"
PLAN_SHA256 = "359f47d45ac86603e56e1f8946fdce8c9d09eb4e30829de3ca5411ee28bff6dc"
REGISTERED_TRANSFER_SHA256 = (
    "1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37"
)
REGISTERED_MEMBERS = 2490
REVIEWED_REVISION = "7bf2a40af48570435f498f68c95d59f31275a6ad"
PROTOCOL_LF_SHA256 = "2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0"
SEEDS = (57, 58, 59, 60, 61)
MODELS = ("C2-FP32", "C2-DYN-LIN", "C2-P25-W", "L0-FP32", "L0-DYN-LIN")
# Registry constants from the frozen protocol (candidate registry).
PARAMETERS = {
    "C2-FP32": 3713091,
    "C2-DYN-LIN": 3713091,
    "C2-P25-W": 2129651,
    "L0-FP32": 6168579,
    "L0-DYN-LIN": 6168579,
}
INT8_STORED = {"C2-DYN-LIN": 164224, "L0-DYN-LIN": 2097536}
MACS = {
    "C2-FP32": 1629267328,
    "C2-DYN-LIN": 1629267328,
    "C2-P25-W": 945257600,
    "L0-FP32": 2016023168,
    "L0-DYN-LIN": 2016023168,
}
HISTORICAL_DEFAULT = (
    Path.home()
    / "sar_experiment_backups"
    / "opensarship-int8-benchmark"
    / "windows-five-seed-001"
)
MIB = 1048576
STAT_KEYS = ("mean", "sample_sd", "median", "minimum", "maximum")


def canonical_sha256(record):
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def frac(text):
    return Fraction(text)


def exact(value):
    return f"{value.numerator}/{value.denominator}"


def num(value):
    """Render a float exactly as Python's shortest round-trip repr."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, Fraction):
        return repr(float(value))
    return repr(value) if isinstance(value, float) else str(value)


def flag(value):
    return "true" if value else "false"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, value):
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True)
        stream.write("\n")


def median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


# ------------------------------------------------------------------ evidence


def inventory_entries(inventory):
    """Parse and validate a transfer inventory; return {relative path: (bytes, sha)}.

    Rejects a different header, empty, absolute, drive-qualified, dotted or
    backslash-escaped paths, duplicate paths (also differing only in case or
    separator), and malformed sizes or digests.
    """
    entries = {}
    seen = set()
    with open(inventory, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["Path", "Bytes", "SHA256"]:
            raise SystemExit(f"unexpected inventory header: {reader.fieldnames}")
        for row in reader:
            text = row["Path"]
            relative = text.replace("\\", "/")
            parts = relative.split("/")
            if (
                not text
                or "\x00" in text
                or relative.startswith("/")
                or ":" in text
                or any(part in ("", ".", "..") for part in parts)
            ):
                raise SystemExit(f"unsafe inventory path: {text!r}")
            if relative.casefold() in seen:
                raise SystemExit(f"duplicate inventory path: {text!r}")
            seen.add(relative.casefold())
            if not row["Bytes"].isdigit():
                raise SystemExit(f"malformed size for {text!r}")
            digest = row["SHA256"].lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise SystemExit(f"malformed digest for {text!r}")
            entries[relative] = (int(row["Bytes"]), digest)
    return entries


def verify_transfer(
    backup,
    transfer,
    registered=REGISTERED_TRANSFER_SHA256,
    expected_members=REGISTERED_MEMBERS,
    root_name=ROOT_NAME,
):
    """Verify the definitive transfer inventory against the registered identity.

    The supplied digest must equal the registered definitive digest, the
    inventory must hash to it, hold the registered member count, and describe
    exactly the files under the evidence root: nothing missing and nothing extra.
    """
    if transfer != registered:
        raise SystemExit("transfer digest is not the registered definitive digest")
    inventory = backup / f"{root_name}-sha256.csv"
    if file_sha256(inventory) != registered:
        raise SystemExit("transfer inventory SHA-256 mismatch")
    entries = inventory_entries(inventory)
    if len(entries) != expected_members:
        raise SystemExit(
            f"inventory holds {len(entries)} members, expected {expected_members}"
        )
    root = backup / root_name
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise SystemExit(f"symbolic link in evidence root: {path}")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(entries):
        missing = sorted(set(entries) - actual)[:3]
        extra = sorted(actual - set(entries))[:3]
        raise SystemExit(f"file set differs from inventory: {missing} / {extra}")
    total = 0
    for relative, (size, digest) in entries.items():
        path = root / relative
        if path.stat().st_size != size or file_sha256(path) != digest:
            raise SystemExit(f"inventory mismatch: {relative}")
        total += size
    return len(entries), total


def load_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def sealed_body(path):
    record = load_json(path)
    body = record["body"]
    if canonical_sha256(body) != record["sha256"]:
        raise SystemExit(f"canonical digest mismatch: {path}")
    return body, record["sha256"]


def cell_parts(key):
    """Split ``C2-FP32/W-MO/threads-1/B=1`` into its parts."""
    model, workload, threads, size = key.split("/")
    return model, workload, int(threads.split("-")[1]), int(size.split("=")[1])


def ratio_parts(key):
    pair, workload, threads, size = key.split("/")
    for sep in ("_over_", "_vs_"):
        if sep in pair:
            cand, ref = pair.split(sep)
            return cand, ref, workload, int(threads.split("-")[1]), int(size[2:])
    raise ValueError(key)


def stat_cells(stat):
    return [num(stat[k]) for k in STAT_KEYS]


# ------------------------------------------------------------------ raw scan


def scan_timing(root):
    """Return {(model, seed, workload, threads, rep): (member_index, record)}."""
    out = {}
    for path in sorted(
        root.glob("invocations/*/timing/seed-*/*/threads-*/rep-*/attempt-*/")
    ):
        if not (path / "completion.json").exists():
            continue
        for member in sorted(path.glob("member-*.json")):
            body, _ = sealed_body(member)
            key = (
                body["model"],
                body["seed"],
                body["boundary"],
                body["threads"],
                body["repetition"],
            )
            if key in out:
                raise SystemExit(f"duplicate accepted timing worker {key}")
            out[key] = (body["member_index"], body)
    return out


def scan_memory(root):
    out = {}
    for path in sorted(
        root.glob("invocations/*/memory/seed-*/*/threads-*/B-*/*/attempt-*/")
    ):
        if not (path / "completion.json").exists():
            continue
        body, _ = sealed_body(path / "record.json")
        key = (
            body["model"],
            body["seed"],
            body["boundary"],
            body["threads"],
            body["batch_size"],
        )
        if key in out:
            raise SystemExit(f"duplicate accepted memory worker {key}")
        out[key] = body
    return out


def scan_admission(root):
    accepted, failed = {}, []
    for path in sorted(
        root.glob("invocations/*/admission/*/seed-*/threads-*/attempt-*/")
    ):
        if (path / "completion.json").exists():
            body, _ = sealed_body(path / "record.json")
            key = (body["model"], body["seed"], body["threads"])
            if key in accepted:
                raise SystemExit(f"duplicate accepted admission worker {key}")
            accepted[key] = body
        elif (path / "failure.json").exists():
            failed.append((path, sealed_body(path / "failure.json")[0]))
    return accepted, failed


# ------------------------------------------------------------------ tables


def timing_tables(agg, raw, out):
    timing = agg["timing"]
    absolute = {**timing["C2"]["absolute"], **timing["L0"]["absolute"]}
    rows, seed_rows = [], []
    for key in sorted(
        absolute, key=lambda k: (MODELS.index(cell_parts(k)[0]), cell_parts(k)[1:])
    ):
        model, workload, threads, size = cell_parts(key)
        cell = absolute[key]
        campaign = cell.get("campaign", "fresh Windows campaign")
        if model.startswith("L0"):
            campaign = "imported historical schema-3 L0 pairs"
        rows.append(
            [model, workload, threads, size, flag(cell["descriptive"]), campaign]
            + stat_cells(cell["median_ms"])
            + stat_cells(cell["p95_ms"])
            + stat_cells(cell["images_per_second"])
        )
        for seed, level in zip(SEEDS, cell["seed_level"]):
            med, p95, ips = (
                frac(level[k]) for k in ("median_ms", "p95_ms", "images_per_second")
            )
            seed_rows.append(
                [
                    model,
                    workload,
                    threads,
                    size,
                    seed,
                    num(med),
                    num(p95),
                    num(ips),
                    exact(med),
                    exact(p95),
                    exact(ips),
                ]
            )
    header = ["model", "boundary", "threads", "batch_size", "descriptive", "campaign"]
    for q in ("median_ms", "p95_ms", "images_per_second"):
        header += [f"{q}_{s}" for s in ("mean", "sample_sd", "median", "min", "max")]
    write_csv(out / "timing_absolute.csv", header, rows)
    write_csv(
        out / "timing_seed_level.csv",
        [
            "model",
            "boundary",
            "threads",
            "batch_size",
            "seed",
            "median_ms",
            "p95_ms",
            "images_per_second",
            "median_ms_exact",
            "p95_ms_exact",
            "images_per_second_exact",
        ],
        seed_rows,
    )
    reps = []
    for (model, seed, workload, threads, rep), (member, body) in sorted(
        raw["timing"].items(),
        key=lambda kv: (kv[0][2], kv[0][3], kv[0][1], kv[0][4], kv[1][0]),
    ):
        for size in (1, 8, 32):
            cell = body["cells"][str(size)]
            reps.append(
                [
                    model,
                    workload,
                    threads,
                    size,
                    seed,
                    rep,
                    member,
                    cell["processed_images"],
                    num(cell["median_ms"]),
                    num(cell["p95_ms"]),
                    num(cell["images_per_second"]),
                ]
            )
    write_csv(
        out / "timing_repetitions.csv",
        [
            "model",
            "boundary",
            "threads",
            "batch_size",
            "seed",
            "repetition",
            "block_member_index",
            "timed_images",
            "median_ms",
            "p95_ms",
            "images_per_second",
        ],
        reps,
    )
    return len(rows), len(seed_rows), len(reps)


def imported_l0_blocks(historical, agg):
    """Recompute the imported L0 pair blocks after checking every file hash."""
    bound = agg["timing"]["L0"]["binding"]["records"]
    cells = {}
    for name, digest in bound.items():
        path = historical / name
        if file_sha256(path) != digest:
            raise SystemExit(f"historical record differs from the bound hash: {name}")
        record = load_json(path)
        mode = {"model_only": "W-MO", "preprocessing_inclusive": "W-E2E"}[
            record["mode"]
        ]
        cells_ = (
            record["model_only"]
            if mode == "W-MO"
            else record["preprocessing_inclusive"]
        )
        for size, cell in cells_.items():
            d = sorted(cell["raw_duration_ns"])
            n = cell["processed_images"]
            cells[
                (
                    record["candidate"],
                    record["seed"],
                    mode,
                    record["threads"],
                    record["repetition"],
                    int(size),
                )
            ] = {
                "median": Fraction(d[49] + d[50], 2 * 10**6),
                "p95": Fraction(d[94], 10**6),
                "ips": Fraction(n * 10**9, sum(d)),
            }
    return cells


def ratio_tables(agg, raw, historical, out):
    timing = agg["timing"]
    block_rows, seed_rows, summary_rows = [], [], []

    def add(comparison, cand, ref, key, cell, orientation):
        _, workload, threads, size = cell_parts(key)
        descriptive = cell["descriptive"]
        names = (
            ("speed_single_image", "speed_throughput")
            if orientation == "direct"
            else ("latency_speedup", "tail_speedup", "throughput_ratio")
        )
        stats = {n: cell[n] for n in names}
        summary_rows.append(
            [
                comparison,
                cand,
                ref,
                workload,
                threads,
                size,
                flag(descriptive),
                cell.get("campaign", "fresh Windows campaign"),
            ]
            + [
                x
                for n in names
                for x in stat_cells(stats[n]) + [stats[n]["seeds_above_one"]]
            ]
        )
        blocks = cell.get("blocks")
        for index, seed in enumerate(SEEDS):
            level = cell["seed_level"][index]
            row = [comparison, cand, ref, workload, threads, size, seed]
            for n in names:
                value = frac(level[n])
                low = high = ""
                if blocks:
                    values = [frac(blocks[str(seed)][str(r)][n]) for r in (1, 2, 3)]
                    low, high = num(min(values)), num(max(values))
                row += [num(value), exact(value), low, high]
            seed_rows.append(row)
            if blocks:
                for rep in (1, 2, 3):
                    block = blocks[str(seed)][str(rep)]
                    block_rows.append(
                        [comparison, cand, ref, workload, threads, size, seed, rep]
                        + [x for n in names for x in (num(frac(block[n])), block[n])]
                    )
        return cell

    for key, cell in sorted(timing["C2"]["matched_ratios"].items()):
        cand, ref, workload, threads, size = ratio_parts(key)
        add("fresh C2 triplet blocks", cand, ref, key, cell, "matched")
    for key, cell in sorted(timing["C2"]["direct_C2-P25-W_over_C2-DYN-LIN"].items()):
        cand, ref, workload, threads, size = ratio_parts(key)
        add(
            "fresh C2 triplet blocks (direct, descriptive)",
            cand,
            ref,
            key,
            cell,
            "direct",
        )

    # Imported L0 pairs: recompute the blocks from the verified historical records.
    cells = imported_l0_blocks(historical, agg)
    for key, cell in sorted(timing["L0"]["matched_ratios"].items()):
        cand, ref, workload, threads, size = ratio_parts(key)
        blocks = {}
        for seed in SEEDS:
            blocks[str(seed)] = {}
            for rep in (1, 2, 3):
                r = cells[(ref, seed, workload, threads, rep, size)]
                c = cells[(cand, seed, workload, threads, rep, size)]
                blocks[str(seed)][str(rep)] = {
                    "latency_speedup": exact(r["median"] / c["median"]),
                    "tail_speedup": exact(r["p95"] / c["p95"]),
                    "throughput_ratio": exact(c["ips"] / r["ips"]),
                }
            seed_level = {
                n: exact(
                    median([frac(blocks[str(seed)][str(r)][n]) for r in (1, 2, 3)])
                )
                for n in ("latency_speedup", "tail_speedup", "throughput_ratio")
            }
            stored = cell["seed_level"][SEEDS.index(seed)]
            if any(frac(seed_level[n]) != frac(stored[n]) for n in seed_level):
                raise SystemExit(f"imported L0 seed-level mismatch: {key} seed {seed}")
        add(
            "imported historical L0 pairs",
            cand,
            ref,
            key,
            {**cell, "blocks": blocks},
            "matched",
        )

    names3 = ("latency_speedup", "tail_speedup", "throughput_ratio")
    header_blocks = [
        "comparison",
        "candidate",
        "reference",
        "boundary",
        "threads",
        "batch_size",
        "seed",
        "repetition",
    ]
    # Blocks table: matched ratios use three columns; direct blocks use two. Keep one
    # layout by naming the two direct columns after their orientation.
    matched_blocks = [r for r in block_rows if "direct" not in r[0]]
    direct_blocks = [r for r in block_rows if "direct" in r[0]]
    write_csv(
        out / "matched_ratios_blocks.csv",
        header_blocks + [x for n in names3 for x in (n, n + "_exact")],
        matched_blocks,
    )
    write_csv(
        out / "direct_ratios_blocks.csv",
        header_blocks
        + [
            "speed_single_image",
            "speed_single_image_exact",
            "speed_throughput",
            "speed_throughput_exact",
        ],
        direct_blocks,
    )
    matched_seed = [r for r in seed_rows if "direct" not in r[0]]
    direct_seed = [r for r in seed_rows if "direct" in r[0]]
    head_seed = [
        "comparison",
        "candidate",
        "reference",
        "boundary",
        "threads",
        "batch_size",
        "seed",
    ]
    write_csv(
        out / "matched_ratios_seed_level.csv",
        head_seed
        + [
            x
            for n in names3
            for x in (n, n + "_exact", n + "_block_min", n + "_block_max")
        ],
        matched_seed,
    )
    write_csv(
        out / "direct_ratios_seed_level.csv",
        head_seed
        + [
            x
            for n in ("speed_single_image", "speed_throughput")
            for x in (n, n + "_exact", n + "_block_min", n + "_block_max")
        ],
        direct_seed,
    )
    head_sum = [
        "comparison",
        "candidate",
        "reference",
        "boundary",
        "threads",
        "batch_size",
        "descriptive",
        "campaign",
    ]
    matched_sum = [r for r in summary_rows if "direct" not in r[0]]
    direct_sum = [r for r in summary_rows if "direct" in r[0]]
    write_csv(
        out / "matched_ratios_summary.csv",
        head_sum
        + [
            f"{n}_{s}"
            for n in names3
            for s in ("mean", "sample_sd", "median", "min", "max", "seeds_above_one")
        ],
        matched_sum,
    )
    write_csv(
        out / "direct_ratios_summary.csv",
        head_sum
        + [
            f"{n}_{s}"
            for n in ("speed_single_image", "speed_throughput")
            for s in ("mean", "sample_sd", "median", "min", "max", "seeds_above_one")
        ],
        direct_sum,
    )
    return len(matched_blocks), len(direct_blocks)


def memory_tables(agg, raw, out):
    rows = []
    for (model, seed, workload, threads, size), body in sorted(
        raw["memory"].items(),
        key=lambda kv: (MODELS.index(kv[0][0]), kv[0][2], kv[0][3], kv[0][4], kv[0][1]),
    ):
        d = body["derived"]
        ws, pc = d["working_set"], d["private_commit"]
        counts = d["sampling"]["sample_counts"]
        errors = sum(d["sampling"]["sampler_errors"].values())
        rows.append(
            [
                model,
                workload,
                threads,
                size,
                seed,
                ws["observation_phase_peak"]["peak"],
                pc["observation_phase_peak"]["peak"],
                ws["observation_phase_peak"]["status"].split(";")[0],
                flag(ws["observation_phase_peak"]["lifetime_contributed"]),
                pc["observation_phase_peak"]["status"].split(";")[0],
                flag(pc["observation_phase_peak"]["lifetime_contributed"]),
                ws["sampled_phase_maximum"]["observation"],
                pc["sampled_phase_maximum"]["observation"],
                ws["loading_phase_peak"]["peak"],
                pc["loading_phase_peak"]["peak"],
                ws["point_values"]["M0"],
                ws["point_values"]["M1"],
                ws["point_values"]["M2"],
                ws["point_values"]["M3"],
                ws["point_values"]["M4"],
                ws["lifetime_high_water"]["M4"],
                num(ws["derived_mib"]["model_residency"]),
                num(ws["derived_mib"]["loading_transient"]),
                num(ws["derived_mib"]["steady_state_increment"]),
                num(ws["derived_mib"]["inference_increment"]),
                counts["loading"],
                counts["warmup"],
                counts["observation"],
                errors,
                body["attempt"],
                body["unit"],
            ]
        )
    write_csv(
        out / "memory_workers.csv",
        [
            "model",
            "workload",
            "threads",
            "batch_size",
            "seed",
            "observation_peak_working_set_bytes",
            "observation_peak_private_commit_bytes",
            "working_set_peak_status",
            "working_set_lifetime_contributed",
            "private_commit_peak_status",
            "private_commit_lifetime_contributed",
            "observation_sampled_maximum_working_set_bytes",
            "observation_sampled_maximum_private_commit_bytes",
            "loading_peak_working_set_bytes",
            "loading_peak_private_commit_bytes",
            "working_set_M0_bytes",
            "working_set_M1_bytes",
            "working_set_M2_bytes",
            "working_set_M3_bytes",
            "working_set_M4_bytes",
            "lifetime_peak_working_set_M4_bytes",
            "model_residency_mib",
            "loading_transient_mib",
            "steady_state_increment_mib",
            "inference_increment_mib",
            "sampler_readings_loading",
            "sampler_readings_warmup",
            "sampler_readings_observation",
            "sampler_errors",
            "attempt",
            "unit",
        ],
        rows,
    )
    summary = []
    for key, cell in sorted(
        agg["memory"]["per_model"].items(),
        key=lambda kv: (MODELS.index(cell_parts(kv[0])[0]), cell_parts(kv[0])[1:]),
    ):
        model, workload, threads, size = cell_parts(key)
        ws, pc = (
            cell["observation_peak_working_set_mib"],
            cell["observation_peak_private_commit_mib"],
        )
        summary.append(
            [model, workload, threads, size, flag(size == 8)]
            + stat_cells(ws)
            + stat_cells(pc)
        )
    write_csv(
        out / "memory_summary.csv",
        ["model", "workload", "threads", "batch_size", "descriptive"]
        + [
            f"observation_peak_working_set_mib_{s}"
            for s in ("mean", "sample_sd", "median", "min", "max")
        ]
        + [
            f"observation_peak_private_commit_mib_{s}"
            for s in ("mean", "sample_sd", "median", "min", "max")
        ],
        summary,
    )
    seed_rows, sum_rows = [], []
    for key, cell in sorted(agg["memory"]["ratios"].items()):
        cand, ref, workload, threads, size = ratio_parts(key)
        descriptive = size == 8 or (cand, ref) == ("C2-P25-W", "C2-DYN-LIN")
        sum_rows.append(
            [cand, ref, workload, threads, size, flag(descriptive)]
            + stat_cells(cell)
            + [cell["seeds_above_one"]]
        )
        for seed, value in zip(SEEDS, cell["seed_level"]):
            v = frac(value)
            seed_rows.append(
                [cand, ref, workload, threads, size, seed, num(v), exact(v)]
            )
    write_csv(
        out / "memory_ratios_seed_level.csv",
        [
            "candidate",
            "reference",
            "workload",
            "threads",
            "batch_size",
            "seed",
            "ratio",
            "ratio_exact",
        ],
        seed_rows,
    )
    write_csv(
        out / "memory_ratios_summary.csv",
        [
            "candidate",
            "reference",
            "workload",
            "threads",
            "batch_size",
            "descriptive",
            "mean",
            "sample_sd",
            "median",
            "min",
            "max",
            "seeds_above_one",
        ],
        sum_rows,
    )
    return len(rows), len(summary)


def selection_tables(agg, out):
    guard_rows, decision_rows = [], []
    for arch in ("C2", "L0"):
        for entry in agg["selections"][arch]:
            profile = entry["profile"]
            if profile == "storage":
                for cand, info in sorted(entry["candidates"].items()):
                    ratio = frac(info["artifact_ratio"])
                    guard_rows.append(
                        [
                            arch,
                            profile,
                            "all",
                            cand,
                            "artifact",
                            exact(ratio),
                            num(ratio),
                            "n/a",
                            "n/a",
                            flag(info["size_benefit"]),
                            "ratio <= 9/10",
                            "",
                            "",
                            flag(info["eligible_in_every_runtime_profile"]),
                            flag(info["passes_guards_in_every_runtime_profile"]),
                            flag(info["qualifies"]),
                        ]
                    )
                decision_rows.append(
                    [
                        arch,
                        profile,
                        "all",
                        entry["reference"],
                        ",".join(sorted(entry["candidates"])),
                        entry["selected"],
                        entry["decision"],
                        "; ".join(entry["reasons"]),
                        "not applicable",
                    ]
                )
                continue
            for cand, info in sorted(entry["candidates"].items()):
                seeds = entry["evidence"][cand]
                for quantity in ("speed", "tail", "e2e", "memory"):
                    mean = frac(info["means"][quantity])
                    levels = [frac(x) for x in seeds[quantity]]
                    memory = quantity == "memory"
                    benefit = (
                        info["benefits"][quantity]
                        if quantity in ("speed", "memory")
                        else None
                    )
                    if benefit is None:
                        benefit_rule = "descriptive"
                    elif memory:
                        benefit_rule = "mean <= 9/10 and every seed <= 1"
                    else:
                        benefit_rule = "mean >= 11/10 and every seed >= 1"
                    guard_rows.append(
                        [
                            arch,
                            profile,
                            entry["threads"],
                            cand,
                            quantity,
                            exact(mean),
                            num(mean),
                            "mean <= 11/10" if memory else "mean >= 19/20",
                            flag(info["guards"][quantity]),
                            "n/a" if benefit is None else flag(benefit),
                            benefit_rule,
                            num(min(levels)),
                            num(max(levels)),
                            flag(info["eligible"]),
                            flag(info["passes_guards"]),
                            flag(info["beneficial"]),
                        ]
                    )
            decision_rows.append(
                [
                    arch,
                    profile,
                    entry["threads"],
                    entry["reference"],
                    ",".join(sorted(entry["candidates"])),
                    entry["selected"],
                    entry["decision"],
                    "; ".join(entry["reasons"]),
                    "imported historical L0 pairs (timing); fresh isolated workers (memory)"
                    if arch == "L0"
                    else "fresh Windows campaign",
                ]
            )
    write_csv(
        out / "guards_and_benefits.csv",
        [
            "architecture",
            "profile",
            "threads",
            "candidate",
            "quantity",
            "five_seed_mean_exact",
            "five_seed_mean",
            "guard_rule",
            "guard_passed",
            "benefit_passed",
            "benefit_rule",
            "seed_level_min",
            "seed_level_max",
            "eligible_or_storage_eligible_every_profile",
            "passes_guards_or_storage_passes_every_profile",
            "beneficial_or_storage_qualifies",
        ],
        guard_rows,
    )
    write_csv(
        out / "selection_decisions.csv",
        [
            "architecture",
            "profile",
            "threads",
            "reference",
            "candidates",
            "selected",
            "decision",
            "reasons",
            "evidence_campaigns",
        ],
        decision_rows,
    )
    write_json(
        out / "selection_decisions.json",
        {
            "platform": "windows",
            "thresholds_exact": agg["thresholds"],
            "summary": agg["summary"],
            "selections": agg["selections"],
        },
    )


def admission_tables(root, agg, out):
    accepted, failed = scan_admission(root)
    adm = load_json(root / "admission.json")["body"]
    rows = []
    for (model, seed, threads), body in sorted(
        accepted.items(), key=lambda kv: (MODELS.index(kv[0][0]), kv[0][2], kv[0][1])
    ):
        p, s = body["primary"], body["singleton"]
        mp, ms = p["metrics"], s["metrics"]
        worker = adm["workers"][body["unit"]]
        pc = worker["primary_compatibility"]
        differing = sum(a != b for a, b in zip(p["predictions"], s["predictions"]))
        max_logit = max(
            abs(a - b)
            for ra, rb in zip(p["logits"], s["logits"])
            for a, b in zip(ra, rb)
        )
        hist = worker.get("historical_singleton") or {}
        rows.append(
            [
                model,
                seed,
                threads,
                body["attempt"],
                worker["status"],
                flag(pc["compatible"]),
                pc["granularity"],
                flag(pc["checks"]["predictions"]),
                flag(pc["checks"]["rows"]),
                flag(pc["checks"]["confusion_matrix"]),
                flag(pc["checks"]["cross_entropy"]),
                num(pc["cross_entropy"]["registered"]),
                num(pc["cross_entropy"]["observed"]),
                num(
                    abs(
                        pc["cross_entropy"]["observed"]
                        - pc["cross_entropy"]["registered"]
                    )
                ),
                mp["correct_predictions"],
                num(mp["accuracy_pct"]),
                num(mp["macro_f1"]),
                num(mp["balanced_accuracy"]),
                num(mp["unweighted_cross_entropy"]),
                num(ms["unweighted_cross_entropy"]),
                num(ms["unweighted_cross_entropy"] - mp["unweighted_cross_entropy"]),
                differing,
                num(max_logit),
                json.dumps(mp["confusion_matrix"], separators=(",", ":")),
                json.dumps(ms["confusion_matrix"], separators=(",", ":")),
                flag(mp["confusion_matrix"] == ms["confusion_matrix"]),
                "" if not hist else flag(hist["confusion_equal"]),
                "" if not hist else num(hist["cross_entropy"]["absolute_difference"]),
                ""
                if not hist or hist["differing_predictions"] is None
                else hist["differing_predictions"],
                body["unit"],
            ]
        )
    write_csv(
        out / "admission_workers.csv",
        [
            "model",
            "seed",
            "threads",
            "attempt",
            "status",
            "primary_compatible",
            "comparison_granularity",
            "predictions_match_registered",
            "rows_match_registered",
            "confusion_matches_registered",
            "cross_entropy_within_tolerance",
            "registered_cross_entropy",
            "primary_cross_entropy_observed",
            "abs_cross_entropy_difference",
            "primary_correct_of_135",
            "primary_accuracy_pct",
            "primary_macro_f1",
            "primary_balanced_accuracy",
            "primary_unweighted_cross_entropy",
            "singleton_unweighted_cross_entropy",
            "singleton_minus_primary_cross_entropy",
            "images_differing_primary_vs_singleton",
            "max_abs_logit_difference_primary_vs_singleton",
            "primary_confusion_matrix",
            "singleton_confusion_matrix",
            "confusion_equal_primary_vs_singleton",
            "historical_singleton_confusion_equal",
            "historical_singleton_abs_ce_difference",
            "historical_singleton_differing_predictions",
            "unit",
        ],
        rows,
    )
    eligibility = {
        "platform": "windows",
        "schedule": "135 singleton batches",
        "reference_admitted_every_profile": all(
            p["reference_admitted"]
            for a in adm["profiles"].values()
            for p in a.values()
        ),
        "hard_failures": adm["hard_failures"],
        "configuration_specific_failures": adm["configuration_specific_failures"],
        "candidates": adm["candidates"],
        "profiles": adm["profiles"],
    }
    write_json(out / "singleton_eligibility.json", eligibility)
    interrupted = [
        {
            "unit": str(p.relative_to(root)).replace("\\", "/"),
            "category": body["category"],
            "reason": body["reason"],
        }
        for p, body in failed
    ]
    return len(rows), interrupted


def footprint_table(raw, out):
    seen = {}
    for (model, seed, *_), (_, body) in raw["timing"].items():
        seen[(model, seed)] = body["checkpoint"]
    for (model, seed, *_), body in raw["memory"].items():
        seen.setdefault((model, seed), body["checkpoint"])
    rows = []
    for (model, seed), ckpt in sorted(
        seen.items(), key=lambda kv: (MODELS.index(kv[0][0]), kv[0][1])
    ):
        q = INT8_STORED.get(model, 0)
        rows.append(
            [
                model,
                seed,
                ckpt["bytes"],
                ckpt["checkpoint_sha256"] or "",
                ckpt["archive_sha256"] or "",
                PARAMETERS[model],
                q,
                4 * PARAMETERS[model] - 3 * q,
                MACS[model],
            ]
        )
    # L0 models were not timed freshly; their memory workers supply the records.
    write_csv(
        out / "footprint_and_complexity.csv",
        [
            "model",
            "seed",
            "artifact_bytes",
            "checkpoint_sha256",
            "archive_sha256",
            "logical_parameters",
            "int8_stored_elements",
            "analytical_payload_bytes",
            "analytical_macs_per_image",
        ],
        rows,
    )
    return len(rows)


def sentinel_table(root, out):
    body = load_json(root / "l0-branch-decision.json")["body"]
    rows = []
    for item in body["sentinel"]["comparisons"]:
        rows.append(
            [
                item["model"] or "C2-DYN-LIN_over_C2-FP32",
                item["workload"],
                item["threads"],
                item["batch_size"],
                item["quantity"],
                item["status"],
                item["fresh"],
                num(item["fresh_float"]),
                item["historical"],
                num(item["historical_float"]),
                item.get("lower", ""),
                item.get("upper", ""),
                item["rule"],
                flag(item["passed"]),
            ]
        )
    write_csv(
        out / "sentinel_comparisons.csv",
        [
            "model",
            "boundary",
            "threads",
            "batch_size",
            "quantity",
            "status",
            "fresh_exact",
            "fresh",
            "historical_exact",
            "historical",
            "lower_bound_exact",
            "upper_bound_exact",
            "rule",
            "passed",
        ],
        rows,
    )
    return body


def dominated(entry, entries, lower_is_better):
    """True when another entry is no worse on every axis and better on one."""
    _, speed, memory, artifact = entry
    for other in entries:
        if other is entry:
            continue
        _, o_speed, o_memory, o_artifact = other
        if lower_is_better:
            no_worse, better = o_speed <= speed, o_speed < speed
        else:
            no_worse, better = o_speed >= speed, o_speed > speed
        if (
            no_worse
            and o_memory <= memory
            and o_artifact <= artifact
            and (better or o_memory < memory or o_artifact < artifact)
        ):
            return True
    return False


def pareto_table(agg, out):
    """Descriptive C2 view. L0 is omitted because its timing and memory come from
    two distinct campaigns (imported timing, fresh memory)."""
    absolute = agg["timing"]["C2"]["absolute"]
    memory = agg["memory"]["per_model"]
    sizes = {"C2-FP32": 14856530, "C2-DYN-LIN": 14364533, "C2-P25-W": 8522770}
    rows = []
    for threads in (1, 4):
        for profile, size, metric in (
            ("single_image", 1, "median_ms"),
            ("batch_throughput", 32, "images_per_second"),
        ):
            entries = []
            for model, artifact in sizes.items():
                cell = f"{model}/W-MO/threads-{threads}/B={size}"
                entries.append(
                    (
                        model,
                        absolute[cell][metric]["mean"],
                        memory[cell]["observation_peak_working_set_mib"]["mean"],
                        artifact,
                    )
                )
            for entry in entries:
                model, speed, mib, artifact = entry
                rows.append(
                    [
                        profile,
                        threads,
                        f"W-MO B={size}",
                        model,
                        num(speed),
                        metric,
                        num(mib),
                        artifact,
                        flag(not dominated(entry, entries, metric == "median_ms")),
                    ]
                )
    write_csv(
        out / "pareto_view.csv",
        [
            "profile",
            "threads",
            "boundary_and_batch",
            "model",
            "five_seed_mean_speed_metric",
            "speed_metric",
            "peak_working_set_mean_mib",
            "artifact_bytes",
            "nondominated",
        ],
        rows,
    )


def accounting(root, agg, raw, members, total_bytes, interrupted, out):
    ledger = [load_json(p)["body"] for p in sorted((root / "ledger").glob("*.json"))]
    by = {}
    for item in ledger:
        key = f"{item['kind']}/{item.get('phase')}"
        by[key] = by.get(key, 0) + 1
    timed_images = sum(
        body["cells"][str(s)]["processed_images"]
        for _, body in raw["timing"].values()
        for s in (1, 8, 32)
    )
    readings = sum(
        sum(b["derived"]["sampling"]["sample_counts"].values())
        for b in raw["memory"].values()
    )
    invocations = []
    for item in ledger:
        if item["kind"] == "invocation":
            stamps = [x["utc"] for x in ledger if x["invocation"] == item["invocation"]]
            invocations.append(
                {
                    "invocation": item["invocation"],
                    "command": item["command"],
                    "first_charge_utc": min(stamps),
                    "last_charge_utc": max(stamps),
                    "charges": len(stamps),
                }
            )
    record = {
        "archive_members": members,
        "archive_bytes": total_bytes,
        "ledger_entries": len(ledger),
        "ledger_entries_by_kind_and_phase": dict(sorted(by.items())),
        "completed_units": agg["campaign"]["completed_units"],
        "required_measurement_units": agg["campaign"]["required_measurement_units"],
        "campaign_state": agg["campaign"]["state"],
        "branch": agg["campaign"]["branch"],
        "admission_workers_accepted": 50,
        "admission_launches": agg["totals"]["admission_launches"],
        "admission_interrupted_attempts": interrupted,
        "timing_blocks": 60,
        "timing_workers": len(raw["timing"]),
        "timing_cells": len(raw["timing"]) * 3,
        "timed_images": timed_images,
        "memory_workers": len(raw["memory"]),
        "memory_sampler_readings": readings,
        "l0_timing_workers_run": 0,
        "imported_l0_pairs": 60,
        "invocations": invocations,
        "aggregate_totals": agg["totals"],
        "ceilings": agg["ceilings"],
        "technical_retries": {
            "timing_blocks": agg["totals"]["timing_block_retries"],
            "memory_workers": agg["totals"]["memory_worker_retries"],
            "l0_pairs": agg["totals"]["l0_pair_retries"],
            "admission_launches_beyond_one_per_worker": agg["totals"][
                "admission_launches"
            ]
            - 50,
        },
        "blocking_failures": len(agg["campaign"]["blocking_failures"]),
        "hard_admission_failures": len(agg["campaign"]["hard_admission_failures"]),
        "exhausted_units": len(agg["campaign"]["exhausted_units"]),
        "note": (
            "Invocation spans are the first and last ledger charge times. They are not "
            "measurements of inference latency and exclude command time after the last charge."
        ),
    }
    write_json(out / "execution_accounting.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backup", required=True, type=Path)
    parser.add_argument("--transfer-sha256", required=True)
    parser.add_argument("--historical", type=Path, default=HISTORICAL_DEFAULT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/results/opensarship_definitive_efficiency/windows",
    )
    args = parser.parse_args(argv)
    backup = args.backup.resolve()
    root = backup / ROOT_NAME
    members, total_bytes = verify_transfer(backup, args.transfer_sha256)
    pointer = root / "aggregates" / AGGREGATE_SHA256 / "results.json"
    agg_record = load_json(pointer)
    if (
        canonical_sha256(agg_record["body"]) != AGGREGATE_SHA256
        or agg_record["sha256"] != AGGREGATE_SHA256
    ):
        raise SystemExit("aggregate canonical digest mismatch")
    agg = agg_record["body"]
    if agg["plan_sha256"] != PLAN_SHA256 or agg["campaign"]["state"] != "complete":
        raise SystemExit("aggregate is not the complete definitive Windows aggregate")
    plan, _ = sealed_body(root / "plan.json")
    if plan["reviewed_revision"] != REVIEWED_REVISION:
        raise SystemExit("unexpected reviewed revision")
    args.output.mkdir(parents=True, exist_ok=True)
    raw = {
        "timing": scan_timing(root),
        "memory": scan_memory(root),
    }
    if len(raw["timing"]) != 180 or len(raw["memory"]) != 300:
        raise SystemExit("incomplete raw records")
    counts = {}
    counts["timing"] = timing_tables(agg, raw, args.output)
    counts["ratio_blocks"] = ratio_tables(agg, raw, args.historical, args.output)
    counts["memory"] = memory_tables(agg, raw, args.output)
    selection_tables(agg, args.output)
    count, interrupted = admission_tables(root, agg, args.output)
    counts["admission"] = count
    counts["footprint"] = footprint_table(raw, args.output)
    sentinel = sentinel_table(root, args.output)
    pareto_table(agg, args.output)
    accounting(root, agg, raw, members, total_bytes, interrupted, args.output)

    files = {}
    for path in sorted(args.output.iterdir()):
        if path.name != "manifest.json":
            files[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
    write_json(
        args.output / "manifest.json",
        {
            "description": (
                "Machine-readable projections of the sealed Windows definitive efficiency "
                "aggregate and its per-worker records. No raw evidence, checkpoint or dataset "
                "is included, and memory_workers.csv summarizes each memory worker rather than "
                "republishing its complete raw phase records, which remain in the verified backup. Imported historical L0 timing and fresh isolated L0 memory are "
                "distinct campaigns, and no ratio crosses platforms, architectures or campaigns."
            ),
            "platform": "windows",
            "task": "9.2.5f",
            "sources": {
                "reviewed_revision": REVIEWED_REVISION,
                "protocol_lf_sha256": PROTOCOL_LF_SHA256,
                "plan_canonical_sha256": PLAN_SHA256,
                "aggregate_canonical_sha256": AGGREGATE_SHA256,
                "aggregate_file_sha256": file_sha256(pointer),
                "admission_canonical_sha256": load_json(root / "admission.json")[
                    "sha256"
                ],
                "l0_branch_decision_canonical_sha256": agg["l0_branch_decision"][
                    "record_sha256"
                ],
                "definitive_backup": {
                    "directory": backup.name,
                    "transfer_inventory_sha256": args.transfer_sha256,
                    "members": members,
                },
                "historical_l0_evidence": {
                    "revision": "04ad82e3b7d39473717b6e6ed6bd3db0078fd080",
                    "benchmark_json_sha256": sentinel["historical"]["files"][
                        "benchmark.json"
                    ],
                    "benchmark_plan_sha256": sentinel["historical"]["files"][
                        "benchmark-plan.json"
                    ],
                    "inventory_sha256": sentinel["historical"]["inventory_sha256"],
                },
            },
            "files": files,
        },
    )
    print(
        json.dumps(
            {"output": str(args.output), "counts": counts, "files": len(files) + 1}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
