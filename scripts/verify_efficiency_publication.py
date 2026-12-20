"""Independent verification of the published definitive efficiency results.

Standard library only. It imports neither the ``sar_classification`` package nor
the generator scripts.

Scope. For the WINDOWS campaign it recomputes the published quantities from the
raw records with exact rational arithmetic (floating values only where the
protocol allows them): timing, matched ratios, the imported historical L0 pairs,
the sentinel, memory peaks and ratios, the admission confusion matrices and CE,
the schedule-dependent singleton predicates of all three non-reference
candidates (C2-P25-W, C2-DYN-LIN and L0-DYN-LIN), the ten selections and the
accounting. It also validates the transfer inventory strictly (registered digest
and member count, exact file set, no duplicate or unsafe entries) and rejects
duplicate accepted worker identities. Two inputs are only checked for identity
and are not recomputed: the singleton predicates inherited from the registered
qualification (smaller archive, restricted reload), and the aggregate-bound
binding of the historical L0 records beyond their file hashes.

For the DGX campaign it performs IDENTITY and PRESERVATION checks only: transfer
hashes, the canonical aggregate SHA-256 read from the archive, completeness of
the sealed state, the sealed selections against the published selections, and
every approved DGX result file against the approved manifest. It does not
recompute DGX timing, memory or ratios from raw records. For the consolidated
tables it checks equality with the platform tables and the figure hashes. It
does not re-render the figures.

Exit status 0 means every check passed. The report is written as JSON to stdout.

Usage (from the repository root)::

    python -I scripts/verify_efficiency_publication.py \
        --windows-backup <dir 20261220T141840Z> --windows-transfer-sha256 <hex> \
        --dgx-backup <dir 20261218T212039Z> --dgx-transfer-sha256 <hex>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tarfile
import tempfile
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs/results/opensarship_definitive_efficiency"
SEEDS = (57, 58, 59, 60, 61)
SIZES = (1, 8, 32)
WIN_AGG = "b394332519e8d13f99cef10451f1eb1686876d66ce7df1e3da9ceb868f7a6f88"
DGX_AGG = "9c4f076cc03114db593a48f0dfa24814e1c20938a6cffe4a8438fc7cda035637"
WIN_TRANSFER = "1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37"
WIN_MEMBERS = 2490
PROTOCOL_SHA = "2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0"
T_GUARD, T_SPEED, T_MEM_GUARD, T_MEM_BEN = (
    Fraction(19, 20),
    Fraction(11, 10),
    Fraction(11, 10),
    Fraction(9, 10),
)
HISTORICAL_DEFAULT = (
    Path.home()
    / "sar_experiment_backups/opensarship-int8-benchmark/windows-five-seed-001"
)

REPORT = []


def check(name, ok, detail=""):
    REPORT.append({"check": name, "passed": bool(ok), "detail": str(detail)[:400]})
    return bool(ok)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(record):
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def load(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def sealed(path):
    record = load(path)
    return (
        record["body"],
        record["sha256"],
        canonical(record["body"]) == record["sha256"],
    )


def close(a, b):
    """Typed tolerance of the protocol for floating summaries."""
    return abs(a - b) <= max(1e-12 * max(abs(a), abs(b)), 1e-12)


def median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def describe(values):
    n = len(values)
    mean = sum(values, Fraction(0)) / n
    var = sum(((v - mean) ** 2 for v in values), Fraction(0)) / (n - 1)
    return {
        "mean": mean,
        "sd": math.sqrt(float(var)),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "above_one": sum(v > 1 for v in values),
    }


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


# ------------------------------------------------------------------ raw cells


def worker_cell(durations, images):
    d = sorted(durations)
    if len(d) != 100:
        raise ValueError("expected 100 durations")
    return {
        "median": Fraction(d[49] + d[50], 2 * 10**6),
        "p95": Fraction(d[94], 10**6),
        "ips": Fraction(images * 10**9, sum(d)),
    }


def stored_matches(cell, stored):
    return (
        float(cell["median"]) == stored["median_ms"]
        and float(cell["p95"]) == stored["p95_ms"]
        and float(cell["ips"]) == stored["images_per_second"]
    )


def scan_fresh_timing(root):
    cells, bad_floats, workers = {}, 0, 0
    seen, duplicates = set(), []
    for member in sorted(
        root.glob(
            "invocations/*/timing/seed-*/*/threads-*/rep-*/attempt-*/member-*.json"
        )
    ):
        if not (member.parent / "completion.json").exists():
            continue
        body, _, ok = sealed(member)
        check("member record digest", ok, member.name) if not ok else None
        workers += 1
        identity = (
            body["model"],
            body["seed"],
            body["boundary"],
            body["threads"],
            body["repetition"],
        )
        if identity in seen:
            duplicates.append(identity)
        seen.add(identity)
        for size in SIZES:
            raw = body["cells"][str(size)]
            cell = worker_cell(raw["raw_duration_ns"], raw["processed_images"])
            if not stored_matches(cell, raw):
                bad_floats += 1
            cells[
                (
                    body["model"],
                    body["seed"],
                    body["boundary"],
                    body["threads"],
                    body["repetition"],
                    size,
                )
            ] = cell
    check(
        "accepted timing worker identities are unique",
        not duplicates,
        duplicates,
    )
    return cells, workers, bad_floats


def scan_memory(root):
    out, bad = {}, 0
    for path in sorted(
        root.glob("invocations/*/memory/seed-*/*/threads-*/B-*/*/attempt-*/record.json")
    ):
        if not (path.parent / "completion.json").exists():
            continue
        body, _, ok = sealed(path)
        if not ok:
            bad += 1
        d = body["derived"]["working_set"]
        raw = body["raw"]
        # Rule: sampled observation maximum covers the M3 and M4 point values and
        # every observation sample; the phase peak is raised to the lifetime
        # counter only when it rose during the phase.
        points = raw["points"]
        sampled = max(
            raw["sampled_maximum"]["working_set"]["observation"],
            points["M3"]["host"]["working_set_bytes"],
            points["M4"]["host"]["working_set_bytes"],
        )
        h_start = points["M3"]["host"]["peak_working_set_bytes"]
        h_end = points["M4"]["host"]["peak_working_set_bytes"]
        peak = max(sampled, h_end) if h_end > h_start else sampled
        if (
            peak != d["observation_phase_peak"]["peak"]
            or peak != body["derived"]["primary_metric"]["bytes"]
        ):
            bad += 1
        key = (
            body["model"],
            body["seed"],
            body["boundary"],
            body["threads"],
            body["batch_size"],
        )
        if key in out:
            check("accepted memory worker identity is unique", False, key)
        out[key] = {"peak": peak, "bytes": body["checkpoint"]["bytes"], "record": body}
    return out, bad


def pair_order(model_a, model_b):
    return model_a, model_b


# ------------------------------------------------------------------ statistics


def seed_level_absolute(cells, model, workload, threads, size):
    out = {}
    for seed in SEEDS:
        reps = [cells[(model, seed, workload, threads, r, size)] for r in (1, 2, 3)]
        out[seed] = {k: median([c[k] for c in reps]) for k in ("median", "p95", "ips")}
    return out


def block_ratios(cells, cand, ref, workload, threads, size):
    out = {}
    for seed in SEEDS:
        for rep in (1, 2, 3):
            r = cells[(ref, seed, workload, threads, rep, size)]
            c = cells[(cand, seed, workload, threads, rep, size)]
            out[(seed, rep)] = {
                "latency": r["median"] / c["median"],
                "tail": r["p95"] / c["p95"],
                "throughput": c["ips"] / r["ips"],
            }
    return out


def seed_level_ratio(blocks, key):
    return {seed: median([blocks[(seed, r)][key] for r in (1, 2, 3)]) for seed in SEEDS}


# ------------------------------------------------------------------ checks


def read_inventory(inventory):
    """Strictly parse a transfer inventory into {relative path: (bytes, sha)}."""
    entries, seen, problems = {}, set(), []
    with open(inventory, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["Path", "Bytes", "SHA256"]:
            problems.append(f"header {reader.fieldnames}")
        for row in reader:
            text = row["Path"]
            relative = text.replace("\\", "/")
            parts = relative.split("/")
            digest = row["SHA256"].lower()
            if (
                not text
                or "\x00" in text
                or relative.startswith("/")
                or ":" in text
                or any(part in ("", ".", "..") for part in parts)
            ):
                problems.append(f"unsafe path {text!r}")
            elif relative.casefold() in seen:
                problems.append(f"duplicate path {text!r}")
            elif not row["Bytes"].isdigit():
                problems.append(f"malformed size {text!r}")
            elif len(digest) != 64 or set(digest) - set("0123456789abcdef"):
                problems.append(f"malformed digest {text!r}")
            else:
                seen.add(relative.casefold())
                entries[relative] = (int(row["Bytes"]), digest)
    return entries, problems


def check_transfer(backup, name, expect):
    inv = backup / f"{name}-sha256.csv"
    check(
        "supplied Windows transfer digest is the registered definitive digest",
        expect == WIN_TRANSFER,
    )
    check("windows transfer inventory SHA-256", sha256_file(inv) == WIN_TRANSFER)
    entries, problems = read_inventory(inv)
    check(
        "transfer inventory entries are well formed and unique", not problems, problems
    )
    check(
        "transfer inventory holds the registered member count",
        len(entries) == WIN_MEMBERS,
        len(entries),
    )
    root = backup / name
    actual = set()
    links = 0
    for path in root.rglob("*"):
        links += path.is_symlink()
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    check(
        "evidence root holds exactly the inventoried files, with no links",
        actual == set(entries) and not links,
        f"missing {len(set(entries) - actual)}, extra {len(actual - set(entries))}",
    )
    bad = 0
    for relative, (size, digest) in entries.items():
        path = root / relative
        if (
            not path.is_file()
            or path.stat().st_size != size
            or sha256_file(path) != digest
        ):
            bad += 1
    check(
        "windows archive members match the inventory",
        bad == 0,
        f"{len(entries)} members, {bad} mismatches",
    )
    return len(entries)


def verify_windows(backup, transfer, historical, results):
    root = backup / "windows-001"
    check_transfer(backup, "windows-001", transfer)
    agg_record = load(root / "aggregates" / WIN_AGG / "results.json")
    agg = agg_record["body"]
    check(
        "windows aggregate canonical SHA-256",
        canonical(agg) == WIN_AGG == agg_record["sha256"],
    )
    check(
        "windows campaign complete",
        agg["campaign"]["state"] == "complete"
        and agg["campaign"]["branch"] == "import",
    )

    cells, workers, bad_floats = scan_fresh_timing(root)
    check("fresh timing workers", workers == 180, workers)
    check(
        "stored median, p95 and throughput equal the correctly rounded rationals",
        bad_floats == 0,
        f"{bad_floats} differing cells",
    )
    check("fresh timing cells", len(cells) == 540)
    mem, mem_bad = scan_memory(root)
    check("memory workers", len(mem) == 300, len(mem))
    check(
        "memory phase peaks recomputed from raw points and sampler maxima",
        mem_bad == 0,
        f"{mem_bad} differences",
    )

    # --- absolute C2 timing against the aggregate and the published table
    absolute = {}
    for model in ("C2-FP32", "C2-DYN-LIN", "C2-P25-W"):
        for workload in ("W-MO", "W-E2E"):
            for threads in (1, 4):
                for size in SIZES:
                    absolute[(model, workload, threads, size)] = seed_level_absolute(
                        cells, model, workload, threads, size
                    )
    mismatched = 0
    for (model, workload, threads, size), levels in absolute.items():
        stored = agg["timing"]["C2"]["absolute"][
            f"{model}/{workload}/threads-{threads}/B={size}"
        ]["seed_level"]
        for seed, item in zip(SEEDS, stored):
            if (
                Fraction(item["median_ms"]) != levels[seed]["median"]
                or Fraction(item["p95_ms"]) != levels[seed]["p95"]
                or Fraction(item["images_per_second"]) != levels[seed]["ips"]
            ):
                mismatched += 1
    check(
        "seed-level absolute values equal the aggregate (exact)",
        mismatched == 0,
        mismatched,
    )
    published = {
        (r["model"], r["boundary"], int(r["threads"]), int(r["batch_size"])): r
        for r in read_csv(results / "windows/timing_absolute.csv")
    }
    diffs = 0
    for (model, workload, threads, size), levels in absolute.items():
        row = published[(model, workload, threads, size)]
        for q, key in (
            ("median_ms", "median"),
            ("p95_ms", "p95"),
            ("images_per_second", "ips"),
        ):
            d = describe([levels[s][key] for s in SEEDS])
            for col, value in (
                (f"{q}_mean", float(d["mean"])),
                (f"{q}_sample_sd", d["sd"]),
                (f"{q}_median", float(d["median"])),
                (f"{q}_min", float(d["min"])),
                (f"{q}_max", float(d["max"])),
            ):
                if not close(float(row[col]), value):
                    diffs += 1
    check("published C2 absolute timing equals recomputation", diffs == 0, diffs)

    # --- matched ratios (C2)
    diffs = 0
    published = {
        (
            r["candidate"],
            r["reference"],
            r["boundary"],
            int(r["threads"]),
            int(r["batch_size"]),
        ): r
        for r in read_csv(results / "windows/matched_ratios_summary.csv")
        if r["comparison"].startswith("fresh")
    }
    seed_rows = {
        (
            r["candidate"],
            r["reference"],
            r["boundary"],
            int(r["threads"]),
            int(r["batch_size"]),
            int(r["seed"]),
        ): r
        for r in read_csv(results / "windows/matched_ratios_seed_level.csv")
    }
    ratio_store = {}
    for cand in ("C2-DYN-LIN", "C2-P25-W"):
        for workload in ("W-MO", "W-E2E"):
            for threads in (1, 4):
                for size in SIZES:
                    blocks = block_ratios(
                        cells, cand, "C2-FP32", workload, threads, size
                    )
                    stored = agg["timing"]["C2"]["matched_ratios"][
                        f"{cand}_vs_C2-FP32/{workload}/threads-{threads}/B={size}"
                    ]
                    for seed in SEEDS:
                        for rep in (1, 2, 3):
                            s = stored["blocks"][str(seed)][str(rep)]
                            b = blocks[(seed, rep)]
                            if (
                                Fraction(s["latency_speedup"]),
                                Fraction(s["tail_speedup"]),
                                Fraction(s["throughput_ratio"]),
                            ) != (b["latency"], b["tail"], b["throughput"]):
                                diffs += 1
                    levels = {
                        k: seed_level_ratio(blocks, k)
                        for k in ("latency", "tail", "throughput")
                    }
                    ratio_store[(cand, "C2-FP32", workload, threads, size)] = levels
                    row = published[(cand, "C2-FP32", workload, threads, size)]
                    for key, col in (
                        ("latency", "latency_speedup"),
                        ("tail", "tail_speedup"),
                        ("throughput", "throughput_ratio"),
                    ):
                        d = describe([levels[key][s] for s in SEEDS])
                        for suffix, value in (
                            ("mean", float(d["mean"])),
                            ("sample_sd", d["sd"]),
                            ("median", float(d["median"])),
                            ("min", float(d["min"])),
                            ("max", float(d["max"])),
                        ):
                            if not close(float(row[f"{col}_{suffix}"]), value):
                                diffs += 1
                        if int(row[f"{col}_seeds_above_one"]) != d["above_one"]:
                            diffs += 1
                        for seed in SEEDS:
                            if (
                                Fraction(
                                    seed_rows[
                                        (cand, "C2-FP32", workload, threads, size, seed)
                                    ][f"{col}_exact"]
                                )
                                != levels[key][seed]
                            ):
                                diffs += 1
    check(
        "C2 matched blocks, seed-level ratios and published summaries equal recomputation",
        diffs == 0,
        diffs,
    )

    # --- direct comparison (descriptive: it is decisive only if both are beneficial)
    diffs = 0
    for workload in ("W-MO", "W-E2E"):
        for threads in (1, 4):
            for size in SIZES:
                a = block_ratios(
                    cells, "C2-P25-W", "C2-DYN-LIN", workload, threads, size
                )
                stored = agg["timing"]["C2"]["direct_C2-P25-W_over_C2-DYN-LIN"][
                    f"C2-P25-W_over_C2-DYN-LIN/{workload}/threads-{threads}/B={size}"
                ]
                for seed in SEEDS:
                    for rep in (1, 2, 3):
                        s = stored["blocks"][str(seed)][str(rep)]
                        if (
                            Fraction(s["speed_single_image"]),
                            Fraction(s["speed_throughput"]),
                        ) != (a[(seed, rep)]["latency"], a[(seed, rep)]["throughput"]):
                            diffs += 1
    check(
        "direct C2-P25-W over C2-DYN-LIN blocks equal recomputation", diffs == 0, diffs
    )

    # --- imported L0 pairs from historical raw records
    bound = agg["timing"]["L0"]["binding"]["records"]
    inventory = {}
    inventory_csv = historical.parent / (historical.name + "-sha256.csv")
    with open(inventory_csv, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            inventory[row["Path"].replace("\\", "/")] = row["SHA256"].lower()
    hist_cells, hist_bad, loaded = {}, 0, 0
    for path in sorted(historical.glob("seed-*.json")):
        digest = sha256_file(path)
        if inventory.get(path.name) != digest or (
            path.name in bound and bound[path.name] != digest
        ):
            hist_bad += 1
            continue
        loaded += 1
        rec = load(path)
        mode = {"model_only": "W-MO", "preprocessing_inclusive": "W-E2E"}[rec["mode"]]
        for size, cell in rec[rec["mode"]].items():
            hist_cells[
                (
                    rec["candidate"],
                    rec["seed"],
                    mode,
                    rec["threads"],
                    rec["repetition"],
                    int(size),
                )
            ] = worker_cell(cell["raw_duration_ns"], cell["processed_images"])
    check(
        "240 historical worker records equal the historical inventory, and the 120 L0 records the aggregate binding",
        hist_bad == 0 and loaded == 240 and len(bound) == 120,
        f"{loaded} loaded, {len(bound)} bound, {hist_bad} differing",
    )
    diffs = 0
    l0_levels = {}
    published = {
        (
            r["candidate"],
            r["reference"],
            r["boundary"],
            int(r["threads"]),
            int(r["batch_size"]),
        ): r
        for r in read_csv(results / "windows/matched_ratios_summary.csv")
        if r["comparison"].startswith("imported")
    }
    for workload in ("W-MO", "W-E2E"):
        for threads in (1, 4):
            for size in SIZES:
                blocks = block_ratios(
                    hist_cells, "L0-DYN-LIN", "L0-FP32", workload, threads, size
                )
                stored = agg["timing"]["L0"]["matched_ratios"][
                    f"L0-DYN-LIN_vs_L0-FP32/{workload}/threads-{threads}/B={size}"
                ]
                levels = {
                    k: seed_level_ratio(blocks, k)
                    for k in ("latency", "tail", "throughput")
                }
                l0_levels[(workload, threads, size)] = levels
                for i, seed in enumerate(SEEDS):
                    s = stored["seed_level"][i]
                    if (
                        Fraction(s["latency_speedup"]),
                        Fraction(s["tail_speedup"]),
                        Fraction(s["throughput_ratio"]),
                    ) != (
                        levels["latency"][seed],
                        levels["tail"][seed],
                        levels["throughput"][seed],
                    ):
                        diffs += 1
                row = published[("L0-DYN-LIN", "L0-FP32", workload, threads, size)]
                for key, col in (
                    ("latency", "latency_speedup"),
                    ("tail", "tail_speedup"),
                    ("throughput", "throughput_ratio"),
                ):
                    d = describe([levels[key][s] for s in SEEDS])
                    if not close(
                        float(row[f"{col}_mean"]), float(d["mean"])
                    ) or not close(float(row[f"{col}_sample_sd"]), d["sd"]):
                        diffs += 1
    check(
        "imported L0 pair ratios equal recomputation from the historical raw records",
        diffs == 0,
        diffs,
    )

    # --- drift sentinel: 36 comparisons from raw records
    sentinel = {}
    for model in ("C2-FP32", "C2-DYN-LIN"):
        for workload in ("W-MO", "W-E2E"):
            for threads in (1, 4):
                for size in SIZES:
                    fresh = describe(
                        [
                            absolute[(model, workload, threads, size)][s]["median"]
                            for s in SEEDS
                        ]
                    )["mean"]
                    hist = seed_level_absolute(
                        hist_cells, model, workload, threads, size
                    )
                    sentinel[(model, workload, threads, size, "latency")] = (
                        fresh,
                        sum((hist[s]["median"] for s in SEEDS), Fraction(0)) / 5,
                    )
    for workload in ("W-MO", "W-E2E"):
        for threads in (1, 4):
            for size in SIZES:
                fresh = describe(
                    list(
                        ratio_store[("C2-DYN-LIN", "C2-FP32", workload, threads, size)][
                            "latency"
                        ].values()
                    )
                )["mean"]
                hb = seed_level_ratio(
                    block_ratios(
                        hist_cells, "C2-DYN-LIN", "C2-FP32", workload, threads, size
                    ),
                    "latency",
                )
                sentinel[("C2-DYN-LIN", workload, threads, size, "speedup")] = (
                    fresh,
                    sum(hb.values(), Fraction(0)) / 5,
                )
    passed = 0
    published = read_csv(results / "windows/sentinel_comparisons.csv")
    for row in published:
        kind = (
            "latency" if row["quantity"] == "mean_seed_median_latency_ms" else "speedup"
        )
        fresh, hist = sentinel[
            (
                "C2-DYN-LIN" if kind == "speedup" else row["model"],
                row["boundary"],
                int(row["threads"]),
                int(row["batch_size"]),
                kind,
            )
        ]
        tolerance = hist / 20 if kind == "latency" else Fraction(3, 100)
        ok = abs(fresh - hist) <= tolerance
        passed += ok
        if (
            Fraction(row["fresh_exact"]) != fresh
            or Fraction(row["historical_exact"]) != hist
            or (row["passed"] == "true") != ok
        ):
            check("sentinel row", False, row)
    check(
        "36 sentinel comparisons recomputed, all within their inclusive bounds",
        len(published) == 36 and passed == 36,
        f"{len(published)} rows, {passed} passed",
    )

    # --- memory ratios and published memory tables
    diffs = 0
    mem_ratio = {}
    published = {
        (
            r["candidate"],
            r["reference"],
            r["workload"],
            int(r["threads"]),
            int(r["batch_size"]),
        ): r
        for r in read_csv(results / "windows/memory_ratios_summary.csv")
    }
    for cand, ref in (
        ("C2-DYN-LIN", "C2-FP32"),
        ("C2-P25-W", "C2-FP32"),
        ("C2-P25-W", "C2-DYN-LIN"),
        ("L0-DYN-LIN", "L0-FP32"),
    ):
        for threads in (1, 4):
            for size in SIZES:
                ratios = {
                    s: Fraction(
                        mem[(cand, s, "W-MO", threads, size)]["peak"],
                        mem[(ref, s, "W-MO", threads, size)]["peak"],
                    )
                    for s in SEEDS
                }
                mem_ratio[(cand, ref, threads, size)] = ratios
                stored = agg["memory"]["ratios"][
                    f"{cand}_over_{ref}/W-MO/threads-{threads}/B={size}"
                ]["seed_level"]
                if [Fraction(x) for x in stored] != [ratios[s] for s in SEEDS]:
                    diffs += 1
                d = describe(list(ratios.values()))
                row = published[(cand, ref, "W-MO", threads, size)]
                if (
                    not close(float(row["mean"]), float(d["mean"]))
                    or not close(float(row["sample_sd"]), d["sd"])
                    or int(row["seeds_above_one"]) != d["above_one"]
                ):
                    diffs += 1
    check(
        "memory ratios (observation-phase peak working set) equal recomputation",
        diffs == 0,
        diffs,
    )
    rows = read_csv(results / "windows/memory_workers.csv")
    diffs = 0
    for row in rows:
        key = (
            row["model"],
            int(row["seed"]),
            row["workload"],
            int(row["threads"]),
            int(row["batch_size"]),
        )
        if int(row["observation_peak_working_set_bytes"]) != mem[key]["peak"]:
            diffs += 1
    check(
        "published memory worker table equals recomputed peaks",
        diffs == 0 and len(rows) == 300,
        diffs,
    )

    # --- selections: independent decision rule
    sizes = {}
    for (model, seed, *_), item in mem.items():
        sizes.setdefault(model, set()).add(item["bytes"])
    check(
        "artifact bytes identical at every seed",
        all(len(v) == 1 for v in sizes.values()),
    )
    artifact = {m: next(iter(v)) for m, v in sizes.items()}
    adm = load(root / "admission.json")["body"]
    selections = recompute_windows_selection(
        ratio_store, l0_levels, mem_ratio, artifact, adm
    )
    differ = []
    for arch in ("C2", "L0"):
        for entry in agg["selections"][arch]:
            mine = selections[(arch, entry["profile"])]
            if mine["selected"] != entry["selected"]:
                differ.append((arch, entry["profile"]))
            for cand, info in entry.get("candidates", {}).items():
                if entry["profile"] == "storage":
                    if mine["detail"][cand] != (
                        info["qualifies"],
                        info["size_benefit"],
                    ):
                        differ.append((arch, entry["profile"], cand))
                    continue
                m = mine["detail"][cand]
                if (
                    m["means"] != {k: Fraction(v) for k, v in info["means"].items()}
                    or m["guards"] != info["guards"]
                    or m["benefits"] != info["benefits"]
                    or m["beneficial"] != info["beneficial"]
                ):
                    differ.append((arch, entry["profile"], cand))
    check(
        "ten Windows selections, guards, benefits and means equal independent recomputation",
        not differ,
        differ,
    )
    published = read_csv(results / "windows/selection_decisions.csv")
    check(
        "published Windows selection table equals recomputation",
        all(
            r["selected"] == selections[(r["architecture"], r["profile"])]["selected"]
            for r in published
        )
        and len(published) == 10,
    )

    # --- accounting
    ledger = [load(p)["body"] for p in sorted((root / "ledger").glob("*.json"))]
    kinds = {}
    for item in ledger:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    check(
        "ledger entries",
        len(ledger) == 453
        and kinds
        == {"invocation": 7, "probe": 35, "admission": 51, "timing": 60, "memory": 300},
        kinds,
    )
    timed = warm = 0
    for member in root.glob(
        "invocations/*/timing/seed-*/*/threads-*/rep-*/attempt-*/member-*.json"
    ):
        body = load(member)["body"]
        for size in SIZES:
            c = body["cells"][str(size)]
            timed += c["timed_batches"]
            warm += c["warmup_batches"]
    observed = sum(m["record"]["batches"]["observed"] for m in mem.values())
    warmup_mem = sum(m["record"]["batches"]["warmup"] for m in mem.values())
    check(
        "timed, warm-up and memory batch totals",
        (timed, warm, observed, warmup_mem) == (54000, 10800, 6000, 6000),
        (timed, warm, observed, warmup_mem),
    )
    acc = load(results / "windows/execution_accounting.json")
    check(
        "published accounting equals aggregate totals",
        acc["aggregate_totals"] == agg["totals"]
        and acc["timing_cells"] == 540
        and acc["memory_workers"] == 300,
    )
    return agg, adm, root


def recompute_windows_selection(ratio_store, l0_levels, mem_ratio, artifact, adm):
    """The frozen decision procedure, written independently from the project code."""
    out = {}
    runtime = {}
    for arch, ref, cands in (
        ("C2", "C2-FP32", ("C2-DYN-LIN", "C2-P25-W")),
        ("L0", "L0-FP32", ("L0-DYN-LIN",)),
    ):
        for profile, size, e2e_size in (
            ("single_image", 1, 1),
            ("batch_throughput", 32, 32),
        ):
            for threads in (1, 4):
                detail = {}
                for cand in cands:
                    if arch == "C2":
                        mo = ratio_store[(cand, ref, "W-MO", threads, size)]
                        e2e = ratio_store[(cand, ref, "W-E2E", threads, e2e_size)]
                    else:
                        mo = l0_levels[("W-MO", threads, size)]
                        e2e = l0_levels[("W-E2E", threads, e2e_size)]
                    primary = "latency" if profile == "single_image" else "throughput"
                    levels = {
                        "speed": [mo[primary][s] for s in SEEDS],
                        "tail": [mo["tail"][s] for s in SEEDS],
                        "e2e": [e2e[primary][s] for s in SEEDS],
                        "memory": [
                            mem_ratio[(cand, ref, threads, size)][s] for s in SEEDS
                        ],
                    }
                    means = {k: sum(v, Fraction(0)) / 5 for k, v in levels.items()}
                    guards = {k: means[k] >= T_GUARD for k in ("speed", "tail", "e2e")}
                    guards["memory"] = means["memory"] <= T_MEM_GUARD
                    benefits = {
                        "speed": means["speed"] >= T_SPEED
                        and all(x >= 1 for x in levels["speed"]),
                        "memory": means["memory"] <= T_MEM_BEN
                        and all(x <= 1 for x in levels["memory"]),
                    }
                    worker_key = f"{cand}/threads-{threads}"
                    del worker_key
                    info = adm["candidates"][cand][str(threads)]
                    eligible = info["primary_compatible_all_seeds"] and (
                        profile != "single_image" or info["singleton"]["eligible"]
                    )
                    passes = all(guards.values())
                    beneficial = (
                        eligible
                        and passes
                        and (benefits["speed"] or benefits["memory"])
                    )
                    detail[cand] = {
                        "means": means,
                        "guards": guards,
                        "benefits": benefits,
                        "beneficial": beneficial,
                        "passes": passes,
                        "eligible": eligible,
                    }
                beneficial = [c for c in cands if detail[c]["beneficial"]]
                if len(beneficial) > 1:
                    raise SystemExit(
                        "two beneficial candidates: direct comparison would be needed"
                    )
                selected = beneficial[0] if beneficial else ref
                out[(arch, f"{profile}/threads-{threads}")] = {
                    "selected": selected,
                    "detail": detail,
                }
                runtime[(arch, profile, threads)] = detail
    for arch, ref, cands in (
        ("C2", "C2-FP32", ("C2-DYN-LIN", "C2-P25-W")),
        ("L0", "L0-FP32", ("L0-DYN-LIN",)),
    ):
        qualified, detail = [], {}
        for cand in cands:
            ratio = Fraction(artifact[cand], artifact[ref])
            benefit = ratio <= Fraction(9, 10)
            every = all(
                runtime[(arch, p, t)][cand]["eligible"]
                and runtime[(arch, p, t)][cand]["passes"]
                for p in ("single_image", "batch_throughput")
                for t in (1, 4)
            )
            q = benefit and every
            detail[cand] = (q, benefit)
            if q:
                qualified.append((ratio, cand))
        out[(arch, "storage")] = {
            "selected": min(qualified)[1] if qualified else ref,
            "detail": detail,
        }
    return out


def mean_pp(values):
    """Exact five-seed mean of rate deltas, in percentage points."""
    return sum(values, Fraction(0)) / 5 * 100


def verify_admission(root, results, adm):
    accepted = {}
    for path in sorted(
        root.glob("invocations/*/admission/*/seed-*/threads-*/attempt-*/record.json")
    ):
        if (path.parent / "completion.json").exists():
            body, _, ok = sealed(path)
            check("admission record digest", ok, path) if not ok else None
            key = (body["model"], body["seed"], body["threads"])
            if key in accepted:
                check("accepted admission worker identity is unique", False, key)
            accepted[key] = body
    check(
        "50 accepted admission workers (25 model-seeds at 1 and 4 threads)",
        len(accepted) == 50,
    )
    bad = 0
    for body in accepted.values():
        for schedule in ("primary", "singleton"):
            s = body[schedule]
            cm = [[0] * 3 for _ in range(3)]
            for t, p in zip(s["targets"], s["predictions"]):
                cm[t][p] += 1
            if (
                cm != s["metrics"]["confusion_matrix"]
                or sum(r[i] for i, r in enumerate(cm))
                != s["metrics"]["correct_predictions"]
                or len(s["predictions"]) != 135
            ):
                bad += 1
            ce = (
                sum(
                    -(row[t] - math.log(sum(math.exp(v) for v in row)))
                    for row, t in zip(s["logits"], s["targets"])
                )
                / 135
            )
            if abs(ce - s["metrics"]["unweighted_cross_entropy"]) > 1e-6:
                bad += 1
        if (
            body["primary"]["batch_sizes"] != [32, 32, 32, 32, 7]
            or body["singleton"]["batch_sizes"] != [1] * 135
        ):
            bad += 1
    check(
        "admission confusion matrices, correct counts and CE recomputed from stored predictions and logits",
        bad == 0,
        bad,
    )
    rows = {
        (r["model"], int(r["seed"]), int(r["threads"])): r
        for r in read_csv(results / "windows/admission_workers.csv")
    }
    diffs = sum(
        int(rows[k]["primary_correct_of_135"])
        != v["primary"]["metrics"]["correct_predictions"]
        or int(rows[k]["images_differing_primary_vs_singleton"])
        != sum(
            a != b
            for a, b in zip(v["primary"]["predictions"], v["singleton"]["predictions"])
        )
        for k, v in accepted.items()
    )
    check(
        "published admission table equals the stored records",
        diffs == 0 and len(rows) == 50,
        diffs,
    )

    # Exact singleton predicates for C2-P25-W (class-aware rule) with Fractions.
    def rates(cm):
        f1, rec = [], []
        for i in range(3):
            tp = cm[i][i]
            fn = sum(cm[i]) - tp
            fp = sum(cm[r][i] for r in range(3)) - tp
            f1.append(
                Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0)
            )
            rec.append(Fraction(tp, tp + fn) if tp + fn else Fraction(0))
        return f1, rec

    ok_all = True
    for threads in (1, 4):
        deltas = {"macro": [], "bal": [], "cargo": [], "container": []}
        tp_ok = True
        for seed in SEEDS:
            ref = accepted[("C2-FP32", seed, threads)]["singleton"]["metrics"][
                "confusion_matrix"
            ]
            cand = accepted[("C2-P25-W", seed, threads)]["singleton"]["metrics"][
                "confusion_matrix"
            ]
            (rf, rr), (cf, cr) = rates(ref), rates(cand)
            deltas["macro"].append(sum(cf, Fraction(0)) / 3 - sum(rf, Fraction(0)) / 3)
            deltas["bal"].append(sum(cr, Fraction(0)) / 3 - sum(rr, Fraction(0)) / 3)
            deltas["cargo"].append(cf[0] - rf[0])
            deltas["container"].append(cf[2] - rf[2])
            tp_ok &= cand[0][0] - ref[0][0] >= -1 and cand[2][2] - ref[2][2] >= -1
        mean = {k: sum(v, Fraction(0)) / 5 for k, v in deltas.items()}
        ok = (
            mean["macro"] >= Fraction(-1, 100)
            and mean["bal"] >= Fraction(-1, 100)
            and mean["cargo"] >= Fraction(-2, 100)
            and mean["container"] >= Fraction(-2, 100)
            and tp_ok
        )
        stored = adm["candidates"]["C2-P25-W"][str(threads)]["singleton"]
        same = [Fraction(d["macro_f1"]) for d in stored["exact_deltas"]] == deltas[
            "macro"
        ]
        ok_all &= ok and same and stored["eligible"]
    check("C2-P25-W singleton predicates recomputed exactly at 1 and 4 threads", ok_all)

    # Standalone INT8 predicates (schedule-dependent part) for both dynamic INT8
    # candidates, from the stored singleton confusion matrices: means of the rate
    # deltas against the matched FP32 replay, and the minimum true-positive delta.
    # The strictly smaller archive and the restricted reload are inherited from the
    # registered qualification and are only compared with the sealed booleans.
    int8_ok = True
    for candidate, reference in (
        ("C2-DYN-LIN", "C2-FP32"),
        ("L0-DYN-LIN", "L0-FP32"),
    ):
        for threads in (1, 4):
            macro, bal, f1_cargo, f1_container = [], [], [], []
            tp_cargo, tp_container = [], []
            for seed in SEEDS:
                ref = accepted[(reference, seed, threads)]["singleton"]["metrics"][
                    "confusion_matrix"
                ]
                cand = accepted[(candidate, seed, threads)]["singleton"]["metrics"][
                    "confusion_matrix"
                ]
                (rf, rr), (cf, cr) = rates(ref), rates(cand)
                macro.append(sum(cf, Fraction(0)) / 3 - sum(rf, Fraction(0)) / 3)
                bal.append(sum(cr, Fraction(0)) / 3 - sum(rr, Fraction(0)) / 3)
                f1_cargo.append(cf[0] - rf[0])
                f1_container.append(cf[2] - rf[2])
                tp_cargo.append(cand[0][0] - ref[0][0])
                tp_container.append(cand[2][2] - ref[2][2])
            expected = {
                "macro_f1": mean_pp(macro) >= -1,
                "balanced_accuracy": mean_pp(bal) >= -1,
                "Cargo F1": mean_pp(f1_cargo) >= -2,
                "Container Ship F1": mean_pp(f1_container) >= -2,
                "Cargo true positives": min(tp_cargo) >= -1,
                "Container Ship true positives": min(tp_container) >= -1,
            }
            stored = adm["candidates"][candidate][str(threads)]["singleton"]
            means_match = (
                close(float(mean_pp(macro)), stored["means"]["macro_f1"])
                and close(float(mean_pp(bal)), stored["means"]["balanced_accuracy"])
                and close(float(mean_pp(f1_cargo)), stored["means"]["Cargo F1"])
                and close(
                    float(mean_pp(f1_container)), stored["means"]["Container Ship F1"]
                )
                and min(tp_cargo) == stored["means"]["Cargo minimum TP delta"]
                and min(tp_container)
                == stored["means"]["Container Ship minimum TP delta"]
            )
            sealed_match = all(
                stored["checks"][name] is value for name, value in expected.items()
            )
            inherited = all(stored["inherited"].values())
            int8_ok &= (
                means_match
                and sealed_match
                and inherited
                and stored["eligible"] is (all(expected.values()) and inherited)
            )
    check(
        "INT8 singleton predicates of C2-DYN-LIN and L0-DYN-LIN recomputed "
        "from confusion matrices at 1 and 4 threads (inherited archive and reload "
        "booleans compared only with the sealed record)",
        int8_ok,
    )
    check(
        "no hard or configuration-specific admission failure",
        not adm["hard_failures"]
        and not adm["configuration_specific_failures"]
        and adm["status"] == "complete",
    )
    return accepted


# ------------------------------------------------------------------ DGX


def verify_dgx(backup, transfer):
    check(
        "dgx transfer inventory SHA-256",
        sha256_file(backup / "TRANSFER.sha256") == transfer,
    )
    inventory = {}
    for line in (backup / "TRANSFER.sha256").read_text().splitlines():
        digest, name = line.split(None, 1)
        inventory[name.strip().lstrip("*")] = digest
    for name, digest in inventory.items():
        check(
            f"dgx {name} equals its transfer entry",
            sha256_file(backup / name) == digest,
        )
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(backup / "evidence.tar.gz") as archive:
            wanted = [
                m
                for m in archive.getmembers()
                if m.name.endswith(f"aggregates/{DGX_AGG}/results.json")
            ]
            check("dgx archive holds the definitive aggregate", len(wanted) == 1)
            archive.extract(wanted[0], tmp, filter="data")
        record = load(Path(tmp) / wanted[0].name)
    body = record["body"]
    check(
        "dgx aggregate canonical SHA-256",
        canonical(body) == DGX_AGG == record["sha256"],
    )
    check(
        "dgx campaign complete with no failures",
        body["campaign"]["state"] == "complete"
        and not body["campaign"]["blocking_failures"]
        and not body["campaign"]["hard_admission_failures"],
    )
    return body


def verify_dgx_publication(dgx):
    manifest = load(RESULTS / "dgx/manifest.json")
    bad = [
        n
        for n, f in manifest["files"].items()
        if sha256_file(RESULTS / "dgx" / n) != f["sha256"]
    ]
    check(
        "approved DGX result files unchanged since the approved manifest", not bad, bad
    )
    check(
        "DGX manifest binds the verified aggregate",
        manifest["sources"]["aggregate_canonical_sha256"] == DGX_AGG,
    )
    published = {
        (r["architecture"], r["profile"]): r["selected"]
        for r in read_csv(RESULTS / "dgx/selection_decisions.csv")
    }
    ok = all(
        published[(arch, e["profile"])] == e["selected"]
        for arch, rows in dgx["selections"].items()
        for e in rows
    )
    check(
        "DGX published selections equal the sealed aggregate",
        ok and len(published) == 6,
    )


def verify_protocol():
    text = (
        (REPO / "docs/opensarship_definitive_efficiency_protocol.md")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    check(
        "frozen protocol LF SHA-256 unchanged",
        hashlib.sha256(text).hexdigest() == PROTOCOL_SHA,
    )


def verify_consolidated(results):
    """Check the consolidated tables and figures against the platform tables."""
    directory = results / "consolidated"
    manifest = load(directory / "manifest.json")
    bad = [
        name
        for name, entry in manifest["figures"].items()
        if sha256_file(directory / "figures" / name) != entry["sha256"]
        or (directory / "figures" / name).stat().st_size != entry["bytes"]
    ]
    present = {p.name for p in (directory / "figures").iterdir()}
    check(
        "consolidated figures match their manifest size and SHA-256",
        not bad and present == set(manifest["figures"]),
        bad,
    )
    check(
        "consolidated manifest binds the current platform manifests",
        manifest["sources"]["windows_manifest_sha256"]
        == sha256_file(results / "windows/manifest.json")
        and manifest["sources"]["dgx_manifest_sha256"]
        == sha256_file(results / "dgx/manifest.json"),
    )
    forbidden = ("cross", "ratio_between", "per_windows", "over_windows", "over_dgx")
    headers = [
        h
        for name in ("deployment_selections", "candidate_outcomes")
        for h in read_csv(directory / f"{name}.csv")[0]
    ]
    check(
        "no consolidated column holds a cross-platform quantity",
        not any(word in h.lower() for h in headers for word in forbidden),
    )
    selections = read_csv(directory / "deployment_selections.csv")
    for label, platform, source in (
        ("Windows", "Windows x86-64 CPU", results / "windows/selection_decisions.csv"),
        ("DGX", "DGX Spark CUDA (GB10)", results / "dgx/selection_decisions.csv"),
    ):
        expected = [
            (r["architecture"], r["profile"].split("/")[0], r["selected"], r["reasons"])
            for r in read_csv(source)
        ]
        found = [
            (r["architecture"], r["profile"], r["selected"], r["recorded_reason"])
            for r in selections
            if r["platform"] == platform
        ]
        check(
            f"consolidated {label} selections equal the platform table",
            found == expected,
        )
    windows = {
        (r["candidate"], r["profile"], int(r["threads"]), r["quantity"]): r
        for r in read_csv(results / "windows/guards_and_benefits.csv")
        if r["profile"] != "storage"
    }
    dgx = {
        (r["candidate"], r["profile"], r["quantity"]): r
        for r in read_csv(results / "dgx/guards_and_benefits.csv")
    }
    mismatches = []
    outcomes = read_csv(directory / "candidate_outcomes.csv")
    for row in outcomes:
        if row["platform"] == "Windows":
            profile = f"{row['profile']}/threads-{row['intra_op_threads']}"
            speed = windows[
                (row["candidate"], profile, int(row["intra_op_threads"]), "speed")
            ]
            memory = windows[
                (row["candidate"], profile, int(row["intra_op_threads"]), "memory")
            ]
        else:
            speed = dgx[(row["candidate"], row["profile"], "speed")]
            memory = dgx[(row["candidate"], row["profile"], "memory")]
        pairs = (
            (row["speed_ratio_mean"], speed["five_seed_mean"]),
            (row["speed_ratio_seed_min"], speed["seed_level_min"]),
            (row["speed_ratio_seed_max"], speed["seed_level_max"]),
            (row["memory_ratio_mean"], memory["five_seed_mean"]),
            (row["memory_ratio_seed_min"], memory["seed_level_min"]),
            (row["memory_ratio_seed_max"], memory["seed_level_max"]),
        )
        flags = (
            (row["meaningful_speed_benefit"], speed["benefit_passed"]),
            (row["meaningful_memory_benefit"], memory["benefit_passed"]),
        )
        if not all(close(float(a), float(b)) for a, b in pairs) or any(
            a != b for a, b in flags
        ):
            mismatches.append((row["platform"], row["candidate"], row["profile"]))
    check(
        "consolidated candidate outcomes equal the platform guard tables",
        not mismatches and len(outcomes) == 14,
        mismatches,
    )
    absolute = read_csv(directory / "absolute_timing_descriptive.csv")
    windows_abs = {
        (r["model"], r["threads"], r["batch_size"]): r
        for r in read_csv(results / "windows/timing_absolute.csv")
        if r["boundary"] == "W-MO"
    }
    dgx_abs = {
        (r["model"], r["batch_size"]): r
        for r in read_csv(results / "dgx/timing_absolute.csv")
        if r["boundary"] == "G-DEV"
    }
    wrong = []
    windows_rows = 0
    for r in absolute:
        if r["platform"].startswith("Windows"):
            windows_rows += 1
            threads = r["configuration"].split()[0]
            src = windows_abs[(r["model"], threads, r["batch_size"])]
            imported = r["model"].startswith("L0")
            label_ok = (
                r["timing_campaign"].startswith("imported historical") == imported
            )
        else:
            src = dgx_abs[(r["model"], r["batch_size"])]
            label_ok = r["timing_campaign"] == "fresh DGX campaign"
        same = all(
            r[column] == src[source]
            for column, source in (
                ("median_batch_latency_ms_mean", "median_ms_mean"),
                ("median_batch_latency_ms_sample_sd", "median_ms_sample_sd"),
                ("p95_batch_latency_ms_mean", "p95_ms_mean"),
                ("p95_batch_latency_ms_sample_sd", "p95_ms_sample_sd"),
                ("throughput_images_per_second_mean", "images_per_second_mean"),
                (
                    "throughput_images_per_second_sample_sd",
                    "images_per_second_sample_sd",
                ),
            )
        )
        if not (same and label_ok):
            wrong.append((r["platform"], r["model"], r["batch_size"]))
    check(
        "consolidated absolute timing equals the platform tables, with imported "
        "L0 timing labelled (12 Windows rows, 6 DGX rows)",
        not wrong and len(absolute) == 18 and windows_rows == 12,
        wrong,
    )
    environment = manifest.get("figure_environment", {})
    check(
        "consolidated manifest records the figure rendering environment",
        all(
            key in environment
            for key in (
                "matplotlib",
                "numpy",
                "freetype",
                "layout_font",
                "reproducibility",
            )
        ),
    )
    points = read_csv(directory / "decision_plane_points.csv")
    sums = {}
    for r in points:
        key = (r["platform"], r["candidate"], r["intra_op_threads"], r["batch_size"])
        sums.setdefault(key, []).append(
            (
                float(r["speed_ratio_candidate_vs_own_reference"]),
                float(r["memory_ratio_candidate_vs_own_reference"]),
            )
        )
    lookup = {
        (r["platform"], r["candidate"], r["intra_op_threads"], r["batch_size"]): r
        for r in outcomes
    }
    check(
        "decision-plane points are five seeds whose means equal the outcomes",
        set(sums) == set(lookup)
        and all(len(v) == 5 for v in sums.values())
        and all(
            close(sum(x for x, _ in v) / 5, float(lookup[k]["speed_ratio_mean"]))
            and close(sum(y for _, y in v) / 5, float(lookup[k]["memory_ratio_mean"]))
            for k, v in sums.items()
        ),
    )


def verify_manifest(directory):
    manifest = load(directory / "manifest.json")
    present = {
        p.name for p in directory.iterdir() if p.name != "manifest.json" and p.is_file()
    }
    bad = [
        n
        for n, f in manifest["files"].items()
        if sha256_file(directory / n) != f["sha256"]
        or (directory / n).stat().st_size != f["bytes"]
    ]
    check(
        f"{directory.name} manifest lists every file with matching size and SHA-256",
        not bad and present == set(manifest["files"]),
        bad,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--windows-backup", required=True, type=Path)
    parser.add_argument("--windows-transfer-sha256", required=True)
    parser.add_argument("--dgx-backup", required=True, type=Path)
    parser.add_argument("--dgx-transfer-sha256", required=True)
    parser.add_argument("--historical", type=Path, default=HISTORICAL_DEFAULT)
    args = parser.parse_args(argv)
    verify_protocol()
    _, adm, root = verify_windows(
        args.windows_backup, args.windows_transfer_sha256, args.historical, RESULTS
    )
    verify_admission(root, RESULTS, adm)
    dgx = verify_dgx(args.dgx_backup, args.dgx_transfer_sha256)
    verify_dgx_publication(dgx)
    verify_manifest(RESULTS / "windows")
    verify_manifest(RESULTS / "consolidated")
    verify_consolidated(RESULTS)
    failed = [r for r in REPORT if not r["passed"]]
    print(
        json.dumps(
            {"checks": len(REPORT), "failed": len(failed), "report": REPORT}, indent=2
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
