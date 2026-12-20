"""Consolidate the DGX and Windows definitive efficiency results (Task 9.2.5f).

Reads only the committed per-platform result tables under
``docs/results/opensarship_definitive_efficiency/{dgx,windows}`` and writes the
consolidated deployment-selection tables, the decision-plane data and the
figures to ``.../consolidated``. It needs no evidence archive.

Every ratio plotted or tabulated here is a within-platform, within-campaign
matched ratio that the frozen protocol defines. No quantity divides a Windows
value by a DGX value, one architecture by another, or an imported historical
record by a fresh one. The script asserts this on its own output columns.

Requires matplotlib (``pip install -e .[analysis]``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs/results/opensarship_definitive_efficiency"
OUT = RESULTS / "consolidated"
SEEDS = (57, 58, 59, 60, 61)
CANDIDATE_ORDER = ("C2-P25-W", "C2-DYN-LIN", "L0-DYN-LIN")
FORBIDDEN_COLUMN_WORDS = (
    "windows_over_dgx",
    "dgx_over_windows",
    "cross_platform",
    "c2_over_l0",
    "l0_over_c2",
    "imported_over_fresh",
    "fresh_over_imported",
)
REFERENCE = {"C2-P25-W": "C2-FP32", "C2-DYN-LIN": "C2-FP32", "L0-DYN-LIN": "L0-FP32"}
ARCHITECTURE = {"C2-P25-W": "C2", "C2-DYN-LIN": "C2", "L0-DYN-LIN": "L0"}
OPEN_NOTE = (
    "Open markers: at least one of the profile's four guards (speed, tail, "
    "end-to-end, memory) fails on the five-seed mean, including guards not plotted here."
)
L0_NOTE = (
    "L0-DYN-LIN speed ratios come from imported historical Windows timing (04ad82e). "
    "Its memory ratios come from fresh isolated Windows workers. They are two distinct "
    "campaigns and are never divided by each other."
)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, header, rows):
    for name in header:
        if any(word in name.lower() for word in FORBIDDEN_COLUMN_WORDS):
            raise SystemExit(f"forbidden cross-campaign column: {name}")
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tf(text):
    return text == "true"


# ------------------------------------------------------------------ data


def windows_points():
    """(platform, config, candidate, seed) -> {speed, memory}."""
    base = RESULTS / "windows"
    speed_rows = read_csv(base / "matched_ratios_seed_level.csv")
    memory_rows = read_csv(base / "memory_ratios_seed_level.csv")
    memory = {
        (
            r["candidate"],
            r["reference"],
            int(r["threads"]),
            int(r["batch_size"]),
            int(r["seed"]),
        ): float(r["ratio"])
        for r in memory_rows
        if r["workload"] == "W-MO"
    }
    speed = {}
    for r in speed_rows:
        if r["boundary"] != "W-MO" or r["reference"] != REFERENCE.get(r["candidate"]):
            continue
        size = int(r["batch_size"])
        column = "latency_speedup" if size == 1 else "throughput_ratio"
        speed[(r["candidate"], int(r["threads"]), size, int(r["seed"]))] = float(
            r[column]
        )
    points = []
    for candidate in CANDIDATE_ORDER:
        for threads in (1, 4):
            for size in (1, 32):
                for seed in SEEDS:
                    points.append(
                        {
                            "platform": "Windows",
                            "threads": threads,
                            "batch_size": size,
                            "architecture": ARCHITECTURE[candidate],
                            "candidate": candidate,
                            "reference": REFERENCE[candidate],
                            "seed": seed,
                            "speed_ratio": speed[(candidate, threads, size, seed)],
                            "memory_ratio": memory[
                                (candidate, REFERENCE[candidate], threads, size, seed)
                            ],
                        }
                    )
    return points


def dgx_points():
    base = RESULTS / "dgx"
    speed = {}
    for r in read_csv(base / "matched_ratios_seed_level.csv"):
        if r["boundary"] == "G-DEV":
            size = int(r["batch_size"])
            column = "latency_speedup" if size == 1 else "throughput_ratio"
            speed[(size, int(r["seed"]))] = float(r[column])
    memory = {
        (int(r["batch_size"]), int(r["seed"])): float(r["ratio"])
        for r in read_csv(base / "memory_ratios_seed_level.csv")
        if r["workload"] == "G-DEV"
    }
    return [
        {
            "platform": "DGX",
            "threads": 2,
            "batch_size": size,
            "architecture": "C2",
            "candidate": "C2-P25-W",
            "reference": "C2-FP32",
            "seed": seed,
            "speed_ratio": speed[(size, seed)],
            "memory_ratio": memory[(size, seed)],
        }
        for size in (1, 32)
        for seed in SEEDS
    ]


def guard_status():
    """Return ({key: failed guard names}, {key + (quantity,): table row}).

    Keys are (platform, candidate, profile, threads). The row is the published
    guards-and-benefits row of that platform, so means and benefit outcomes are
    quoted, never recomputed here.
    """
    status, rows = {}, {}
    for r in read_csv(RESULTS / "windows/guards_and_benefits.csv"):
        if r["profile"] == "storage":
            continue
        key = ("Windows", r["candidate"], r["profile"].split("/")[0], int(r["threads"]))
        failed = status.setdefault(key, [])
        rows[key + (r["quantity"],)] = r
        if not tf(r["guard_passed"]):
            failed.append(r["quantity"])
    for r in read_csv(RESULTS / "dgx/guards_and_benefits.csv"):
        if r["profile"] == "storage":
            continue
        key = ("DGX", r["candidate"], r["profile"], 2)
        failed = status.setdefault(key, [])
        rows[key + (r["quantity"],)] = r
        if not tf(r["guard_passed"]):
            failed.append(r["quantity"])
    return status, rows


def mean(values):
    return sum(values) / len(values)


# ------------------------------------------------------------------ tables


def selection_table():
    rows = []
    config = {
        "single_image": "B = 1",
        "batch_throughput": "B = 32",
        "storage": "artifact bytes",
    }
    for r in read_csv(RESULTS / "windows/selection_decisions.csv"):
        profile = r["profile"].split("/")[0]
        threads = r["threads"]
        label = (
            "all runtime profiles"
            if profile == "storage"
            else f"{config[profile]}, {threads} intra-op thread{'s' if threads != '1' else ''}"
        )
        rows.append(
            [
                "Windows x86-64 CPU",
                r["architecture"],
                profile,
                label,
                r["reference"],
                r["candidates"].replace(",", " "),
                r["selected"],
                "no" if r["selected"] == r["reference"] else "yes",
                r["reasons"],
                r["evidence_campaigns"],
            ]
        )
    for r in read_csv(RESULTS / "dgx/selection_decisions.csv"):
        profile = r["profile"]
        label = (
            "all runtime profiles"
            if profile == "storage"
            else f"{config[profile]}, 2 intra-op threads"
        )
        candidates = "" if r["candidate"].startswith("(none") else r["candidate"]
        rows.append(
            [
                "DGX Spark CUDA (GB10)",
                r["architecture"],
                profile,
                label,
                r["reference"],
                candidates,
                r["selected"],
                "no" if r["selected"] == r["reference"] else "yes",
                r["reasons"],
                "fresh DGX campaign"
                + (
                    " (descriptive; FP32 by construction)"
                    if r["architecture"] == "L0"
                    else ""
                ),
            ]
        )
    write_csv(
        OUT / "deployment_selections.csv",
        [
            "platform",
            "architecture",
            "profile",
            "configuration",
            "reference",
            "candidates_evaluated",
            "selected",
            "candidate_selected",
            "recorded_reason",
            "evidence_campaigns",
        ],
        rows,
    )
    return rows


def candidate_outcomes(windows, dgx, status, table):
    rows = []
    for points in (windows, dgx):
        keys = sorted(
            {
                (p["platform"], p["candidate"], p["threads"], p["batch_size"])
                for p in points
            },
            key=lambda k: (k[0] != "Windows", CANDIDATE_ORDER.index(k[1]), k[2], k[3]),
        )
        for platform, candidate, threads, size in keys:
            sel = [
                p
                for p in points
                if (p["platform"], p["candidate"], p["threads"], p["batch_size"])
                == (platform, candidate, threads, size)
            ]
            profile = "single_image" if size == 1 else "batch_throughput"
            failed = status[(platform, candidate, profile, threads)]
            speed = [p["speed_ratio"] for p in sel]
            memory = [p["memory_ratio"] for p in sel]
            key = (platform, candidate, profile, threads)
            speed_row, memory_row = table[key + ("speed",)], table[key + ("memory",)]
            rows.append(
                [
                    platform,
                    ARCHITECTURE[candidate],
                    candidate,
                    REFERENCE[candidate],
                    profile,
                    threads,
                    size,
                    speed_row["five_seed_mean"],
                    repr(min(speed)),
                    repr(max(speed)),
                    memory_row["five_seed_mean"],
                    repr(min(memory)),
                    repr(max(memory)),
                    "all four" if not failed else "fails " + "+".join(failed),
                    speed_row["benefit_passed"],
                    memory_row["benefit_passed"],
                ]
            )
    write_csv(
        OUT / "candidate_outcomes.csv",
        [
            "platform",
            "architecture",
            "candidate",
            "reference",
            "profile",
            "intra_op_threads",
            "batch_size",
            "speed_ratio_mean",
            "speed_ratio_seed_min",
            "speed_ratio_seed_max",
            "memory_ratio_mean",
            "memory_ratio_seed_min",
            "memory_ratio_seed_max",
            "guards",
            "meaningful_speed_benefit",
            "meaningful_memory_benefit",
        ],
        rows,
    )
    return rows


ABSOLUTE_MODELS = ("C2-FP32", "C2-P25-W", "L0-FP32")
ABSOLUTE_HEADER = [
    "platform",
    "configuration",
    "boundary",
    "model",
    "batch_size",
    "timing_campaign",
    "median_batch_latency_ms_mean",
    "median_batch_latency_ms_sample_sd",
    "p95_batch_latency_ms_mean",
    "p95_batch_latency_ms_sample_sd",
    "throughput_images_per_second_mean",
    "throughput_images_per_second_sample_sd",
]


def absolute_timing_table():
    """Descriptive absolute pure-inference timing of the variants both platforms ran.

    Values are copied from the platform tables. Latency is per batch, in
    milliseconds. Throughput is images per second. The table is side by side
    only: it forms no ratio, difference, ranking or preference.
    """
    out = []

    def row(platform, configuration, source, campaign_of):
        out.append(
            [
                platform,
                configuration,
                source["boundary"],
                source["model"],
                source["batch_size"],
                campaign_of(source),
                source["median_ms_mean"],
                source["median_ms_sample_sd"],
                source["p95_ms_mean"],
                source["p95_ms_sample_sd"],
                source["images_per_second_mean"],
                source["images_per_second_sample_sd"],
            ]
        )

    windows = {
        (r["model"], r["boundary"], r["threads"], r["batch_size"]): r
        for r in read_csv(RESULTS / "windows/timing_absolute.csv")
    }
    for threads in ("1", "4"):
        for model in ABSOLUTE_MODELS:
            for size in ("1", "32"):
                source = windows[(model, "W-MO", threads, size)]
                label = f"{threads} intra-op thread{'s' if threads != '1' else ''}"
                row(
                    "Windows x86-64 CPU",
                    f"{label}, 1 inter-op thread, CPU affinity 0/2/4/6",
                    source,
                    lambda r: (
                        "imported historical schema-3 Windows L0 pairs (04ad82e, benchmark.json 5b29ccb5)"
                        if r["model"].startswith("L0")
                        else "fresh Windows campaign"
                    ),
                )
    dgx = {
        (r["model"], r["boundary"], r["batch_size"]): r
        for r in read_csv(RESULTS / "dgx/timing_absolute.csv")
    }
    for model in ABSOLUTE_MODELS:
        for size in ("1", "32"):
            row(
                "DGX Spark CUDA (GB10)",
                "cuda:0, device-resident batch, 2 intra-op threads",
                dgx[(model, "G-DEV", size)],
                lambda r: "fresh DGX campaign",
            )
    return out


def decision_plane_points(windows, dgx):
    rows = [
        [
            p["platform"],
            p["threads"],
            p["batch_size"],
            p["architecture"],
            p["candidate"],
            p["reference"],
            p["seed"],
            repr(p["speed_ratio"]),
            repr(p["memory_ratio"]),
        ]
        for p in windows + dgx
    ]
    write_csv(
        OUT / "decision_plane_points.csv",
        [
            "platform",
            "intra_op_threads",
            "batch_size",
            "architecture",
            "candidate",
            "reference",
            "seed",
            "speed_ratio_candidate_vs_own_reference",
            "memory_ratio_candidate_vs_own_reference",
        ],
        rows,
    )


# ------------------------------------------------------------------ figures

INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STYLE = {
    "C2-P25-W": (BLUE, "o"),
    "C2-DYN-LIN": (ORANGE, "s"),
    "L0-DYN-LIN": (AQUA, "^"),
}


def figure_setup():
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "sar-definitive-efficiency",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
        }
    )
    return plt


def figure_environment():
    """Rendering environment of the SVG files, recorded in the manifest."""
    import platform

    import matplotlib
    import numpy
    from matplotlib import font_manager, ft2font

    font = Path(font_manager.findfont("DejaVu Sans", fallback_to_default=False))
    return {
        "matplotlib": matplotlib.__version__,
        "numpy": numpy.__version__,
        "freetype": ft2font.__freetype_version__,
        "freetype_build": getattr(ft2font, "__freetype_build_type__", "unknown"),
        "python": platform.python_version(),
        "operating_system": platform.system(),
        "svg_text": "svg.fonttype none: text stays text and glyphs are drawn by the viewer",
        "layout_font": {
            "family": "DejaVu Sans",
            "file": font.name,
            "sha256": sha256_file(font),
            "matplotlib_bundled": "mpl-data" in font.as_posix(),
        },
        "reproducibility": (
            "Byte-identical regeneration was observed only in this environment. "
            "A different Matplotlib, FreeType or font changes text extents and "
            "therefore the tight bounding box and the file bytes, while the plotted "
            "values come from the committed tables and do not change."
        ),
    }


def save(fig, name):
    path = OUT / "figures" / name
    path.parent.mkdir(exist_ok=True)
    buffer = io.StringIO()
    fig.savefig(
        buffer,
        format="svg",
        metadata={"Date": None, "Creator": None},
        bbox_inches="tight",
    )
    # Bytes with LF line endings so the recorded hash survives any checkout.
    path.write_bytes(buffer.getvalue().replace("\r\n", "\n").encode("utf-8"))
    return path


def figure_decision_plane(windows, dgx, status):
    from matplotlib.lines import Line2D

    plt = figure_setup()
    import numpy as np  # noqa: F401 - matplotlib dependency, kept explicit for log ticks

    panels = [
        ("Windows", 1, 1, "Windows CPU · 1 thread · B = 1"),
        ("Windows", 4, 1, "Windows CPU · 4 threads · B = 1"),
        ("DGX", 2, 1, "DGX GPU · B = 1"),
        ("Windows", 1, 32, "Windows CPU · 1 thread · B = 32"),
        ("Windows", 4, 32, "Windows CPU · 4 threads · B = 32"),
        ("DGX", 2, 32, "DGX GPU · B = 32"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.4), sharex=True, sharey=True)
    xlim, ylim = (0.88, 1.75), (0.6, 3.3)
    for ax, (platform, threads, size, title) in zip(axes.flat, panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        # Region in which the plotted five-seed MEAN speed and memory ratios meet
        # the benefit criteria: speed >= 11/10 with memory <= 11/10, or memory
        # <= 9/10 with speed >= 19/20. It does not test eligibility, the tail
        # and end-to-end guards, or the per-seed benefit conditions.
        ax.fill(
            [1.1, xlim[1], xlim[1], 1.1],
            [ylim[0], ylim[0], 1.1, 1.1],
            color=AQUA,
            alpha=0.10,
            lw=0,
        )
        ax.fill(
            [0.95, 1.1, 1.1, 0.95],
            [ylim[0], ylim[0], 0.9, 0.9],
            color=AQUA,
            alpha=0.10,
            lw=0,
        )
        for x in (0.95, 1.1):
            ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        for y in (0.9, 1.1):
            ax.axhline(y, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.axvline(1.0, color=GRID, lw=0.8, zorder=0)
        ax.axhline(1.0, color=GRID, lw=0.8, zorder=0)
        ax.set_title(title, fontsize=9.5, loc="left", fontweight="bold")
        ax.set_xticks([0.9, 1.0, 1.1, 1.25, 1.5])
        ax.set_xticklabels(["0.90", "1.00", "1.10", "1.25", "1.50"])
        ax.set_yticks([0.6, 0.9, 1.1, 1.5, 2.0, 3.0])
        ax.set_yticklabels(["0.60", "0.90", "1.10", "1.50", "2.00", "3.00"])
        ax.minorticks_off()
        ax.grid(False)
        profile = "single_image" if size == 1 else "batch_throughput"
        notes = []
        for candidate in CANDIDATE_ORDER:
            sel = [
                p
                for p in (windows + dgx)
                if (p["platform"], p["threads"], p["batch_size"], p["candidate"])
                == (platform, threads, size, candidate)
            ]
            if not sel:
                continue
            color, marker = STYLE[candidate]
            failed = status[(platform, candidate, profile, threads)]
            xs = [p["speed_ratio"] for p in sel]
            ys = [p["memory_ratio"] for p in sel]
            ax.scatter(
                xs, ys, s=22, marker=marker, color=color, alpha=0.55, lw=0, zorder=3
            )
            ax.scatter(
                [mean(xs)],
                [mean(ys)],
                s=88,
                marker=marker,
                facecolor="white" if failed else color,
                edgecolor=color,
                linewidth=1.8,
                zorder=4,
            )
            if failed:
                notes.append(f"{candidate}: fails {' + '.join(failed)} guard")
        for i, note in enumerate(notes):
            ax.text(
                0.97,
                0.97 - 0.07 * i,
                note,
                transform=ax.transAxes,
                fontsize=7.8,
                ha="right",
                va="top",
                color=INK,
            )
    handles = [
        Line2D(
            [], [], marker=STYLE[c][1], color=STYLE[c][0], ls="", markersize=8, label=c
        )
        for c in CANDIDATE_ORDER
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=MUTED,
            color=MUTED,
            ls="",
            markersize=8,
            label="open: a guard fails (five-seed mean)",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        ncol=4,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(1.0, 0.965),
    )
    fig.supxlabel(
        "Matched speed ratio, candidate over its own FP32 reference (higher is faster)",
        fontsize=9,
    )
    fig.supylabel(
        "Peak memory ratio, candidate over its own reference (lower is smaller)",
        fontsize=9,
    )
    fig.suptitle(
        "Deployment decision plane: five seeds per candidate, each against its own platform's FP32 reference",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.0,
    )
    fig.text(
        0.01,
        -0.035,
        "Small markers: seeds. Large markers: five-seed means. Dashed lines: speed guard 0.95 and benefit 1.10, memory benefit 0.90 and guard 1.10.\n"
        "Green shading: the plotted five-seed mean speed and memory ratios meet the benefit criteria (speed >= 1.10 with memory <= 1.10,\n"
        "or memory <= 0.90 with speed >= 0.95). Eligibility, tail and end-to-end guards and per-seed benefit conditions are evaluated separately.\n"
        "Open markers: at least one of the profile's four guards (speed, tail, end-to-end, memory) fails on the five-seed mean,\n"
        "including guards not plotted here. Speed: matched median-latency speedup (B = 1) or throughput ratio (B = 32) of pure inference.\n"
        "Memory: observation-phase peak working set (Windows) or peak allocated bytes (DGX). Tail and end-to-end guards are tabulated, not plotted.\n"
        "No ratio is formed between platforms. L0-DYN-LIN speed is imported historical Windows timing, its memory is fresh isolated workers:\n"
        "two distinct campaigns, never divided.",
        fontsize=7.6,
        color=MUTED,
        ha="left",
        va="top",
    )
    fig.tight_layout(rect=(0.01, 0, 1, 0.93))
    return save(fig, "deployment_decision_plane.svg")


def figure_dots(windows, key, name, title, xlabel, thresholds, xlim, status, footnote):
    plt = figure_setup()
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.9), sharex=True)
    for ax, (threads, size) in zip(axes.flat, [(1, 1), (4, 1), (1, 32), (4, 32)]):
        profile = "single_image" if size == 1 else "batch_throughput"
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, 2.7)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(CANDIDATE_ORDER)
        ax.invert_yaxis()
        ax.set_title(
            f"{threads} thread{'s' if threads > 1 else ''} · B = {size}",
            loc="left",
            fontsize=9.5,
            fontweight="bold",
        )
        for value, style, label in thresholds:
            ax.axvline(value, color=MUTED, lw=0.8, ls=style)
        ax.axvline(1.0, color=GRID, lw=0.8, zorder=0)
        for row, candidate in enumerate(CANDIDATE_ORDER):
            sel = [
                p
                for p in windows
                if (p["threads"], p["batch_size"], p["candidate"])
                == (threads, size, candidate)
            ]
            color, marker = STYLE[candidate]
            failed = status[("Windows", candidate, profile, threads)]
            values = [p[key] for p in sel]
            ax.scatter(
                values,
                [row] * len(values),
                s=26,
                marker=marker,
                color=color,
                alpha=0.6,
                lw=0,
                zorder=3,
            )
            ax.scatter(
                [mean(values)],
                [row],
                s=95,
                marker=marker,
                facecolor="white" if failed else color,
                edgecolor=color,
                linewidth=1.8,
                zorder=4,
            )
            ax.annotate(
                f"{mean(values):.3f}",
                (mean(values), row),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                fontsize=7.6,
                color=INK,
            )
        ax.grid(False)
    fig.supxlabel(xlabel, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.0)
    fig.text(
        0.01, -0.01, footnote, fontsize=7.6, color=MUTED, ha="left", va="top", wrap=True
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save(fig, name)


def main():
    OUT.mkdir(exist_ok=True)
    windows, dgx = windows_points(), dgx_points()
    status, table = guard_status()
    selections = selection_table()
    outcomes = candidate_outcomes(windows, dgx, status, table)
    decision_plane_points(windows, dgx)
    write_csv(
        OUT / "absolute_timing_descriptive.csv",
        ABSOLUTE_HEADER,
        absolute_timing_table(),
    )
    figures = [
        figure_decision_plane(windows, dgx, status),
        figure_dots(
            windows,
            "speed_ratio",
            "windows_matched_speed.svg",
            "Windows: matched pure-inference speed ratio against the FP32 reference",
            "Speed ratio, candidate over reference (B = 1 latency speedup, B = 32 throughput ratio)",
            [(0.95, (0, (4, 3)), "guard"), (1.1, (0, (4, 3)), "benefit")],
            (0.9, 1.7),
            status,
            "Small markers: seeds. Large: five-seed means. "
            + OPEN_NOTE
            + " Dashed lines: guard 0.95 and benefit 1.10.\n"
            "C2 candidates come from fresh triplet blocks. " + L0_NOTE,
        ),
        figure_dots(
            windows,
            "memory_ratio",
            "windows_memory_ratios.svg",
            "Windows: observation-phase peak working-set ratio against the FP32 reference",
            "Memory ratio, candidate over reference (lower is smaller)",
            [(0.9, (0, (4, 3)), "benefit"), (1.1, (0, (4, 3)), "guard")],
            (0.85, 1.15),
            status,
            "Small markers: seeds, from fresh isolated memory workers (one per model, seed, workload, thread count and batch size). Large: five-seed means. "
            + OPEN_NOTE
            + "\n"
            "Dashed lines: benefit 0.90 and guard 1.10. L0 memory is fresh; its timing is imported (separate campaigns).",
        ),
    ]
    manifest = {
        "description": (
            "Consolidated deployment selections and figure data derived only from the committed "
            "per-platform result tables. Every ratio is a within-platform, within-campaign matched "
            "ratio. No ratio is formed across platforms, architectures or campaigns."
        ),
        "task": "9.2.5f",
        "sources": {
            "dgx_manifest_sha256": sha256_file(RESULTS / "dgx/manifest.json"),
            "windows_manifest_sha256": sha256_file(RESULTS / "windows/manifest.json"),
        },
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(OUT.iterdir())
            if p.is_file() and p.name != "manifest.json"
        },
        "figures": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(figures)
        },
        "figure_environment": figure_environment(),
    }
    with open(OUT / "manifest.json", "w", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "selections": len(selections),
                "outcomes": len(outcomes),
                "figures": [p.name for p in figures],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
