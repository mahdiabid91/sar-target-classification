"""Rebuild synthesis tables and figures from tracked OpenSARShip records."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean, median, stdev

from matplotlib import rc_context

from sar_classification.analysis.figures import _BLUE, _GOLD, _GRAY, _GREEN, _STYLE
from sar_classification.analysis.figures import _figure as figure_grid

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
OUTPUT = RESULTS / "opensarship_scientific_synthesis"
GROUPS = (
    ("Historical CNN", "historical_TraditionalCNN", "C0", _GRAY),
    ("Historical CNN-LSTM", "historical_HybridCNNLSTM", "L0", _GRAY),
    ("Reproduced CNN", "reproduced_TraditionalCNN", "C0", _BLUE),
    ("Reproduced CNN-LSTM", "reproduced_HybridCNNLSTM", "L0", _BLUE),
    ("C2-A", "C2-A", "C2", _GREEN),
    ("C2-B", "C2-B", "C2", _GOLD),
    ("L0-A", "L0-A", "L0", _GREEN),
    ("L0-B", "L0-B", "L0", _GOLD),
)
SCORES = {
    "accuracy_pct": "Accuracy (%)",
    "macro_f1_pct": "Macro-F1 (%)",
    "balanced_accuracy_pct": "Balanced accuracy (%)",
    "test_ce": "Unweighted test CE",
}


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def historical_run(row):
    has_class_metrics = row["macro_f1"] != ""
    observations = 673 if row["architecture"] == "TraditionalCNN" else 672
    epochs = int(row["stopping_epoch"])
    checkpoint = int(row["best_epoch"])
    updates = ceil(observations / 32)
    return {
        "accuracy_pct": 100 * int(row["correct"]) / int(row["samples"]),
        "macro_f1_pct": (
            100 * mean(float(row[f"class_{i}_f1"]) for i in range(3))
            if has_class_metrics
            else None
        ),
        "balanced_accuracy_pct": (
            100 * mean(float(row[f"class_{i}_recall"]) for i in range(3))
            if has_class_metrics
            else None
        ),
        "test_ce": float(row["test_cross_entropy"])
        if row["test_cross_entropy"]
        else None,
        "fitting_partition_samples": 673,
        "distinct_processed_fitting_samples": observations,
        "training_observations_per_epoch": observations,
        "optimizer_updates_per_epoch": updates,
        "completed_epochs": epochs,
        "checkpoint_epoch": checkpoint,
        "processed_observations": observations * epochs,
        "checkpoint_processed_observations": observations * checkpoint,
        "optimizer_updates": updates * epochs,
        "checkpoint_optimizer_updates": updates * checkpoint,
        "training_seconds": float(row["training_seconds"]),
        "total_fitting_seconds": None,
    }


def corrected_scores(test):
    matrix = test["confusion_matrix"]
    supports = [sum(row) for row in matrix]
    predicted = list(map(sum, zip(*matrix, strict=True)))
    correct = [row[i] for i, row in enumerate(matrix)]
    return {
        "accuracy_pct": 100 * sum(correct) / sum(supports),
        "macro_f1_pct": 100
        * mean(
            2 * tp / (support + count)
            for tp, support, count in zip(correct, supports, predicted, strict=True)
        ),
        "balanced_accuracy_pct": 100
        * mean(tp / support for tp, support in zip(correct, supports, strict=True)),
        "test_ce": test["cross_entropy_numerator"] / test["cross_entropy_denominator"],
    }


def corrected_run(row):
    return {
        **corrected_scores(row["test"]),
        "fitting_partition_samples": row["fitting_samples"],
        "distinct_processed_fitting_samples": row["fitting_samples"],
        "training_observations_per_epoch": row["fitting_samples"],
        "optimizer_updates_per_epoch": ceil(row["fitting_samples"] / 32),
        **{
            field: row[field]
            for field in (
                "completed_epochs",
                "checkpoint_epoch",
                "processed_observations",
                "checkpoint_processed_observations",
                "optimizer_updates",
                "checkpoint_optimizer_updates",
                "training_seconds",
                "total_fitting_seconds",
            )
        },
    }


def summarize(values):
    """Require full group coverage for a statistic and distinguish zero from missing."""
    if not values or None in values:
        return dict.fromkeys(("mean", "sample_sd", "median", "sum"))
    return {
        "mean": mean(values),
        "sample_sd": stdev(values) if len(values) > 1 else None,
        "median": median(values),
        "sum": sum(values),
    }


def tables(groups, complexity):
    comparison, computation = [], []
    for label, key, candidate, _ in GROUPS:
        runs = groups[key]
        identity = {"group": label, "architecture_id": candidate, "runs": len(runs)}
        statistics = {
            field: summarize([run[field] for run in runs]) for field in runs[0]
        }
        timing = {
            field: statistics[field]["mean"]
            for field in ("training_seconds", "total_fitting_seconds")
        }
        cost = complexity[candidate]
        comparison.append(
            {
                **identity,
                **{
                    f"{field}_{stat}": statistics[field][stat]
                    for field in SCORES
                    for stat in ("mean", "sample_sd", "median")
                },
                "trainable_parameters": cost["trainable_parameters"],
                "mean_completed_epochs": statistics["completed_epochs"]["mean"],
                **{f"mean_{field}": value for field, value in timing.items()},
            }
        )
        computation.append(
            {
                **identity,
                "trainable_parameters": cost["trainable_parameters"],
                "analytical_macs_per_image": cost["macs_per_image"],
                **{
                    field: runs[0][field]
                    for field in (
                        "fitting_partition_samples",
                        "distinct_processed_fitting_samples",
                        "training_observations_per_epoch",
                        "optimizer_updates_per_epoch",
                    )
                },
                **{
                    f"{stat}_{field}": statistics[field][stat]
                    for field in (
                        "completed_epochs",
                        "checkpoint_epoch",
                        "processed_observations",
                        "checkpoint_processed_observations",
                        "optimizer_updates",
                        "checkpoint_optimizer_updates",
                        "training_seconds",
                        "total_fitting_seconds",
                    )
                    for stat in ("mean", "sample_sd", "sum")
                },
            }
        )
    return comparison, computation


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_panel(ax, groups, fields, title, *, log=False):
    labels = []
    for i, (label, key, _, color) in enumerate(GROUPS):
        runs = groups[key]
        labels.append(f"{label} (n={len(runs)})")
        for field, offset, marker, caption in fields:
            values = [run[field] for run in runs]
            stats = summarize(values)
            if stats["mean"] is None:
                ax.annotate(
                    "Unavailable",
                    (0.02, i),
                    xycoords=("axes fraction", "data"),
                    color=_GRAY,
                    va="center",
                    fontsize=8,
                )
                continue
            ax.errorbar(
                stats["mean"],
                i + offset,
                xerr=stats["sample_sd"],
                fmt=marker,
                color=color,
                capsize=3,
                markersize=5,
                markerfacecolor="none" if marker == "o" else color,
                label=caption if i == 0 else None,
            )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x")
    ax.set_title(title, loc="left")
    if log:
        ax.set_xscale("log")
    if len(fields) > 1:
        ax.legend(loc="lower right", fontsize=8, labelcolor=_GRAY)


def save_figure(figure, directory, name):
    figure.savefig(directory / f"{name}.png", dpi=180)
    figure.savefig(directory / f"{name}.svg", metadata={"Date": None})


def figures(directory, groups, complexity):
    directory.mkdir(exist_ok=True)
    with rc_context(_STYLE):
        figure, axes = figure_grid(11, 6.5, rows=2, columns=2)
        for ax, (field, title) in zip(axes.flat, SCORES.items(), strict=True):
            run_panel(ax, groups, [(field, 0, "D", None)], title)
            if field == "accuracy_pct":
                ax.axvline(100 * 105 / 169, color=_GRAY, linestyle="--", linewidth=1)
                ax.set_xlim(left=61)
                ax.text(
                    62.5,
                    0.02,
                    "Bulk Carrier baseline",
                    transform=ax.get_xaxis_transform(),
                    fontsize=8,
                    color=_GRAY,
                )
        figure.suptitle("OpenSARShip test performance · Mean ± sample SD")
        save_figure(figure, directory, "test_performance")

        figure, axes = figure_grid(10, 3.1, columns=2)
        candidates = ("C0", "L0", "C2")
        labels = ("C0 · Historical CNN", "L0 · CNN-LSTM", "C2 · Selected CNN")
        for ax, (field, scale, title) in zip(
            axes,
            (
                ("trainable_parameters", 1e6, "Trainable parameters (millions)"),
                ("macs_per_image", 1e9, "Analytical MACs/image (billions)"),
            ),
            strict=True,
        ):
            values = [complexity[candidate][field] / scale for candidate in candidates]
            bars = ax.barh(labels, values, color=[_GRAY, _BLUE, _GREEN], height=0.55)
            ax.bar_label(bars, fmt="%.2f", padding=4)
            ax.set_xlim(0, max(values) * 1.18)
            ax.invert_yaxis()
            ax.grid(axis="x")
            ax.set_title(title, loc="left")
        figure.suptitle("OpenSARShip architecture complexity")
        save_figure(figure, directory, "architecture_complexity")

        figure, axes = figure_grid(11, 4.7, columns=2)
        for ax, (field, title) in zip(
            axes,
            (
                ("optimizer_updates", "Optimizer updates per fit"),
                ("processed_observations", "Training observations per fit"),
            ),
            strict=True,
        ):
            run_panel(
                ax,
                groups,
                [
                    (field, -0.14, "D", "All completed epochs"),
                    (f"checkpoint_{field}", 0.14, "o", "Through scored checkpoint"),
                ],
                title,
                log=True,
            )
        figure.suptitle("OpenSARShip fitting effort · Mean ± sample SD · Log scale")
        save_figure(figure, directory, "fitting_effort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    requested_output = parser.parse_args().output_dir
    output = requested_output.resolve()
    if output.is_relative_to(OUTPUT.resolve()):
        parser.error("--output-dir cannot be inside the published synthesis directory")
    if requested_output.is_symlink():
        parser.error("--output-dir must be a fresh directory")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        parser.error("--output-dir must be a fresh directory")

    groups = {key: [] for _, key, _, _ in GROUPS}
    for row in read_csv(RESULTS / "opensarship_comparison/comparative_per_run.csv"):
        groups[row["group"]].append(historical_run(row))
    for row in read_json(RESULTS / "opensarship_final_fitting/per_run.json")["runs"]:
        groups[f"{row['candidate_id']}-{row['strategy']}"].append(corrected_run(row))
    complexity = read_json(
        ROOT / "docs/reference/opensarship_model_selection_complexity.json"
    )["candidates"]
    comparison, computation = tables(groups, complexity)
    write_csv(output / "unified_comparison.csv", comparison)
    write_csv(output / "computational_comparison.csv", computation)
    figures(output / "figures", groups, complexity)


if __name__ == "__main__":
    main()
