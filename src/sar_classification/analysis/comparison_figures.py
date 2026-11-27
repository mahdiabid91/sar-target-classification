"""Render comparative PNG and SVG figures on a headless canvas."""

from itertools import groupby

from matplotlib import rc_context
from matplotlib.ticker import PercentFormatter, ScalarFormatter

from .figures import _LOSS_LINEAR_THRESHOLD, _STYLE, _figure
from .statistics import SHORT_RUN_EPOCHS

_PALETTE = {
    "historical_TraditionalCNN": ("Historical CNN", "#5594ae", "o"),
    "reproduced_TraditionalCNN": ("Reproduced CNN", "#125675", "o"),
    "historical_HybridCNNLSTM": ("Historical CNN-LSTM", "#c88043", "s"),
    "reproduced_HybridCNNLSTM": ("Reproduced CNN-LSTM", "#904327", "s"),
}


def _observations(ax, x, values, color, marker, *, width=0.36):
    for value, repeated in groupby(sorted(values)):
        count = len(list(repeated))
        step = min(width / 4, width / max(1, count - 1))
        xs = [x + step * (i - (count - 1) / 2) for i in range(count)]
        ax.scatter(
            xs,
            [value] * count,
            s=28,
            color=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )


def _distribution(groups, metric, title, ylabel):
    fig, ax = _figure(8.0, 4.0)
    values = [[row[metric] for row in group["rows"]] for group in groups.values()]
    boxes = ax.boxplot(values, widths=0.5, showfliers=False, patch_artist=True)
    for x, (key, series, box, line) in enumerate(
        zip(groups, values, boxes["boxes"], boxes["medians"], strict=True), 1
    ):
        _, color, marker = _PALETTE[key]
        box.set(facecolor="none", edgecolor=color)
        line.set(color=color, linewidth=2)
        _observations(ax, x, series, color, marker)
    ax.set_xticks(
        range(1, len(groups) + 1),
        [_PALETTE[key][0].replace(" ", "\n", 1) for key in groups],
    )
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="y")
    if metric == "accuracy_pct":
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    else:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.axhline(
            SHORT_RUN_EPOCHS, color="#63707b", ls=":", label="300-epoch threshold"
        )
        ax.legend(loc="lower left")
    return fig


def _efficiency(stats):
    fig, axes = _figure(11, 4.2, columns=2)
    groups = stats["groups"]
    left, right = axes
    left.bar(
        range(len(groups)),
        [group["efficiency"]["total_training_seconds"] for group in groups.values()],
        color=[_PALETTE[key][1] for key in groups],
    )
    left.set_xticks(
        range(len(groups)), [_PALETTE[key][0].replace(" ", "\n", 1) for key in groups]
    )
    left.set(title="Total training time", ylabel="Training time (seconds)")
    left.grid(axis="y")
    for offset, (category, ratios) in zip(
        (-0.18, 0.18), stats["architecture_efficiency"].items(), strict=True
    ):
        bars = right.bar(
            [i + offset for i in range(3)],
            [
                ratios[f"cnn_to_hybrid_{metric}_ratio"]
                for metric in (
                    "epoch_count",
                    "pooled_seconds_per_epoch",
                    "total_duration",
                )
            ],
            width=0.32,
            color="#90a0ae" if category == "historical" else "#35485c",
            label=category.title(),
        )
        right.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    right.set_xticks(
        range(3), ["Epoch count", "Pooled time\nper epoch", "Total\nduration"]
    )
    right.set(
        title="Speedup = epoch ratio × per-epoch ratio", ylabel="CNN / CNN-LSTM ratio"
    )
    right.margins(y=0.18)
    right.axhline(1, color="#63707b", ls=":", lw=1)
    right.legend()
    right.grid(axis="y")
    return fig


def _confusion(representatives, classes):
    fig, axes = _figure(9, 7.7, rows=2, columns=2)
    fig.suptitle("Representative confusion matrices", fontweight="bold")
    positions = range(len(classes))
    for ax, (key, rep) in zip(axes.flat, representatives.items(), strict=True):
        normalized = rep["confusion_row_normalized"]
        im = ax.imshow(
            normalized, cmap="Blues", vmin=0, vmax=1, interpolation="nearest"
        )
        for i, row in enumerate(normalized):
            for j, value in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{rep['confusion_matrix'][i][j]}\n{value:.1%}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if value > 0.58 else "#20303c",
                )
        label, color, _ = _PALETTE[key]
        identifier = "run" if rep["provenance_category"] == "historical" else "seed"
        ax.set_title(f"{label}, {identifier} {rep['run_identifier']}", color=color)
        ax.set_xticks(positions, classes, rotation=20, ha="right")
        ax.set_yticks(positions, classes)
    fig.supxlabel("Predicted class")
    fig.supylabel("True class")
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.72,
        label="Within true class",
        format=PercentFormatter(xmax=1),
    )
    return fig


def _per_class(groups, stats):
    fig, axes = _figure(10, 4.0, columns=2)
    labels = stats["class_order"]
    for ax, metric, title in zip(
        axes, ("f1", "recall"), ("Class F1", "Class recall"), strict=True
    ):
        for offset, (key, group) in zip(
            (-0.16, 0.16),
            (
                (key, group)
                for key, group in groups.items()
                if group["provenance_category"] == "reproduced"
            ),
            strict=True,
        ):
            name, color, marker = _PALETTE[key]
            for x, label in enumerate(labels):
                observations = [
                    row["per_class"][label][metric] for row in group["rows"]
                ]
                _observations(ax, x + offset, observations, color, marker, width=0.24)
            ax.scatter([], [], color=color, marker=marker, label=name)
        ax.set_xticks(
            range(len(labels)),
            [f"{label}\n(n={stats['test_class_support'][label]})" for label in labels],
        )
        ax.set(title=title, ylabel="Proportion", ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y")
    axes[0].legend(loc="lower center", fontsize=8)
    return fig


def _scatter(groups, x, y, title, xlabel, ylabel):
    fig, ax = _figure(7.5, 4.4)
    for key, group in groups.items():
        points = [
            (row[x], row[y])
            for row in group["rows"]
            if row[x] is not None and row[y] is not None
        ]
        if points:
            xs, ys = zip(*points, strict=True)
            label, color, marker = _PALETTE[key]
            ax.scatter(
                xs,
                ys,
                color=color,
                marker=marker,
                label=label,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.6,
            )
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if x == "best_training_loss":
        ax.set_xscale("symlog", linthresh=_LOSS_LINEAR_THRESHOLD)
        ax.set_xlim(left=-_LOSS_LINEAR_THRESHOLD / 8)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    else:
        ax.axvline(
            SHORT_RUN_EPOCHS, color="#63707b", ls=":", label="300-epoch threshold"
        )
    ax.grid(axis="y")
    ax.legend(fontsize=8)
    return fig


def generate_figures(directory, groups, stats, representatives):
    directory.mkdir()
    with rc_context(_STYLE):
        figures = {
            "accuracy_distribution": _distribution(
                groups,
                "accuracy_pct",
                "Held-out accuracy by group",
                "Test accuracy (%)",
            ),
            "stopping_epochs": _distribution(
                groups,
                "stopping_epoch",
                "Completed training epochs by group",
                "Completed epochs (log scale)",
            ),
            "computational_efficiency": _efficiency(stats),
            "representative_confusion": _confusion(
                representatives["groups"], stats["class_order"]
            ),
            "reproduced_class_f1_recall": _per_class(groups, stats),
            "training_loss_vs_test_accuracy": _scatter(
                groups,
                "best_training_loss",
                "accuracy_pct",
                "Minimum training loss and held-out accuracy",
                "Minimum training CE (symmetric log scale)",
                "Test accuracy (%)",
            ),
            "test_cross_entropy_vs_stopping_epoch": _scatter(
                groups,
                "stopping_epoch",
                "test_cross_entropy",
                "Reproduced test loss and stopping epoch",
                "Completed epochs",
                "Test cross-entropy",
            ),
        }
        for name, figure in figures.items():
            figure.savefig(directory / f"{name}.png", dpi=220)
            figure.savefig(directory / f"{name}.svg", metadata={"Date": None})
            figure.clear()
