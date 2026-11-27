"""Publication figures rendered directly on a non-interactive Matplotlib canvas."""

from itertools import groupby
from statistics import median

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .statistics import CLASS_METRICS, SHORT_RUN_EPOCHS

_BLUE = "#246683"
_GOLD = "#a45d27"
_GRAY = "#63707b"
_DARK = "#20303c"
_GREEN = "#32765d"
_LOSS_LINEAR_THRESHOLD = 1e-9
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelcolor": _DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#acb7be",
    "axes.axisbelow": True,
    "text.color": _DARK,
    "xtick.color": _DARK,
    "ytick.color": _DARK,
    "grid.color": "#dbe2e8",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "sar-classification",
}


def _figure(width, height, *, rows=1, columns=1, sharex=False):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.subplots(rows, columns, sharex=sharex)


def _group_color(run):
    return _GOLD if run.stopping_epoch < SHORT_RUN_EPOCHS else _BLUE


def _group_legend(ax, runs, marker=None):
    groups = (
        (
            _GOLD,
            f"< {SHORT_RUN_EPOCHS} epochs",
            sum(run.stopping_epoch < SHORT_RUN_EPOCHS for run in runs),
        ),
        (
            _BLUE,
            f"≥ {SHORT_RUN_EPOCHS} epochs",
            sum(run.stopping_epoch >= SHORT_RUN_EPOCHS for run in runs),
        ),
    )
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                ls="none" if marker else "-",
                label=f"{name} (n={n})",
            )
            for color, name, n in groups
            if n
        ]
    )


def _distribution(historical, reproduced, title, ylabel, *, percent=False):
    figure, ax = _figure(5.3, 3.8)
    observations = [historical, reproduced]
    boxes = ax.boxplot(
        observations,
        widths=0.48,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": _DARK, "linewidth": 1.6},
        whiskerprops={"color": _GRAY},
        capprops={"color": _GRAY},
    )
    for index, (box, values, color, fill) in enumerate(
        zip(
            boxes["boxes"],
            observations,
            (_GRAY, _BLUE),
            ("#ecf0f2", "#deedf4"),
            strict=True,
        ),
        1,
    ):
        box.set(facecolor=fill, edgecolor=color)
        for value, tied in groupby(sorted(values)):
            count = len(list(tied))
            step = min(0.09, 0.36 / max(1, count - 1))
            positions = [index + step * (i - (count - 1) / 2) for i in range(count)]
            ax.scatter(
                positions,
                [value] * count,
                s=22,
                color=color,
                edgecolors="white",
                linewidths=0.55,
                zorder=3,
            )
    ax.set(title=title, ylabel=ylabel)
    ax.set_xticks(
        [1, 2],
        [f"Historical (n={len(historical)})", f"Reproduced (n={len(reproduced)})"],
    )
    ax.grid(axis="y")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    return figure


def _accuracy_by_seed(runs, historical_median, selected):
    figure, ax = _figure(7.3, 3.6)
    positions = range(len(runs))
    ax.plot(
        positions,
        [run.accuracy_pct for run in runs],
        marker="o",
        linestyle="none",
        color=_BLUE,
        label="Reproduced run",
    )
    ax.axhline(
        historical_median,
        color=_GOLD,
        ls="--",
        lw=1.3,
        label=f"Historical median ({historical_median:.2f}%)",
    )
    ax.scatter(
        runs.index(selected),
        selected.accuracy_pct,
        s=112,
        facecolors="none",
        edgecolors=_DARK,
        linewidths=1.2,
        label=f"Representative (seed {selected.seed})",
        zorder=3,
    )
    ax.set_xticks(positions, [str(run.seed) for run in runs])
    figure.suptitle("Reproduced test accuracy by seed", fontweight="bold")
    ax.set(xlabel="Seed", ylabel="Test accuracy (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    return figure


def _loss_axis(ax):
    # A linear region next to zero preserves exactly zero and positive near-zero losses.
    ax.set_yscale("symlog", linthresh=_LOSS_LINEAR_THRESHOLD)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Training cross-entropy")


def _training_loss(runs):
    figure, ax = _figure(7.1, 4.1)
    for run in runs:
        ax.plot(
            range(1, run.stopping_epoch + 1),
            [loss for loss, _ in run.history],
            color=_group_color(run),
            lw=0.95,
            alpha=0.68,
        )
    _loss_axis(ax)
    ax.set(title="Training loss across reproduced runs", xlabel="Epoch")
    ax.grid(axis="y")
    _group_legend(ax, runs)
    return figure


def _representative_curves(run):
    figure, (loss_ax, accuracy_ax) = _figure(7.1, 5.4, rows=2, sharex=True)
    epochs = range(1, run.stopping_epoch + 1)
    for ax, series in zip(
        (loss_ax, accuracy_ax), zip(*run.history, strict=True), strict=True
    ):
        ax.plot(epochs, series, color=_BLUE, lw=1.05)
        ax.axvline(
            run.best_epoch,
            ls="--",
            color=_GOLD,
            lw=1.25,
            label=f"Selected checkpoint (epoch {run.best_epoch})",
        )
        ax.axvline(
            run.stopping_epoch,
            ls=":",
            color=_DARK,
            lw=1.35,
            label=f"Stopping epoch ({run.stopping_epoch})",
        )
        ax.scatter(
            [run.best_epoch, run.stopping_epoch],
            [series[run.best_epoch - 1], series[-1]],
            s=25,
            c=[_GOLD, _DARK],
            zorder=3,
        )
        ax.grid(axis="y")
    _loss_axis(loss_ax)
    loss_ax.set_title(f"Representative training history · seed {run.seed}")
    loss_ax.legend(loc="upper center")
    accuracy_ax.set(xlabel="Epoch", ylabel="Training accuracy (%)", ylim=(0, 103))
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    return figure


def _confusion(run, classes):
    figure, axes = _figure(8.0, 4.0, columns=2)
    figure.suptitle(
        f"Representative test confusion · seed {run.seed}", fontweight="bold"
    )
    counts = run.confusion_matrix
    percentages = [[100 * count / sum(row) for count in row] for row in counts]
    for ax, matrix, title, limit, fmt in zip(
        axes,
        (counts, percentages),
        ("Counts", "Within true class (%)"),
        (max(map(max, counts)), 100),
        ("d", ".1f"),
        strict=True,
    ):
        edges = [i - 0.5 for i in range(len(classes) + 1)]
        ax.pcolormesh(edges, edges, matrix, cmap="Blues", vmin=0, vmax=limit)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{value:{fmt}}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.56 * limit else _DARK,
                )
        ax.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set(title=title, xlabel="Predicted class")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("True class")
    return figure


def _class_metrics(summary):
    figure, ax = _figure(7.2, 3.9)
    classes = summary["class_order"]
    width = 0.22
    for i, (key, color) in enumerate(
        zip(CLASS_METRICS, (_BLUE, _GOLD, _GREEN), strict=True)
    ):
        means = [summary["per_class"][label][key]["mean"] for label in classes]
        defined = [
            (j + (i - 1) * width, value)
            for j, value in enumerate(means)
            if value is not None
        ]
        if defined:
            x, y = zip(*defined, strict=True)
            ax.bar(x, y, width, color=color, label="F1" if key == "f1" else key.title())
    ax.set_xticks(
        range(len(classes)),
        [f"{name}\n(n={summary['per_class'][name]['support']})" for name in classes],
    )
    ax.set(
        title=f"Mean class metrics across {summary['experiments']} reproduced runs",
        ylabel="Mean score (proportion)",
        ylim=(0, 1),
    )
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="upper center")
    return figure


def _loss_vs_epochs(runs):
    figure, ax = _figure(6.3, 3.9)
    for run in runs:
        ax.scatter(
            run.stopping_epoch,
            run.test_cross_entropy,
            color=_group_color(run),
            s=37,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
    ax.axvline(SHORT_RUN_EPOCHS, color=_GRAY, ls=":", lw=1.2)
    ax.set(
        xlabel="Stopping epoch",
        ylabel="Test cross-entropy",
        title="Test loss by stopping epoch",
        xlim=(0, max(SHORT_RUN_EPOCHS, *(run.stopping_epoch for run in runs)) * 1.05),
        ylim=(0, None),
    )
    ax.grid(axis="y")
    _group_legend(ax, runs, marker="o")
    return figure


def generate_figures(directory, runs, historical, selected, summary):
    directory.mkdir()
    accuracy = [row["accuracy_pct"] for row in historical]
    with rc_context(_STYLE):
        figures = {
            "accuracy_distribution": _distribution(
                accuracy,
                [run.accuracy_pct for run in runs],
                "Test accuracy by campaign",
                "Test accuracy (%)",
                percent=True,
            ),
            "accuracy_by_seed": _accuracy_by_seed(runs, median(accuracy), selected),
            "stopping_epochs": _distribution(
                [row["stopping_epoch"] for row in historical],
                [run.stopping_epoch for run in runs],
                "Stopping epochs by campaign",
                "Stopping epoch",
            ),
            "training_loss": _training_loss(runs),
            "representative_training": _representative_curves(selected),
            "representative_confusion": _confusion(selected, summary["class_order"]),
            "class_metrics": _class_metrics(summary),
            "test_loss_vs_stopping_epoch": _loss_vs_epochs(runs),
        }
        for name, figure in figures.items():
            architecture = summary["architecture"]
            heading = figure.get_suptitle()
            title = f"{architecture} · {heading or figure.axes[0].get_title()}"
            figure.suptitle(title if heading else architecture, fontweight="bold")
            figure.savefig(
                directory / f"{name}.png", dpi=220, metadata={"Title": title}
            )
            figure.savefig(
                directory / f"{name}.svg", metadata={"Title": title, "Date": None}
            )
            figure.clear()
