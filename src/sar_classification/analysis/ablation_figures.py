"""Headless scientific figures for the matched OpenSARShip ablation study."""

from matplotlib import rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .ablation_provenance import ARMS, SEEDS
from .ablation_results import PERFORMANCE_DISPLAY
from .figures import _BLUE, _DARK, _GOLD, _GRAY, _GREEN, _STYLE, _figure

_CLASS_LABELS = ("Cargo", "Bulk Carrier", "Container Ship")
_CLASS_SLUGS = ("cargo", "bulk_carrier", "container_ship")
_METRIC_COLORS = {"Precision": _BLUE, "Recall": _GOLD, "F1": _GREEN}
_SEED_MARKERS = ("o", "^", "s")
_OFFSETS = (-0.10, 0, 0.10)
_ARM_COLORS = dict(zip("HSIBVW", (_BLUE, _GREEN, _GRAY, _GOLD, "#785a99", "#b04b57")))


def _observations(ax, position, record, color, scale=1, *, horizontal=False, sd=True):
    for i, seed in enumerate(SEEDS):
        value = record["values_by_seed"][seed]
        if value is not None:
            xy = (position + _OFFSETS[i], value * scale)
            ax.scatter(
                *(xy[::-1] if horizontal else xy),
                color=color,
                marker=_SEED_MARKERS[i],
                s=20,
                alpha=0.65,
            )
    if record["mean"] is None:
        return
    mean = record["mean"] * scale
    spread = (
        record["sample_sd"] * scale if sd and record["sample_sd"] is not None else None
    )
    if horizontal:
        ax.errorbar(
            mean, position, xerr=spread, color=_DARK, marker="D", ms=3.5, capsize=2
        )
    else:
        ax.errorbar(
            position, mean, yerr=spread, color=_DARK, marker="D", ms=3.5, capsize=2
        )


def _seed_legend(figure, *, sd=True):
    figure.legend(
        handles=[
            *(
                Line2D(
                    [], [], ls="none", color=_GRAY, marker=marker, label=f"Seed {seed}"
                )
                for seed, marker in zip(SEEDS, _SEED_MARKERS, strict=True)
            ),
            Line2D(
                [],
                [],
                ls="none",
                color=_DARK,
                marker="D",
                label="Mean ± sample SD" if sd else "Mean",
            ),
        ],
        loc="outside lower center",
        ncols=4,
    )


def _validation(stats):
    figure, axes = _figure(12, 5.5, rows=2, columns=4)
    for i, (architecture, arms) in enumerate(ARMS.items()):
        for j, (key, label, scale) in enumerate(PERFORMANCE_DISPLAY):
            ax = axes[i, j]
            for x, arm in enumerate(arms):
                _observations(
                    ax, x, stats["arms"][architecture][arm][key], _BLUE, scale
                )
            ax.set_xticks(range(len(arms)), arms)
            ax.set_title(label if i == 0 else "")
            if j == 0:
                ax.set_ylabel(architecture)
            ax.grid(axis="y")
    figure.suptitle(
        "Selected checkpoint performance on the shared validation partition"
    )
    _seed_legend(figure)
    return figure


def _effects(paired):
    figure, axes = _figure(15, 7.5, rows=2, columns=3)
    labels = [
        f"{contrast['architecture']} {contrast['earlier']} → {contrast['later']}"
        for contrast in paired["adjacent"]
    ]
    for ax, (key, label) in zip(
        axes.flat,
        (
            ("validation_ce", "Change in validation CE"),
            ("validation_accuracy_pct", "Change in accuracy (pp)"),
            ("validation_macro_f1_proportion", "Change in macro F1 (pp)"),
            (
                "validation_balanced_accuracy_proportion",
                "Change in balanced accuracy (pp)",
            ),
            ("optimizer_updates", "Change in derived updates"),
            ("total_fitting_seconds", "Change in total fitting time (s)"),
        ),
        strict=True,
    ):
        ax.axvline(0, color=_GRAY, linewidth=1, linestyle="--", zorder=0)
        for y, contrast in enumerate(paired["adjacent"]):
            _observations(
                ax,
                y,
                contrast["differences"][key],
                _BLUE if contrast["architecture"] == "CNN" else _GREEN,
                horizontal=True,
                sd=False,
            )
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x")
    figure.suptitle("Eight adjacent contrasts · later arm minus earlier arm")
    _seed_legend(figure, sd=False)
    return figure


def _per_class(stats):
    figure, axes = _figure(10.5, 8.2, rows=3, columns=2)
    for i, (slug, label) in enumerate(zip(_CLASS_SLUGS, _CLASS_LABELS, strict=True)):
        for j, (architecture, arms) in enumerate(ARMS.items()):
            ax = axes[i, j]
            for x, arm in enumerate(arms):
                for offset, (metric, color) in zip(
                    (-0.24, 0, 0.24), _METRIC_COLORS.items(), strict=True
                ):
                    record = stats["arms"][architecture][arm][
                        f"validation_{slug}_{metric.lower()}_proportion"
                    ]
                    _observations(ax, x + offset, record, color, 100, sd=False)
                    if record["n"] < len(SEEDS):
                        ax.text(
                            x + offset,
                            105,
                            f"n={record['n']}",
                            color=color,
                            ha="center",
                            fontsize=7,
                        )
            ax.set_xticks(range(len(arms)), arms)
            ax.set_ylim(-4, 113)
            ax.set_yticks(range(0, 101, 25))
            ax.yaxis.set_major_formatter(PercentFormatter(100))
            ax.set_title(f"{architecture} · {label}", color=_GOLD if i == 0 else _DARK)
            ax.grid(axis="y")
    figure.legend(
        handles=[
            Line2D([], [], color=color, marker="o", linestyle="none", label=metric)
            for metric, color in _METRIC_COLORS.items()
        ],
        loc="outside lower center",
        ncols=3,
    )
    figure.suptitle("Selected-checkpoint class metrics · seed values and means")
    return figure


def _convergence(groups):
    figure, axes = _figure(13.5, 8.6, rows=3, columns=4)
    for i, seed in enumerate(SEEDS):
        for j, (architecture, earlier) in enumerate((("CNN", "S"), ("CNN-LSTM", "B"))):
            for phase, title in enumerate(
                ("Fitting diagnostic CE", "Epoch-end validation CE")
            ):
                ax = axes[i, 2 * j + phase]
                for arm, color in ((earlier, _BLUE), ("V", _GOLD)):
                    run = groups[architecture, arm][seed]
                    epochs = [row["epoch"] for row in run.history]
                    values = (
                        [row["unweighted_training_ce"] for row in run.history]
                        if phase == 0
                        else [
                            row["unweighted_cross_entropy"]
                            for row in run.validation_history
                        ]
                    )
                    ax.plot(epochs, values, color=color, linewidth=1.2)
                    selected = run.row["selected_epoch"]
                    ax.scatter(
                        selected,
                        values[selected - 1],
                        color=color,
                        marker="o",
                        s=25,
                        zorder=3,
                    )
                    ax.scatter(
                        epochs[-1], values[-1], color=color, marker="s", s=21, zorder=3
                    )
                    for event in run.dynamics["lr_reductions"]:
                        epoch = event["epoch"]
                        ax.scatter(
                            epoch, values[epoch - 1], color=color, marker="v", s=18
                        )
                ax.set_yscale("symlog", linthresh=0.01)
                ax.grid(axis="y")
                if i == 0:
                    ax.set_title(f"{architecture}\n{title}")
                if i == len(SEEDS) - 1:
                    ax.set_xlabel("Epoch")
                if j == 0 and phase == 0:
                    ax.set_ylabel(f"Seed {seed}")
    figure.suptitle("Monitor contrasts · complete recorded trajectories by seed")
    figure.legend(
        handles=[
            Line2D([], [], color=_BLUE, label="Training monitor (S or B)"),
            Line2D([], [], color=_GOLD, label="Validation monitor (V)"),
            *(
                Line2D([], [], ls="none", color=_GRAY, marker=marker, label=label)
                for marker, label in (
                    ("o", "Selected"),
                    ("s", "Stop"),
                    ("v", "LR reduction"),
                )
            ),
        ],
        loc="outside lower center",
        ncols=5,
    )
    return figure


def _efficiency(groups, stats):
    figure, axes = _figure(15, 6.3, rows=2, columns=5)
    fields = (
        ("stopping_epoch", "Epochs completed", None),
        ("optimizer_updates", "Derived optimizer updates", None),
        ("total_fitting_seconds", "Duration (s)", "training_seconds"),
        (
            "fitting_seconds_per_epoch",
            "Duration per epoch (s)",
            "training_seconds_per_epoch",
        ),
    )
    for i, (architecture, arms) in enumerate(ARMS.items()):
        for j, (key, title, training) in enumerate(fields):
            ax = axes[i, j]
            for index, arm in enumerate(arms):
                record = stats["arms"][architecture][arm]
                _observations(
                    ax,
                    index - 0.12 if training else index,
                    record[key],
                    _BLUE,
                    sd=False,
                )
                if training:
                    _observations(ax, index + 0.12, record[training], _GOLD, sd=False)
            ax.set_xticks(range(len(arms)), arms)
            ax.set_title(title if i == 0 else "")
            if j == 0:
                ax.set_ylabel(architecture)
            ax.grid(axis="y")
        ax = axes[i, -1]
        for arm in arms:
            rows = [run.row for run in groups[architecture, arm].values()]
            color = _ARM_COLORS[arm]
            ax.scatter(
                [row["total_fitting_seconds"] for row in rows],
                [row["validation_ce"] for row in rows],
                color=color,
                alpha=0.65,
                s=20,
                label=arm,
            )
            record = stats["arms"][architecture][arm]
            ax.scatter(
                record["total_fitting_seconds"]["mean"],
                record["validation_ce"]["mean"],
                color=color,
                marker="D",
                edgecolor=_DARK,
                linewidth=0.45,
                s=27,
            )
        ax.set_title("Time–validation trade-off" if i == 0 else "")
        ax.set_xlabel("Total fitting (s)")
        ax.set_ylabel("Validation CE")
        ax.grid(alpha=0.65)
        ax.legend(
            loc="center right",
            ncols=2,
            fontsize=8,
            handletextpad=0.2,
            columnspacing=0.7,
        )
    figure.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", color=_BLUE, label="Total fitting"),
            Line2D([], [], ls="none", marker="o", color=_GOLD, label="Training only"),
            Line2D([], [], ls="none", marker="D", color=_DARK, label="Mean"),
        ],
        loc="outside lower center",
        ncols=2,
    )
    figure.suptitle("Computational budgets · measured durations and derived updates")
    return figure


def _confusion(groups):
    figure, axes = _figure(13, 5.6, rows=2, columns=6)
    labels = ("Cargo", "Bulk", "Container")
    active = []
    for row, (architecture, arms) in zip(axes, ARMS.items(), strict=True):
        for i, ax in enumerate(row):
            if i >= len(arms):
                ax.set_axis_off()
                continue
            arm = arms[i]
            group = groups[architecture, arm].values()
            matrices = [
                run.checked["selected_validation"]["confusion_matrix"] for run in group
            ]
            matrix = [
                [
                    sum(seed[a][p] / sum(seed[a]) for seed in matrices) / len(matrices)
                    for p in range(3)
                ]
                for a in range(3)
            ]
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            active.append(ax)
            for a, values in enumerate(matrix):
                for p, value in enumerate(values):
                    ax.text(
                        p,
                        a,
                        f"{value:.0%}",
                        ha="center",
                        va="center",
                        color="white" if value >= 0.55 else _DARK,
                    )
            ax.set_title(f"{architecture} {arm}")
            ax.set_xticks(range(3), labels, rotation=35, ha="right")
            ax.set_yticks(range(3), labels if i == 0 else [""] * 3)
            if i == 0:
                ax.set_ylabel("True class")
            ax.set_xlabel("Predicted class")
    figure.colorbar(image, ax=active, shrink=0.75, format=PercentFormatter(1))
    figure.suptitle(
        "Mean row-normalized confusion · three fitted seeds on the same 135 images"
    )
    return figure


def generate_figures(directory, groups, stats, paired):
    directory.mkdir()
    with rc_context(_STYLE):
        for name, render, args in (
            ("validation_performance", _validation, (stats,)),
            ("paired_effects", _effects, (paired,)),
            ("per_class_performance", _per_class, (stats,)),
            ("convergence_trajectories", _convergence, (groups,)),
            ("computational_efficiency", _efficiency, (groups, stats)),
            ("confusion_matrices", _confusion, (groups,)),
        ):
            figure = render(*args)
            figure.savefig(directory / f"{name}.svg", metadata={"Date": None})
            figure.savefig(directory / f"{name}.png", dpi=220)
            figure.clear()
