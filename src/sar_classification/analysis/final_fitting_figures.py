"""Headless figures showing individual final fitting seeds."""

from matplotlib import rc_context
from matplotlib.lines import Line2D

from ..data.opensarship import OPENSARSHIP_CLASSES
from .figures import _BLUE, _GRAY, _GREEN, _STYLE, _figure
from .final_fitting_results import _value

_GROUPS = (("A", "C2"), ("B", "C2"), ("A", "L0"), ("B", "L0"))
_COLORS = {"A": _BLUE, "B": _GREEN}
_TEST = (
    ("test.accuracy_pct", "Accuracy (%)", 1),
    ("test.macro_f1", "Macro-F1 (%)", 100),
    ("test.balanced_accuracy", "Balanced accuracy (%)", 100),
    ("test.unweighted_cross_entropy", "Unweighted CE", 1),
)


def _points(ax, position, values, color):
    center = (len(values) - 1) / 2
    for i, value in enumerate(values):
        if value is not None:
            ax.scatter(
                position + 0.24 * (i - center) / max(center, 1),
                value,
                color=color,
                alpha=0.78,
                s=22,
            )


def _group_panel(ax, validated, field, label, scale):
    for i, key in enumerate(_GROUPS):
        values = [_value(run, field) for run in validated.groups[key].values()]
        _points(
            ax,
            i,
            [value * scale if value is not None else None for value in values],
            _COLORS[key[0]],
        )
    ax.set_xticks(
        range(len(_GROUPS)), [f"{candidate} / {arm}" for arm, candidate in _GROUPS]
    )
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.35)


def _group_figure(validated, panels, title, *, columns, rows=1):
    figure, axes = _figure(4.0 * columns, 3.2 * rows, rows=rows, columns=columns)
    for ax, (field, label, scale) in zip(axes.flat, panels, strict=True):
        _group_panel(ax, validated, field, label, scale)
    figure.suptitle(title)
    figure.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", color=color, label=f"Strategy {arm}")
            for arm, color in _COLORS.items()
        ],
        loc="outside lower center",
        ncols=2,
    )
    return figure


def _paired_figure(pairs):
    figure, axes = _figure(9, 6.4, rows=2, columns=2)
    for ax, (field, label, _) in zip(axes.flat, _TEST, strict=True):
        for i, candidate in enumerate(("C2", "L0")):
            values = [
                row["b_minus_a"]
                for row in pairs
                if row["candidate_id"] == candidate and row["metric"] == field
            ]
            _points(ax, i, values, _BLUE)
        ax.axhline(0, color=_GRAY, linewidth=1)
        ax.set_xticks(range(2), ("C2", "L0"))
        ax.set_ylabel(f"{label.removesuffix(' (%)')} (pp)" if "%" in label else label)
        ax.grid(axis="y", alpha=0.35)
    figure.suptitle("Matched-seed test differences · Strategy B minus A")
    return figure


def generate_figures(directory, validated, pairs):
    directory.mkdir()
    panels = [
        (
            "fitting_effort",
            (
                ("checkpoint_optimizer_updates", "Checkpoint updates", 1),
                ("optimizer_updates", "Total updates", 1),
            ),
            "Fitting effort by seed",
            2,
            1,
        ),
        (
            "fitting_durations",
            (
                ("training_seconds", "Training (seconds)", 1),
                ("total_fitting_seconds", "Recorded total fitting (seconds)", 1),
                ("attempt_seconds", "Campaign attempt (seconds)", 1),
            ),
            "Recorded durations by seed",
            3,
            1,
        ),
    ]
    if validated.scope == "post_evaluation":
        panels.extend(
            (
                ("test_performance", _TEST, "Test performance by seed", 2, 2),
                (
                    "per_class_performance",
                    [
                        (
                            f"test.per_class.{label}.{metric}",
                            f"{label} {metric} (%)",
                            100,
                        )
                        for metric in ("recall", "f1")
                        for label in OPENSARSHIP_CLASSES
                    ],
                    "Per-class test performance by seed",
                    3,
                    2,
                ),
            )
        )

    def figures():
        for name, fields, title, columns, rows in panels:
            yield (
                name,
                _group_figure(validated, fields, title, columns=columns, rows=rows),
            )
        if validated.scope == "post_evaluation":
            yield "matched_test_differences", _paired_figure(pairs)

    with rc_context({**_STYLE, "svg.hashsalt": "final-fitting"}):
        for name, figure in figures():
            figure.savefig(directory / f"{name}.svg", metadata={"Date": None})
            figure.savefig(directory / f"{name}.png", dpi=220)
            figure.clear()
