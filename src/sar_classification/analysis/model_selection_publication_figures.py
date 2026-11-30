"""Deterministic validation and fitting-cost figures for model selection."""

from matplotlib import rc_context
from matplotlib.lines import Line2D

from .ablation_results import PERFORMANCE_DISPLAY
from .figures import _BLUE, _DARK, _GOLD, _GRAY, _GREEN, _STYLE, _figure
from .model_selection_publication_results import (
    ACCURACY,
    BALANCED_ACCURACY,
    CARGO_PRECISION,
    CARGO_RECALL,
    CE,
    EPOCH_TIME,
    F1,
    TOTAL_TIME,
    combination_label,
    combination_statistics,
)

_FAMILIES = ("CNN", "CNN-LSTM")
_OBJECTIVE_COLORS = {"unweighted": _BLUE, "weighted": _GOLD}
_STAGE_COLORS = {"screening": _GRAY, "confirmation": _BLUE}
_CLASSES = (
    ("cargo", "Cargo"),
    ("bulk_carrier", "Bulk Carrier"),
    ("container_ship", "Container Ship"),
)
_CLASS_METRICS = (("precision", _BLUE), ("recall", _GOLD), ("f1", _GREEN))
_SEED_MARKERS = ("o", "^", "s")
_CREATOR = "SAR target classification"


def _symbol(label, *, color=_DARK, marker="D", outline=False):
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        marker=marker,
        linestyle="none",
        markerfacecolor="none" if outline else color,
    )


def _legend(figure, handles):
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles))


def _seed_symbols(seeds):
    return [
        _symbol(f"Seed {seed}", color=_GRAY, marker=marker)
        for seed, marker in zip(seeds, _SEED_MARKERS)
    ]


def _objective_symbols():
    return [
        _symbol(label, color=color, marker="o")
        for label, color in zip(
            ("Unweighted (V)", "Weighted (W)"), _OBJECTIVE_COLORS.values(), strict=True
        )
    ]


def _observations(
    ax,
    position,
    record,
    color,
    scale=1,
    *,
    horizontal=False,
    width=0.17,
    mean_marker="D",
    seed_markers=_SEED_MARKERS,
):
    values = record["values_by_seed"].values()
    step = width / max(1, len(values) - 1)
    for i, (value, marker) in enumerate(zip(values, seed_markers, strict=False)):
        if value is not None:
            xy = (position + i * step - width / 2, value * scale)
            ax.scatter(
                *(xy[::-1] if horizontal else xy),
                color=color,
                marker=marker,
                s=19,
                alpha=0.68,
                linewidths=0,
                zorder=3,
            )
    if record["mean"] is not None:
        mean = record["mean"] * scale
        sd = record["sample_sd"]
        spread = sd * scale if sd is not None else None
        x, y = (mean, position) if horizontal else (position, mean)
        ax.errorbar(
            x,
            y,
            xerr=spread if horizontal else None,
            yerr=None if horizontal else spread,
            color=color,
            marker=mean_marker,
            ms=4,
            capsize=2.5,
            lw=1.25,
            zorder=4,
        )


def _candidate_labels(study, stage, screening, confirmation):
    references = {entry["reference"] for entry in study.record["families"].values()}
    promoted = {
        candidate
        for decision in screening.results["selection_decisions"]["families"].values()
        for candidate in decision["promoted_ids"]
    }
    selected = {
        combination_label(decision["selected"])
        for decision in confirmation.results["selection_decisions"]["families"].values()
    }
    replay = screening if stage == "screening" else confirmation
    labels = {}
    for label, item in combination_statistics(replay).items():
        candidate = item["candidate_id"]
        mark = "†" if candidate in references else ""
        if stage == "screening":
            mark += "‡" if candidate in promoted else ""
            labels[label] = candidate + mark
        else:
            mark += "*" if label in selected else ""
            labels[label] = label + mark
    return labels


def _performance(stage, replay, labels):
    figure, axes = _figure(14, 6.3, rows=2, columns=4)
    groups = combination_statistics(replay)
    for row, family in zip(axes, _FAMILIES, strict=True):
        combinations = [
            label for label, item in groups.items() if item["family"] == family
        ]
        for column, (ax, (key, title, scale)) in enumerate(
            zip(row, PERFORMANCE_DISPLAY, strict=True)
        ):
            for x, label in enumerate(combinations):
                item = groups[label]
                _observations(
                    ax,
                    x,
                    item["metrics"][key],
                    _OBJECTIVE_COLORS[item["objective"]],
                    scale,
                )
            ax.set_xticks(
                range(len(combinations)),
                [labels[label] for label in combinations],
                rotation=30 if stage == "confirmation" else 0,
            )
            ax.set_title(title)
            ax.set_xlim(-0.5, len(combinations) - 0.5)
            if column == 0:
                ax.set_ylabel(family, fontweight="bold")
            ax.grid(axis="y")
    note = (
        "† Reference    ‡ Promoted    All fits unweighted"
        if stage == "screening"
        else "† Reference architecture    * Selected configuration"
    )
    figure.suptitle(
        f"{stage.title()} performance on the shared validation images\n{note}"
    )
    seeds = next(iter(groups.values()))["seeds"]
    objectives = _objective_symbols() if stage == "confirmation" else []
    _legend(figure, [*_seed_symbols(seeds), _symbol("Mean ± sample SD"), *objectives])
    return figure


def _weighting(confirmation):
    figure, axes = _figure(13.5, 7, rows=2, columns=3)
    contrasts = confirmation.results["paired_objective_contrasts"]
    pairs = contrasts["paired_architectures"]
    for ax, (metric, title) in zip(
        axes.flat,
        (
            (CE, "Validation CE"),
            (ACCURACY, "Accuracy (pp)"),
            (F1, "Macro F1 (pp)"),
            (BALANCED_ACCURACY, "Balanced accuracy (pp)"),
            (CARGO_RECALL, "Cargo recall (pp)"),
            (CARGO_PRECISION, "Cargo precision (pp)"),
        ),
        strict=True,
    ):
        ax.axvline(0, color=_GRAY, lw=1, ls="--")
        for y, pair in enumerate(pairs):
            record = pair["differences"][metric]
            _observations(
                ax,
                y,
                record,
                _BLUE if pair["family"] == "CNN" else _GREEN,
                horizontal=True,
            )
        ax.set_yticks(
            range(len(pairs)),
            [
                pair["candidate_id"]
                + (" (n=2)" if pair["differences"][metric]["n"] == 2 else "")
                for pair in pairs
            ],
        )
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.set_xlabel(title)
        ax.grid(axis="x")
    figure.suptitle(
        "Paired validation changes in confirmation\nWeighted minus unweighted fitting within each seed"
    )
    _legend(figure, [*_seed_symbols(contrasts["seeds"]), _symbol("Mean ± sample SD")])
    return figure


def _per_class(confirmation, labels):
    figure, axes = _figure(12, 9, rows=3, columns=2)
    groups = combination_statistics(confirmation)
    for row, (slug, class_name) in zip(axes, _CLASSES, strict=True):
        for ax, family in zip(row, _FAMILIES, strict=True):
            combinations = [
                label for label, item in groups.items() if item["family"] == family
            ]
            for x, label in enumerate(combinations):
                item = groups[label]
                for offset, (metric, color) in zip(
                    (-0.25, 0, 0.25), _CLASS_METRICS, strict=True
                ):
                    record = item["metrics"][f"validation_{slug}_{metric}_proportion"]
                    _observations(ax, x + offset, record, color, 100, width=0.13)
                    if record["n"] < len(item["seeds"]):
                        ax.text(
                            x + offset,
                            0.97,
                            f"n={record['n']}",
                            color=color,
                            fontsize=8,
                            ha="center",
                            va="top",
                            transform=ax.get_xaxis_transform(),
                        )
            ax.set_title(f"{family} · {class_name}")
            ax.set_xticks(
                range(len(combinations)), [labels[label] for label in combinations]
            )
            ax.set_yticks(range(0, 101, 25))
            low, high = ax.get_ylim()
            ax.set_ylim(min(low, -4), max(high, 104))
            ax.set_xlim(-0.6, len(combinations) - 0.4)
            ax.set_ylabel("Validation score (%)")
            ax.grid(axis="y")
    figure.suptitle(
        "Confirmation performance by validation class\n† Reference architecture    * Selected configuration"
    )
    seeds = next(iter(groups.values()))["seeds"]
    names = ("Precision", "Recall", "F1")
    _legend(
        figure,
        [
            *(
                _symbol(name, color=color, marker="o")
                for name, (_, color) in zip(names, _CLASS_METRICS, strict=True)
            ),
            *_seed_symbols(seeds),
            _symbol("Mean ± sample SD"),
        ],
    )
    return figure


def _complexity(confirmation, labels):
    figure, axes = _figure(16, 7, rows=2, columns=4)
    groups = combination_statistics(confirmation)
    complexity = confirmation.results["candidate_complexity"]["candidates"]
    frontiers = {
        combination_label(point)
        for points in confirmation.results["pareto_frontier"]["families"].values()
        for point in points
    }
    for row, family in zip(axes, _FAMILIES, strict=True):
        panels = (
            ("trainable_parameters", 1e6, "Trainable parameters (millions)"),
            ("macs_per_image", 1e9, "Analytical MACs per image (billions)"),
        )
        for column, (xkey, divisor, xlabel) in enumerate(panels):
            for ax, (ykey, ylabel, scale) in zip(
                row[2 * column : 2 * column + 2],
                ((CE, "Validation CE", 1), (F1, "Validation macro F1 (%)", 100)),
                strict=True,
            ):
                for label, item in groups.items():
                    if item["family"] != family:
                        continue
                    x = complexity[item["candidate_id"]][xkey] / divisor
                    record = item["metrics"][ykey]
                    y = record["mean"] * scale
                    color = _OBJECTIVE_COLORS[item["objective"]]
                    ax.errorbar(
                        x,
                        y,
                        yerr=record["sample_sd"] * scale,
                        color=color,
                        marker="o",
                        ms=4.5,
                        capsize=2.5,
                        lw=1.2,
                        zorder=3,
                    )
                    if label in frontiers:
                        ax.scatter(
                            [x],
                            [y],
                            s=86,
                            facecolors="none",
                            edgecolors=_DARK,
                            zorder=4,
                        )
                    weighted = item["objective"] == "weighted"
                    ax.annotate(
                        labels[label],
                        (x, y),
                        xytext=(8 if weighted else -8, 0),
                        textcoords="offset points",
                        fontsize=8,
                        color=color,
                        ha="left" if weighted else "right",
                        va="center",
                    )
                ax.margins(x=0.23, y=0.12)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(family)
                ax.grid()
    figure.suptitle(
        "Confirmation performance and analytical complexity\n"
        "Rings mark the frontier on validation CE, macro F1 and trainable parameters"
    )
    _legend(
        figure,
        [
            *_objective_symbols(),
            _symbol("Mean ± sample SD", marker="o"),
            _symbol("Three-criterion Pareto member", marker="o", outline=True),
            _symbol(
                "† Reference architecture    * Selected configuration", marker="None"
            ),
        ],
    )
    return figure


def _efficiency(comparison):
    figure, axes = _figure(13, 6.6, rows=2, columns=3)
    for row, family in zip(axes, _FAMILIES, strict=True):
        combinations = [
            item for item in comparison["combinations"] if item["family"] == family
        ]
        for ax, (keys, title) in zip(
            row,
            (
                (("selected_epoch", "stopping_epoch"), "Selected and stopping epoch"),
                ((EPOCH_TIME,), "Fitting time per epoch (s)"),
                ((TOTAL_TIME,), "Total fitting time per run (s)"),
            ),
            strict=True,
        ):
            for x, item in enumerate(combinations):
                for stage_offset, (stage, color) in zip(
                    (-0.19, 0.19), _STAGE_COLORS.items(), strict=True
                ):
                    for key in keys:
                        stopping = key == "stopping_epoch"
                        _observations(
                            ax,
                            x + stage_offset,
                            item["metrics"][key][stage],
                            color,
                            width=0.23,
                            mean_marker="s" if stopping else "D",
                            seed_markers=("o", "o", "o"),
                        )
            ax.set_xticks(
                range(len(combinations)),
                [item["candidate_id"] + "-V" for item in combinations],
            )
            ax.set_xlim(-0.5, len(combinations) - 0.5)
            ax.set_title(f"{family} · {title}")
            ax.grid(axis="y")
    figure.suptitle(
        "Fitting cost across stages for shortlisted unweighted models\n"
        "Screening and confirmation used different fitting seeds"
    )
    _legend(
        figure,
        [
            *(
                _symbol(stage.title(), color=color)
                for stage, color in _STAGE_COLORS.items()
            ),
            _symbol("Individual fit", marker="o"),
            _symbol("Mean ± sample SD"),
            _symbol("Stopping epoch mean ± sample SD", marker="s"),
        ],
    )
    return figure


def generate_figures(directory, study, screening, confirmation, comparison):
    directory.mkdir()
    screen_labels = _candidate_labels(study, "screening", screening, confirmation)
    confirm_labels = _candidate_labels(study, "confirmation", screening, confirmation)
    files = []
    with rc_context(
        {**_STYLE, "svg.hashsalt": "opensarship-model-selection-publication"}
    ):
        for name, render, args in (
            (
                "screening_performance",
                _performance,
                ("screening", screening, screen_labels),
            ),
            (
                "confirmation_performance",
                _performance,
                ("confirmation", confirmation, confirm_labels),
            ),
            ("paired_weighting_effects", _weighting, (confirmation,)),
            (
                "confirmation_per_class_performance",
                _per_class,
                (confirmation, confirm_labels),
            ),
            ("performance_complexity", _complexity, (confirmation, confirm_labels)),
            ("cross_stage_efficiency", _efficiency, (comparison,)),
        ):
            figure = render(*args)
            svg, png = (directory / f"{name}.{ext}" for ext in ("svg", "png"))
            figure.savefig(svg, metadata={"Creator": _CREATOR, "Date": None})
            figure.savefig(png, dpi=220, metadata={"Software": _CREATOR})
            figure.clear()
            files.extend((svg, png))
    return files
