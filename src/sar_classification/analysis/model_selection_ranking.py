"""Deterministic CE-band decisions for screening and confirmation."""

from dataclasses import asdict, dataclass
from decimal import Context, Decimal, localcontext

from ..training.corrected_artifacts import finite_number, require

OBJECTIVES = ("unweighted", "weighted")
PRIMARY_TOLERANCE = 0.01
SENSITIVITY_TOLERANCES = (0.0, 0.005, PRIMARY_TOLERANCE, 0.02)
RULE = {
    "name": "validation-ce-band-v1",
    "ce_tolerance": PRIMARY_TOLERANCE,
    "sensitivity_tolerances": list(SENSITIVITY_TOLERANCES),
    "boundary": "Inclusive, using exact decimal arithmetic on round-trip mean and tolerance values",
    "tie_break": [
        "mean validation macro F1 descending",
        "trainable parameters ascending",
        "candidate ID ascending (ASCII lexicographic)",
        "unweighted before weighted",
    ],
}


@dataclass(frozen=True)
class RankingPoint:
    candidate_id: str
    objective: str
    mean_validation_ce: float
    mean_validation_macro_f1: float
    trainable_parameters: int

    def __post_init__(self):
        require(
            isinstance(self.candidate_id, str) and self.candidate_id,
            "Invalid candidate ID",
        )
        require(self.objective in OBJECTIVES, "Unknown fitting objective")
        require(finite_number(self.mean_validation_ce), "Invalid mean validation CE")
        require(
            finite_number(self.mean_validation_macro_f1)
            and self.mean_validation_macro_f1 <= 1,
            "Invalid mean validation macro F1",
        )
        require(
            type(self.trainable_parameters) is int and self.trainable_parameters > 0,
            "Invalid trainable parameter count",
        )

    @property
    def identity(self):
        return {"candidate_id": self.candidate_id, "objective": self.objective}

    @property
    def order(self):
        return self.candidate_id, OBJECTIVES.index(self.objective)


def rank(points, tolerance=PRIMARY_TOLERANCE):
    """Select one point and record the eligible set and every tie-break."""
    require(finite_number(tolerance), "CE tolerance must be finite and nonnegative")
    pool = sorted(points, key=lambda point: point.order)
    require(
        pool and len({p.order for p in pool}) == len(pool),
        "Ranking needs a nonempty pool of unique combinations",
    )
    minimum = min(p.mean_validation_ce for p in pool)
    # This precision covers sums across the entire finite binary64 exponent range.
    with localcontext(Context(prec=650)):
        upper = Decimal(str(minimum)) + Decimal(str(tolerance))
        eligible = [p for p in pool if Decimal(str(p.mean_validation_ce)) <= upper]
    best_f1 = max(p.mean_validation_macro_f1 for p in eligible)
    f1_ties = [p for p in eligible if p.mean_validation_macro_f1 == best_f1]
    fewest_parameters = min(p.trainable_parameters for p in f1_ties)
    parameter_ties = [p for p in f1_ties if p.trainable_parameters == fewest_parameters]
    return {
        "tolerance": tolerance,
        "pool": [p.identity for p in pool],
        "minimum_mean_validation_ce": minimum,
        "ce_upper_bound_decimal": str(upper),
        "ce_eligible": [p.identity for p in eligible],
        "highest_mean_macro_f1": best_f1,
        "macro_f1_ties": [p.identity for p in f1_ties],
        "fewest_trainable_parameters": fewest_parameters,
        "parameter_ties_in_final_order": [p.identity for p in parameter_ties],
        "selected": parameter_ties[0].identity,
        "selected_metrics": asdict(parameter_ties[0]),
    }


def promote(points, reference_id, tolerance=PRIMARY_TOLERANCE):
    """Retain the reference and select two others with a freshly computed band."""
    candidates = list(points)
    ids = {p.candidate_id for p in candidates}
    require(
        reference_id in ids
        and len(ids) == len(candidates)
        and all(p.objective == "unweighted" for p in candidates),
        "Screening promotion requires a reference and one unweighted point per candidate",
    )
    pool = [p for p in candidates if p.candidate_id != reference_id]
    first = rank(pool, tolerance)
    second = rank([p for p in pool if p.identity != first["selected"]], tolerance)
    return {
        "retained_reference_id": reference_id,
        "promoted_ids": [
            decision["selected"]["candidate_id"] for decision in (first, second)
        ],
        "iterations": [first, second],
    }


def pareto_frontier(points):
    """Keep all nondominated points, including identical objective vectors."""
    pool = sorted(points, key=lambda point: point.order)

    def vector(point):
        return (
            point.mean_validation_ce,
            -point.mean_validation_macro_f1,
            point.trainable_parameters,
        )

    vectors = [(p, vector(p)) for p in pool]
    return [
        asdict(point)
        for point, target in vectors
        if not any(
            other != target and all(a <= b for a, b in zip(other, target, strict=True))
            for _, other in vectors
        )
    ]
