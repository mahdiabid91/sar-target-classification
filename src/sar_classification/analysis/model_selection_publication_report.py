"""Render a publication report from replayed evidence and statistics."""

from .model_selection_publication_results import (
    ACCURACY,
    BALANCED_ACCURACY,
    CARGO_RECALL,
    CE,
    EPOCH_TIME,
    F1,
    TOTAL_TIME,
    combination_label,
    combination_statistics,
)
from .model_selection_spec import FAMILIES


def _decisions(replays):
    screening, confirmation = (
        replays[stage].results for stage in ("screening", "confirmation")
    )
    candidates = combination_statistics(replays["confirmation"])
    lines = [
        "## Replayed decisions",
        "",
        "| Family | Retained reference | Promotions in order | Confirmation minimum mean CE | Inclusive CE limit | Eligible configurations | Selected |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for family in FAMILIES:
        shortlist = screening["selection_decisions"]["families"][family]
        decision = confirmation["selection_decisions"]["families"][family]
        eligible = ", ".join(
            combination_label(point) for point in decision["ce_eligible"]
        )
        lines.append(
            f"| {family} | {shortlist['retained_reference_id']} | {', '.join(shortlist['promoted_ids'])} "
            f"| {decision['minimum_mean_validation_ce']:.9f} | {float(decision['ce_upper_bound_decimal']):.9f} "
            f"| {eligible} | **{combination_label(decision['selected'])}** |"
        )
    lines.extend(
        [
            "",
            "| Selected | Validation CE, mean ± SD | Accuracy, mean ± SD (%) | Macro F1, mean ± SD (%) | Parameters | MACs per image | Mean checkpoint (MiB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for record in confirmation["final_selection"]["selected"].values():
        label = combination_label(record)
        metrics = candidates[label]["metrics"]
        complexity = confirmation["candidate_complexity"]["candidates"][
            record["candidate_id"]
        ]
        ce, acc, f1, size = (
            metrics[key] for key in (CE, ACCURACY, F1, "checkpoint_bytes")
        )
        lines.append(
            f"| {label} | {ce['mean']:.6f} ± {ce['sample_sd']:.6f} | {acc['mean']:.2f} ± {acc['sample_sd']:.2f} "
            f"| {100 * f1['mean']:.2f} ± {100 * f1['sample_sd']:.2f} | {complexity['trainable_parameters']:,} "
            f"| {complexity['macs_per_image']:,} | {size['mean'] / 2**20:.2f} |"
        )
    lines.extend(
        [
            "",
            "| Hypothetical confirmation CE tolerance | CNN | CNN-LSTM |",
            "| ---: | --- | --- |",
        ]
    )
    for entry in confirmation["sensitivity_analysis"]["hypothetical_decisions"]:
        cnn, hybrid = (
            combination_label(entry["families"][family]["selected"])
            for family in FAMILIES
        )
        lines.append(f"| {entry['ce_tolerance']:.3f} | {cnn} | {hybrid} |")
    lines.extend(
        [
            "",
            "### Pareto frontiers",
            "",
            "The frontier minimizes mean validation CE and trainable parameters and maximizes mean validation macro F1 within each stage and family. A point dominates another if it is at least as good on all three criteria and strictly better on at least one. Figure rings mark membership under these three criteria. Each panel projects the points onto two axes. The MAC panels provide an additional measure of analytical complexity.",
            "",
        ]
    )
    for stage, replay in replays.items():
        for family, points in replay.results["pareto_frontier"]["families"].items():
            labels = ", ".join(combination_label(point) for point in points)
            lines.append(f"- {stage.title()} {family} frontier includes {labels}.")
    return lines


def _production_findings(findings, confirmation):
    changes = findings["c2_v_minus_c0_v_confirmation"]
    reductions = findings["c2_vs_c0_complexity_reductions_percent"]
    l5 = findings["l5_v_minus_l0_v_confirmation"]
    l5_ce = ", ".join(
        f"{seed} ({value:+.5f})"
        for seed, value in findings["l5_v_minus_l0_v_confirmation_ce_by_seed"].items()
    )
    c2_f1 = ", ".join(
        f"{seed} ({value:+.2f} pp)"
        for seed, value in findings["c2_weighting_macro_f1"]["values_by_seed"].items()
    )
    complexity = confirmation.results["candidate_complexity"]["candidates"]["L5"]
    return [
        "",
        "## Production findings",
        "",
        "C2-V has the highest macro F1 among the three CE-eligible CNN configurations. C2-W leads the full CNN pool in both accuracy and macro F1, and its mean CE exceeds the primary limit. L0-V is the only CE-eligible hybrid configuration. L5-V leads the hybrid pool in accuracy and L0-W leads in macro F1. Both exceed the primary CE limit.",
        "",
        f"Compared with C0-V in confirmation, C2-V changes validation CE by {changes[CE]['difference']:+.5f} and accuracy by {changes[ACCURACY]['difference']:+.2f} percentage points (pp). Macro F1 changes by {changes[F1]['difference']:+.2f} pp, balanced accuracy by {changes[BALANCED_ACCURACY]['difference']:+.2f} pp, and Cargo recall by {changes[CARGO_RECALL]['difference']:+.2f} pp. C2 uses {reductions['trainable_parameters']:.2f}% fewer parameters and {reductions['macs_per_image']:.2f}% fewer analytical MACs per image than C0.",
        "",
        f"L5-V's mean screening CE was {abs(findings['l5_v_minus_l0_v_screening_mean_validation_ce']):.5f} lower than L0-V's. In confirmation, L5-V's mean CE was {l5[CE]['difference']:.5f} higher. The CE increase appeared at every confirmation seed, with L5-V minus L0-V equal to {l5_ce}. L5-V improved mean accuracy by {l5[ACCURACY]['difference']:.2f} pp and macro F1 by {l5[F1]['difference']:.2f} pp. It used {complexity['trainable_parameters']:,} parameters and {complexity['macs_per_image']:,} MACs per image, with {abs(l5[TOTAL_TIME]['difference']):.2f} fewer recorded fitting seconds per run on average. Its efficiency and validation classification scores make it a promising trade-off. The confirmation CE placed it outside the selection band.",
        "",
        "### Weighting and minority-class performance",
        "",
        "Weighted fitting increased mean Cargo recall in all six shortlisted architectures and mean macro F1 in five. It also raised mean unweighted validation CE in five. This combination of gains and costs makes weighting a minority-class trade-off whose value depends on the architecture and metric.",
        "",
        f"C2-W improved macro F1 on every paired confirmation seed, with W minus V equal to {c2_f1}. C1-V Cargo precision is undefined at seed 49 because the checkpoint predicted zero Cargo examples. The other two seeds contribute to its precision summary. Defined precision scores of zero remain zero.",
    ]


def _cross_stage(comparison):
    lines = [
        "## Cross-stage comparison",
        "",
        "These changes subtract the screening mean from the confirmation mean for each shortlisted V architecture. The stages use disjoint fitting seeds on the same validation images. Each change is descriptive. The W minus V confirmation contrasts match seeds within each architecture. Sample SDs use the defined seed observations and the n − 1 denominator. JSON encodes undefined precision as null and CSV leaves it empty. Metric summaries preserve valid sample counts.",
        "",
        "| Configuration | Validation CE | Accuracy (pp) | Macro F1 (pp) | Balanced accuracy (pp) | Cargo recall (pp) | Fitting time per epoch (s) | Total fitting time per run (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in comparison["combinations"]:
        keys = (
            CE,
            ACCURACY,
            F1,
            BALANCED_ACCURACY,
            CARGO_RECALL,
            EPOCH_TIME,
            TOTAL_TIME,
        )
        values = [
            f"{item['metrics'][key]['mean_difference']:+.{precision}f}"
            for key, precision in zip(keys, (5, 2, 2, 2, 2, 3, 2), strict=True)
        ]
        lines.append(f"| {combination_label(item)} | {' | '.join(values)} |")
    return lines


def render_report(study, replays, comparison, budgets, provenance, findings):
    inputs = study.record["inputs"]
    fit, val = (inputs[phase] for phase in ("fitting", "validation"))
    counts = ", ".join(
        f"{label} {count}"
        for label, count in zip(inputs["class_order"], val["class_counts"], strict=True)
    )
    lines = [
        "# OpenSARShip architecture and fitting-objective selection",
        "",
        "All predictive metrics in this report are validation results at the selected checkpoint. V denotes unweighted fitting and W denotes weighted fitting. Validation CE remains unweighted for every candidate.",
        "",
        "## Study design and verification",
        "",
        f"The frozen study used {fit['samples']} fitting images and {val['samples']} reused validation images. Validation class counts were {counts}. Screening evaluated architectures with unweighted fitting only. Confirmation compared V and W for the reference and two promoted architectures in each family.",
        "",
        "| Stage | Seeds | Campaigns | Fits | Registered artifacts verified | Configuration Git blobs verified | Backup files verified |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, audit in provenance["stage_audit"].items():
        seeds = ", ".join(map(str, study.record["stages"][stage]["seeds"]))
        backup_count = provenance["backups"].get(stage, {}).get("files_verified", "—")
        lines.append(
            f"| {stage.title()} | {seeds} | {audit['campaigns']} | {audit['fits']} | {audit['registered_artifacts_verified']} "
            f"| {audit['configuration_git_blobs_verified']} | {backup_count} |"
        )
    lines.extend(
        [
            "",
            "Every fit completed on its first attempt. The campaign inventories contained zero excluded attempts and zero explicit test-evaluation artifacts. The inventory covers the archived campaign paths. Historical access outside those records remains unknown.",
            "",
            "The replay checked registered artifact hashes, configuration Git blobs, checkpoint metadata and serialized sizes, validation prediction records, and checkpoint selection. Fitting and validation input mapping, class order, Docker image and fitting runtime agree across both stages after accounting for the recorded fitting revisions. The replayed scientific outputs agree exactly with the original and independent local analyses. The replayed final-selection JSON also agrees byte for byte with both originals. [Publication provenance](publication_provenance.json)",
            "",
            "### Frozen selection rule",
            "",
            "Within each family and ranking pool, compute mean selected-checkpoint validation CE over the stage's seeds. Set the upper limit to the pool's minimum mean CE plus 0.010 using decimal arithmetic on full-precision round-trip values. Within the inclusive band, choose the highest mean macro F1. Resolve exact ties by fewer trainable parameters, ASCII candidate ID, then unweighted fitting.",
            "",
            "Screening retains each reference automatically. Remove the reference, promote the first winner, remove that winner, and recalculate the CE band before promoting the second. Confirmation applies the same rule once per family using only confirmation seeds. Accuracy describes validation performance. The rule considers macro F1 after CE eligibility.",
            "",
            *_decisions(replays),
        ]
    )
    if findings is not None:
        lines.extend(_production_findings(findings, replays["confirmation"]))
    lines.extend(
        [
            "",
            *_cross_stage(comparison),
            "",
            "## Computational budgets and convergence",
            "",
            "| Stage | Fits | Epochs | Optimizer updates | Processed fitting observations | Training (s) | Total fitting (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage in ("screening", "confirmation", "combined"):
        record = budgets[stage]
        lines.append(
            f"| {stage.title()} | {record['fits']} | {record['epochs']:,} | {record['optimizer_updates']:,} "
            f"| {record['processed_fitting_observations']:,} | {record['training_seconds']:,.3f} | {record[TOTAL_TIME]:,.3f} |"
        )
    if findings is not None:
        lines.extend(
            [
                "",
                "All fits ended through early stopping. Confirmation stopping epochs ranged from 29 to 54. Every confirmation run stopped 15 epochs after its selected checkpoint. There were zero exact monitored-loss ties in confirmation.",
            ]
        )
    lines.extend(
        [
            "",
            "The selected epoch is the checkpoint epoch. The stopping epoch is the last epoch executed. Fitting time includes training, epoch-end validation and selected-checkpoint validation. Per-epoch fitting time divides that total by executed epochs for each run. Summed durations cover the recorded fitting sections. Complete campaign wall-clock duration also includes overhead between and around fits.",
            "",
            "## Figures",
            "",
            "| Figure | SVG | PNG |",
            "| --- | --- | --- |",
            *(
                f"| {name.replace('_', ' ').capitalize()} | [SVG](figures/{name}.svg) | [PNG](figures/{name}.png) |"
                for name, ext in (
                    path.rsplit(".", 1) for path in provenance["figure_sha256"]
                )
                if ext == "svg"
            ),
            "",
            "## Interpretation and limitations",
            "",
            "- Screening used two fitting seeds and confirmation used three. These comparisons support descriptive claims. The CE tolerance is a selection preference. The study makes no formal equivalence or significance claims.",
            "- The same validation images informed checkpointing, architecture promotion and final selection. The study provides no independent test-performance evidence.",
            "- Screening used only unweighted fitting. Weighting may affect architectures dropped at screening.",
            "- The image-level split has acquisition-scene overlap. Vessel-level leakage remains unresolved.",
            "- Parameter counts, serialized checkpoint bytes and analytical MACs characterize different aspects of complexity. Actual inference latency, throughput and memory use require separate measurements.",
            "",
            "Neither final fitting strategy will be selected or adjusted based on its test results.",
            "",
            "## Numerical records",
            "",
            "- [Screening run records](screening/per_run.csv) and [screening statistics](screening/candidate_statistics.json)",
            "- [Confirmation run records](confirmation/per_run.csv), [confirmation statistics](confirmation/candidate_statistics.json) and [paired W minus V contrasts](confirmation/paired_objective_contrasts.json)",
            "- [Cross-stage comparisons in JSON](cross_stage_comparison.json) and [CSV](cross_stage_comparison.csv)",
            "- [Computational budgets](computational_budgets.json) and [final selection](confirmation/final_selection.json)",
        ]
    )
    if findings is not None:
        lines.append("- [Verified production findings](verified_findings.json)")
    return "\n".join([*lines, ""])
