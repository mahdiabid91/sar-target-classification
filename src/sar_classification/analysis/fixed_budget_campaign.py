"""Read completed fixed-budget campaigns using registered metadata and file hashes."""

from dataclasses import dataclass
from pathlib import Path

from .. import campaign as shared
from ..campaign_fixed_budget import (
    _REGISTERED_RESULT_FIELDS,
    FixedBudgetCampaignMetadata,
    read_campaign_metadata,
)
from ..training.fixed_budget_artifacts import (
    TERMINAL_CHECKPOINT_NAME,
    _loader_settings,
    validate_fixed_budget_run,
)
from ._portable_campaign import (
    attempt_config,
    completed_registry,
    evaluation_directories,
    local_directory,
    original_path,
    recheck_metadata,
    verify_configuration,
)
from .ablation_provenance import _REPO


@dataclass(frozen=True)
class CompletedFixedBudgetCampaign:
    metadata: FixedBudgetCampaignMetadata
    configuration_blobs: dict
    attempts: dict


def _read_attempt(root, entry, metadata, scope):
    frozen, config = metadata.specification, metadata.config
    seed = entry["seed"]
    provenance = frozen["provenance"]
    fitting = provenance["inputs"]["fitting"]
    checked = {}

    def validate(run, config, seed, provenance, registered):
        expected = attempt_config(config, frozen, seed, entry["attempt"])
        checked.update(
            validate_fixed_budget_run(
                run,
                tensors=False,
                expected_config=expected,
                expected_input={**fitting, **_loader_settings(expected)},
                expected_runtime={**provenance["environment"], "seed": seed},
                recorded_hashes=registered,
                scope=scope,
            )
        )
        return {key: checked[key] for key in _REGISTERED_RESULT_FIELDS}

    try:
        shared._check_completed_attempt(
            root,
            seed,
            entry,
            config,
            provenance,
            validate,
            checkpoint_name=TERMINAL_CHECKPOINT_NAME,
        )
    except shared._ARTIFACT_ERRORS as exc:
        raise ValueError(f"Seed {seed}: completed fixed-budget attempt: {exc}") from exc
    return checked


def load_completed_campaign(
    campaign_dir,
    *,
    configuration_paths,
    git_root=_REPO,
    scope="fitting_only",
    evaluation_runs=None,
):
    """Read completed attempts in spec seed order and retain the full status history.

    Configuration paths are repository-relative Git blob names for the campaign
    and single run. The local campaign directory supplies artifact bytes only.
    """
    root = local_directory(campaign_dir)
    metadata = read_campaign_metadata(root)
    frozen, config = metadata.specification, metadata.config
    provenance = frozen["provenance"]
    fitting = provenance["inputs"]["fitting"]
    for key in ("dataset_root", "archive_root"):
        original_path(fitting[key])
    selected = completed_registry(
        metadata.status, metadata.seeds, frozen, config, TERMINAL_CHECKPOINT_NAME
    )
    blobs = verify_configuration(
        Path(git_root).resolve(), configuration_paths, frozen, fixed_budget=True
    )
    evaluation_directories(root, selected, scope, evaluation_runs=evaluation_runs)
    attempts = {
        seed: _read_attempt(
            root,
            entry,
            metadata,
            "post_evaluation"
            if scope == "post_evaluation" or entry["run_dir"] in (evaluation_runs or ())
            else "fitting",
        )
        for seed, entry in selected.items()
    }
    recheck_metadata(root, metadata.specification_sha256, metadata.status_sha256)
    return CompletedFixedBudgetCampaign(metadata, blobs, attempts)
