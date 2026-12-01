"""Verify the frozen final fitting configurations and fitting-only input evidence."""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from . import campaign_corrected, campaign_fixed_budget
from ._campaign_artifacts import fingerprint, record_sha256
from ._campaign_inputs import input_files
from .analysis._portable_campaign import local_directory
from .analysis.ablation_provenance import _REPO
from .analysis.final_fitting_spec import (
    PROMOTION_PATH,
    PROMOTION_RAW,
    STUDY_RAW,
    _committed_record,
    load_study,
)
from .analysis.model_selection_artifacts import _verified_blob
from .analysis.model_selection_spec import effective_template
from .campaign import _git_record
from .campaign_fixed_budget import _input_roots
from .data.manifests import (
    normalize_identifier,
    opensarship_torch_manifest,
    parse_manifest,
    validate_unique,
)
from .data.opensarship import match_label, parse_ship_xml, sample_reference
from .final_fitting_completion import _output_path, _publish_new_record
from .training.config import load_config
from .training.corrected_artifacts import (
    read_record,
    require,
    required_file,
    same_record,
)
from .training.fixed_budget_artifacts import _label_digest
from .training.fixed_budget_config import load_fixed_budget_config
from .training.losses import fitting_class_counts
from .training.runtime import ordered_identifier_digest
from .training.runtime_records import match_fields

STUDY_PATH = "configs/opensarship_final_fitting_study.json"


def verify_fitting_configurations(study, repo, *, revision=None):
    """Check all four pairs against the study and optionally bind their Git blobs."""
    repo = Path(repo).resolve()
    paths = {}
    for strategy, candidate in study.matrix:
        key = f"{strategy}:{candidate}"
        stem = (
            f"configs/opensarship_final_fitting_{strategy.lower()}_{candidate.lower()}"
        )
        paths[key] = names = {
            "campaign": f"{stem}_campaign.json",
            "single_run": f"{stem}.json",
        }
        files = {kind: required_file(repo, name) for kind, name in names.items()}
        if revision is not None:
            for kind, name in names.items():
                _verified_blob(repo, revision, name, fingerprint(files[kind]))
        require(
            read_record(files["campaign"]).get("training_config")
            == files["single_run"].name,
            f"{key} campaign must reference its paired single-run configuration",
        )
        if strategy == "A":
            campaign = campaign_corrected.load_campaign(files["campaign"])
            single = load_config(files["single_run"])
        else:
            campaign = campaign_fixed_budget.load_campaign(files["campaign"])
            single = load_fixed_budget_config(files["single_run"])
        expected = effective_template(study.experiment(strategy, candidate))
        require(
            same_record(effective_template(single), expected),
            f"{key} single-run configuration disagrees with the frozen study",
        )
        require(
            campaign.training_path == files["single_run"]
            and campaign.seeds == study.seeds
            and same_record(effective_template(campaign.config), expected),
            f"{key} effective campaign configuration or seeds disagree with the study",
        )
    return paths


def _clean_revision(repo):
    require((repo / ".git").exists(), "Preflight requires a Git checkout root")
    git = _git_record(repo=repo)
    require(
        re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", git["commit"])
        and git["dirty"] is False,
        "Preflight requires a clean committed fitting checkout",
    )
    return git["commit"]


def _study_at_revision(repo, revision, allow_synthetic):
    path = required_file(repo, STUDY_PATH)
    _verified_blob(repo, revision, STUDY_PATH, fingerprint(path))
    study = load_study(path, git_root=repo, allow_synthetic=allow_synthetic)
    if study.production:
        _committed_record(repo, revision, STUDY_PATH, STUDY_RAW)
        selection = study.sources["final_selection"]
        for name, digest in (
            (selection["path"], selection["raw_sha256"]),
            (PROMOTION_PATH, PROMOTION_RAW),
        ):
            _committed_record(repo, revision, name, digest)
            require(
                fingerprint(required_file(repo, name)) == digest,
                f"Checkout differs from frozen record: {name}",
            )
    return study


def _read_partition(phase, expected, manifests, files, verify):
    name = expected["partition"]
    path = opensarship_torch_manifest(Path("historical_archive"), name)
    relative = path.as_posix()
    require(manifests[name]["path"] == relative, f"Unexpected {name} manifest path")
    contents = verify(path, "manifest", read_bytes=True)
    require(
        same_record(manifests[name], {"path": relative, **files[relative]}),
        f"Incorrect frozen {name} manifest fingerprint",
    )
    identifiers = parse_manifest(contents.decode("utf-8-sig"))
    validate_unique(identifiers, partition=name)
    match_fields(
        expected,
        {
            "samples": len(identifiers),
            "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
        },
        f"{phase} sample count or ordered identifier fingerprint",
    )
    return relative, identifiers


def _verify_fitting_inputs(bundle, inputs):
    _, files, verify = input_files(
        bundle, expected_inventory_sha256=inputs["dataset_inventory_sha256"]
    )
    phases = inputs["phases"]
    manifests = {
        phase: _read_partition(phase, phases[phase], inputs["manifests"], files, verify)
        for phase in ("fitting", "validation", "entire_train")
    }
    keys = {
        phase: set(map(normalize_identifier, identifiers))
        for phase, (_, identifiers) in manifests.items()
    }
    train, valid = keys["fitting"], keys["validation"]
    require(train.isdisjoint(valid), "Fitting and validation identifiers overlap")
    require(
        keys["entire_train"] == train | valid,
        "entire_train must be the exact union of fitting and validation identifiers",
    )

    scenes, labels_by_phase, paths_by_phase, digests = {}, {}, {}, {}
    for phase, (manifest, identifiers) in manifests.items():
        paths, labels = {manifest}, []
        for identifier in identifiers:
            image, xml, coordinates = sample_reference(identifier)
            image, xml = Path("OpenSARShip") / image, Path("OpenSARShip") / xml
            verify(image, "tiff")
            if xml not in scenes:
                scenes[xml] = parse_ship_xml(verify(xml, "xml", read_bytes=True))
            paths.update((image.as_posix(), xml.as_posix()))
            labels.append(match_label(scenes[xml], coordinates))
        paths_by_phase[phase] = paths
        labels_by_phase[phase] = dict(
            zip(map(normalize_identifier, identifiers), labels, strict=True)
        )
        digest = digests[phase] = _label_digest(identifiers, labels)
        match_fields(
            phases[phase],
            {"class_counts": list(fitting_class_counts(labels))},
            f"{phase} class counts",
        )
        frozen_digest = phases[phase]["ordered_identifier_labels_sha256"]
        require(
            frozen_digest is None or digest == frozen_digest,
            f"Incorrect {phase} ordered identifier-label fingerprint",
        )
    require(
        labels_by_phase["entire_train"]
        == labels_by_phase["fitting"] | labels_by_phase["validation"],
        "entire_train labels disagree with verified fitting and validation labels",
    )

    expected = inputs["input_file_fingerprints"]
    for arm, paths in (
        ("strategy_a", paths_by_phase["fitting"] | paths_by_phase["validation"]),
        ("strategy_b_expected", paths_by_phase["entire_train"]),
    ):
        mapping = {path: files[path] for path in paths}
        counts = Counter(file["kind"] for file in mapping.values())
        common = {
            path: file for path, file in mapping.items() if file["kind"] != "manifest"
        }
        require(
            counts
            == {
                kind: expected[arm][f"{kind}_count"]
                for kind in ("manifest", "tiff", "xml")
            }
            and record_sha256(mapping) == expected[arm]["input_files_sha256"],
            f"Incorrect {arm} fitting input mapping",
        )
        require(
            record_sha256(common) == expected["tiff_and_xml_input_files_sha256"],
            "Incorrect common TIFF/XML fingerprint",
        )
    return digests["entire_train"]


def publish_fitting_preflight(
    bundle_root, output, *, git_root=_REPO, allow_synthetic=False
):
    """Verify inputs and publish schema-v1 evidence without replacing an existing file."""
    destination = _output_path(output)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite fitting preflight: {destination}")
    repo = local_directory(git_root)
    revision = _clean_revision(repo)
    study = _study_at_revision(repo, revision, allow_synthetic)
    paths = verify_fitting_configurations(study, repo, revision=revision)
    bundle = local_directory(bundle_root)
    require(
        not destination.is_relative_to(bundle),
        "Preflight output must be outside the input bundle",
    )
    dataset, archive = _input_roots(bundle)
    digest = _verify_fitting_inputs(bundle, study.record["inputs"])
    evidence = {
        "schema_version": 1,
        "study_canonical_sha256": study.canonical_sha256,
        "fitting_revision": revision,
        "original_input_roots": {
            "dataset_root": str(dataset),
            "archive_root": str(archive),
        },
        "entire_train_ordered_identifier_labels_sha256": digest,
        "configuration_paths": paths,
    }

    def recheck():
        require(
            _clean_revision(repo) == revision,
            "Fitting revision changed during preflight",
        )

    _publish_new_record(destination, evidence, recheck)
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path("/bundle"))
    parser.add_argument("--git-root", type=Path, default=_REPO)
    parser.add_argument(
        "--output", type=Path, required=True, help="New preflight JSON path"
    )
    args = parser.parse_args(argv)
    try:
        evidence = publish_fitting_preflight(
            args.bundle_root, args.output, git_root=args.git_root
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Fitting preflight error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Published {args.output} for fitting revision {evidence['fitting_revision']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
