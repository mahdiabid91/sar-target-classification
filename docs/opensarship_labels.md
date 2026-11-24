# OpenSARShip label reconstruction and verification

## Evidence and historical semantics

Audited on 2026-11-24 against the read-only archive:

- `dev/libs/data_preprocessing/OSS_preprocessing_torch.py`,
  `prepare_data_tensor_OSS`, especially the coordinate/XML/label loop.
- `dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py`,
  data selection and sorting by ship type, with the same matching loop.
- `paper/sensors-24-07954-v2.pdf`, section 4.2 (pp. 13–15), Table 11 (p. 15).
- The 22 available GRD `Ship.xml` documents, inspected read-only. All have
  `ShipList/ship` records with coordinates under `SARShipInformation` and
  `Elaborated_type` under `MarineTrafficInformation`. No missing coordinate/label
  fields or duplicate coordinate pairs were found in these GRD documents.

The historical identifier is `scene/Patch_Cal/Cargo_x<X>_y<Y>.tif` (originally
backslash-separated). The loop extracts X between the last `x` and `_y`, and Y
after the last `y` up to `.tif`. It removes the filename and patch directory,
then opens `scene/Ship.xml`. It compares X/Y **as strings** to `Center_x` and
`Center_y` in XML, using parallel global lists in document order. At the first
match it reads the corresponding `Elaborated_type`. The class order is Cargo=0,
Bulk Carrier=1, Container Ship=2. A `Cargo_` filename does not establish the class.

The coordinates are scene center pixel identifiers, not latitude/longitude or
indices within the patch. Neither code nor inspected metadata establishes a need
for a pixel-origin conversion: do not add/subtract one, swap axes, round, use
nearest neighbors, or coerce `012` into `12`. A numeric pixel-origin convention
(zero-based versus one-based) is unnecessary for exact identifier matching and
has not been independently established here.

The paper associates classes with `Elaborated_type` and selects GRD, VV, dimensions
greater than 70 in both axes, and the three classes. It does not define the
coordinate join; that procedure comes from source and XML evidence. Pixel
preprocessing, polarization/channel verification and dimension checks are deferred.

## Portable implementation and explicit failures

`data/opensarship.py` accepts either path separator, parses coordinates from the
basename, constructs relative `pathlib` paths, and uses standard-library XML
parsing with the file's encoding declaration. It associates fields within each
`ship` record rather than aligning potentially incomplete global lists.
`opensarship_class_label(identifier, dataset_root)` returns the historical integer
label. The dataset root is always a caller argument.

Successful joins preserve established historical semantics. Error handling is
deliberately explicit: `OpenSARLabelError.code` distinguishes invalid identifiers,
missing/unreadable XML, malformed XML, invalid metadata, unmatched coordinates,
ambiguous coordinates and unsupported labels. Missing/empty/duplicate coordinate
or label elements invalidate the scene, including malformed unrelated records;
coordinates must contain only digits, preserving leading zeros. Attribute-only substitutes, unexpected
schemas/namespaces and non-exact class strings are not guessed or coerced.
Other valid ship types may exist in a scene but cannot label a selected sample.

Duplicate coordinates fail even if both labels agree. Historically the first match
won; absent matches could run beyond the lists, and unsupported labels remained
`-1`. We do not reproduce these silent/accidental failure behaviors. No such
exceptions were required for the recovered samples.

## Read-only verification results

Run `python -m sar_classification.data.verify_opensarship` with explicit
`--dataset-root` and `--archive-root` arguments (set `PYTHONPATH=src`). The utility
uses only the recovered `BCC_GRD_min70_torch` manifests, validates their membership
and counts, caches XML per scene, checks files without loading pixels, and emits
JSON to stdout. Exit status is 1 for incomplete checks or manifest errors. A label
may resolve even when its image is missing; file availability is checked separately.
An inaccessible root is reported as `dataset_unavailable`, never as verified data.

The [recorded JSON report](opensarship_verification.json) was produced on
2026-11-24 against the separately stored dataset path supplied for Task 3.
It lists both complete scene sets, not merely their counts:

- 41 `Ship.xml` files in total, 22 in GRD scene directories.
- All 22 scene identifiers referenced by the manifests exactly equal the available
  GRD directory identifiers; no missing or extra GRD scenes.
- All 842 distinct referenced image files and corresponding XML files are present.
- Zero unresolved labels, missing images/XML, ambiguous matches or other issues.

| Class | Train | Validation | Entire training | Test |
| --- | ---: | ---: | ---: | ---: |
| Cargo | 99 | 25 | 124 | 31 |
| Bulk Carrier | 335 | 84 | 419 | 105 |
| Container Ship | 104 | 26 | 130 | 33 |
| Total | 538 | 135 | 673 | 169 |

Every distribution matches Table 11 exactly. Entire training is checked separately
and repeats train/validation samples by design; summing all four rows of partition
results would double count those samples.

This verifies availability and reconstructible metadata labels, not pixel validity,
dataset byte identity, absence of vessel/scene leakage, or training reproducibility.
Cross-partition scenes can recur; scene-set equality does not establish independent
ships. Original RNG state, run environments/checkpoints and publication-run
provenance remain unresolved. No preprocessing or training was performed.
