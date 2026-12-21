# Model bundles and split manifests (release v0.1.0)

**Published as [release v0.1.0](https://github.com/mahdiabid91/sar-target-classification/releases/tag/v0.1.0).** Download the eight assets from the release page.

Release v0.1.0 attaches three trained seed-57 model bundles and an archive of
the original OpenSARShip split manifests to the GitHub release of this
repository. They are not in the Git repository ([NOTICE](../NOTICE), section 5).
This page is the repository's independent record of their digests. Results and
limitations are summarized in the
[top-level README](../README.md#trained-model-bundles-and-split-manifests) and
detailed in the model card inside each bundle. The bundle format and loader are
documented in the [inference guide](inference.md).

## Assets

Sizes in this table are the sizes of the release assets as downloaded, so the
ZIP sizes are compressed.

| Asset | Content | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `sar-opensarship-C2-FP32-seed57-bundle.zip` | C2-FP32 model bundle | 13,694,540 | `3bbb4a3c3ae0429f8fb8bdf42b62143a731cf6533bcafc668ccff0b064f4af38` |
| `sar-opensarship-C2-P25-W-seed57-bundle.zip` | C2-P25-W model bundle | 7,866,369 | `8a6e93a494142a42d51ab595c8ec37738464a78a00b7e662cb2e16908e90499c` |
| `sar-opensarship-L0-FP32-seed57-bundle.zip` | L0-FP32 model bundle | 22,718,222 | `6e650377378bc2a2e1c26f5965c9409debd47bb269752a7bfa2d486bbc13693c` |
| `opensarship-original-split-manifests.zip` | original split manifests (not MIT) | 34,136 | `acdce662d5fffc1f8c9ba988fe124154b78419918122f8639d1ffea7fb1b946b` |
| `USAGE.md` | download, verification and usage instructions | 8,964 | `578d9c1b05f00cce9b1f7c2120747ed879844c3f295a557cdc6888ef712300f8` |
| `RELEASE_CONTENTS_SHA256SUMS.txt` | SHA-256 of every file inside the ZIPs | 2,864 | `0745ce3d8aa1049b55f3eea040939016031dd200d57014a80bf2ffce9e39b8d8` |
| `release_manifest.json` | machine-readable inventory | 21,107 | `cbef371d10ea14edbeabf1355141ce96e5bad1fc5b79c9153931d0391570ee55` |
| `RELEASE_SHA256SUMS.txt` | SHA-256 of the other seven assets | 693 | `be858f93b737fc12f4430761adfcfa549c396b725c46d1364f54280e0ab7c7a4` |

Sizes in the next table are the uncompressed `weights.pt` files inside the
bundles. A pinned weights digest does not authenticate the other `bundle.json`
fields, so both digests are listed.

| Bundle | `weights.pt` bytes (uncompressed) | `weights.pt` SHA-256 | `bundle.json` SHA-256 |
| --- | ---: | --- | --- |
| C2-FP32 | 14,856,530 | `0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736` | `a57465a122f9af74c8ff4763bbd81e959452d3515b27aaa9ff72e202c97888ae` |
| C2-P25-W | 8,522,770 | `b73145c3135850ac60add5c249e4dceadece7cf280a44fedcb9ff3a5b11bcb9e` | `e52c736e3179b6d08959c74b8864096d936f321a8cda1f9d0dd1e306cb78f0a8` |
| L0-FP32 | 24,679,064 | `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` | `ee5c9b01e3b7ebbf25882290f2fb4fdc21d40d447c7894d2d9a60d7d0fb3469d` |

The `weights.pt` digests are those of the registered checkpoints in the tracked
evidence: the
[efficiency footprint table](results/opensarship_definitive_efficiency/dgx/footprint_and_complexity.csv),
the [final-fitting artifact registry](results/opensarship_final_fitting/artifact_sha256.csv)
and the [class-aware pruning selection](results/opensarship_class_aware_pruning/selection.json).

## Verify the assets

Download the eight assets into one directory and run one sequence there. The
expected digest of `RELEASE_SHA256SUMS.txt` is taken from the table above, so this
page is the independent record that the checks start from.

Linux (Bash with GNU coreutils `sha256sum`; other systems need an equivalent
SHA-256 tool):

```bash
(
set -euo pipefail
expected_sums='be858f93b737fc12f4430761adfcfa549c396b725c46d1364f54280e0ab7c7a4'  # RELEASE_SHA256SUMS.txt, from the table above
archives=(
    sar-opensarship-C2-FP32-seed57-bundle.zip
    sar-opensarship-C2-P25-W-seed57-bundle.zip
    sar-opensarship-L0-FP32-seed57-bundle.zip
    opensarship-original-split-manifests.zip
)
[[ $expected_sums =~ ^[0-9a-f]{64}$ ]] || { echo "Set expected_sums first." >&2; exit 1; }
printf '%s  RELEASE_SHA256SUMS.txt\n' "$expected_sums" | sha256sum --strict -c -
sha256sum --strict -c RELEASE_SHA256SUMS.txt
mkdir extracted                      # fails if it already exists
for z in "${archives[@]}"; do unzip -q -n "$z" -d extracted; done
cd extracted
sha256sum --strict -c ../RELEASE_CONTENTS_SHA256SUMS.txt
echo "All checks passed."
)
```

Windows PowerShell 5.1 or PowerShell 7:

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $expectedSums = 'be858f93b737fc12f4430761adfcfa549c396b725c46d1364f54280e0ab7c7a4'  # RELEASE_SHA256SUMS.txt, from the table above
    $archives = @('sar-opensarship-C2-FP32-seed57-bundle.zip',
                 'sar-opensarship-C2-P25-W-seed57-bundle.zip',
                 'sar-opensarship-L0-FP32-seed57-bundle.zip',
                 'opensarship-original-split-manifests.zip')
    function Test-Sha256Sums([string]$SumsFile, [string]$Root = '.') {
        $failed = 0
        foreach ($line in Get-Content -LiteralPath $SumsFile) {
            $expected, $name = $line -split '  ', 2
            $path = Join-Path $Root $name
            $actual = $null
            if (Test-Path -LiteralPath $path -PathType Leaf) {
                $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $path -ErrorAction Stop).Hash.ToLowerInvariant()
            }
            if ($actual -ceq $expected) { "OK      $name" } else { "FAILED  $name"; $failed++ }
        }
        if ($failed) { throw "$failed file(s) listed in $SumsFile failed verification" }
    }
    if ($expectedSums -cnotmatch '^[0-9a-f]{64}$') { throw 'Set $expectedSums first.' }
    $actualSums = (Get-FileHash -Algorithm SHA256 -LiteralPath RELEASE_SHA256SUMS.txt -ErrorAction Stop).Hash.ToLowerInvariant()
    if ($actualSums -cne $expectedSums) { throw 'RELEASE_SHA256SUMS.txt does not match the expected digest' }
    'OK      RELEASE_SHA256SUMS.txt'
    Test-Sha256Sums RELEASE_SHA256SUMS.txt
    New-Item -ItemType Directory -Path extracted | Out-Null   # fails if it already exists
    foreach ($zip in $archives) { Expand-Archive -LiteralPath $zip -DestinationPath extracted -ErrorAction Stop }
    Test-Sha256Sums RELEASE_CONTENTS_SHA256SUMS.txt extracted
    'All checks passed.'
}
```

The sequence stops at the first failure and never extracts an archive whose
digest did not match. The digest of `RELEASE_SHA256SUMS.txt` authenticates that
inventory, the inventory authenticates the other seven assets, and
`RELEASE_CONTENTS_SHA256SUMS.txt` (one of them) authenticates every extracted
file. Only the four archives named in the commands are extracted, into a new
directory `extracted` that must not exist yet. Other files in the download
directory are ignored.

Then load each bundle through the restricted loader with its pinned digest, for
example
`sar-predict --bundle extracted/C2-FP32-seed57 --expect-sha256 <weights.pt SHA-256> --verify-only`.
`USAGE.md` gives the commands for all three bundles and examples of
classification.

## Licence scope

- Each bundle's `weights.pt` and the bundle documentation written for the
  release (`bundle.json`, `MODEL_CARD.md`, `LICENSE_SCOPE.md`, `SHA256SUMS` and
  `INVENTORY.json`) are under the MIT License, Copyright (c) 2026 Mahdi Abid.
  Each bundle contains the licence text and its scope.
- The split manifests and the supplemental label CSV are dataset-derived
  metadata. Their archive is not licensed under the MIT License.
- The MIT License does not cover the OpenSARShip dataset, Sentinel-1 data, the
  2024 paper or third-party software. The weights were learned from OpenSARShip
  data, and using them with that dataset remains subject to the providers'
  terms.
- The research-use cautions in the model cards and the README are guidance.
  They add no conditions to the MIT License.

## Provenance and release revision

| Role | Revision |
| --- | --- |
| Original training and test evaluation (C2-FP32, L0-FP32) | `544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6` |
| Original pruning and fine-tuning (C2-P25-W) | `ebd3666b10aab15680d58d8d0143aeec51b78be7` |
| Packaging and loader verification of `weights.pt` and `bundle.json` (recorded in each `bundle.json`) | `87aad1230f8a7de7b015e0afe7b5d4d38b9b57df` |
| Release revision | The commit named by tag `v0.1.0`, given in the release description |

The first three revisions are verified provenance of the checkpoint bytes, which
are the registered originals. The release revision is a later commit that
contains this page. It is recorded neither here nor in the assets, because both
are fixed before that commit exists. Check it with
`git rev-parse "v0.1.0^{commit}"`.
