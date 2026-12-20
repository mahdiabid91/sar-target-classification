# Security policy

## Supported versions

This is a research repository without releases. Only the latest commit on
`main` is supported.

## Reporting a vulnerability

Please report security problems privately and do not open a public issue. Use
GitHub's private vulnerability reporting: open the repository's **Security**
tab and choose **Report a vulnerability**
([direct link](https://github.com/mahdiabid91/sar-target-classification/security/advisories/new)).

If that option is not available, open a public issue that says only that you
have a security report and asks for a private way to send it. Do not include
details in the issue.

This is a personal project maintained on a best-effort basis. I aim to
acknowledge a report within about a week, but I cannot promise a fix schedule.

## What is in scope

Vulnerabilities in the code or automation of this repository, for example:

- unsafe handling of files and paths in the data bundling, verification and
  campaign tools, or in `scripts/dgx_run.sh`;
- code execution or unsafe deserialization when loading checkpoints or
  evidence records;
- problems in the CI workflow, such as excessive permissions.

## Handling untrusted inputs

The tools are written for the official OpenSARShip data and for evidence
produced by this project. Do not point them at files you do not trust. Model
checkpoints are loaded with PyTorch's restricted `weights_only` mode, but
treat checkpoints and archives from unknown sources with caution. TIFF and XML
files are parsed with third-party and standard-library parsers.

## Out of scope

Vulnerabilities in third-party dependencies (report them upstream), and
scientific or methodological disagreements (use the issue tracker).
