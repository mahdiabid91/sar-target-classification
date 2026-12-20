# Contributing

This is a personal research repository that preserves the evidence for a set
of frozen studies. Bug reports, reproducibility reports and focused fixes are
welcome. Because published results depend on exact file contents and Git
history, some changes are not possible. Read [PRESERVATION.md](PRESERVATION.md)
first. In short:

- Do not edit frozen protocols, existing results, configurations or the
  production measurement code, and do not rewrite history.
- New documents, tests and bug fixes in new code are fine. Open an issue
  before any change to existing source under `src/sar_classification/`,
  because it can affect recorded fingerprints.

## Set up

Follow the [Quick start](README.md#quick-start) in the README. Use a full Git
checkout, not a shallow clone, because the provenance tests read frozen
configuration blobs by commit ID.

## Check your change

Run these before opening a pull request:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -p no:cacheprovider tests/test_cnn.py tests/test_cnn_lstm.py \
  tests/test_preprocessing.py tests/test_labels.py tests/test_manifests.py
```

The complete suite (`python -m pytest -p no:cacheprovider`) runs about 2,000
tests and is long, so run it when you change shared code and rely on CI
otherwise. On hosts that fail the static INT8 numerical check, the static INT8
tests are skipped by design (see
[Continuous integration](README.md#continuous-integration)). If pytest cannot
create its temporary directory, pass `--basetemp` with a writable folder.

Then confirm that the change only adds files, as described in section 8 of
[PRESERVATION.md](PRESERVATION.md).

## Data and artifacts

Do not commit datasets, tensors, checkpoints, run directories or credentials.
The OpenSARShip dataset is obtained from its providers (see
[NOTICE](NOTICE)). Describe the data you used in your report, never attach it.

## Pull requests

Keep them small and explain what changed and why. Mention the tests you ran.
By contributing you agree that your contribution is licensed under the
[MIT License](LICENSE) and that you have the right to submit it.

Questions and reports go to the
[issue tracker](https://github.com/mahdiabid91/sar-target-classification/issues).
Security problems follow [SECURITY.md](SECURITY.md) instead.
