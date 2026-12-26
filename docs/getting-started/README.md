# Getting started

This guide creates a reproducible local development environment and verifies
the repository scaffold. Dataset acquisition and model installation are
separate procedures and are not required here.

## Prerequisites

- Git
- GNU Make
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- network access for the first Python and dependency download

Do not add API tokens to shell history or tracked files. Copy `.env.example`
to `.env` only when a later workflow requires credentials; `.env` is ignored.

## Clone and install

```bash
git clone git@github.com:bbun-550/koasr-eval.git
cd koasr-eval
make setup
```

`make setup` asks uv to install the reference Python 3.12 interpreter and
syncs the locked development environment into `.venv`. It does not install
packages into the macOS or Linux system Python.

The lockfile is authoritative. If `make setup` reports that `uv.lock` is out
of date, do not bypass `--locked`: update the declared dependencies in
`pyproject.toml`, run `uv lock`, review the lockfile diff, and commit both
files in the same pull request.

## Verify

```bash
make check
```

This runs, in order:

1. `ruff check .`
2. the CPU pytest suite
3. `koasr-eval --help` as a CLI smoke test

The commands can also be run separately:

```bash
make lint
make test
make smoke
```

A successful setup must leave `git status --short` empty. `.venv`, caches,
credentials, raw audio, model weights, and generated run outputs must remain
untracked.

## Supported Python versions

The package metadata supports Python 3.10 through 3.12. Python 3.12 is the
reference local version selected by `.python-version`; CI is responsible for
the lower-version compatibility checks.

## Score saved predictions

To produce predictions on Apple Silicon, see the [MLX Whisper setup and run
commands](../../configs/models/whisper/README.md#mlx-whisper-small).

Use the repository checkout and `make setup`. The data loader uses the `data`
extra for Zeroth-Korean Parquet files and requires `ffmpeg` on `PATH` for its
FLAC decoder. Each run directory represents one dataset and split.

```bash
uv run koasr-eval prepare \
  --config configs/experiments/rq1/eval-clean.yaml \
  --data-root /path/to/koasr-data \
  --run-dir outputs/runs/kspon-clean-001
```

`--data-root` can also be set with `KOASR_DATA_ROOT`. The example selects
KsponSpeech `eval_clean`. For other runs, use a YAML selection with
`ksponspeech` / `eval_other` or `zeroth-korean` / `test` and
`protocol_version: v0.3-pilot`. `prepare` reads the pinned source data and
writes `manifest.jsonl` and `resolved-config.yaml`. Its JSON summary includes
the actual `manifest_sha256` and `resolved_config_sha256` for the inference
handoff.

Place the terminal `run.json` and `predictions.jsonl` for those prepared files
in the run directory. See the [synthetic artifact example][artifact-example]
for field names and the [schemas][schemas] for required values. The producer
must record the actual dataset, split, model ID/revision, run ID, and the two
hashes from `prepare`. Each prediction row uses that run ID and the manifest's
sample ID and duration. The example's placeholder identifiers, versions and
hashes must be replaced with values from the actual run. Run scoring from a
committed, clean checkout so the report records the exact scorer revision.

```bash
uv run koasr-eval score --run-dir outputs/runs/kspon-clean-001
```

The default attempt writes a flat CSV, detailed JSONL, and diagnostics in
`score-001/`. A complete eligible prediction set also produces report JSON
and CSV. The command prints a JSON summary with the output path and retry IDs.
Full split counts apply by default. Explicit `--synthetic` allows small
test fixtures and labels their reports `synthetic-validation`.

For a blocked attempt, use `diagnostics.json` to identify missing or failed
predictions. Save a complete, corrected prediction snapshot and use a new
attempt name. Supply `--run-json` as well if the terminal run metadata needed
to be updated after retrying inference. Keep the original files for tracing
the first attempt.

```bash
uv run koasr-eval score \
  --run-dir outputs/runs/kspon-clean-001 \
  --attempt 002 \
  --predictions outputs/runs/kspon-clean-001/predictions-retry.jsonl
```

Exit code `0` means the command completed, `1` means an input or operational
error, `2` means invalid CLI arguments, and `3` means the score attempt wrote
diagnostics and withheld the report. Both commands refuse to overwrite an
existing run or attempt. Paths passed to commands are relative to the working
directory. Files under `outputs/runs/` are local and Git-ignored. Run the
commands independently for each evaluation split.

[artifact-example]: ../../examples/artifacts/v0.1/sample-bundle.json
[schemas]: ../../schemas/README.md

## Troubleshooting

### The system Python is older than 3.10

Run `make setup`. uv installs and selects Python 3.12 for this project, so the
system Python version is not used.

### `uv` or `make` is not found

Install the missing prerequisite and restart the shell so its executable is
on `PATH`. Do not replace the locked workflow with an unrecorded global pip
installation.

### Dependency resolution changes unexpectedly

Confirm that the current branch intentionally changes `pyproject.toml`. A
normal clone should use `make setup`, which refuses to rewrite `uv.lock`.

## Cleaning local tool caches

```bash
make clean
```

This removes only the repository-local pytest, ruff, build, and distribution
caches named in the Makefile. It does not remove `.venv`, datasets, models,
or experiment outputs.
