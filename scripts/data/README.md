# Data scripts

Dataset acquisition checks, extraction, manifest creation, and validation.

`run_p1_exp_001.py` reads the fixed Zeroth-Korean train and KsponSpeech dev
samples without altering the source files. It requires the `data` extra and
`ffmpeg` on `PATH` for embedded FLAC decoding:

```sh
uv run --extra data python scripts/data/run_p1_exp_001.py \
  --data-root "$KOASR_DATA_ROOT" \
  --manifest outputs/data-prep/p1-exp-001-run-001.jsonl
```

The output is deliberately Git-ignored because it includes source transcripts.
The script refuses to overwrite an existing manifest. Run it a second time
with a different manifest filename and compare the printed SHA-256 values to
check deterministic output. It never reads the evaluation splits.

`build_evaluation_manifest.py` reads one complete evaluation split at a time:
KsponSpeech `eval_clean` (3,000), `eval_other` (3,000), or Zeroth-Korean `test`
(457). It checks pinned source checksums, source IDs and transcripts, audio
format, decoded sample counts, and the exact KsponSpeech evaluation PCM policy.
It writes schema v0.1.0 JSONL only under the Git-ignored `outputs/data-prep/`
directory and refuses to overwrite an existing file. It requires the `data`
extra and `ffmpeg` on `PATH` for Zeroth-Korean FLAC decoding.

```sh
uv run --extra data python scripts/data/build_evaluation_manifest.py \
  --data-root "$KOASR_DATA_ROOT" --dataset ksponspeech --split eval_clean \
  --manifest outputs/data-prep/kspon-eval-clean.jsonl
uv run --extra data python scripts/data/build_evaluation_manifest.py \
  --data-root "$KOASR_DATA_ROOT" --dataset ksponspeech --split eval_other \
  --manifest outputs/data-prep/kspon-eval-other.jsonl
uv run --extra data python scripts/data/build_evaluation_manifest.py \
  --data-root "$KOASR_DATA_ROOT" --dataset zeroth-korean --split test \
  --manifest outputs/data-prep/zeroth-test.jsonl
```

Use distinct output names for repeat runs and compare the printed manifest
SHA-256 values. These files contain restricted source transcripts and must
never be committed. A missing, duplicate, or invalid item fails the whole
split; there is no silent exclusion. This script performs no inference or
scoring.

`verify_dev_normalization.py` applies normalizer `v0.3-pilot` to exactly the
32 pinned Run 001 development IDs. It rejects evaluation IDs, missing rows,
and duplicates. It prints only aggregate statuses, analysis-set counts, and
the deterministic normalized SHA-256. An optional local output retains raw,
parser and normalized text, versions, counted events, and reference-derived
analysis sets:

```sh
uv run python scripts/data/verify_dev_normalization.py \
  --source outputs/data-prep/p1-exp-001-run-001.jsonl \
  --output outputs/data-prep/normalization-v0.3-pilot.jsonl
```

The output must be a new file under `outputs/data-prep/` and contains restricted
transcripts. Compare hashes across Python 3.10/3.12; retain historical files.
See `docs/protocols/rq1/v0.3/normalizer.md` for policy and unit-scope limits.
