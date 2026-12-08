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
