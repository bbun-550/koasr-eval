# Whisper configurations

Pin the model identifier or revision, language, task, decoding parameters,
precision, and backend-specific options.

## MLX Whisper small

`mlx-small.yaml` pins the multilingual Whisper small checkpoint, `mlx-whisper`
version, Metal GPU, FP16 and Korean decoding settings. Install the optional
runtime on Apple Silicon with `uv sync --locked --extra data --extra dev --extra mlx`.
Keep the downloaded model directory outside tracked files. Use `config.json`
and `weights.npz` from the exact [checkpoint revision][checkpoint]. The adapter
checks the SHA-256 of both files before using them. The run does not fetch a
model from the network.

Run 001 provides the pinned 32-sample development manifest. With that file
already generated, prepare and transcribe each split independently:

```bash
export KOASR_DATA_ROOT=/path/to/koasr-data
uv run koasr-eval prepare \
  --config configs/experiments/rq1/kspon-dev-smoke.yaml \
  --model-config configs/models/whisper/mlx-small.yaml \
  --development-manifest outputs/data-prep/p1-exp-001-run-001.jsonl \
  --run-dir outputs/runs/whisper-small-kspon-dev
uv run koasr-eval predict \
  --run-dir outputs/runs/whisper-small-kspon-dev \
  --model-dir /path/to/local/whisper-small-mlx
```

For the Zeroth sample, select `zeroth-train-smoke.yaml` and a new run directory.
Zeroth needs `ffmpeg` on `PATH`. `predict` writes `run.json`,
`predictions.jsonl`, and `inference-environment.json`. It returns `3` when the
run has failed or incomplete predictions. Input and operational errors before
inference return `1`. An interrupted attempt keeps any existing files. Restart
in a new prepared directory. Development runs retain `dev` or `train` and use
`run_kind: data-smoke`. Their predictions stay local.

For a complete evaluation split, prepare using its evaluation selection with
`--model-config` and run `predict` followed by `score`. See the [CLI guide][cli]
for the artifact layout and scoring retry procedure.

[checkpoint]: https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e
[cli]: ../../../docs/getting-started/README.md#score-saved-predictions
