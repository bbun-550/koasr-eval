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

When the pinned backend's consecutive timestamp branch would leave an audio
window's position unchanged, the adapter retries that window once without
timestamps. Both models use this same rule and retain the configured precision
and temperature. The run summary reports recovered windows.

For a complete evaluation split, prepare using its evaluation selection with
`--model-config` and run `predict` followed by `score`. See the [CLI guide][cli]
for the artifact layout and scoring retry procedure.

## MLX Whisper medium

`mlx-medium.yaml` uses the same MLX adapter, GPU, FP16, and Korean decoding
settings as `mlx-small.yaml`. Download `config.json` and `weights.npz` from the
fixed [medium revision][medium] into a separate local checkpoint directory.
Use the same split selection and development manifest as in the small example,
pass `--model-config configs/models/whisper/mlx-medium.yaml` to `prepare`, and
point `predict --model-dir` at the medium checkpoint. Use a new run directory.
Keep the same locked runtime with `uv run --locked --extra data --extra mlx`.

Before comparing the two runs, check that `run.json` identifies the same dataset
and split and that `manifest_sha256` matches. The resolved configuration hashes
record each model's own checkpoint and decoding settings. Development predictions
use `data-smoke`. The official evaluation splits use the saved-prediction scoring
workflow in the [CLI guide][cli].

[checkpoint]: https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e
[medium]: https://huggingface.co/mlx-community/whisper-medium-mlx/tree/7fc08c4eac4c316526498f147dfdee6f6303f975
[cli]: ../../../docs/getting-started/README.md#score-saved-predictions
