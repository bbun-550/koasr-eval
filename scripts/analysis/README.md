# Analysis scripts

Rescoring, bootstrap aggregation, error analysis, and calibration analysis.

## WBS 3.4 efficiency measurement

Run on the 32 GiB M1 Pro connected to AC with low-power mode disabled. Close
competing workloads. Use the locked Apple Silicon environment with the data
and mlx extras, the pinned local checkpoints and all six completed WBS 3.3 runs.

```sh
caffeinate -i python scripts/analysis/benchmark_efficiency.py \
  --assets "$PWD" --data-root ../koasr-data \
  --output outputs/runs/wbs-3.4-efficiency-001
```

The output directory must be new. Each split's plan records its source manifest
hash, exact model pins, audio identifiers, PCM hashes and sample durations.
The runner draws 25 utterances from each duration quartile, then draws three
disjoint warm-up utterances. All six four-utterance pilots must validate before
the measured rounds start. Each model gets a fresh process per round, with the
same within-round utterance order. Small runs first in rounds 1 and 4.
Retain interrupted attempts separately and use a fresh output path for a rerun.

Timing starts with verified in-memory PCM and ends after final text and GPU
synchronization. Batch size and concurrency are one. Each comparison CSV
reports the median of four round-level corpus RTFs and interpolated utterance
p50/p95 latencies, the RTF range, and median and maximum memory peaks. MLX
peak covers active allocations during measured inference, including weights.
Darwin peak RSS covers the worker's lifetime including model load and warm-up.
The medium/small row divides the corresponding summaries. Original timings,
text hashes, recovery counts, hardware, runtime versions and power checks are
in the round JSON files. Keep local run outputs and audio out of Git.
