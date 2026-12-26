# RQ1 paired comparison

Prepare, predict and score both pinned Whisper models for each of `eval_clean`,
`eval_other` and Zeroth `test`. Use `configs/experiments/rq1/eval-clean.yaml`,
`eval-other.yaml` and `zeroth-test.yaml`, respectively. Check that the two
manifests are byte-identical before inference. Keep inference and comparison
artifacts in local ignored output paths.

Compare one split at a time. Model A is `small`, so positive deltas mean
`small` has the higher error rate. Model B is `medium`.

```bash
uv run --locked --extra data python scripts/analysis/compare_rq1.py \
  --model-a outputs/runs/wbs-3.3-eval-clean-small-001/score-001 \
  --model-b outputs/runs/wbs-3.3-eval-clean-medium-001/score-001 \
  --output-dir outputs/runs/wbs-3.3-compare-eval-clean
```

Pass `--speaker-parquet /path/to/zeroth-korean/test-00000-of-00001.parquet`
for Zeroth. The program checks the shard's pinned digest and complete
utterance-to-speaker mapping. KsponSpeech uses paired utterance resampling
because the evaluation distribution has no verified speaker/session key.
Its intervals assume independence between utterances. Zeroth uses whole
speaker clusters. Interpret intervals from a small number of speakers with
appropriate caution.

The comparison verifies official reports and bound source SHA-256 hashes,
common protocol, settings, complete paired keys, reference eligibility, and
numerators and denominators reconstructed from Primary score rows. It rejects
synthetic and incomplete score bundles. The score directory is a child of
the prepared run directory and uses the CLI's default artifact file names.

Each draw resamples the same units for both models and all three protocols.
Micro errors and reference counts are summed in each draw. The default 5,000
draws and seed 20261208 produce linear-percentile 95% intervals for P1/P2/P3
deltas and the primary contrast `(A−B)P2 − (A−B)P3`. `comparison.csv` gives
percent rates and percentage-point deltas. `comparison.json` retains the
unrounded rates, counts, exclusion reasons, auxiliary reports, rank reversal
frequency and input provenance. The individual reports record their
point estimates, with the intervals stored in the comparison bundle.
