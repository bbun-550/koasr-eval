# Saved-prediction scoring (WBS 2.3)

The scorer consumes one manifest, terminal run, prediction JSONL, and resolved
configuration for exactly one evaluation split. It validates v0.1 inputs,
actual manifest/config hashes, run/sample joins, unique IDs, finite numbers,
sample durations, and the frozen v0.3 protocol. A real evaluation requires all
3,000 eval_clean, 3,000 eval_other, or 457 Zeroth-Korean test records. Small
synthetic checks require an explicit flag and carry `synthetic-validation`
in diagnostics and reports.

## Distance and eligibility

`metrics/edit_distance.py` implements unit-cost Levenshtein. Reverse traceback
selects match, substitution, deletion, then insertion when predecessors tie.
The version is `levenshtein-v0.1`; the recorded policy is
`traceback-from-end:match-substitute-delete-insert`. Reversing `가 나` to
`나 가` therefore gives two substitutions for P1. Alignment includes every
match and error with zero-based normalized token indices. Deletions have a
null hypothesis side; insertions have a null reference side. P2 indices count
Unicode code points including ASCII spaces, while P3 indices address no-space
text. Reconstruct the protocol token sequences from the inline alignment.

P1/P2/P3 derive from the same reference/hypothesis Base pair. Reference-only
eligibility and unit uncertainty follow v0.3. A hypothesis review is diagnostic
and remains scored. A successful empty hypothesis is a full deletion. Empty
references remain excluded, with nonempty output recorded separately as
`empty_reference_hallucination`. Rates are fractions `(S+D+I)/N`; insertion
errors can produce rates above 1. No clipping or percentage conversion occurs.

Aggregate by summing S/D/I/N, never by averaging utterance rates. Primary and
No-numeric/Fluent-only/Clean-text are separate. A zero-denominator auxiliary
set has `status: unavailable`, `error_rate: null`, and `reason: empty_subset`.
The same exclusion accounting covers every manifest sample in each set.

## Files and publication gate

Use a committed, clean checkout so the output records the exact scoring commit:

```sh
uv run python scripts/score_predictions.py \
  --manifest outputs/data-prep/zeroth-test.jsonl \
  --run outputs/runs/inference/run.json \
  --predictions outputs/runs/inference/predictions.jsonl \
  --resolved-config outputs/runs/inference/resolved-config.yaml \
  --output-dir outputs/runs/scoring-new
```

The resolved config can contain protocol fields at the top level or under
`protocol`; its actual bytes must match `run.resolved_config_sha256`. Input
versions, P1/P2/P3 tokenization, and reference-only eligibility must match the
implemented policy. The script never performs inference or changes inputs.

Each new immutable output directory contains:

- `scores.jsonl`: one row per manifest sample and P1/P2/P3, with raw/parser/
  normalized text, events, versions, set membership, status, S/D/I/N, and
  **inline full alignment** for scored records. Excluded/missing/failed rows
  have no invented scores or alignment. Prediction failure is distinct from
  an empty successful output.
- `scores.csv`: a flat count/status projection; nested alignment remains in
  JSONL. Empty numeric cells represent unscored rows, not zeros.
- `diagnostics.json`: per-sample status, all-input prediction status,
  unit/review counts, retry IDs/reasons, input/output hashes, scorer metadata,
  and blocking reasons. Missing predictions for reference-excluded samples
  do not change the fixed target.
- `report.json` and `report.csv`: only when every eligible prediction is
  available, the run is completed, Primary is nonempty, and sources have not
  changed. The report is schema-validated and published last with an atomic
  non-overwriting link. An interrupted directory without report.json is not
  a published report.

Missing/failed eligible predictions produce partial scores and diagnostics but
no report; the script exits 2. Invalid input contracts fail before creating the
bundle. Existing output directories are never overwritten. Retry inference
separately and score the new input snapshot into a new output directory.

The report explicitly states that paired bootstrap was not computed. The
predeclared 5,000-repeat paired/cluster comparison remains a later model
comparison step; all per-utterance counts are retained for it. Efficiency
measurement, inference, and the final evaluator CLI are outside WBS 2.3.

Schemas `v0.2/score.schema.json` and `v0.2/report.schema.json` describe these
outputs; root v0.1 schemas and their historical examples are unchanged.
JSON Schema checks structure; tests separately verify alignment/count
identities, Micro aggregation, joins, and report blocking. All text-bearing
files stay Git-ignored. Default tests use synthetic strings, not evaluation
transcripts. Run `uv run pytest tests/unit/test_edit_distance.py
tests/integration/test_scoring.py` to reproduce the core checks.
