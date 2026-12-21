# Artifact schemas

WBS 2.3 adds `v0.2/score.schema.json` and `v0.2/report.schema.json` (version
`0.2.0`) for inline alignment, scorer metadata, failure/missing status, analysis
sets, and null error rates for empty auxiliary sets. The original root v0.1
schemas and examples remain valid historical contracts. Manifest/run/prediction
inputs continue to use `0.1.0`; each artifact is independently versioned.
See `docs/metrics/scoring.md` for semantic checks and publication gates.

JSON Schema Draft 2020-12 defines one-record contracts for:

- `manifest.schema.json`
- `run.schema.json`
- `prediction.schema.json`
- `score.schema.json`
- `report.schema.json`

Each original schema has `schema_version: 0.1.0` and a versioned URN `$id`. JSONL
artifacts validate one line at a time. The synthetic bundle in
`examples/artifacts/v0.1/sample-bundle.json` and the contract tests show valid
records. Run `uv run pytest tests/unit/test_artifact_schemas.py` after
`make setup` to validate the schemas and examples.

Artifact chain: `manifest -> run -> prediction -> score -> report`. Inference
stores raw predictions separately from normalization and scoring, allowing a
new scoring policy to reuse predictions. Reports cover exactly one evaluation
split; `eval_clean`, `eval_other`, and Zeroth-Korean `test` are never combined.
P1/P2/P3 are required report results; P4 remains optional and exploratory.

These schemas check shape, allowed splits, required fields, and basic ranges.
They do **not** verify cross-file joins, actual SHA-256 values, `sample_count /
sampling_rate_hz == duration_seconds`, or `error_rate == (S+D+I)/N`. WBS 2
implements those semantic checks. A passing schema is not evidence of model
accuracy or dataset integrity.

Real manifest, prediction, and score artifacts may include restricted source
text or model outputs. Keep them in ignored local outputs; do not commit them.
Only synthetic fixtures and reviewed aggregate reports can be committed.
`P1-EXP-001` predates schema v0.1 and is not claimed to conform retroactively.
