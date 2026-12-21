# RQ1 protocol configurations

The active pilot is `v0.3-pilot.yaml` with normalizer `v0.3-pilot` and
`units-v0.1`. It resolves numeric-symbol contexts, reference-only eligibility,
unit uncertainty, common disfluency, and automatic known technical patterns.
See `docs/protocols/rq1/v0.3/normalizer.md`. Retain v0.2 for historical runs.

RQ1 compares Base-WER, Base-CER, and No-space CER under a versioned Korean
normalization policy. Config versions must match `docs/protocols/rq1/`.

`v0.2-pilot.yaml` implements the internal DEC-002 and DEC-003 pilot decisions.
P1/P2/P3 are primary, P4 is disabled and exploratory. The config is not a
claim that the final evaluation protocol has been frozen.
