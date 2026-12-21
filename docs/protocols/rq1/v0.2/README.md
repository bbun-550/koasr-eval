# RQ1 protocol v0.2

Planned frozen components:

- Base-WER (P1)
- Base-CER with internal spaces (P2)
- No-space CER (P3)
- optional MorphER exploration (P4)
- paired or cluster bootstrap confidence intervals
- spacing-specific auxiliary analysis

The machine-readable pilot configuration is
`configs/protocols/rq1/v0.2-pilot.yaml`. It records the DEC-002 protocol and
DEC-003 normalizer decisions, separate reporting for the three evaluation
splits, corpus-micro aggregation, and the predeclared P2/P3 comparison. P4 is
disabled in this pilot config. This is **not** the final evaluation freeze;
implementation and data checks must pass before promotion.

The [pilot normalizer implementation](normalizer.md) documents the WBS 2.2
parser, common Base transform, tokenization invariants, and unresolved
sensitivity-set classification limits.
