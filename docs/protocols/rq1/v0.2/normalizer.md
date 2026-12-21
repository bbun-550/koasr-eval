# RQ1 pilot text normalizer

Historical v0.2 implementation notes. The active implementation and resolved
policy are documented in [v0.3-pilot](../v0.3/normalizer.md).

`src/koasr_eval/text/ksponspeech.py` parses dataset annotations before the
shared `normalize_base` function in `src/koasr_eval/text/normalizer.py`.
Both references and hypotheses use the same Base transformation. The source
policy is DEC-003 and the project's Korean normalization design, version
`v0.2-pilot`. This version is a pilot freeze, not the final evaluation freeze.

The parser selects orthographic text from KsponSpeech `(orth)/(phon)` pairs and
retains a separate phonetic rendering. It removes standalone `b/`, `l/`,
`o/`, and `n/` event marks, but keeps spoken filler and repeated text while
removing their `/` and `+` annotation marks. `u/` and a word-final `*` exclude
the reference. Unparsed parentheses require review. The [KsponSpeech corpus
paper](https://doi.org/10.3390/app10196936) describes these annotation
families; this implementation does not infer words from uncertain audio.

The common transform applies NFC, explicit Unicode White_Space mapping,
invisible/control-character handling, casefolding, the fixed numeric-symbol
allowlist, punctuation-to-space conversion, and Latin-internal apostrophe or
hyphen removal in the documented order. A nonnumeric technical expression
such as `C++`, `R&D`, or `A/B` is preserved and marked `review`, never silently
rewritten. Normalization events include rule IDs, code points where relevant,
and counts. The raw input and parser result are retained in immutable return
objects. `P1` splits Base on ASCII spaces, `P2` uses Unicode code points with
spaces, and `P3` uses the same Base after removing only ASCII spaces.

The available policy does not define a complete unit lexicon or a way to
distinguish repetition, fragments, and self-correction from the `+` marker
alone. The implementation records `contains_unit_candidate` for the explicit
unit examples in the design and `contains_plus_disfluency` for `+`; it does
**not** claim that absent flags prove absence of units or identify a subtype.
No-numeric, Fluent-only, and Clean-text sensitivity sets must not rely on
those negative flags until their classification criteria are fixed and tested.

Verification uses synthetic policy fixtures and the KsponSpeech `dev` split
only. Evaluation split transcripts are not inspected to alter rules. This
module performs no scoring; WBS 2.3 will consume its outputs after the
remaining review and sensitivity-set decisions are fixed.
