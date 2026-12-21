# RQ1 normalizer v0.3-pilot

The active pilot configuration is `configs/protocols/rq1/v0.3-pilot.yaml`.
It supersedes v0.2 following the policy interview and decision DEC-006.
The historical v0.2 config and artifact examples remain unchanged. This is
a pilot freeze; final evaluation still requires the evaluation freeze gate.

`normalize_reference` parses dataset syntax, retains raw/orthographic/phonetic
text, and returns Base, no-space text, status, exclusion/review reasons,
normalizer and unit-lexicon versions, flags, and counted events. The immutable
`normalize_pair` result also retains the hypothesis and reference-derived
analysis sets. Empty hypotheses remain valid for nonempty references; an
empty reference with a nonempty hypothesis carries the separate
`empty_reference_hallucination` diagnostic.

## Shared Base and symbol rules

Both sides use NFC, the explicit Unicode White_Space table, control/invisible
character handling, casefold, contextual symbols, punctuation-to-space,
Latin-internal apostrophe/hyphen deletion, and ASCII-space collapse. Numeric
and unit spellings and their internal spaces are retained. P1 splits on ASCII
spaces; P2 uses code points including spaces; P3 removes only ASCII spaces.

The number-symbol rule examines adjacent characters instead of any digit in
an entire whitespace token. Decimal points, grouped thousands, fractions,
clock separators, dates, ranges, comparisons, dimensions, signs, currency
prefixes, percentages, and temperature suffixes are preserved in recognized
numeric positions. `100원,감사합니다` becomes `100원 감사합니다`;
`1,000`, `3.14`, `2026-11-10`, `-10℃`, and `85%` retain their symbols.
Malformed grouping (`1,23`), repeated decimal points, and unresolved symbol
expressions retain their symbols and enter review. The grammar is syntactic:
it does not validate calendar dates or infer mathematical meaning.

Known technical patterns consist of ASCII Latin alphanumeric identifiers
joined by `&` or `/`, or identifiers followed by `++` or `#` with an optional
numeric version. `C++`, `C++17`, `C#`, `R&D`, and `A/B` are preserved after
casefold and automatically included. Other symbol expressions, such as
`A+B`, `C+++`, and `A / B`, retain their symbols and require review.
An unresolved reference review prevents primary eligibility; a hypothesis
review is diagnostic and never changes eligibility or the reference sets.

## Unit evidence and analysis sets

The packaged `text/units.py` freezes `units-v0.1`: 개/명/마리/번;
년/월/일/시/분/초; mm/cm/m/km/mg/g/kg/mL/L and their Korean names;
원/달러/엔/유로/%/퍼센트/도/℃; KB/MB/GB/TB and their Korean names.
Matching is casefolded and uses the explicit suffix boundaries in that file.
Arabic numerals and valid Sino-Korean/native-Korean numerals tied to a known
unit give `present`. A bare unit, invalid numeral, unknown Arabic-number unit,
or recognized unit with an unsupported suffix gives `unknown`. Otherwise the
status is `absent` within this frozen scope, not a claim of unrestricted
semantic unit recognition. `삼 킬로그램` is numeric/unit evidence; `일이 많다`
is conservatively unknown and is not asserted to contain a number.

- Primary: included references, including unknown unit status.
- No-numeric: Primary with no number and unit status `absent`.
- Fluent-only: Primary with neither filler nor `+` disfluency evidence.
- Clean-text: No-numeric and Fluent-only with no recorded punctuation,
  numeric/technical/unresolved symbol, or non-speech annotation evidence.

KsponSpeech `+` removes only the annotation mark, retains all spoken text,
and records common disfluency without inventing a subtype. `u/` or ambiguous
pronunciation in either side of a dual transcription excludes the reference.
Annotation events count original occurrences once, not rendered variants.
Speaker/noise symbols and dual syntax follow the
[KsponSpeech corpus description](https://doi.org/10.3390/app10196936).

Keep unknown/review/exclusion counts with each split. Future unit or pattern
additions require discussion, a new version and decision, and regeneration
of pilot artifacts. Evaluation transcripts and model scores do not supply
exceptions. Verification uses synthetic fixtures and development data only;
WBS 2.3 remains responsible for scoring and result storage.
