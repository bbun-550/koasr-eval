"""Versioned pilot normalization, shared by references and hypotheses."""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

from koasr_eval.text.ksponspeech import ParsedReference, parse_ksponspeech, parse_zeroth_korean
from koasr_eval.text.symbols import symbol_contexts
from koasr_eval.text.units import UNIT_LEXICON_VERSION, classify_units

NORMALIZER_VERSION = "v0.3-pilot"
WHITE_SPACE = frozenset(
    [
        *range(0x0009, 0x000E),
        0x0020,
        0x0085,
        0x00A0,
        0x1680,
        *range(0x2000, 0x200B),
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
    ]
)
APOSTROPHES = frozenset("'’")


@dataclass(frozen=True)
class BaseText:
    raw: str
    base: str
    no_space: str
    normalizer_version: str
    unit_status: str
    unit_lexicon_version: str
    events: tuple[str, ...]
    flags: frozenset[str]
    review_reason: str | None


@dataclass(frozen=True)
class NormalizedReference:
    raw: str
    dataset_id: str
    orthographic: str
    phonetic: str | None
    base: str
    no_space: str
    normalizer_version: str
    unit_status: str
    unit_lexicon_version: str
    events: tuple[str, ...]
    flags: frozenset[str]
    status: str
    exclusion_reason: str | None
    review_reason: str | None


@dataclass(frozen=True)
class NormalizedPair:
    reference: NormalizedReference
    hypothesis: BaseText
    sets: frozenset[str]
    diagnostic: str | None


def _event(events: Counter[str], rule: str, character: str | None = None) -> None:
    key = rule if character is None else f"{rule}:U+{ord(character):04X}"
    events[key] += 1


def _event_list(events: Counter[str]) -> tuple[str, ...]:
    return tuple(f"{key}:count={count}" for key, count in sorted(events.items()))


def _latin(character: str) -> bool:
    return "LATIN" in unicodedata.name(character, "") and unicodedata.category(character)[0] == "L"


def normalize_base(raw: str) -> BaseText:
    if not isinstance(raw, str):
        raise TypeError("text must be a string")
    events: Counter[str] = Counter()
    flags: set[str] = set()
    text = unicodedata.normalize("NFC", raw)
    if text != raw:
        _event(events, "N-001:nfc")

    visible = []
    for character in text:
        if character == "\ufeff":
            _event(events, "N-008:remove_bom", character)
        elif character == "\u200b":
            visible.append(" ")
            _event(events, "N-008:zero_width_space", character)
        elif character in {"\u200c", "\u200d"}:
            _event(events, "N-008:remove_joiner", character)
        elif ord(character) in WHITE_SPACE:
            visible.append(" ")
            if character != " ":
                _event(events, "N-002:white_space", character)
        elif unicodedata.category(character).startswith("C"):
            _event(events, "N-008:remove_control", character)
        else:
            visible.append(character)
    text = "".join(visible)

    folded = unicodedata.normalize("NFC", text.casefold())
    if folded != text:
        _event(events, "N-004:casefold")
    text = folded

    contexts = symbol_contexts(text)
    if contexts.technical:
        flags.add("contains_technical_symbol")
    if contexts.review:
        flags.add("contains_unresolved_symbol")
    output = []
    for index, character in enumerate(text):
        if index in contexts.technical | contexts.review:
            output.append(character)
            if unicodedata.category(character)[0] in {"P", "S"}:
                rule = "technical_preserve" if index in contexts.technical else "symbol_review"
                _event(events, f"N-010:{rule}", character)
        elif (
            character in APOSTROPHES | {"-"}
            and index > 0
            and index + 1 < len(text)
            and _latin(text[index - 1])
            and _latin(text[index + 1])
        ):
            _event(events, "N-003:latin_internal_marker", character)
        elif index in contexts.numeric:
            output.append(character)
            flags.add("contains_numeric_symbol")
            _event(events, "N-003:preserve_numeric_symbol", character)
        elif unicodedata.category(character)[0] in {"P", "S"}:
            output.append(" ")
            flags.add("contains_special_symbol")
            _event(events, "N-003:punctuation_or_symbol", character)
        else:
            output.append(character)
    before_collapse = "".join(output)
    base = " ".join(part for part in before_collapse.split(" ") if part)
    if base != before_collapse:
        _event(events, "N-002:collapse_or_trim")
    units = classify_units(text)
    if units.contains_number:
        flags.add("contains_number")
    if units.status == "present":
        flags.add("contains_unit")
    elif units.status == "unknown":
        flags.add("unit_unknown")
    _event(events, f"N-006:{UNIT_LEXICON_VERSION}:{units.status}")
    return BaseText(
        raw=raw,
        base=base,
        no_space=base.replace(" ", ""),
        normalizer_version=NORMALIZER_VERSION,
        unit_status=units.status,
        unit_lexicon_version=units.lexicon_version,
        events=_event_list(events),
        flags=frozenset(flags),
        review_reason="unresolved_symbol" if contexts.review else None,
    )


def normalize_reference(raw: str, dataset_id: str) -> NormalizedReference:
    parsers = {"ksponspeech": parse_ksponspeech, "zeroth-korean": parse_zeroth_korean}
    if dataset_id not in parsers:
        raise ValueError(f"unsupported dataset: {dataset_id}")
    parsed: ParsedReference = parsers[dataset_id](raw)
    normalized = normalize_base(parsed.orthographic)
    exclusion_reason = parsed.exclusion_reason
    if exclusion_reason is None and not parsed.orthographic.strip():
        exclusion_reason = "empty_reference"
    if exclusion_reason is None and not normalized.base:
        exclusion_reason = "empty_after_normalization"
    review_reason = parsed.review_reason or normalized.review_reason
    status = "excluded" if exclusion_reason else "review" if review_reason else "included"
    return NormalizedReference(
        raw=raw,
        dataset_id=dataset_id,
        orthographic=parsed.orthographic,
        phonetic=parsed.phonetic,
        base=normalized.base,
        no_space=normalized.no_space,
        normalizer_version=NORMALIZER_VERSION,
        unit_status=normalized.unit_status,
        unit_lexicon_version=normalized.unit_lexicon_version,
        events=parsed.events + normalized.events,
        flags=parsed.flags | normalized.flags,
        status=status,
        exclusion_reason=exclusion_reason,
        review_reason=review_reason,
    )


def normalize_hypothesis(raw: str) -> BaseText:
    return normalize_base(raw)


def analysis_sets(reference: NormalizedReference) -> frozenset[str]:
    """Fix eligibility from the reference alone, independently of model outputs."""
    if reference.status != "included":
        return frozenset()
    sets = {"Primary"}
    numeric = "contains_number" in reference.flags or reference.unit_status != "absent"
    disfluent = bool(reference.flags & {"contains_filler", "contains_plus_disfluency"})
    special = bool(
        reference.flags
        & {
            "contains_technical_symbol",
            "contains_unresolved_symbol",
            "contains_numeric_symbol",
            "contains_special_symbol",
            "contains_non_speech_annotation",
        }
    )
    if not numeric:
        sets.add("No-numeric")
    if not disfluent:
        sets.add("Fluent-only")
    if not numeric and not disfluent and not special:
        sets.add("Clean-text")
    return frozenset(sets)


def normalize_pair(reference_raw: str, hypothesis_raw: str, dataset_id: str) -> NormalizedPair:
    reference = normalize_reference(reference_raw, dataset_id)
    hypothesis = normalize_hypothesis(hypothesis_raw)
    diagnostic = None
    if not reference.base and hypothesis.base:
        diagnostic = "empty_reference_hallucination"
    return NormalizedPair(reference, hypothesis, analysis_sets(reference), diagnostic)


def protocol_units(base: str, protocol_code: str) -> tuple[str, ...]:
    if protocol_code == "P1":
        return tuple(base.split(" ")) if base else ()
    if protocol_code == "P2":
        return tuple(base)
    if protocol_code == "P3":
        return tuple(base.replace(" ", ""))
    raise ValueError(f"unsupported protocol: {protocol_code}")
