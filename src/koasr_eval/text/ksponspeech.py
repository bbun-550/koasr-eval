"""Parse KsponSpeech annotation syntax before shared text normalization."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

DUAL = re.compile(r"\(([^()]*)\)/\(([^()]*)\)")
NON_SPEECH = re.compile(r"(?<!\w)([blon])/(?=\s|$|[.,!?)])")
UNKNOWN = re.compile(r"(?<!\w)u/(?=\s|$|[.,!?)])")
FILLER = re.compile(r"(?<=[가-힣])/(?=\s|$|[.,!?)])")
PLUS = re.compile(r"(?<=[가-힣])\+(?=\s|$|[가-힣.,!?)])")
AMBIGUOUS = re.compile(r"(?<=\w)\*(?=\s|$|[.,!?)])")


@dataclass(frozen=True)
class ParsedReference:
    raw: str
    orthographic: str
    phonetic: str | None
    events: tuple[str, ...]
    flags: frozenset[str]
    exclusion_reason: str | None = None
    review_reason: str | None = None


def parse_ksponspeech(raw: str) -> ParsedReference:
    if not isinstance(raw, str):
        raise TypeError("reference must be a string")
    events: Counter[str] = Counter()
    flags: set[str] = set()
    orthographic = DUAL.sub(lambda match: match.group(1), raw)
    dual_count = len(DUAL.findall(raw))
    phonetic = DUAL.sub(lambda match: match.group(2), raw) if dual_count else None
    if phonetic is not None:
        flags.add("has_dual_transcription")
        events["N-007:dual_transcription"] = dual_count

    exclusion_reason = None
    review_reason = None
    if UNKNOWN.search(raw):
        exclusion_reason = "unknown_reference"
        flags.add("contains_unknown_reference")
        events["N-007:unknown_reference_marker"] = len(UNKNOWN.findall(raw))
    if AMBIGUOUS.search(raw):
        if exclusion_reason is None:
            exclusion_reason = "ambiguous_pronunciation"
        flags.add("ambiguous_pronunciation")
        events["N-007:ambiguous_pronunciation_marker"] = len(AMBIGUOUS.findall(raw))
    if "(" in orthographic or ")" in orthographic:
        review_reason = "unparsed_ksponspeech_parentheses"

    for pattern, flag, event in (
        (NON_SPEECH, "contains_non_speech_annotation", "non_speech_annotation"),
        (FILLER, "contains_filler", "filler_marker"),
        (PLUS, "contains_plus_disfluency", "plus_disfluency_marker"),
    ):
        matches = list(pattern.finditer(raw))
        if matches:
            flags.add(flag)
            events[f"N-007:{event}"] = len(matches)
            for match in matches:
                events[f"N-007:marker:{match.group()}"] += 1

    def strip_annotations(text: str) -> str:
        text = NON_SPEECH.sub(" ", text)
        text = UNKNOWN.sub(" ", text)
        text = FILLER.sub("", text)
        text = PLUS.sub("", text)
        text = AMBIGUOUS.sub("", text)
        return text

    orthographic = strip_annotations(orthographic)
    if phonetic is not None:
        phonetic = strip_annotations(phonetic)
    return ParsedReference(
        raw=raw,
        orthographic=orthographic,
        phonetic=phonetic,
        events=tuple(f"{key}:count={value}" for key, value in sorted(events.items())),
        flags=frozenset(flags),
        exclusion_reason=exclusion_reason,
        review_reason=review_reason,
    )


def parse_zeroth_korean(raw: str) -> ParsedReference:
    if not isinstance(raw, str):
        raise TypeError("reference must be a string")
    return ParsedReference(raw=raw, orthographic=raw, phonetic=None, events=(), flags=frozenset())
