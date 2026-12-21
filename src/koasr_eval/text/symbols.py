"""Context rules for numeric and technical symbols, independent of whitespace."""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMERIC_SYMBOLS = frozenset(".,/:~–—+-−±₩$€¥£%‰‱°℃℉=<>≤≥≈×")
_IDENTIFIER = r"[a-z][a-z0-9]*"
TECHNICAL = re.compile(
    rf"(?<![a-z0-9_])(?:{_IDENTIFIER}(?:[&/]{_IDENTIFIER})+|"
    rf"{_IDENTIFIER}(?:\+\+|#)\d*)(?![a-z0-9_+#&/])"
)
_GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?\Z")
_NUMERIC_RUN = re.compile(r"\d[\d,.]*\d|\d")


@dataclass(frozen=True)
class SymbolContexts:
    numeric: frozenset[int]
    technical: frozenset[int]
    review: frozenset[int]


def symbol_contexts(text: str) -> SymbolContexts:
    numeric: set[int] = set()
    technical: set[int] = set()
    review: set[int] = set()
    for match in TECHNICAL.finditer(text):
        technical.update(range(match.start(), match.end()))
    for match in re.finditer(r"(?<=[a-z0-9])[+#]+", text):
        if not set(range(match.start(), match.end())) <= technical:
            review.update(range(match.start(), match.end()))
    for match in re.finditer(r"(?<!\w)[=<>≤≥≈]?[₩$€¥£]?[+\-−±]?(?=\d)", text):
        numeric.update(range(match.start(), match.end()))
    for match in _NUMERIC_RUN.finditer(text):
        value = match.group()
        if ("," in value and not _GROUPED.fullmatch(value)) or value.count(".") > 1:
            review.update(
                match.start() + offset
                for offset, character in enumerate(value)
                if character in ",."
            )
    for index, character in enumerate(text):
        if index in technical or index in review or index in numeric:
            continue
        left = text[index - 1] if index else ""
        right = text[index + 1] if index + 1 < len(text) else ""
        left_digit, right_digit = left.isdecimal(), right.isdecimal()
        if character in ".,/:~–—-−±×=<>≤≥≈" and left_digit and right_digit:
            numeric.add(index)
        elif character in "+-−±₩$€¥£=<>≤≥≈" and right_digit:
            if not left or not left.isalnum():
                numeric.add(index)
        elif character in "%‰‱°℃℉" and left_digit:
            numeric.add(index)
        elif character in "&#/+*=<>≤≥≈×±~" and left.isalnum() and right.isalnum():
            review.add(index)
        elif character in "+#" and left and left.isalpha():
            review.add(index)
        elif character in "-−–—" and (left_digit or right_digit):
            review.add(index)
        elif character in "&/+#*=<>≤≥≈×±~₩$€¥£%‰‱°℃℉":
            before, after = text[:index].rstrip(), text[index + 1 :].lstrip()
            if before or after:
                review.add(index)
    return SymbolContexts(frozenset(numeric), frozenset(technical), frozenset(review))
