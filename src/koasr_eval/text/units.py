"""Versioned, conservative number/unit evidence for sensitivity sets."""

from __future__ import annotations

import re
from dataclasses import dataclass

UNIT_LEXICON_VERSION = "units-v0.1"
UNIT_ALIASES = (
    "개",
    "명",
    "마리",
    "번",
    "년",
    "월",
    "일",
    "시",
    "분",
    "초",
    "mm",
    "cm",
    "m",
    "km",
    "mg",
    "g",
    "kg",
    "ml",
    "l",
    "밀리미터",
    "센티미터",
    "미터",
    "킬로미터",
    "밀리그램",
    "그램",
    "킬로그램",
    "밀리리터",
    "리터",
    "원",
    "달러",
    "엔",
    "유로",
    "%",
    "퍼센트",
    "도",
    "℃",
    "kb",
    "mb",
    "gb",
    "tb",
    "킬로바이트",
    "메가바이트",
    "기가바이트",
    "테라바이트",
)
PARTICLES = (
    "입니다",
    "이었다",
    "이다",
    "이고",
    "이면",
    "까지",
    "부터",
    "으로",
    "에서",
    "보다",
    "처럼",
    "정도",
    "이나",
    "라도",
    "에",
    "의",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "와",
    "과",
    "도",
    "만",
    "씩",
)
_SUFFIX = "|".join(sorted(PARTICLES, key=len, reverse=True))
_ALIAS = "|".join(re.escape(unit) for unit in sorted(UNIT_ALIASES, key=len, reverse=True))
_END = rf"(?:(?:{_SUFFIX}))?(?![가-힣A-Za-z])"
UNIT = re.compile(rf"(?:{_ALIAS}){_END}")
ARABIC = re.compile(r"\d+(?:[.,]\d+)*")
HANGUL_NUMBER = re.compile(r"(?<![가-힣A-Za-z])[영공일이삼사오육칠팔구십백천만억조]+")
NATIVE_ONES = (
    "한",
    "하나",
    "두",
    "둘",
    "세",
    "셋",
    "네",
    "넷",
    "다섯",
    "여섯",
    "일곱",
    "여덟",
    "아홉",
)
NATIVE_TENS = ("열", "스무", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
NATIVE_NUMBERS = frozenset(NATIVE_ONES + NATIVE_TENS) | frozenset(
    tens + ones for tens in NATIVE_TENS if tens != "스무" for ones in NATIVE_ONES
)
NATIVE = re.compile(
    r"(?<![가-힣A-Za-z])(?:" + "|".join(sorted(NATIVE_NUMBERS, key=len, reverse=True)) + r")"
)


@dataclass(frozen=True)
class UnitEvidence:
    status: str
    contains_number: bool
    matched_units: tuple[str, ...]
    lexicon_version: str = UNIT_LEXICON_VERSION


def _sino_number(text: str) -> bool:
    if text in {"영", "공"}:
        return True
    if any(character in "영공" for character in text):
        return False
    # Each chunk permits descending scales and at most one digit between scales.
    scales = {"십": 10, "백": 100, "천": 1000, "만": 10_000, "억": 100_000_000, "조": 10**12}
    last_small, last_large, digit = 10_000, 10**16, False
    for character in text:
        if character not in scales:
            if digit:
                return False
            digit = True
            continue
        scale = scales[character]
        if scale >= 10_000:
            if scale >= last_large:
                return False
            last_large, last_small = scale, 10_000
        else:
            if scale >= last_small:
                return False
            last_small = scale
        digit = False
    return True


def classify_units(text: str) -> UnitEvidence:
    """Return present/absent/unknown within the frozen lexicon; never rewrite text."""
    matched: list[str] = []
    consumed: set[int] = set()
    contains_number = any(character.isdecimal() for character in text)
    unknown = False
    for pattern in (ARABIC, HANGUL_NUMBER, NATIVE):
        for number in pattern.finditer(text):
            tail = number.end()
            while tail < len(text) and text[tail] == " ":
                tail += 1
            unit = UNIT.match(text, tail)
            if unit is None:
                if pattern is ARABIC and tail < len(text) and text[tail].isalpha():
                    unknown = True
                elif any(text.startswith(alias, tail) for alias in UNIT_ALIASES):
                    unknown = True
                continue
            if pattern is HANGUL_NUMBER and not _sino_number(number.group()):
                unknown = True
                continue
            contains_number = True
            matched.append(unit.group())
            consumed.update(range(number.start(), unit.end()))
    for unit in UNIT.finditer(text):
        if unit.start() in consumed:
            continue
        # A bare/ambiguous unit is not affirmative numeric evidence.
        if unit.start() == 0 or not text[unit.start() - 1].isalpha():
            unknown = True
    status = "present" if matched else "unknown" if unknown else "absent"
    return UnitEvidence(status, contains_number, tuple(matched))
