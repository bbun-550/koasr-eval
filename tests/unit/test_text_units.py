"""Fixed unit lexicon and conservative contextual Korean numeral evidence."""

import pytest

from koasr_eval.text.normalizer import normalize_base
from koasr_eval.text.units import UNIT_ALIASES, UNIT_LEXICON_VERSION, classify_units


@pytest.mark.parametrize("unit", UNIT_ALIASES)
def test_every_registered_unit_with_arabic_number(unit: str) -> None:
    for separator in ("", " "):
        result = classify_units("100" + separator + unit)
        assert result.status == "present"
        assert result.contains_number
        assert result.lexicon_version == UNIT_LEXICON_VERSION


@pytest.mark.parametrize(
    "text",
    [
        "삼 킬로그램",
        "한 명",
        "두명",
        "스물세 개",
        "삼백십이 원",
        "일억 원",
        "백 미터",
        "영 도",
        "100kg을",
        "3명이",
        "삼 킬로그램입니다",
        "100 MB",
    ],
)
def test_numbers_require_known_unit_and_valid_suffix(text: str) -> None:
    result = normalize_base(text)
    assert result.unit_status == "present"
    assert "contains_number" in result.flags
    assert result.base == text.casefold()


@pytest.mark.parametrize("text", ["일이 많다", "이삼 kg", "100widget", "kg", "한 kg정도인가"])
def test_ambiguous_or_unregistered_units_are_unknown(text: str) -> None:
    assert normalize_base(text).unit_status == "unknown"


@pytest.mark.parametrize("text", ["학교에서 공부한다", "나는 분석한다", "영어를 공부한다"])
def test_nonunit_words_do_not_match_unit_substrings(text: str) -> None:
    assert classify_units(text).status == "absent"


def test_hangul_word_is_not_automatically_a_number() -> None:
    result = normalize_base("일이 많다")
    assert "contains_number" not in result.flags
    assert "unit_unknown" in result.flags


def test_unit_spacing_and_numeric_spelling_are_never_rewritten() -> None:
    assert normalize_base("100kg").base != normalize_base("100 kg").base
    assert normalize_base("삼 kg").base != normalize_base("3 kg").base
