"""Policy fixtures for DEC-003; no evaluation transcripts are used."""

from __future__ import annotations

import itertools
import unicodedata

import pytest

from koasr_eval.text.ksponspeech import parse_ksponspeech
from koasr_eval.text.normalizer import (
    NORMALIZER_VERSION,
    analysis_sets,
    normalize_base,
    normalize_hypothesis,
    normalize_pair,
    normalize_reference,
    protocol_units,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  오늘\t날씨\n좋다  ", "오늘 날씨 좋다"),
        ("안녕,세상!", "안녕 세상"),
        ("₩10,000!", "₩10,000"),
        ("-10℃", "-10℃"),
        ("10~20개", "10~20개"),
        ("OpenAI K-pop", "openai kpop"),
        ("좋아요😊", "좋아요"),
        ("100원!", "100원"),
        ("안녕,세상", "안녕 세상"),
        ('"한국어"입니다', "한국어 입니다"),
        ("2026-11-10", "2026-11-10"),
        ("3±0.5", "3±0.5"),
        ("1920×1080", "1920×1080"),
        ("don't e-mail", "dont email"),
        ("서울-부산", "서울 부산"),
    ],
)
def test_frozen_base_examples(raw: str, expected: str) -> None:
    assert normalize_base(raw).base == expected


def test_nfc_and_unicode_white_space_and_invisible_characters() -> None:
    result = normalize_base("\ufeff한\u00a0\u200b글\u200d\x7f\t😊")
    assert result.base == "한 글"
    assert result.no_space == "한글"
    assert any("N-001:nfc" in event for event in result.events)
    assert any("U+FEFF" in event for event in result.events)
    assert any("U+200B" in event for event in result.events)
    assert any("U+200D" in event for event in result.events)
    assert any("U+007F" in event for event in result.events)


def test_numeric_context_keeps_units_and_number_spacing() -> None:
    result = normalize_base("85% 100원! 안녕,세상 100 kg 100kg")
    assert result.base == "85% 100원 안녕 세상 100 kg 100kg"
    assert {"contains_number", "contains_unit"} <= result.flags


@pytest.mark.parametrize("raw", ["C++", "R&D", "A/B", "C#", "C++17", "A/B2"])
def test_known_technical_symbols_are_preserved_and_included(raw: str) -> None:
    result = normalize_base(raw)
    assert result.base == raw.casefold()
    assert result.review_reason is None
    assert "contains_technical_symbol" in result.flags
    assert normalize_reference(raw, "zeroth-korean").status == "included"


def test_kspon_dual_transcription_and_annotations() -> None:
    raw = "b/ 아/ 모+ 몬 (70%)/(칠 십 퍼센트) 확률 n/"
    parsed = parse_ksponspeech(raw)
    assert parsed.orthographic == "  아 모 몬 70% 확률  "
    assert parsed.phonetic == "  아 모 몬 칠 십 퍼센트 확률  "
    assert {
        "has_dual_transcription",
        "contains_non_speech_annotation",
        "contains_filler",
        "contains_plus_disfluency",
    } <= parsed.flags
    result = normalize_reference(raw, "ksponspeech")
    assert result.base == "아 모 몬 70% 확률"
    assert result.status == "included"
    assert result.normalizer_version == NORMALIZER_VERSION
    assert result.raw == raw


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("u/ 모른다", "unknown_reference"),
        ("u/, 모른다", "unknown_reference"),
        ("모호한* 발음", "ambiguous_pronunciation"),
    ],
)
def test_kspon_exclusion_markers(raw: str, reason: str) -> None:
    result = normalize_reference(raw, "ksponspeech")
    assert result.status == "excluded"
    assert result.exclusion_reason == reason


def test_unknown_reason_precedes_ambiguous_when_both_present() -> None:
    result = normalize_reference("u/ 모호한*", "ksponspeech")
    assert result.exclusion_reason == "unknown_reference"
    assert {"contains_unknown_reference", "ambiguous_pronunciation"} <= result.flags


def test_kspon_unparsed_parentheses_require_review() -> None:
    result = normalize_reference("말 (불완전)/발음", "ksponspeech")
    assert result.status == "review"
    assert result.review_reason == "unparsed_ksponspeech_parentheses"


def test_reference_and_hypothesis_share_base_rules() -> None:
    text = "OpenAI, 안녕!"
    reference = normalize_reference(text, "zeroth-korean")
    hypothesis = normalize_hypothesis(text)
    assert reference.base == hypothesis.base == "openai 안녕"
    assert reference.no_space == hypothesis.no_space == "openai안녕"
    assert reference.orthographic == text
    assert reference.phonetic is None


def test_normalization_returns_new_immutable_result() -> None:
    raw = "  안녕!  "
    result = normalize_reference(raw, "zeroth-korean")
    assert raw == "  안녕!  "
    assert result.raw == raw
    assert result.base == "안녕"
    with pytest.raises(AttributeError):
        result.base = "changed"


def test_empty_reference_excluded_but_empty_hypothesis_retained() -> None:
    assert normalize_reference("", "zeroth-korean").exclusion_reason == "empty_reference"
    result = normalize_reference("😊", "zeroth-korean")
    assert result.status == "excluded"
    assert result.exclusion_reason == "empty_after_normalization"
    assert normalize_hypothesis("").base == ""


def test_protocol_units_keep_p2_p3_difference_only_in_spaces() -> None:
    base = normalize_base("학교에서  공부한다").base
    assert protocol_units(base, "P1") == ("학교에서", "공부한다")
    assert protocol_units(base, "P2") == tuple("학교에서 공부한다")
    assert protocol_units(base, "P3") == tuple("학교에서공부한다")
    with pytest.raises(ValueError, match="unsupported protocol"):
        protocol_units(base, "P4")


def test_base_is_idempotent_and_p3_is_p2_without_spaces() -> None:
    pieces = ["한글", "OpenAI", "10,000원", "😊", " \t", "안녕!", "C++", "삼 kg", "1,23"]
    for left, right in itertools.product(pieces, repeat=2):
        result = normalize_base(left + right)
        assert normalize_base(result.base).base == result.base
        assert protocol_units(result.base, "P3") == tuple(
            character for character in protocol_units(result.base, "P2") if character != " "
        )


def test_casefold_output_stays_nfc_and_idempotent() -> None:
    result = normalize_base("ΐ 한 OpenAI")
    assert unicodedata.is_normalized("NFC", result.base)
    assert normalize_base(result.base).base == result.base


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("100원,감사합니다", "100원 감사합니다"),
        ("안녕,세상1", "안녕 세상1"),
        ("1,000 3.14 2026-11-10 -10℃ 85%", "1,000 3.14 2026-11-10 -10℃ 85%"),
        ("가격은 $-10.5입니다.", "가격은 $-10.5입니다"),
        ("12:30에 3/4만 10~20개 ≤5%", "12:30에 3/4만 10~20개 ≤5%"),
        ("C++17,좋아요!", "c++17 좋아요"),
    ],
)
def test_contextual_numeric_symbols(raw: str, expected: str) -> None:
    result = normalize_base(raw)
    assert result.base == expected
    assert result.review_reason is None


@pytest.mark.parametrize("raw", ["1,23", "1.2.3", "A+B", "C+++", "A / B", "10-kg"])
def test_unresolved_symbol_keeps_original_expression_for_review(raw: str) -> None:
    result = normalize_base(raw)
    assert result.base == raw.casefold()
    assert result.review_reason == "unresolved_symbol"
    assert normalize_reference(raw, "zeroth-korean").status == "review"


@pytest.mark.parametrize("hypothesis", ["씨", "C++", "A+B", "", "삼 킬로그램"])
def test_hypothesis_never_changes_reference_eligibility(hypothesis: str) -> None:
    pair = normalize_pair("씨플러스플러스", hypothesis, "zeroth-korean")
    assert pair.sets == {"Primary", "No-numeric", "Fluent-only", "Clean-text"}
    assert pair.reference.status == "included"


def test_reference_review_and_exclusion_never_enter_analysis_sets() -> None:
    assert not normalize_pair("A+B", "쉬운 출력", "zeroth-korean").sets
    assert not normalize_pair("u/", "출력", "ksponspeech").sets
    pair = normalize_pair("", "모델의 출력", "zeroth-korean")
    assert not pair.sets
    assert pair.diagnostic == "empty_reference_hallucination"


def test_sensitivity_sets_apply_reference_units_and_disfluency() -> None:
    for text in ("삼 킬로그램", "100kg", "일이 많다"):
        result = normalize_reference(text, "zeroth-korean")
        assert result.status == "included"
        assert analysis_sets(result) == {"Primary", "Fluent-only"}
    result = normalize_reference("저+ 저는 말해요", "ksponspeech")
    assert result.base == "저 저는 말해요"
    assert analysis_sets(result) == {"Primary", "No-numeric"}


def test_parser_logs_marker_types_and_counts_without_inventing_subtypes() -> None:
    result = normalize_reference("b/ 아/ 아/ 저+ 저는 n/", "ksponspeech")
    assert "N-007:filler_marker:count=2" in result.events
    assert "N-007:marker:b/:count=1" in result.events
    assert "N-007:marker:n/:count=1" in result.events
    assert "contains_plus_disfluency" in result.flags
    assert "contains_repetition" not in result.flags


def test_ambiguous_phonetic_branch_is_not_lost() -> None:
    result = normalize_reference("(정서법)/(발음*)", "ksponspeech")
    assert result.status == "excluded"
    assert result.exclusion_reason == "ambiguous_pronunciation"
