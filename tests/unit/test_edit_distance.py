"""Independent minimum-distance oracle and full alignment invariants."""

import itertools

import pytest

from koasr_eval.metrics.edit_distance import align


def oracle(reference: tuple, hypothesis: tuple) -> int:
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    return min(
        oracle(reference[1:], hypothesis[1:]) + (reference[0] != hypothesis[0]),
        oracle(reference[1:], hypothesis) + 1,
        oracle(reference, hypothesis[1:]) + 1,
    )


def test_exhaustive_short_sequences_match_independent_oracle_and_roundtrip() -> None:
    sequences = [items for length in range(4) for items in itertools.product("가나", repeat=length)]
    for reference, hypothesis in itertools.product(sequences, repeat=2):
        result = align(reference, hypothesis)
        assert result.errors == oracle(reference, hypothesis)
        assert result.reference_units == len(reference)
        assert (
            tuple(
                step["reference_token"]
                for step in result.alignment
                if step["reference_index"] is not None
            )
            == reference
        )
        assert (
            tuple(
                step["hypothesis_token"]
                for step in result.alignment
                if step["hypothesis_index"] is not None
            )
            == hypothesis
        )
        assert [
            step["reference_index"]
            for step in result.alignment
            if step["reference_index"] is not None
        ] == list(range(len(reference)))
        assert [
            step["hypothesis_index"]
            for step in result.alignment
            if step["hypothesis_index"] is not None
        ] == list(range(len(hypothesis)))
        assert result.substitutions == sum(s["operation"] == "substitute" for s in result.alignment)
        assert result.deletions == sum(s["operation"] == "delete" for s in result.alignment)
        assert result.insertions == sum(s["operation"] == "insert" for s in result.alignment)


def test_equal_cost_alignment_prefers_substitutions() -> None:
    result = align(("가", "나"), ("나", "가"))
    assert (result.substitutions, result.deletions, result.insertions) == (2, 0, 0)
    assert [step["operation"] for step in result.alignment] == ["substitute", "substitute"]


def test_match_priority_during_reverse_traceback() -> None:
    result = align(("가", "가"), ("가",))
    assert [step["operation"] for step in result.alignment] == ["delete", "match"]


@pytest.mark.parametrize(
    ("reference", "hypothesis", "rate"),
    [("가", "", 1), ("가", "나다라", 3), ("", "가", None), ("", "", None)],
)
def test_empty_inputs_and_unbounded_error_rate(reference: str, hypothesis: str, rate) -> None:
    assert align(reference, hypothesis).error_rate == rate
