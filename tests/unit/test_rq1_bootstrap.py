import itertools

import pytest

from koasr_eval.analysis.rq1 import _cluster_vectors, _contrasts, _percentile, paired_bootstrap


def test_tied_models_have_point_intervals_and_no_rank_reversal() -> None:
    units = [(1, 1, 2, 2, 2, 5, 1, 1, 4), (3, 3, 7, 4, 4, 12, 3, 3, 10)]
    result = paired_bootstrap(units, repetitions=20)
    assert result["rank_reversal_frequency"] == 0
    assert not result["rank_reversed"]
    assert all(v == {"estimate": 0.0, "ci95": [0.0, 0.0]} for v in result["contrasts"].values())


def test_bootstrap_hand_computed_micro_and_reproducibility() -> None:
    units = [(1, 0, 2, 1, 0, 3, 0, 1, 2), (0, 0, 8, 0, 0, 9, 0, 0, 8)]
    first = paired_bootstrap(units, repetitions=300)
    assert first == paired_bootstrap(units, repetitions=300)
    assert first["rank_reversed"]
    assert first["contrasts"]["P1"]["estimate"] == pytest.approx(1 / 10)
    assert first["contrasts"]["P2-P3"]["estimate"] == pytest.approx(1 / 12 + 1 / 10)
    assert first["contrasts"]["P2-P3"]["ci95"] == pytest.approx([0, 1 / 3 + 1 / 2])
    swapped = [
        tuple(value for i in (0, 3, 6) for value in (u[i + 1], u[i], u[i + 2])) for u in units
    ]
    other = paired_bootstrap(swapped, repetitions=300)
    for key, result in first["contrasts"].items():
        assert other["contrasts"][key]["estimate"] == pytest.approx(-result["estimate"])
        assert other["contrasts"][key]["ci95"] == pytest.approx(
            [-x for x in reversed(result["ci95"])]
        )


def test_cluster_sums_equal_exhaustive_whole_cluster_resampling() -> None:
    vectors = {"a": (1, 0, 2) * 3, "b": (2, 1, 3) * 3, "c": (0, 1, 2) * 3}
    grouped = _cluster_vectors(vectors, {"a": 1, "b": 1, "c": 2})
    assert grouped == [(3, 1, 5) * 3, (0, 1, 2) * 3]
    for sample in itertools.product(range(2), repeat=2):
        expanded = [u for index in sample for u in (("a", "b") if index == 0 else ("c",))]
        exact = _contrasts(tuple(map(sum, zip(*(vectors[u] for u in expanded), strict=True))))
        compressed = _contrasts(tuple(map(sum, zip(*(grouped[i] for i in sample), strict=True))))
        assert exact == compressed


def test_linear_quantile() -> None:
    assert _percentile([0.0, 2.0], 0.25) == 0.5


def test_cross_family_pairs_keep_the_scoring_contract():
    from dataclasses import replace

    from koasr_eval.analysis.rq1 import REPORT_KEYS, Bundle, Score, _paired_vectors

    counts = dict(
        substitutions=0,
        deletions=0,
        insertions=0,
        reference_units=1,
        included_samples=1,
        excluded_samples=0,
        exclusion_reasons={},
        error_rate=0.0,
    )
    protocols = ("P1", "P2", "P3")
    report = {
        **dict.fromkeys(REPORT_KEYS, "fixed"),
        "total_samples": 1,
        "model_id": "model-a",
        "model_revision": "a",
        "source_artifacts": {"manifest_sha256": "paired"},
        "protocol_results": {p: counts for p in protocols},
    }
    scores = {("utt", p): Score("scored", None, (0, 0, 0, 1)) for p in protocols}
    a = Bundle(report, "a", {"resolved": {"protocol": "v0.3"}, "environment": "first"}, scores)
    b = Bundle(
        {**report, "model_id": "model-b", "scoring_code_commit": "new"},
        "b",
        {**a.provenance, "environment": "second"},
        scores,
    )
    with pytest.raises(ValueError, match="controlled settings"):
        _paired_vectors(a, b)
    assert _paired_vectors(a, b, cross_family=True)[0] == {"utt"}
    wrong = replace(b, provenance={**b.provenance, "resolved": {"protocol": "changed"}})
    with pytest.raises(ValueError, match="controlled settings"):
        _paired_vectors(a, wrong, cross_family=True)
    wrong = replace(b, scores={**scores, ("utt", "P2"): Score("scored", None, (0, 0, 0, 2))})
    with pytest.raises(ValueError, match="denominators"):
        _paired_vectors(a, wrong, cross_family=True)
