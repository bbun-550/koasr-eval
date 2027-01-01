import runpy
from pathlib import Path

import pytest

review = runpy.run_path(Path(__file__).resolve().parents[2] / "scripts/analysis/review_errors.py")


def test_sampling_is_order_independent_and_excludes_perfect_pairs():
    pools = {label: [f"{label}-{i}" for i in range(20)] for label in review["GROUPS"]}
    draw = review["draw"]
    first = draw(pools, "split-a")
    assert len(set(first)) == 30
    assert first == draw({k: v[::-1] for k, v in pools.items()}, "split-a")
    assert first != draw(pools, "split-b")
    assert review["group"](0, 0) is None
    with pytest.raises(ValueError):
        draw({k: v[:9] for k, v in pools.items()}, "split-a")


def test_validate_paired_reviews_and_follow_up():
    cases, rows = [], []
    for split in review["SPLITS"]:
        for label, errors in zip(review["GROUPS"], [(1, 0), (0, 1), (2, 2)]):
            for i in range(10):
                key = f"{split}-{label}-{i}"
                case = {"split": split, "case": key, "sample_id": key, "group": label}
                rows.append(
                    {**case, "observation": "합성 정렬 대조", "action": "완료", "reason": ""}
                )
                for model, n in zip(review["MODELS"], errors):
                    case[model] = {"P1": {"substitutions": 0, "deletions": n, "insertions": 0}}
                cases.append(case)
    validate = review["validate"]
    validate(cases, rows)
    rows[0]["action"] = "원음"
    with pytest.raises(ValueError, match="reason"):
        validate(cases, rows)
    rows[0]["reason"] = "합성 음절 경계 확인"
    validate(cases, rows)
    with pytest.raises(ValueError, match="identity"):
        validate(cases, [{**rows[0], "sample_id": "other"}, *rows[1:]])
    with pytest.raises(ValueError, match="missing"):
        validate(cases, rows[1:])
