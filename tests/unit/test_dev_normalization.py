"""Prevent evaluation samples entering the development normalization audit."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUDIT = runpy.run_path(str(ROOT / "scripts/data/verify_dev_normalization.py"))


def synthetic_rows() -> list[dict]:
    return [
        {
            "dataset_id": dataset,
            "split": split,
            "sample_id": sample_id,
            "reference_raw": "  삼 킬로그램!  ",
        }
        for (dataset, split), filename in AUDIT["DEV_IDS"].items()
        for sample_id in (ROOT / "configs/datasets" / filename).read_text().splitlines()
    ]


def test_development_audit_roundtrip_and_deterministic_order(tmp_path: Path) -> None:
    rows = synthetic_rows()
    source = tmp_path / "synthetic.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    summary, payload = AUDIT["verify"](source)
    normalized = [json.loads(line) for line in payload.splitlines()]
    assert summary["records"] == 32
    assert all(row["raw"] == "  삼 킬로그램!  " for row in normalized)
    assert all(row["base"] == "삼 킬로그램" for row in normalized)
    assert all(row["unit_status"] == "present" for row in normalized)
    source.write_text("\n".join(json.dumps(row) for row in reversed(rows)), encoding="utf-8")
    assert AUDIT["verify"](source) == (summary, payload)


@pytest.mark.parametrize("mutation", ["evaluation", "missing", "duplicate"])
def test_audit_rejects_nonpinned_or_incomplete_inputs(tmp_path: Path, mutation: str) -> None:
    rows = synthetic_rows()
    if mutation == "evaluation":
        rows[0]["split"] = "eval_clean"
    elif mutation == "missing":
        rows.pop()
    else:
        rows[-1] = rows[0]
    source = tmp_path / "invalid.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="pinned Run 001"):
        AUDIT["verify"](source)
