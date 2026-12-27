import csv
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/analysis/benchmark_efficiency.py"
bench = runpy.run_path(str(SCRIPT))


def test_sampling_preserves_quartiles_with_ties():
    rows = [{"sample_id": f"id{i:03}", "sample_count": i // 5} for i in range(457)]
    ids, warm = bench["selection"](rows)
    assert bench["selection"](rows[::-1]) == (ids, warm)
    assert len(set(ids + warm)) == 103
    for i in range(4):
        group = rows[len(rows) * i // 4 : len(rows) * (i + 1) // 4]
        assert len(set(ids) & {row["sample_id"] for row in group}) == 25


def test_paired_summary_rejects_swapped_order(tmp_path):
    ids = ["short", "long"]
    plan = {"measured": ids, "audio": {"short": {"seconds": 1}, "long": {"seconds": 3}}}
    path = tmp_path / "plan.json"
    bench["save"](path, plan)
    for i in range(1, 5):
        order = ids.copy()
        bench["random"].Random(bench["SEED"] + i).shuffle(order)
        for model, factor in (("small", 1), ("medium", 2)):
            records = [
                {"id": key, "latency_s": factor * plan["audio"][key]["seconds"]} for key in order
            ]
            result = {
                "round": i,
                "model": model,
                "records": records,
                "rss_bytes": 2**32,
                "peak_bytes": 2**30,
                "plan_sha256": bench["file_sha256"](path),
            }
            target = tmp_path / f"round-{i}-{model}.json"
            bench["save"](target, result)
    bench["summarize"](tmp_path)
    with (tmp_path / "comparison.csv").open() as stream:
        small, medium, ratio = csv.DictReader(stream)
    assert float(small["rtf"]) == 1
    assert float(small["p95_ms"]) == pytest.approx(2900)
    assert float(medium["p50_ms"]) == 4000
    assert float(ratio["p95_ms"]) == 2
    assert float(medium["rss_peak_gib_max"]) == 4
    result["records"].reverse()
    target.unlink()
    bench["save"](target, result)
    with pytest.raises(ValueError, match="unpaired"):
        bench["paired"](tmp_path, 4)
