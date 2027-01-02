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


def test_four_model_order_balances_position_and_predecessor():
    orders = bench["ORDERS"]
    names = set(bench["FOUR"])
    for position in zip(*orders):
        assert set(position) == names
    assert {(a, b) for order in orders for a, b in zip(order, order[1:])} == {
        (a, b) for a in names for b in names if a != b
    }


def test_four_model_pilot_checks_reference_hash(tmp_path):
    ids = ["a", "b", "c", "d"]
    plan = {
        "orders": bench["ORDERS"],
        "measured": ids,
        "audio": {k: {"seconds": 1} for k in ids},
        "expected_text": {m: dict.fromkeys(ids, "ok") for m in bench["FOUR"]},
    }
    path = tmp_path / "plan.json"
    bench["save"](path, plan)
    order = ids.copy()
    bench["random"].Random(bench["SEED"]).shuffle(order)
    for name in bench["FOUR"]:
        records = [{"id": k, "latency_s": 0.2, "audio_s": 1, "text_sha256": "ok"} for k in order]
        if name == "cohere":
            records[-1]["text_sha256"] = "different"
        bench["save"](
            tmp_path / f"round-0-{name}.json",
            {
                "round": 0,
                "model": name,
                "records": records,
                "rss_bytes": 100,
                "peak_bytes": 50,
                "plan_sha256": bench["file_sha256"](path),
            },
        )
    with pytest.raises(ValueError, match="cohere transcription"):
        bench["paired"](tmp_path, 0)
