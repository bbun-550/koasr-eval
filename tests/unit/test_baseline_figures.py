"""Read the published SVG geometry back in axis units and compare it with the CSVs."""

import csv
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

REPORT = Path(__file__).resolve().parents[2] / "reports/synthesis/baseline"


def csv_rows(name):
    with (REPORT / name).open() as stream:
        return list(csv.DictReader(stream))


def coordinates(svg, gid, xlim, ylim):
    group = svg.find(f".//*[@id='{gid}']")
    clipped = group.find(".//*[@clip-path]")
    ref = clipped.attrib["clip-path"][5:-1]
    rect = svg.find(f".//*[@id='{ref}']/{{*}}rect")
    left, top, width, height = [float(rect.get(k)) for k in ("x", "y", "width", "height")]
    marker = clipped.find(".//{*}use")
    if marker is None:
        values = list(map(float, re.findall(r"-?[\d.]+", clipped.attrib["d"])))
    else:
        values = [float(marker.get(k)) for k in ("x", "y")]
    return [
        (
            xlim[0] + (x - left) / width * (xlim[1] - xlim[0]),
            ylim[1] - (y - top) / height * (ylim[1] - ylim[0]),
        )
        for x, y in zip(values[::2], values[1::2])
    ]


def test_tradeoff_uses_primary_wer_and_median_rtf():
    svg = ET.parse(REPORT / "wer-rtf.svg")
    for i, row in enumerate(csv_rows("models.csv")):
        (point,) = coordinates(svg, f"wer-{i // 2}-{i % 2}", (0, 0.225), (24, 37))
        assert point == pytest.approx((float(row["rtf"]), float(row["P1_pct"])), abs=1e-6)


def test_intervals_show_paired_difference_in_percentage_points():
    svg = ET.parse(REPORT / "accuracy-intervals.svg")
    for i, row in enumerate(csv_rows("contrasts.csv")):
        gid = f"{i // 4}-{i % 4}"
        limits = ((-11, 11), (-0.5, 3.7))
        (point,) = coordinates(svg, "delta-" + gid, *limits)
        ends = coordinates(svg, "ci-" + gid, *limits)
        assert [point[0], *(p[0] for p in ends)] == pytest.approx(
            [float(row[k]) for k in ("a_minus_b_pp", "ci95_low_pp", "ci95_high_pp")], abs=1e-6
        )


@pytest.mark.parametrize(
    "name,columns,axis_max",
    [
        ("latency", [("rtf", "rtf_min", "rtf_max"), ("p50_ms", "p50_ms", "p95_ms")], (0.25, 1450)),
        (
            "memory",
            [
                ("mlx_peak_gib", "mlx_peak_gib", "mlx_peak_gib_max"),
                ("rss_peak_gib", "rss_peak_gib", "rss_peak_gib_max"),
            ],
            (2.8, 2.8),
        ),
    ],
)
def test_efficiency_points_and_ranges(name, columns, axis_max):
    svg = ET.parse(REPORT / (name + ".svg"))
    for i, row in enumerate(csv_rows("models.csv")):
        for col, fields in enumerate(columns):
            limits = ((0, axis_max[col]), (-1.2, 5.6))
            (point,) = coordinates(svg, f"value-{col}-{i}", *limits)
            ends = coordinates(svg, f"range-{col}-{i}", *limits)
            assert [point[0], *(p[0] for p in ends)] == pytest.approx(
                [float(row[k]) for k in fields], abs=1e-5
            )
