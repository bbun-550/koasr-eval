# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Build the Primary model comparison from WBS 3.3 and 3.4 artifacts."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SPLITS = ("eval-clean", "eval-other", "zeroth-test")
MODELS = ("small", "medium")
MEASURES = ("P1", "P2", "P3", "P2-P3")
COLORS = ("#126c78", "#b1492c")
LABELS = ("KsponSpeech · eval_clean", "KsponSpeech · eval_other", "Zeroth-Korean · test")
DEST = Path("reports/synthesis/baseline")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def equivalent(actual, expected):
    if not math.isclose(float(actual), expected, abs_tol=1e-10):
        raise ValueError(f"source mismatch: {actual} vs {expected}")


def collect(root):
    models, contrasts = [], []
    for slug in SPLITS:
        accuracy = root / f"wbs-3.3-compare-{slug}"
        efficiency = root / "wbs-3.4-efficiency-001" / slug
        comp = json.loads((accuracy / "comparison.json").read_text())
        plan = json.loads((efficiency / "plan.json").read_text())
        split = "test" if slug == "zeroth-test" else slug.replace("-", "_")
        if (
            comp["manifest_sha256"] != plan["manifest_sha256"]
            or plan["split"] != slug
            or comp["split"] != split
            or comp["direction"] != "A-minus-B"
            or comp["bootstrap"]["iterations"] != 5000
            or len(set(plan["measured"])) != 100
        ):
            raise ValueError("incompatible runs")
        times = table(efficiency / "comparison.csv")
        errors = table(accuracy / "comparison.csv")
        if [r["model"] for r in times] != [*MODELS, "medium/small"] or [
            r["measure"] for r in errors
        ] != list(MEASURES):
            raise ValueError("unexpected comparison rows")
        for key in times[0].keys() - {"model"}:
            equivalent(times[2][key], float(times[1][key]) / float(times[0][key]))
        for i, name in enumerate(MODELS):
            source = comp[("model_a", "model_b")[i]]
            attempt = "002" if slug == "eval-clean" else "001"
            run = root / f"wbs-3.3-{slug}-{name}-{attempt}"
            report = run / "score-001/report.json"
            if hashlib.sha256(report.read_bytes()).hexdigest() != source["report_sha256"]:
                raise ValueError("official report changed")
            official = json.loads(report.read_text())
            if (
                source["model_revision"] != plan["models"][name]["model_revision"]
                or official["split"] != split
                or official["model_revision"] != source["model_revision"]
                or official["source_artifacts"]["manifest_sha256"] != plan["manifest_sha256"]
            ):
                raise ValueError("model or split mismatch")
            row = dict(
                split=slug,
                primary_n=comp["primary_samples"],
                efficiency_n=len(plan["measured"]),
                model=name,
                revision=source["model_revision"],
                manifest_sha256=plan["manifest_sha256"],
            )
            for metric in errors[:3]:
                key = metric["measure"]
                value = metric[("a_rate_pct", "b_rate_pct")[i]]
                result = official["protocol_results"][key]
                equivalent(value, 100 * result["error_rate"])
                equivalent(row["primary_n"], result["included_samples"])
                row[key + "_pct"] = value
            models.append({**row, **times[i]})
        for entry in errors:
            metric = entry["measure"]
            boot = comp["bootstrap"]["contrasts"][metric]
            for key, ref in zip(
                ("a_minus_b_pp", "ci95_low_pp", "ci95_high_pp"), (boot["estimate"], *boot["ci95"])
            ):
                equivalent(entry[key], 100 * ref)
            contrasts.append({"split": slug, **entry})
    return models, contrasts


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(out, font):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if font:
        font_manager.fontManager.addfont(font)
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        family = "Apple SD Gothic Neo"
    font_manager.findfont(family, fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#99a6ac",
            "text.color": "#162e39",
            "svg.hashsalt": "koasr-wbs35",
            "axes.unicode_minus": False,
        }
    )
    models = table(out / "models.csv")
    contrasts = table(out / "contrasts.csv")

    def panels(title, note, count):
        fig, axes = plt.subplots(1, count, figsize=(13, 5))
        fig.subplots_adjust(left=0.12, right=0.96, top=0.72, bottom=0.19, wspace=0.32)
        fig.text(0.055, 0.9, title, fontsize=23, weight="bold")
        fig.text(0.055, 0.82, note, fontsize=12, color="#405766")
        for ax in axes:
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dee6e8")
        return fig, axes

    def save(fig, name):
        fig.savefig(out / (name + ".svg"), metadata={"Date": None})
        fig.savefig(out / (name + ".png"), dpi=160)
        plt.close(fig)

    fig, axes = panels(
        "단어 오류율과 추론 시간",
        "M1 Pro · MLX FP16    |    가로축은 음성 길이 대비 처리 시간, 세로축은 Primary 단어 오류율",
        3,
    )
    for i, (ax, label) in enumerate(zip(axes, LABELS)):
        pair = models[2 * i : 2 * i + 2]
        x = [float(r["rtf"]) for r in pair]
        y = [float(r["P1_pct"]) for r in pair]
        ax.plot(x, y, color="#92a6ac", lw=2)
        for j, r in enumerate(pair):
            ax.plot(x[j], y[j], ("o", "s")[j], color=COLORS[j], ms=8, gid=f"wer-{i}-{j}")
            ax.annotate(
                f"{r['model']}  {y[j]:.2f}%",
                (x[j], y[j]),
                xytext=(0, 10 if j == 0 else -17),
                textcoords="offset points",
                ha="center",
            )
        ax.set(xlim=(0, 0.225), ylim=(24, 37), xlabel="RTF", title=label)
        ax.text(
            0.04,
            0.035,
            f"WER {y[0] - y[1]:.2f}%p 감소  ·  시간 {x[1] / x[0]:.2f}배",
            transform=ax.transAxes,
            fontsize=10,
        )
        ax.text(
            0.5,
            -0.28,
            f"Primary {int(pair[0]['primary_n']):,}발화  ·  효율 100발화 × 4회",
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
        )
    axes[0].set_ylabel("P1 WER (%)")
    save(fig, "wer-rtf")

    fig, axes = panels(
        "모델 간 오류율 차이",
        "small − medium (%p)    |    점은 추정치, 선은 paired bootstrap 5,000회의 95% 신뢰구간",
        3,
    )
    for i, (ax, label) in enumerate(zip(axes, LABELS)):
        ax.axvline(0, color="#65777f", lw=1)
        for j, r in enumerate(contrasts[4 * i : 4 * i + 4]):
            point, lo, hi = [float(r[k]) for k in ("a_minus_b_pp", "ci95_low_pp", "ci95_high_pp")]
            ax.hlines(3 - j, lo, hi, color="#126c78", linewidth=2, gid=f"ci-{i}-{j}")
            ax.plot(point, 3 - j, "D", ms=6, color="#126c78", gid=f"delta-{i}-{j}")
            ax.annotate(
                f"{point:+.2f}",
                (point, 3 - j),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set(
            title=label,
            xlim=(-11, 11),
            ylim=(-0.5, 3.7),
            xlabel="오류율 차이 (%p)",
            yticks=[3, 2, 1, 0],
            yticklabels=["P1", "P2", "P3", "Γ"],
        )
    fig.text(
        0.055,
        0.047,
        "P1  WER     P2  공백 포함 CER     P3  공백 제외 CER     Γ  P2 격차 − P3 격차"
        "     |     재표집 단위  KsponSpeech 발화 · Zeroth 화자",
    )
    save(fig, "accuracy-intervals")

    for memory in (False, True):
        if memory:
            fig, axes = panels(
                "모델별 최대 메모리",
                "M1 Pro 통합 메모리    |    채운 점은 4회 피크의 중앙값, 세로 눈금은 관측 최댓값",
                2,
            )
            specs = [
                ("MLX 최대 활성 메모리 (GiB)", "mlx_peak_gib", "mlx_peak_gib_max"),
                ("프로세스 최대 RSS (GiB)", "rss_peak_gib", "rss_peak_gib_max"),
            ]
        else:
            fig, axes = panels(
                "음성 처리 속도와 최종 전사 지연",
                "M1 Pro · 100발화 × 4회    |    "
                "RTF는 중앙값과 최소–최대, 지연은 회차별 p50(●)과 p95(│)의 중앙값",
                2,
            )
            specs = [("RTF", "rtf", "rtf_max"), ("최종 전사 지연 (ms)", "p50_ms", "p95_ms")]
        fig.subplots_adjust(left=0.2, wspace=0.15)
        for col, (ax, (label, key, end)) in enumerate(zip(axes, specs)):
            for i, r in enumerate(models):
                y = 5 - i - (i // 2) * 0.35
                value, high = float(r[key]), float(r[end])
                low = float(r["rtf_min"]) if key == "rtf" else value
                color = COLORS[i % 2]
                ax.hlines(y, low, high, color=color, lw=2, gid=f"range-{col}-{i}")
                ax.plot(value, y, "o", color=color, ms=6, gid=f"value-{col}-{i}")
                ax.plot(high, y, "|", ms=13, color=color)
                ax.annotate(
                    f"{value:.3f} / {high:.3f}"
                    if memory
                    else (f"{value:.4f}" if key == "rtf" else f"{value:.0f} / {high:.0f}"),
                    (high, y),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                )
            ax.set(
                title=label,
                ylim=(-1.2, 5.6),
                yticks=[5 - i - (i // 2) * 0.35 for i in range(6)],
                yticklabels=[f"{LABELS[i // 2]}   {r['model']}" for i, r in enumerate(models)]
                if col == 0
                else [],
                xlim=(0, 2.8 if memory else (0.25 if key == "rtf" else 1450)),
            )
        save(fig, "memory" if memory else "latency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="validate original summaries and rebuild CSVs")
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--font", type=Path, help="Korean font file (default: Apple SD Gothic Neo)")
    args = parser.parse_args()
    if args.runs:
        rows, deltas = collect(args.runs)
        args.out.mkdir(parents=True, exist_ok=True)
        write(args.out / "models.csv", rows)
        write(args.out / "contrasts.csv", deltas)
    render(args.out, args.font)
