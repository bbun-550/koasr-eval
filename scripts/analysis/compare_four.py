"""Compare official MLX ASR reports on a single RQ1 split."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import yaml

from koasr_eval.analysis.rq1 import (
    PROTOCOLS,
    REPETITIONS,
    SEED,
    _cluster_vectors,
    _load_bundle,
    _paired_vectors,
    _speaker_map,
    paired_bootstrap,
)

CONFIGS = {
    "small": "whisper/mlx-small",
    "medium": "whisper/mlx-medium",
    "qwen": "asr/qwen",
    "cohere": "asr/cohere",
}
REPO = Path(__file__).resolve().parents[2]


def compare(paths, speaker_parquet=None):
    bundles = {}
    models = []
    contrasts = []
    for name, path in paths.items():
        b = _load_bundle(path, REPO)
        config = yaml.safe_load((REPO / "configs/models" / (CONFIGS[name] + ".yaml")).read_text())
        for key in ("model_id", "model_revision"):
            if config.pop(key) != b.report[key]:
                raise ValueError("wrong checkpoint")
        config.pop("model_files")
        if config != b.provenance["model_settings"]:
            raise ValueError("decoding or runtime settings changed")
        bundles[name] = b
        for protocol in PROTOCOLS:
            r = b.report["protocol_results"][protocol]
            models.append(
                {
                    "dataset": b.report["dataset_id"],
                    "split": b.report["split"],
                    "model": name,
                    "protocol": protocol,
                    "total": b.report["total_samples"],
                    "primary": r["included_samples"],
                    "rate_pct": 100 * r["error_rate"],
                    **{
                        key: r[key]
                        for key in ("substitutions", "deletions", "insertions", "reference_units")
                    },
                    "report_sha256": b.report_sha256,
                    "revision": b.report["model_revision"],
                    "manifest_sha256": b.report["source_artifacts"]["manifest_sha256"],
                    "scoring_commit": b.report["scoring_code_commit"],
                }
            )
    for left, right in combinations(paths, 2):
        a, b = bundles[left], bundles[right]
        ids, vectors = _paired_vectors(a, b, cross_family=True)
        zeroth = a.report["dataset_id"] == "zeroth-korean"
        if zeroth != bool(speaker_parquet):
            raise ValueError("Zeroth test requires its pinned speaker mapping")
        units = list(vectors.values())
        if zeroth:
            mapping, _ = _speaker_map(speaker_parquet, REPO, ids)
            units = _cluster_vectors(vectors, mapping)
        # Sorted IDs, identical eligibility and the fixed seed reproduce the same
        # draws for every pair, including the original Whisper comparison.
        result = paired_bootstrap(units)
        for metric, r in result["contrasts"].items():
            contrasts.append(
                {
                    "split": a.report["split"],
                    "a": left,
                    "b": right,
                    "metric": metric,
                    "delta_pp": 100 * r["estimate"],
                    "lo95_pp": 100 * r["ci95"][0],
                    "hi95_pp": 100 * r["ci95"][1],
                    "unit": "speaker" if zeroth else "utterance",
                    "units": len(units),
                    "iterations": REPETITIONS,
                    "seed": SEED,
                }
            )
    return models, contrasts


def verify_whisper(models, contrasts, original):
    old = json.loads((original / "comparison.json").read_text())
    for row in models:
        if row["model"] not in ("small", "medium"):
            continue
        source = old["model_a" if row["model"] == "small" else "model_b"]
        if (
            row["report_sha256"] != source["report_sha256"]
            or row["rate_pct"] != 100 * source["protocol_results"][row["protocol"]]["error_rate"]
        ):
            raise ValueError("Whisper report reproduction failed")
    for row in contrasts:
        if (row["a"], row["b"]) == ("small", "medium"):
            source = old["bootstrap"]["contrasts"][row["metric"]]
            if [row[k] for k in ("delta_pp", "lo95_pp", "hi95_pp")] != [
                100 * x for x in (source["estimate"], *source["ci95"])
            ]:
                raise ValueError("Whisper bootstrap reproduction failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in CONFIGS:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--speaker-parquet", type=Path)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = compare({m: getattr(args, m) for m in CONFIGS}, args.speaker_parquet)
    verify_whisper(*tables, args.original)
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, rows in zip(("models.csv", "contrasts.csv"), tables):
        with (args.out / filename).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
