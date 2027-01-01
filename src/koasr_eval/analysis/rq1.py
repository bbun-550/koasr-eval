"""Paired corpus-Micro contrasts from one split's two official score bundles."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from koasr_eval.metrics.scoring import NUMBERS, PROTOCOLS, _dump, _json, _validator, file_sha256

SEED = 20_261_208
REPETITIONS = 5_000
METRICS = (*PROTOCOLS, "P2-P3")
REPORT_KEYS = (
    "dataset_id",
    "split",
    "total_samples",
    "total_audio_seconds",
    "scoring_code_commit",
    "protocol_version",
    "normalizer_version",
    "unit_lexicon_version",
    "scorer_version",
    "tie_break",
)


@dataclass(frozen=True)
class Score:
    status: str
    reason: str | None
    counts: tuple[int, ...]


@dataclass(frozen=True)
class Bundle:
    report: dict
    report_sha256: str
    provenance: dict
    scores: dict[tuple[str, str], Score]


def _load_bundle(path: Path, repo: Path) -> Bundle:
    report_path = path / "report.json"
    report_hash = file_sha256(report_path)
    report = _json(report_path.read_text(encoding="utf-8"))
    _validator(repo / "schemas" / "v0.2", "report").validate(report)
    if report["status"] != "completed" or report["report_kind"] != "evaluation":
        raise ValueError("comparison requires a completed official evaluation report")
    sources = report["source_artifacts"]
    artifacts = {
        "manifest_sha256": path.parent / "manifest.jsonl",
        "resolved_config_sha256": path.parent / "resolved-config.yaml",
        "run_sha256": path.parent / "run.json",
        "predictions_sha256": path.parent / "predictions.jsonl",
        "scores_sha256": path / "scores.jsonl",
    }
    if any(file_sha256(file) != sources[key] for key, file in artifacts.items()):
        raise ValueError("a report input SHA-256 differs from its saved artifact")
    run = _json(artifacts["run_sha256"].read_text(encoding="utf-8"))
    if run["status"] != "completed" or any(
        run[field] != report[field]
        for field in (
            "run_id",
            "dataset_id",
            "split",
            "model_id",
            "model_revision",
        )
    ):
        raise ValueError("report identity differs from its terminal run")
    environment_path = path.parent / "inference-environment.json"
    environment_bytes = environment_path.read_bytes()
    environment = _json(environment_bytes.decode("utf-8"))
    resolved = yaml.safe_load(artifacts["resolved_config_sha256"].read_text(encoding="utf-8"))
    model = dict(resolved.pop("model"))
    identity = (model.pop("model_id"), model.pop("model_revision"))
    model.pop("model_files")
    if identity != (report["model_id"], report["model_revision"]):
        raise ValueError("report model differs from its resolved configuration")

    scores = {}
    with artifacts["scores_sha256"].open(encoding="utf-8") as stream:
        for line in stream:
            row = _json(line)
            key = (row["sample_id"], row["protocol_code"])
            if (
                key in scores
                or key[1] not in PROTOCOLS
                or any(row[field] != report[field] for field in ("run_id", "dataset_id", "split"))
            ):
                raise ValueError("duplicate, unsupported or mismatched score row")
            status = row["status"]
            if status not in {"scored", "excluded"}:
                raise ValueError("official comparison requires scored or reference-excluded rows")
            if status == "scored" and "Primary" not in row["analysis_sets"]:
                raise ValueError("scored row is outside Primary")
            counts = tuple(row[field] for field in NUMBERS) if status == "scored" else ()
            if counts and (
                any(type(value) is not int or value < 0 for value in counts) or not counts[-1]
            ):
                raise ValueError("invalid Primary edit counts")
            scores[key] = Score(status, row.get("exclusion_reason"), counts)

    if (
        file_sha256(report_path) != report_hash
        or environment_path.read_bytes() != environment_bytes
        or any(file_sha256(file) != sources[key] for key, file in artifacts.items())
    ):
        raise ValueError("comparison input changed while reading")
    return Bundle(
        report,
        report_hash,
        {
            "resolved": resolved,
            "model_settings": model,
            "inference_code_commit": run["code_commit"],
            "environment": environment,
        },
        scores,
    )


def _speaker_map(parquet_path: Path, repo: Path, ids: set[str]) -> tuple[dict, str]:
    import pyarrow.parquet as pq

    config = yaml.safe_load((repo / "configs/datasets/zeroth-korean-v2.yaml").read_text())
    pinned = config["local_parquet_sha256"].get(parquet_path.name)
    if (
        not parquet_path.name.startswith("test-")
        or pinned is None
        or file_sha256(parquet_path) != pinned
    ):
        raise ValueError("speaker mapping requires the pinned Zeroth-Korean test shard")
    rows = pq.read_table(parquet_path, columns=["id", "speaker_id"]).to_pylist()
    mapping = {row["id"]: row["speaker_id"] for row in rows}
    if (
        len(mapping) != len(rows)
        or set(mapping) != ids
        or any(value is None for value in mapping.values())
    ):
        raise ValueError("speaker mapping must cover every manifest ID exactly once")
    if file_sha256(parquet_path) != pinned:
        raise ValueError("speaker shard changed while reading")
    return mapping, pinned


def _paired_vectors(
    a: Bundle, b: Bundle, *, cross_family: bool = False
) -> tuple[set[str], dict[str, tuple[int, ...]]]:
    keys = REPORT_KEYS
    settings_a, settings_b = a.provenance, b.provenance
    if cross_family:
        # Commits may include adapter changes. Keep scorer/normalizer versions and all
        # non-model resolved configuration (including dataset and protocol pins) equal.
        keys = tuple(key for key in REPORT_KEYS if key != "scoring_code_commit")
        settings_a, settings_b = (bundle.provenance["resolved"] for bundle in (a, b))
    if any(a.report[k] != b.report[k] for k in keys) or settings_a != settings_b:
        raise ValueError("reports differ in split, protocol, scorer or controlled settings")
    if (
        a.report["source_artifacts"]["manifest_sha256"]
        != b.report["source_artifacts"]["manifest_sha256"]
    ):
        raise ValueError("reports do not use the same manifest")
    if (a.report["model_id"], a.report["model_revision"]) == (
        b.report["model_id"],
        b.report["model_revision"],
    ):
        raise ValueError("comparison requires two distinct model checkpoints")
    ids = {key[0] for key in a.scores}
    if (
        len(ids) != a.report["total_samples"]
        or a.scores.keys() != b.scores.keys()
        or a.scores.keys() != {(sample_id, protocol) for sample_id in ids for protocol in PROTOCOLS}
    ):
        raise ValueError("models do not have the same complete sample and protocol keys")

    summaries = {p: (Counter(), Counter(), Counter()) for p in PROTOCOLS}
    vectors = {}
    for sample_id in sorted(ids):
        vector = []
        statuses = set()
        for protocol in PROTOCOLS:
            first, second = a.scores[(sample_id, protocol)], b.scores[(sample_id, protocol)]
            statuses.add(first.status)
            if (first.status, first.reason) != (second.status, second.reason):
                raise ValueError("model eligibility or exclusion reason differs")
            sums_a, sums_b, exclusions = summaries[protocol]
            if first.status == "excluded":
                exclusions[first.reason or "not_in_subset"] += 1
                continue
            if first.counts[-1] != second.counts[-1]:
                raise ValueError("paired reference denominators differ")
            vector.extend((sum(first.counts[:-1]), sum(second.counts[:-1]), first.counts[-1]))
            for counts, sums in ((first.counts, sums_a), (second.counts, sums_b)):
                sums.update(dict(zip(NUMBERS, counts, strict=True)))
                sums["included_samples"] += 1
        if len(statuses) != 1:
            raise ValueError("Primary eligibility differs across protocols")
        if vector:
            vectors[sample_id] = tuple(vector)

    for protocol, (sums_a, sums_b, exclusions) in summaries.items():
        for bundle, sums in ((a, sums_a), (b, sums_b)):
            expected = bundle.report["protocol_results"][protocol]
            if (
                not sums["reference_units"]
                or any(sums[k] != expected[k] for k in (*NUMBERS, "included_samples"))
                or dict(exclusions) != expected["exclusion_reasons"]
                or sum(exclusions.values()) != expected["excluded_samples"]
                or sum(sums[k] for k in NUMBERS[:-1]) / sums["reference_units"]
                != expected["error_rate"]
            ):
                raise ValueError("Primary score rows do not reproduce the official report")
    return ids, vectors


def _cluster_vectors(vectors: dict[str, tuple[int, ...]], mapping: dict) -> list[tuple[int, ...]]:
    grouped = defaultdict(list)
    for key, vector in vectors.items():
        grouped[mapping[key]].append(vector)
    return [tuple(map(sum, zip(*group, strict=True))) for group in grouped.values()]


def _contrasts(totals: tuple[int, ...]) -> tuple[float, ...]:
    delta = tuple((totals[i] - totals[i + 1]) / totals[i + 2] for i in (0, 3, 6))
    return (*delta, delta[1] - delta[2])


def _percentile(ordered: list[float], probability: float) -> float:
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def paired_bootstrap(units: list[tuple[int, ...]], repetitions: int = REPETITIONS) -> dict:
    """Sample the same utterances or whole clusters for both models and all protocols."""
    if len(units) < 2 or repetitions < 2:
        raise ValueError("bootstrap requires at least two resampling units and replicates")
    point = _contrasts(tuple(map(sum, zip(*units, strict=True))))
    rng = random.Random(SEED)
    draws = []
    reversals = 0
    for _ in range(repetitions):
        totals = tuple(map(sum, zip(*rng.choices(units, k=len(units)), strict=True)))
        values = _contrasts(totals)
        draws.append(values)
        reversals += values[1] * values[2] < 0
    intervals = {}
    for metric, estimate, raw in zip(METRICS, point, zip(*draws, strict=True), strict=True):
        ordered = sorted(raw)
        intervals[metric] = {
            "estimate": estimate,
            "ci95": [_percentile(ordered, 0.025), _percentile(ordered, 0.975)],
        }
    return {
        "iterations": repetitions,
        "seed": SEED,
        "confidence_level": 0.95,
        "interval_method": "linear-percentile",
        "sampling_units": len(units),
        "contrasts": intervals,
        "rank_reversed": point[1] * point[2] < 0,
        "rank_reversal_frequency": reversals / repetitions,
    }


def compare_split(a_path: Path, b_path: Path, repo: Path, *, speaker_parquet: Path | None) -> dict:
    a, b = (_load_bundle(path, repo) for path in (a_path, b_path))
    ids, vectors = _paired_vectors(a, b)
    units = list(vectors.values())
    sampling = {"unit": "utterance", "limitation": "no verified speaker/session mapping"}
    if a.report["dataset_id"] == "zeroth-korean":
        if speaker_parquet is None:
            raise ValueError("Zeroth-Korean requires its verified speaker Parquet")
        mapping, digest = _speaker_map(speaker_parquet, repo, ids)
        units = _cluster_vectors(vectors, mapping)
        sampling = {
            "unit": "speaker",
            "source_sha256": digest,
            "largest_cluster": max(Counter(mapping[key] for key in vectors).values()),
        }
    elif speaker_parquet is not None:
        raise ValueError("the verified speaker Parquet applies only to Zeroth-Korean test")

    def summary(bundle: Bundle) -> dict:
        return {
            **{
                key: bundle.report[key]
                for key in (
                    "model_id",
                    "model_revision",
                    "run_id",
                    "protocol_results",
                    "subset_results",
                )
            },
            "report_sha256": bundle.report_sha256,
            "scores_sha256": bundle.report["source_artifacts"]["scores_sha256"],
        }

    return {
        "comparison_version": "rq1-v0.1",
        "dataset_id": a.report["dataset_id"],
        "split": a.report["split"],
        "manifest_sha256": a.report["source_artifacts"]["manifest_sha256"],
        "total_samples": len(ids),
        "total_audio_seconds": a.report["total_audio_seconds"],
        "inference_code_commit": a.provenance["inference_code_commit"],
        "inference_environment": a.provenance["environment"],
        "primary_samples": len(vectors),
        "model_a": summary(a),
        "model_b": summary(b),
        "primary_contrast": "delta_P2_minus_delta_P3",
        "direction": "A-minus-B",
        "bootstrap": {**sampling, **paired_bootstrap(units)},
    }


def write_comparison(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("measure", "a_rate_pct", "b_rate_pct", "a_minus_b_pp", "ci95_low_pp", "ci95_high_pp")
        )
        for metric, item in result["bootstrap"]["contrasts"].items():
            rates = (
                [
                    result[k]["protocol_results"][metric]["error_rate"] * 100
                    for k in ("model_a", "model_b")
                ]
                if metric in PROTOCOLS
                else [None, None]
            )
            writer.writerow(
                (metric, *rates, item["estimate"] * 100, *(x * 100 for x in item["ci95"]))
            )
    with (output / "comparison.json").open("x", encoding="utf-8") as stream:
        stream.write(_dump(result))
