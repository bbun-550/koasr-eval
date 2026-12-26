"""Validated per-manifest scoring, streamed score artifacts, and gated reports."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, FormatChecker

from koasr_eval.metrics.edit_distance import SCORER_VERSION, TIE_BREAK, align
from koasr_eval.text.normalizer import (
    NORMALIZER_VERSION,
    analysis_sets,
    normalize_hypothesis,
    normalize_reference,
    protocol_units,
)
from koasr_eval.text.units import UNIT_LEXICON_VERSION

PROTOCOL_VERSION = "v0.3-pilot"
PROTOCOLS = ("P1", "P2", "P3")
SUBSETS = ("Primary", "No-numeric", "Fluent-only", "Clean-text")
COUNTS = {
    ("ksponspeech", "eval_clean"): 3000,
    ("ksponspeech", "eval_other"): 3000,
    ("zeroth-korean", "test"): 457,
}
NUMBERS = ("substitutions", "deletions", "insertions", "reference_units")
CSV_COLUMNS = (
    "run_id",
    "dataset_id",
    "split",
    "sample_id",
    "protocol_code",
    "evaluation_unit",
    "status",
    "analysis_sets",
    "unit_status",
    "normalizer_version",
    "scorer_version",
    "substitutions",
    "deletions",
    "insertions",
    "reference_units",
    "error_rate",
    "exclusion_reason",
    "error_code",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number")
    return parsed


def _json(text: str) -> dict:
    result = json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )
    if not isinstance(result, dict):
        raise ValueError("artifact records must be JSON objects")
    return result


def _dump(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def _validator(schema_dir: Path, name: str) -> Draft202012Validator:
    schema = _json((schema_dir / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _load_records(path: Path, validator: Draft202012Validator) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = _json(line)
            validator.validate(row)
            sample_id = row["sample_id"]
            if sample_id in records:
                raise ValueError(f"duplicate sample ID in {path.name}: {sample_id}")
            records[sample_id] = row
    return records


def validate_scoring_config(config: dict) -> None:
    """Validate the resolved protocol against the scorer's frozen policy."""
    protocol = config.get("protocol", config)
    if not isinstance(protocol, dict):
        raise ValueError("resolved config must contain protocol fields")
    if (
        protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("normalizer_version") != NORMALIZER_VERSION
        or protocol.get("unit_lexicon_version") != UNIT_LEXICON_VERSION
        or protocol.get("aggregation") != "corpus-micro"
    ):
        raise ValueError("resolved protocol/normalizer/unit version or aggregation mismatch")
    expected = {
        "P1": {
            "name": "Base-WER",
            "unit": "eojeol",
            "input": "base",
            "tokenization": "ascii-space-split",
        },
        "P2": {
            "name": "Base-CER",
            "unit": "unicode-codepoint",
            "input": "base",
            "spaces": "included",
        },
        "P3": {
            "name": "No-space CER",
            "unit": "unicode-codepoint",
            "input": "no-space",
            "spaces": "removed",
        },
    }
    if protocol.get("primary_protocols") != expected:
        raise ValueError("resolved protocol tokenization differs from implemented P1/P2/P3")
    eligibility = {
        "source": "reference-only",
        "hypothesis_review_changes_eligibility": False,
        "unresolved_reference_review": "excluded-until-resolved",
        "unresolved_unit_primary": "included",
        "unresolved_unit_sensitivity": "excluded-from-no-numeric-and-clean-text",
        "plus_disfluency": "common-marker-without-subtypes",
        "technical_symbols": "preserve-known-patterns-review-others",
    }
    if protocol.get("eligibility") != eligibility:
        raise ValueError("resolved eligibility differs from implemented reference-only policy")


def _prepare(
    manifest_path: Path,
    run_path: Path,
    predictions_path: Path,
    resolved_config_path: Path,
    schema_dir: Path,
    synthetic: bool,
) -> tuple[dict, dict[str, dict], dict[str, dict], dict]:
    paths = {
        "manifest_sha256": manifest_path,
        "run_sha256": run_path,
        "predictions_sha256": predictions_path,
        "resolved_config_sha256": resolved_config_path,
    }
    hashes = {key: file_sha256(path) for key, path in paths.items()}
    run = _json(run_path.read_text(encoding="utf-8"))
    _validator(schema_dir, "run").validate(run)
    if run["run_kind"] != "evaluation" or run["status"] not in {"completed", "failed"}:
        raise ValueError("scoring requires a terminal evaluation run")
    if (
        run["protocol_version"] != PROTOCOL_VERSION
        or run["normalizer_version"] != NORMALIZER_VERSION
    ):
        raise ValueError("run protocol or normalizer version mismatch")
    for key in ("manifest_sha256", "resolved_config_sha256"):
        if run[key] != hashes[key]:
            raise ValueError(f"run {key} differs from actual input")
    config = yaml.safe_load(resolved_config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("resolved configuration must be a mapping")
    validate_scoring_config(config)
    if "evaluation_input" in config:
        selection = config["evaluation_input"]
        if not isinstance(selection, dict) or (
            selection.get("dataset_id"),
            selection.get("split"),
        ) != (run["dataset_id"], run["split"]):
            raise ValueError("resolved dataset/split differs from run")
    manifest = _load_records(manifest_path, _validator(schema_dir, "manifest"))
    predictions = _load_records(predictions_path, _validator(schema_dir, "prediction"))
    if not manifest:
        raise ValueError("empty manifest")
    key = (run["dataset_id"], run["split"])
    if key not in COUNTS:
        raise ValueError("unsupported dataset/split")
    if not synthetic and len(manifest) != COUNTS[key]:
        raise ValueError("manifest must cover the complete evaluation split")
    if set(predictions) - set(manifest):
        raise ValueError("prediction IDs outside manifest")
    for row in manifest.values():
        if (row["dataset_id"], row["split"]) != key:
            raise ValueError("mixed dataset or split in manifest")
        if not math.isclose(
            row["duration_seconds"],
            row["sample_count"] / row["sampling_rate_hz"],
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError("manifest sample count/duration mismatch")
    for row in predictions.values():
        if row["run_id"] != run["run_id"]:
            raise ValueError("prediction run ID mismatch")
        if not math.isclose(
            row["audio_seconds"],
            manifest[row["sample_id"]]["duration_seconds"],
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError("prediction audio duration mismatch")
    # Reject source changes during parsing before publishing any output.
    if any(file_sha256(path) != hashes[key] for key, path in paths.items()):
        raise ValueError("source changed during validation")
    return run, manifest, predictions, hashes


def _sample_scores(row: dict, prediction: dict | None, run: dict):
    reference = normalize_reference(row["reference_raw"], run["dataset_id"])
    sets = sorted(analysis_sets(reference))
    hypothesis = None
    if prediction is not None and prediction["status"] == "ok":
        hypothesis = normalize_hypothesis(prediction["hypothesis_raw"])
    if not sets:
        status = "excluded"
        reason = reference.exclusion_reason or f"reference_review:{reference.review_reason}"
    elif prediction is None:
        status, reason = "missing", "missing_prediction"
    elif prediction["status"] == "failed":
        status, reason = "failed", prediction["error_code"]
    else:
        status, reason = "scored", None
    diagnostic = None
    if not reference.base and hypothesis is not None and hypothesis.base:
        diagnostic = "empty_reference_hallucination"
    for protocol in PROTOCOLS:
        record = {
            "schema_version": "0.2.0",
            "run_id": run["run_id"],
            "dataset_id": run["dataset_id"],
            "split": run["split"],
            "sample_id": row["sample_id"],
            "protocol_version": PROTOCOL_VERSION,
            "normalizer_version": NORMALIZER_VERSION,
            "unit_lexicon_version": UNIT_LEXICON_VERSION,
            "scorer_version": SCORER_VERSION,
            "tie_break": TIE_BREAK,
            "protocol_code": protocol,
            "evaluation_unit": "eojeol" if protocol == "P1" else "unicode-codepoint",
            "status": status,
            "analysis_sets": sets,
            "unit_status": reference.unit_status,
            "reference_raw": reference.raw,
            "reference_orthographic": reference.orthographic,
            "reference_phonetic": reference.phonetic,
            "reference_base": reference.base,
            "reference_no_space": reference.no_space,
            "reference_normalized": reference.no_space if protocol == "P3" else reference.base,
            "hypothesis_raw": hypothesis.raw if hypothesis else None,
            "hypothesis_base": hypothesis.base if hypothesis else None,
            "hypothesis_no_space": hypothesis.no_space if hypothesis else None,
            "hypothesis_normalized": (hypothesis.no_space if protocol == "P3" else hypothesis.base)
            if hypothesis
            else None,
            "normalization_events": {
                "reference": list(reference.events),
                "hypothesis": list(hypothesis.events) if hypothesis else [],
            },
            "reference_flags": sorted(reference.flags),
            "reference_review_reason": reference.review_reason,
            "hypothesis_review_reason": hypothesis.review_reason if hypothesis else None,
            "diagnostic": diagnostic,
        }
        if status == "scored":
            result = align(
                protocol_units(reference.base, protocol), protocol_units(hypothesis.base, protocol)
            )
            if result.reference_units == 0:
                raise ValueError("included reference must have positive denominator")
            record.update({key: getattr(result, key) for key in NUMBERS})
            record.update(error_rate=result.error_rate, alignment=list(result.alignment))
        elif status == "excluded":
            record["exclusion_reason"] = reason
        else:
            record["error_code"] = reason
        yield record


def _aggregate(records: Counter, excluded: Counter) -> dict:
    n = records["reference_units"]
    result = {
        "status": "available" if n else "unavailable",
        "included_samples": records["included_samples"],
        "excluded_samples": sum(excluded.values()),
        **{key: records[key] for key in NUMBERS},
        "error_rate": sum(records[key] for key in NUMBERS[:3]) / n if n else None,
        "exclusion_reasons": dict(sorted(excluded.items())),
    }
    if not n:
        result["reason"] = "empty_subset"
    return result


def score_files(
    manifest_path: Path,
    run_path: Path,
    predictions_path: Path,
    resolved_config_path: Path,
    output_dir: Path,
    *,
    schema_dir: Path,
    scoring_code_commit: str,
    synthetic: bool = False,
) -> dict:
    """Write a new bundle; incomplete/empty-Primary runs never receive report.json.

    Synthetic validation must be explicit and is labeled in all diagnostics
    and reports. Real evaluations require the pinned complete split count.
    """
    if len(scoring_code_commit) != 40 or any(
        c not in "0123456789abcdef" for c in scoring_code_commit
    ):
        raise ValueError("scoring code commit must be a full lowercase Git SHA")
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite an existing scoring bundle")
    run, manifest, predictions, hashes = _prepare(
        manifest_path, run_path, predictions_path, resolved_config_path, schema_dir, synthetic
    )
    score_validator = _validator(schema_dir / "v0.2", "score")
    report_validator = _validator(schema_dir / "v0.2", "report")
    sums = {(subset, protocol): Counter() for subset in SUBSETS for protocol in PROTOCOLS}
    exclusions = {(subset, protocol): Counter() for subset in SUBSETS for protocol in PROTOCOLS}
    statuses: Counter[str] = Counter()
    unit_statuses: Counter[str] = Counter()
    review_reasons: Counter[str] = Counter()
    failures = []
    output_dir.mkdir(parents=True, exist_ok=False)
    with (
        (output_dir / "scores.jsonl").open("x", encoding="utf-8") as scores,
        (output_dir / "scores.csv").open("x", encoding="utf-8", newline="") as flat,
    ):
        writer = csv.DictWriter(flat, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for sample_id in sorted(manifest):
            for record in _sample_scores(manifest[sample_id], predictions.get(sample_id), run):
                record["scoring_code_commit"] = scoring_code_commit
                score_validator.validate(record)
                scores.write(_dump(record))
                flat_record = {key: record.get(key, "") for key in CSV_COLUMNS}
                flat_record["analysis_sets"] = "|".join(record["analysis_sets"])
                writer.writerow(flat_record)
                protocol = record["protocol_code"]
                if protocol == "P1":
                    statuses[record["status"]] += 1
                    unit_statuses[record["unit_status"]] += 1
                    if record["reference_review_reason"]:
                        review_reasons[record["reference_review_reason"]] += 1
                    if record["status"] in {"missing", "failed"}:
                        failures.append(
                            {
                                "sample_id": sample_id,
                                "status": record["status"],
                                "error_code": record["error_code"],
                            }
                        )
                for subset in SUBSETS:
                    key = (subset, protocol)
                    if record["status"] == "scored" and subset in record["analysis_sets"]:
                        sums[key].update({name: record[name] for name in NUMBERS})
                        sums[key]["included_samples"] += 1
                    else:
                        reason = record.get("exclusion_reason") or record.get("error_code")
                        exclusions[key][reason or "not_in_subset"] += 1
    hashes["scores_sha256"] = file_sha256(output_dir / "scores.jsonl")
    blocked = []
    if failures:
        blocked.append("inference_failures_or_missing_predictions")
    if not sums[("Primary", "P1")]["reference_units"]:
        blocked.append("empty_primary")
    if run["status"] != "completed":
        blocked.append("run_not_completed")
    for name, path in (
        ("manifest_sha256", manifest_path),
        ("run_sha256", run_path),
        ("predictions_sha256", predictions_path),
        ("resolved_config_sha256", resolved_config_path),
    ):
        if file_sha256(path) != hashes[name]:
            blocked.append("source_changed_during_scoring")
            break
    diagnostics = {
        "status": "blocked" if blocked else "completed",
        "blocked_reasons": blocked,
        "report_kind": "synthetic-validation" if synthetic else "evaluation",
        "run_id": run["run_id"],
        "scoring_code_commit": scoring_code_commit,
        "sample_statuses": dict(sorted(statuses.items())),
        "prediction_statuses": dict(
            sorted(
                Counter(
                    predictions[sample_id]["status"] if sample_id in predictions else "missing"
                    for sample_id in manifest
                ).items()
            )
        ),
        "unit_statuses": dict(sorted(unit_statuses.items())),
        "reference_review_reasons": dict(sorted(review_reasons.items())),
        "retry_samples": failures,
        "source_artifacts": hashes,
        "scorer_version": SCORER_VERSION,
        "tie_break": TIE_BREAK,
    }
    with (output_dir / "diagnostics.json").open("x", encoding="utf-8") as stream:
        stream.write(_dump(diagnostics))
    if blocked:
        return diagnostics
    results = {
        subset: {
            protocol: _aggregate(sums[(subset, protocol)], exclusions[(subset, protocol)])
            for protocol in PROTOCOLS
        }
        for subset in SUBSETS
    }
    report = {
        "schema_version": "0.2.0",
        "report_version": "0.2.0",
        "status": "completed",
        "report_kind": diagnostics["report_kind"],
        "scoring_code_commit": scoring_code_commit,
        **{
            key: run[key] for key in ("run_id", "dataset_id", "split", "model_id", "model_revision")
        },
        "protocol_version": PROTOCOL_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "unit_lexicon_version": UNIT_LEXICON_VERSION,
        "scorer_version": SCORER_VERSION,
        "tie_break": TIE_BREAK,
        "aggregation": "corpus-micro",
        "total_samples": len(manifest),
        "total_audio_seconds": math.fsum(row["duration_seconds"] for row in manifest.values()),
        "source_artifacts": hashes,
        "protocol_results": results["Primary"],
        "subset_results": {key: results[key] for key in SUBSETS[1:]},
        "uncertainty": {
            "status": "not_computed",
            "reason": "paired-bootstrap-deferred-to-model-comparison",
        },
    }
    report_validator.validate(report)
    with (output_dir / "report.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = (
            "subset",
            "protocol_code",
            "status",
            "included_samples",
            "excluded_samples",
            *NUMBERS,
            "error_rate",
            "reason",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for subset in SUBSETS:
            for protocol, result in results[subset].items():
                writer.writerow(
                    {
                        "subset": subset,
                        "protocol_code": protocol,
                        **{key: result.get(key, "") for key in fields[2:]},
                    }
                )
    # A link publishes the already-written report atomically without overwriting.
    pending = output_dir / ".report.pending"
    with pending.open("x", encoding="utf-8") as stream:
        stream.write(_dump(report))
    os.link(pending, output_dir / "report.json")
    pending.unlink()
    return diagnostics
