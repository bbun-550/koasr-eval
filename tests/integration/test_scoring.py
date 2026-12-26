"""Synthetic saved-input scoring and report-publication gates."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from jsonschema import ValidationError

from koasr_eval.analysis.rq1 import compare_split, write_comparison
from koasr_eval.metrics import scoring
from koasr_eval.metrics.scoring import file_sha256, score_files

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = json.loads((ROOT / "examples/artifacts/v0.1/sample-bundle.json").read_text())


def jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def fixture(tmp_path: Path, pairs: list[tuple[str, str | None]]) -> tuple:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest, run, predictions, config = [
        tmp_path / name
        for name in ("manifest.jsonl", "run.json", "predictions.jsonl", "config.yaml")
    ]
    config.write_bytes((ROOT / "configs/protocols/rq1/v0.3-pilot.yaml").read_bytes())
    references, hypotheses = [], []
    for i, (ref, hyp) in enumerate(pairs):
        row = copy.deepcopy(EXAMPLES["manifest"])
        row.update(sample_id=f"synthetic-{i}", reference_raw=ref)
        references.append(row)
        if hyp is not None:
            prediction = copy.deepcopy(EXAMPLES["prediction"])
            prediction.update(sample_id=row["sample_id"], hypothesis_raw=hyp)
            hypotheses.append(prediction)
    jsonl(manifest, references)
    jsonl(predictions, hypotheses)
    metadata = copy.deepcopy(EXAMPLES["run"])
    metadata.update(
        protocol_version="v0.3-pilot",
        normalizer_version="v0.3-pilot",
        manifest_sha256=file_sha256(manifest),
        resolved_config_sha256=file_sha256(config),
    )
    run.write_text(json.dumps(metadata), encoding="utf-8")
    return manifest, run, predictions, config, tmp_path / "output"


def execute(paths: tuple, synthetic: bool = True) -> dict:
    return score_files(
        *paths, schema_dir=ROOT / "schemas", scoring_code_commit="a" * 40, synthetic=synthetic
    )


def read_scores(output: Path) -> list[dict]:
    return [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]


def test_official_pair_cluster_comparison_uses_report_provenance(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(scoring.COUNTS, ("zeroth-korean", "test"), 2)
    outputs = []
    for size, hypotheses in (("small", ("가나", "다라")), ("medium", ("가 나", "다라"))):
        ready = tmp_path / size
        _, run, _, config, output = paths = fixture(
            ready, list(zip(("가 나", "다라"), hypotheses, strict=True))
        )
        model = yaml.safe_load((ROOT / f"configs/models/whisper/mlx-{size}.yaml").read_text())
        resolved = ready / "resolved-config.yaml"
        resolved.write_text(
            yaml.safe_dump({"model": model, "protocol": yaml.safe_load(config.read_text())})
        )
        metadata = json.loads(run.read_text())
        metadata.update(
            model_id=model["model_id"],
            model_revision=model["model_revision"],
            resolved_config_sha256=file_sha256(resolved),
        )
        run.write_text(json.dumps(metadata))
        (ready / "inference-environment.json").write_text(json.dumps({"device": "test"}))
        assert execute((*paths[:3], resolved, output), synthetic=False)["status"] == "completed"
        outputs.append(output)

    repo = tmp_path / "repo"
    (repo / "configs/datasets").mkdir(parents=True)
    (repo / "schemas").symlink_to(ROOT / "schemas", target_is_directory=True)
    shard = tmp_path / "test-fixture.parquet"
    pq.write_table(pa.table({"id": ["synthetic-0", "synthetic-1"], "speaker_id": [1, 2]}), shard)
    (repo / "configs/datasets/zeroth-korean-v2.yaml").write_text(
        yaml.safe_dump(
            {
                "local_parquet_sha256": {shard.name: file_sha256(shard)},
            }
        )
    )
    result = compare_split(*outputs, repo, speaker_parquet=shard)
    assert result["primary_samples"] == 2
    assert result["bootstrap"]["iterations"] == 5000
    assert result["bootstrap"]["sampling_units"] == 2
    assert result["bootstrap"]["unit"] == "speaker"
    assert result["bootstrap"]["contrasts"]["P2-P3"]["estimate"] == pytest.approx(1 / 5)
    write_comparison(result, tmp_path / "report")
    assert len((tmp_path / "report/comparison.csv").read_text().splitlines()) == 5
    with pytest.raises(FileExistsError):
        write_comparison(result, tmp_path / "report")

    with (outputs[0] / "scores.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="input SHA-256"):
        compare_split(*outputs, repo, speaker_parquet=shard)


def test_inline_alignment_csv_micro_aggregation_and_source_hashes(tmp_path: Path) -> None:
    paths = fixture(tmp_path, [("가", ""), ("나다라마", "나다라마")])
    result = execute(paths)
    assert result["status"] == "completed"
    output = paths[-1]
    scores = read_scores(output)
    assert len(scores) == 6
    assert scores[0]["hypothesis_raw"] == ""
    assert scores[0]["deletions"] == 1
    assert scores[0]["alignment"][0]["operation"] == "delete"
    assert scores[0]["alignment"][0]["hypothesis_index"] is None
    report = json.loads((output / "report.json").read_text())
    assert report["report_kind"] == "synthetic-validation"
    assert report["protocol_results"]["P3"]["error_rate"] == pytest.approx(1 / 5)
    assert report["source_artifacts"]["scores_sha256"] == file_sha256(output / "scores.jsonl")
    assert report["uncertainty"]["status"] == "not_computed"
    assert len(list(csv.DictReader((output / "scores.csv").open()))) == 6
    assert len(list(csv.DictReader((output / "report.csv").open()))) == 12
    assert not (output / ".report.pending").exists()


@pytest.mark.parametrize("failure", ["missing", "failed"])
def test_failure_or_missing_predictions_preserve_results_but_block_report(
    tmp_path: Path, failure: str
):
    paths = fixture(tmp_path, [("가", None if failure == "missing" else "가")])
    if failure == "failed":
        row = copy.deepcopy(EXAMPLES["prediction"])
        row.update(sample_id="synthetic-0", status="failed", error_code="out-of-memory")
        del row["hypothesis_raw"]
        jsonl(paths[2], [row])
    diagnostics = execute(paths)
    assert diagnostics["status"] == "blocked"
    assert "inference_failures_or_missing_predictions" in diagnostics["blocked_reasons"]
    assert diagnostics["retry_samples"][0]["status"] == failure
    assert all(row["status"] == failure for row in read_scores(paths[-1]))
    assert not (paths[-1] / "report.json").exists()
    assert not (paths[-1] / "report.csv").exists()


def test_missing_prediction_for_excluded_reference_does_not_change_fixed_target(tmp_path: Path):
    paths = fixture(tmp_path, [("😊", None), ("가", "가")])
    diagnostics = execute(paths)
    assert diagnostics["status"] == "completed"
    assert diagnostics["sample_statuses"] == {"excluded": 1, "scored": 1}


def test_empty_primary_blocks_and_empty_auxiliary_is_null(tmp_path: Path):
    paths = fixture(tmp_path / "primary", [("", "모델의 출력")])
    assert "empty_primary" in execute(paths)["blocked_reasons"]
    assert read_scores(paths[-1])[0]["diagnostic"] == "empty_reference_hallucination"
    assert not (paths[-1] / "report.json").exists()
    other = fixture(tmp_path / "subset", [("삼 킬로그램", "3 kg")])
    assert execute(other)["status"] == "completed"
    report = json.loads((other[-1] / "report.json").read_text())
    subset = report["subset_results"]["No-numeric"]["P1"]
    assert subset["status"] == "unavailable"
    assert subset["included_samples"] == subset["reference_units"] == 0
    assert subset["error_rate"] is None


def test_hypothesis_review_is_scored_and_unit_unknown_only_changes_auxiliary(tmp_path: Path):
    paths = fixture(tmp_path, [("일이 많다", "A+B")])
    assert execute(paths)["status"] == "completed"
    row = read_scores(paths[-1])[0]
    assert row["status"] == "scored"
    assert row["hypothesis_review_reason"] == "unresolved_symbol"
    assert row["analysis_sets"] == ["Fluent-only", "Primary"]
    assert row["unit_status"] == "unknown"


def test_incomplete_run_status_blocks_even_when_predictions_exist(tmp_path: Path):
    paths = fixture(tmp_path, [("가", "가")])
    metadata = json.loads(paths[1].read_text())
    metadata["status"] = "failed"
    paths[1].write_text(json.dumps(metadata))
    assert "run_not_completed" in execute(paths)["blocked_reasons"]
    assert not (paths[-1] / "report.json").exists()


def test_small_manifest_requires_explicit_synthetic_mode(tmp_path: Path):
    paths = fixture(tmp_path, [("가", "가")])
    with pytest.raises(ValueError, match="complete evaluation split"):
        execute(paths, synthetic=False)
    assert not paths[-1].exists()


@pytest.mark.parametrize("mutation", ["duplicate", "unknown", "wrong-run", "duration"])
def test_join_integrity_rejects_bad_prediction_inputs(tmp_path: Path, mutation: str):
    paths = fixture(tmp_path, [("가", "가")])
    row = json.loads(paths[2].read_text())
    if mutation == "duplicate":
        rows = [row, row]
    else:
        if mutation == "unknown":
            row["sample_id"] = "outside-manifest"
        elif mutation == "wrong-run":
            row["run_id"] = "other-run"
        else:
            row["audio_seconds"] = 2.0
        rows = [row]
    jsonl(paths[2], rows)
    with pytest.raises(ValueError):
        execute(paths)
    assert not paths[-1].exists()


def test_hash_config_and_schema_fail_before_publishing(tmp_path: Path):
    paths = fixture(tmp_path / "hash", [("가", "가")])
    paths[0].write_text(paths[0].read_text() + "\n")
    with pytest.raises(ValueError, match="manifest_sha256"):
        execute(paths)
    other = fixture(tmp_path / "schema", [("가", "가")])
    row = json.loads(other[2].read_text())
    row["hypothesis_raw"] = None
    jsonl(other[2], [row])
    with pytest.raises(ValidationError):
        execute(other)
    config_paths = fixture(tmp_path / "config", [("가", "가")])
    config = yaml.safe_load(config_paths[3].read_text())
    config["primary_protocols"]["P2"]["spaces"] = "removed"
    config_paths[3].write_text(yaml.safe_dump(config))
    run = json.loads(config_paths[1].read_text())
    run["resolved_config_sha256"] = file_sha256(config_paths[3])
    config_paths[1].write_text(json.dumps(run))
    with pytest.raises(ValueError, match="tokenization"):
        execute(config_paths)


def test_no_overwrite_and_deterministic_artifact_bytes(tmp_path: Path):
    first = fixture(tmp_path / "first", [("가 나", "나 가"), ("100 kg", "100kg")])
    execute(first)
    before = (first[-1] / "scores.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        execute(first)
    assert (first[-1] / "scores.jsonl").read_bytes() == before
    second = fixture(tmp_path / "second", [("가 나", "나 가"), ("100 kg", "100kg")])
    execute(second)
    for name in ("scores.jsonl", "scores.csv", "report.json", "report.csv", "diagnostics.json"):
        assert (first[-1] / name).read_bytes() == (second[-1] / name).read_bytes()


@pytest.mark.parametrize("mutation", ["alignment", "missing-alignment", "empty-subset-zero"])
def test_v02_schema_rejects_invalid_alignment_and_empty_subset_rate(tmp_path: Path, mutation: str):
    paths = fixture(tmp_path, [("3 kg", "")])
    execute(paths)
    if mutation == "empty-subset-zero":
        report = json.loads((paths[-1] / "report.json").read_text())
        report["subset_results"]["No-numeric"]["P1"]["error_rate"] = 0.0
        with pytest.raises(ValidationError):
            scoring._validator(ROOT / "schemas/v0.2", "report").validate(report)
    else:
        row = read_scores(paths[-1])[0]
        if mutation == "alignment":
            row["alignment"][0]["hypothesis_index"] = 0
        else:
            del row["alignment"]
        with pytest.raises(ValidationError):
            scoring._validator(ROOT / "schemas/v0.2", "score").validate(row)


def test_source_changes_during_scoring_block_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = fixture(tmp_path, [("가", "가")])
    original = scoring.align

    def changed_source(reference, hypothesis):
        paths[2].write_text(paths[2].read_text() + " ")
        return original(reference, hypothesis)

    monkeypatch.setattr(scoring, "align", changed_source)
    result = execute(paths)
    assert "source_changed_during_scoring" in result["blocked_reasons"]
    assert not (paths[-1] / "report.json").exists()


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "1e999"])
def test_nonfinite_inputs_rejected(tmp_path: Path, bad: str):
    paths = fixture(tmp_path, [("가", "가")])
    text = paths[2].read_text().replace('"inference_seconds": 0.1', '"inference_seconds": ' + bad)
    paths[2].write_text(text)
    with pytest.raises(ValueError, match="non-finite"):
        execute(paths)


def test_duplicate_manifest_ids_and_mixed_split_rejected(tmp_path: Path):
    for mutation in ("duplicate", "split"):
        paths = fixture(tmp_path / mutation, [("가", "가"), ("나", "나")])
        rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
        if mutation == "duplicate":
            rows[1]["sample_id"] = rows[0]["sample_id"]
        else:
            rows[1].update(
                dataset_id="ksponspeech",
                split="eval_clean",
                source_fingerprint={"kind": "archive-sha256", "value": "a" * 64},
                pcm_policy="s16le_mono_16000_exclude_one_unmatched_eval_trailing_byte_v1",
            )
        jsonl(paths[0], rows)
        metadata = json.loads(paths[1].read_text())
        metadata["manifest_sha256"] = file_sha256(paths[0])
        paths[1].write_text(json.dumps(metadata))
        with pytest.raises(ValueError):
            execute(paths)
