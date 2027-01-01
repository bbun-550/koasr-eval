"""Exercise real manifest records through the saved-prediction scorer."""

import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from koasr_eval import cli
from koasr_eval.data import inference_audio, manifest
from koasr_eval.metrics.scoring import score_files
from koasr_eval.runner import evaluation, inference

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = json.loads((ROOT / "examples/artifacts/v0.1/sample-bundle.json").read_text())
PCM = (b"\x01\x00\x02\x00", b"\x03\x00\x04\x00\x05\x00")
PCM_POLICY = "s16le_mono_16000_exclude_one_unmatched_eval_trailing_byte_v1"
REPORT_FILES = {"scores.jsonl", "scores.csv", "diagnostics.json", "report.json", "report.csv"}


def write_kspon(root: Path, split: str) -> tuple[list[str], tuple[bytes, ...], dict]:
    start = 1 if split == "eval_clean" else 3001
    ids = [f"KsponSpeech_E{i:05d}" for i in range(start, start + 2)]
    audio, scripts = root / "fixture.zip", root / "KsponSpeech_scripts.zip"
    sources = tuple(pcm + b"\xff" for pcm in PCM)
    with ZipFile(audio, "w") as archive:
        for sample_id, source in zip(ids, sources, strict=True):
            archive.writestr(f"{split}/{sample_id}.pcm", source)
    with ZipFile(scripts, "w") as archive:
        archive.writestr(
            f"{split}.trn",
            f"KsponSpeech_eval/{split}/{ids[0]}.pcm :: b/ 가 나!\n"
            f"KsponSpeech_eval/{split}/{ids[1]}.pcm :: 다라마\n",
        )
    return (
        ids,
        sources,
        {
            "splits": {
                split: {
                    "rows": 2,
                    "pcm_trailing_byte_expected": True,
                    "pcm_archive": audio.name,
                    "transcript": f"{split}.trn",
                }
            },
            "local_archive_sha256": {
                path.name: manifest.file_sha256(path) for path in (audio, scripts)
            },
            "expected": {"evaluation_pcm_policy": PCM_POLICY},
        },
    )


def flac_streaminfo_fixture(sample_count: int) -> bytes:
    packed = (16_000 << 44) | (15 << 36) | sample_count
    return b"fLaC\x80\x00\x00\x22" + bytes(10) + packed.to_bytes(8, "big") + bytes(16)


def write_zeroth(root: Path, monkeypatch: pytest.MonkeyPatch):
    ids = ["fixture-a", "fixture-b"]
    sources = tuple(flac_streaminfo_fixture(len(pcm) // 2) for pcm in PCM)
    # Exercise Parquet and STREAMINFO parsing while keeping CI independent of ffmpeg.
    pcm_by_source = dict(zip(sources, PCM, strict=True))
    monkeypatch.setattr(manifest, "decode_flac", pcm_by_source.__getitem__)
    shard = root / "test-00000-of-00001.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ids[::-1],
                "audio": [{"bytes": source} for source in reversed(sources)],
                "text": ["다라마", "가 나!"],
            }
        ),
        shard,
    )
    return (
        ids,
        sources,
        {
            "source": {"revision": "a" * 40},
            "splits": {"test": {"files": 1, "rows": 2}},
            "local_parquet_sha256": {shard.name: manifest.file_sha256(shard)},
        },
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


@pytest.fixture(
    params=[
        ("ksponspeech", "eval_clean"),
        ("ksponspeech", "eval_other"),
        ("zeroth-korean", "test"),
    ],
    ids=["eval_clean", "eval_other", "test"],
)
def source_bundle(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dataset, split = request.param
    data_dir, config_dir = tmp_path / dataset, tmp_path / "configs" / "datasets"
    data_dir.mkdir()
    config_dir.mkdir(parents=True)
    if dataset == "ksponspeech":
        ids, sources, dataset_config = write_kspon(data_dir, split)
    else:
        ids, sources, dataset_config = write_zeroth(data_dir, monkeypatch)
    (config_dir / manifest.CONFIG_NAMES[dataset]).write_text(
        yaml.safe_dump({"dataset_id": dataset, **dataset_config}), encoding="utf-8"
    )
    rows = manifest.build_records(tmp_path, dataset, split, config_dir)
    assert [row["sample_id"] for row in rows] == ids
    for row, source, pcm in zip(rows, sources, PCM, strict=True):
        assert row["sample_count"] == len(pcm) // 2
        assert row["duration_seconds"] == len(pcm) / 32_000
        assert row["source_audio_sha256"] == manifest.sha256(source)
        assert row["decoded_pcm_sha256"] == manifest.sha256(pcm)
    return dataset, split, rows


@pytest.fixture
def bundle(source_bundle, tmp_path: Path):
    dataset, split, rows = source_bundle
    manifest_path = tmp_path / "manifest.jsonl"
    run_path = tmp_path / "run.json"
    predictions_path = tmp_path / "predictions.jsonl"
    protocol = ROOT / "configs/protocols/rq1/v0.3-pilot.yaml"
    write_jsonl(manifest_path, rows)
    run = {
        **EXAMPLE["run"],
        "dataset_id": dataset,
        "split": split,
        "protocol_version": "v0.3-pilot",
        "normalizer_version": "v0.3-pilot",
        "manifest_sha256": manifest.file_sha256(manifest_path),
        "resolved_config_sha256": manifest.file_sha256(protocol),
    }
    run_path.write_text(json.dumps(run), encoding="utf-8")
    predictions = [
        {
            **EXAMPLE["prediction"],
            "sample_id": row["sample_id"],
            "audio_seconds": row["duration_seconds"],
            "hypothesis_raw": hypothesis,
        }
        for row, hypothesis in zip(rows, ("가 다", "다라마"), strict=True)
    ]
    write_jsonl(predictions_path, predictions[::-1])
    return (manifest_path, run_path, predictions_path, protocol), rows, predictions


def score(paths, output: Path) -> dict:
    return score_files(
        *paths, output, schema_dir=ROOT / "schemas", scoring_code_commit="a" * 40, synthetic=True
    )


def test_loader_to_report(bundle, tmp_path: Path) -> None:
    paths, rows, _ = bundle
    output, repeat = tmp_path / "scores", tmp_path / "repeat"
    assert score(paths, output)["sample_statuses"] == {"scored": 2}
    assert score(paths, repeat)["status"] == "completed"
    assert {path.name for path in output.iterdir()} == REPORT_FILES
    assert {path.name for path in repeat.iterdir()} == REPORT_FILES
    for name in REPORT_FILES:
        assert (output / name).read_bytes() == (repeat / name).read_bytes(), name

    scores = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert {(row["sample_id"], row["protocol_code"]) for row in scores} == {
        (row["sample_id"], protocol) for row in rows for protocol in ("P1", "P2", "P3")
    }
    assert len(scores) == 6
    first_p3 = next(
        row
        for row in scores
        if row["sample_id"] == rows[0]["sample_id"] and row["protocol_code"] == "P3"
    )
    assert first_p3["reference_raw"] == rows[0]["reference_raw"]
    assert first_p3["reference_normalized"] == "가나"
    assert first_p3["alignment"] == [
        {
            "operation": "match",
            "reference_token": "가",
            "hypothesis_token": "가",
            "reference_index": 0,
            "hypothesis_index": 0,
        },
        {
            "operation": "substitute",
            "reference_token": "나",
            "hypothesis_token": "다",
            "reference_index": 1,
            "hypothesis_index": 1,
        },
    ]

    report = json.loads((output / "report.json").read_text())
    assert (report["dataset_id"], report["split"]) == (rows[0]["dataset_id"], rows[0]["split"])
    assert report["report_kind"] == "synthetic-validation"
    assert report["total_samples"] == 2
    assert report["total_audio_seconds"] == pytest.approx(5 / 16_000)
    for protocol, units in {"P1": 3, "P2": 6, "P3": 5}.items():
        metrics = report["protocol_results"][protocol]
        assert metrics["reference_units"] == units
        assert (metrics["substitutions"], metrics["deletions"], metrics["insertions"]) == (1, 0, 0)
        assert metrics["error_rate"] == pytest.approx(1 / units)
    artifacts = dict(zip(("manifest", "run", "predictions", "resolved_config"), paths, strict=True))
    artifacts["scores"] = output / "scores.jsonl"
    for name, path in artifacts.items():
        assert report["source_artifacts"][f"{name}_sha256"] == manifest.file_sha256(path)


@pytest.mark.parametrize("fault", ["sample_id", "manifest_sha256", "audio_seconds"])
def test_loader_contract_mismatch_produces_no_output(bundle, tmp_path: Path, fault: str) -> None:
    paths, _, predictions = bundle
    output = tmp_path / "rejected"
    if fault == "manifest_sha256":
        with paths[0].open("a", encoding="utf-8") as stream:
            stream.write("\n")  # Change bytes without replacing a record.
        message = "run manifest_sha256 differs from actual input"
    else:
        bad_value, message = {
            "sample_id": ("unknown-id", "prediction IDs outside manifest"),
            "audio_seconds": (1.0, "prediction audio duration mismatch"),
        }[fault]
        predictions[0][fault] = bad_value
        write_jsonl(paths[2], predictions)
    with pytest.raises(ValueError, match=message):
        score(paths, output)
    assert not output.exists()


def test_missing_prediction_preserves_diagnostics_and_blocks_report(bundle, tmp_path: Path) -> None:
    paths, rows, predictions = bundle
    write_jsonl(paths[2], predictions[:1])
    output = tmp_path / "blocked"
    diagnostics = score(paths, output)
    assert diagnostics["status"] == "blocked"
    assert diagnostics["sample_statuses"] == {"missing": 1, "scored": 1}
    assert diagnostics["retry_samples"] == [
        {"sample_id": rows[1]["sample_id"], "status": "missing", "error_code": "missing_prediction"}
    ]
    assert {path.name for path in output.iterdir()} == {
        "scores.jsonl",
        "scores.csv",
        "diagnostics.json",
    }
    assert json.loads((output / "diagnostics.json").read_text()) == diagnostics


@pytest.fixture
def cli_checkout(bundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths, rows, predictions = bundle
    protocol = tmp_path / "configs" / "protocols" / "rq1" / "v0.3-pilot.yaml"
    protocol.parent.mkdir(parents=True)
    protocol.write_bytes(paths[3].read_bytes())
    (tmp_path / "schemas").symlink_to(ROOT / "schemas", target_is_directory=True)
    config = tmp_path / "selection.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset_id": rows[0]["dataset_id"],
                "split": rows[0]["split"],
                "protocol_version": "v0.3-pilot",
            }
        )
    )
    monkeypatch.setattr(cli, "REPO", tmp_path)
    monkeypatch.setattr(evaluation, "_scoring_commit", lambda _: "f" * 40)
    monkeypatch.setenv("KOASR_DATA_ROOT", str(tmp_path))
    run_dir = tmp_path / "outputs" / "runs" / "integration"
    return config, run_dir, rows, predictions


def test_cli_prepares_scores_and_retries_saved_predictions(cli_checkout, capsys) -> None:
    config, run_dir, rows, predictions = cli_checkout
    prepare = ["prepare", "--config", str(config), "--run-dir", str(run_dir)]
    assert cli.main(prepare) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["records"] == len(rows)
    assert prepared["manifest_sha256"] == manifest.file_sha256(run_dir / "manifest.jsonl")
    records = (run_dir / "manifest.jsonl").read_text().splitlines()
    assert [json.loads(record) for record in records] == rows
    assert cli.main(prepare) == 1
    assert "overwrite" in capsys.readouterr().err

    run = {
        **EXAMPLE["run"],
        "dataset_id": prepared["dataset_id"],
        "split": prepared["split"],
        "protocol_version": "v0.3-pilot",
        "normalizer_version": "v0.3-pilot",
        "manifest_sha256": prepared["manifest_sha256"],
        "resolved_config_sha256": prepared["resolved_config_sha256"],
    }
    (run_dir / "run.json").write_text(json.dumps(run))
    initial_predictions = run_dir / "predictions.jsonl"
    write_jsonl(initial_predictions, predictions[:1])
    original_hash = manifest.file_sha256(initial_predictions)
    score_args = ["score", "--run-dir", str(run_dir), "--synthetic"]
    assert cli.main(score_args) == 3
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["retry_samples"][0]["sample_id"] == rows[1]["sample_id"]
    first_attempt = run_dir / "score-001"
    assert {path.name for path in first_attempt.iterdir()} == {
        "scores.jsonl",
        "scores.csv",
        "diagnostics.json",
    }
    assert cli.main(score_args) == 1
    assert "overwrite" in capsys.readouterr().err

    complete = run_dir / "predictions-retry.jsonl"
    write_jsonl(complete, predictions[::-1])
    replacement_run = run_dir / "run-retry.json"
    replacement_run.write_text(json.dumps({**run, "completed_at": "2026-12-08T00:00:02Z"}))
    assert (
        cli.main(
            [
                *score_args,
                "--attempt",
                "002",
                "--predictions",
                str(complete),
                "--run-json",
                str(replacement_run),
            ]
        )
        == 0
    )
    completed = json.loads(capsys.readouterr().out)
    assert completed["report_kind"] == "synthetic-validation"
    assert completed["sample_statuses"] == {"scored": 2}
    assert completed["retry_samples"] == []
    report = json.loads((run_dir / "score-002" / "report.json").read_text())
    assert report["protocol_results"]["P3"]["error_rate"] == pytest.approx(1 / 5)
    assert report["scoring_code_commit"] == "f" * 40
    assert report["source_artifacts"]["run_sha256"] == manifest.file_sha256(replacement_run)
    assert manifest.file_sha256(initial_predictions) == original_hash


def test_cli_rejects_invalid_config_and_hashes(cli_checkout, capsys) -> None:
    config, run_dir, rows, predictions = cli_checkout
    prepare = ["prepare", "--config", str(config), "--run-dir", str(run_dir)]
    original = config.read_text()
    config.write_text(original.replace("v0.3-pilot", "v0.2-pilot"))
    assert cli.main(prepare) == 1
    assert "protocol_version" in capsys.readouterr().err
    assert not run_dir.exists()
    config.write_text(original)
    assert cli.main(prepare) == 0
    prepared = json.loads(capsys.readouterr().out)

    run = {
        **EXAMPLE["run"],
        "dataset_id": rows[0]["dataset_id"],
        "split": rows[0]["split"],
        "protocol_version": "v0.3-pilot",
        "normalizer_version": "v0.3-pilot",
        "manifest_sha256": prepared["manifest_sha256"],
        "resolved_config_sha256": "0" * 64,
    }
    run_path = run_dir / "run.json"
    run_path.write_text(json.dumps(run))
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    score_args = ["score", "--run-dir", str(run_dir)]
    assert cli.main([*score_args, "--synthetic"]) == 1
    assert "resolved_config_sha256" in capsys.readouterr().err
    assert not (run_dir / "score-001").exists()

    run["resolved_config_sha256"] = prepared["resolved_config_sha256"]
    run_path.write_text(json.dumps(run))
    assert cli.main(score_args) == 1
    assert "complete evaluation split" in capsys.readouterr().err
    assert not (run_dir / "score-001").exists()

    resolved_path = run_dir / "resolved-config.yaml"
    resolved = yaml.safe_load(resolved_path.read_text())
    resolved["evaluation_input"]["split"] = "dev"
    resolved_path.write_text(yaml.safe_dump(resolved))
    run["resolved_config_sha256"] = manifest.file_sha256(resolved_path)
    run_path.write_text(json.dumps(run))
    assert cli.main([*score_args, "--synthetic"]) == 1
    assert "resolved dataset/split differs from run" in capsys.readouterr().err
    assert not (run_dir / "score-001").exists()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("model_size", ["small", "medium", "qwen", "cohere"])
def test_cli_predict_round_trip(cli_checkout, monkeypatch, capsys, failure, model_size) -> None:
    config, run_dir, rows, _ = cli_checkout
    dataset, split = rows[0]["dataset_id"], rows[0]["split"]
    model_path = ROOT / "configs/models/whisper" / f"mlx-{model_size}.yaml"
    whisper = model_size in ("small", "medium")
    if not whisper:
        model_path = ROOT / "configs/models/asr" / f"{model_size}.yaml"
    model = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(inference, "COUNTS", {(dataset, split): 2})
    monkeypatch.setattr(inference, "_scoring_commit", lambda _: "f" * 40)
    if dataset == "zeroth-korean":
        monkeypatch.setattr(inference_audio, "decode_flac", manifest.decode_flac)

    class StubModel:
        versions = {"mlx-whisper": "0.4.3"}
        recovered_windows = 0

        def __init__(self, model_config, _path):
            assert model_config == model
            assert model_config["decoding"]["language"] == (
                "Korean" if model_size == "qwen" else "ko"
            )
            assert model_config["precision"] == ("float16" if whisper else "bfloat16")

        def transcribe(self, pcm):
            if pcm == PCM[0]:
                if failure:
                    raise RuntimeError("injected inference error")
                return "가 다"
            assert pcm == PCM[1]
            return "다라마"

    monkeypatch.setattr(inference, "MlxWhisper" if whisper else "MlxAsr", StubModel)
    assert (
        cli.main(
            [
                "prepare",
                "--config",
                str(config),
                "--run-dir",
                str(run_dir),
                "--model-config",
                str(model_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    predict = ["predict", "--run-dir", str(run_dir), "--model-dir", str(run_dir)]
    assert cli.main(predict) == (3 if failure else 0)
    summary = json.loads(capsys.readouterr().out)
    assert summary["prediction_statuses"] == ({"ok": 1, "failed": 1} if failure else {"ok": 2})
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["model_id"] == model["model_id"]
    assert run["model_revision"] == model["model_revision"]
    assert cli.main(predict) == 1
    assert "overwrite" in capsys.readouterr().err
    assert cli.main(["score", "--run-dir", str(run_dir), "--synthetic"]) == (3 if failure else 0)
    result = json.loads(capsys.readouterr().out)
    if failure:
        assert result["retry_samples"] == [
            {
                "sample_id": rows[0]["sample_id"],
                "status": "failed",
                "error_code": "inference_failed",
            }
        ]
        assert not (run_dir / "score-001" / "report.json").exists()
    else:
        report = json.loads((run_dir / "score-001" / "report.json").read_text())
        assert report["protocol_results"]["P3"]["error_rate"] == pytest.approx(1 / 5)


def test_inference_rejects_changed_audio(source_bundle) -> None:
    dataset, _, rows = source_bundle
    if dataset == "ksponspeech":
        payload = PCM[0] + b"\xff"
    else:
        payload = flac_streaminfo_fixture(len(PCM[0]) // 2)
    with pytest.raises(ValueError, match="source audio checksum mismatch"):
        inference_audio.verified_pcm(rows[0], payload + b"\x00")
