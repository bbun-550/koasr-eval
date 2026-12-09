"""Synthetic tests for strict evaluation-split loading."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import jsonschema
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from koasr_eval.data import manifest

SCHEMA = json.loads(
    (Path(__file__).resolve().parents[2] / "schemas/manifest.schema.json").read_text(
        encoding="utf-8"
    )
)


def kspon_fixture(tmp_path: Path, *, missing_audio: bool = False) -> tuple[Path, dict]:
    root = tmp_path / "ksponspeech"
    root.mkdir()
    audio = root / "KsponSpeech_eval.zip"
    scripts = root / "KsponSpeech_scripts.zip"
    ids = ["KsponSpeech_E00001", "KsponSpeech_E00002"]
    with ZipFile(audio, "w") as archive:
        for sample_id in ids[:1] if missing_audio else ids:
            archive.writestr(f"eval_clean/{sample_id}.pcm", b"\x01\x00\x02\x00\xff")
    with ZipFile(scripts, "w") as archive:
        archive.writestr(
            "eval_clean.trn",
            "".join(
                f"KsponSpeech_eval/eval_clean/{sample_id}.pcm :: synthetic {sample_id}\n"
                for sample_id in ids
            ),
        )
    config = {
        "splits": {
            "eval_clean": {
                "rows": 2,
                "pcm_trailing_byte_expected": True,
                "pcm_archive": audio.name,
                "transcript": "eval_clean.trn",
            }
        },
        "local_archive_sha256": {
            audio.name: manifest.file_sha256(audio),
            scripts.name: manifest.file_sha256(scripts),
        },
        "expected": {
            "evaluation_pcm_policy": "s16le_mono_16000_exclude_one_unmatched_eval_trailing_byte_v1"
        },
    }
    return tmp_path, config


def test_kspon_records_are_deterministic_and_schema_valid(tmp_path: Path) -> None:
    root, config = kspon_fixture(tmp_path)
    first = manifest.kspon_records(root, "eval_clean", config)
    assert first == manifest.kspon_records(root, "eval_clean", config)
    assert [record["sample_id"] for record in first] == ["KsponSpeech_E00001", "KsponSpeech_E00002"]
    for record in first:
        jsonschema.validate(record, SCHEMA)
        assert record["sample_count"] == 2
        assert record["duration_seconds"] == 2 / 16_000
        assert not record["source_locator"].startswith("/")


def test_kspon_missing_audio_fails(tmp_path: Path) -> None:
    root, config = kspon_fixture(tmp_path, missing_audio=True)
    with pytest.raises(ValueError, match="ZIP entries"):
        manifest.kspon_records(root, "eval_clean", config)


def test_kspon_source_checksum_mismatch_fails(tmp_path: Path) -> None:
    root, config = kspon_fixture(tmp_path)
    config["local_archive_sha256"]["KsponSpeech_eval.zip"] = "0" * 64
    with pytest.raises(ValueError, match="checksum mismatch"):
        manifest.kspon_records(root, "eval_clean", config)


def test_kspon_unexpected_even_length_fails(tmp_path: Path) -> None:
    root, config = kspon_fixture(tmp_path)
    audio = root / "ksponspeech/KsponSpeech_eval.zip"
    with ZipFile(audio, "w") as archive:
        for sample_id in ("KsponSpeech_E00001", "KsponSpeech_E00002"):
            archive.writestr(f"eval_clean/{sample_id}.pcm", b"\x01\x00\x02\x00")
    config["local_archive_sha256"][audio.name] = manifest.file_sha256(audio)
    with pytest.raises(ValueError, match="unmatched trailing byte"):
        manifest.kspon_records(root, "eval_clean", config)


def test_kspon_duplicate_transcript_fails(tmp_path: Path) -> None:
    root, config = kspon_fixture(tmp_path)
    scripts = root / "ksponspeech/KsponSpeech_scripts.zip"
    with ZipFile(scripts, "w") as archive:
        line = "KsponSpeech_eval/eval_clean/KsponSpeech_E00001.pcm :: synthetic\n"
        archive.writestr("eval_clean.trn", line + line)
    config["local_archive_sha256"][scripts.name] = manifest.file_sha256(scripts)
    with pytest.raises(ValueError, match="duplicate"):
        manifest.kspon_records(root, "eval_clean", config)


def zeroth_fixture(tmp_path: Path) -> tuple[Path, dict]:
    root = tmp_path / "zeroth-korean"
    root.mkdir()
    shard = root / "test-00000-of-00001.parquet"
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "id": ["id_2", "id_1"],
            "audio": pa.array(
                [
                    {"bytes": b"synthetic2", "path": None},
                    {"bytes": b"synthetic1", "path": None},
                ],
                type=audio_type,
            ),
            "text": ["synthetic two", "synthetic one"],
        }
    )
    pq.write_table(table, shard)
    return tmp_path, {
        "source": {"revision": "a" * 40},
        "splits": {"test": {"files": 1, "rows": 2}},
        "local_parquet_sha256": {shard.name: manifest.file_sha256(shard)},
    }


def test_zeroth_records_are_sorted_and_schema_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config = zeroth_fixture(tmp_path)
    monkeypatch.setattr(manifest, "flac_streaminfo", lambda payload: (16_000, 1, 16, 2))
    monkeypatch.setattr(manifest, "decode_flac", lambda payload: b"\x01\x00\x02\x00")
    records = manifest.zeroth_records(root, "test", config)
    assert [record["sample_id"] for record in records] == ["id_1", "id_2"]
    for record in records:
        jsonschema.validate(record, SCHEMA)
        assert record["source_locator"] == "test-00000-of-00001.parquet"


def test_zeroth_duplicate_id_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, config = zeroth_fixture(tmp_path)
    shard = root / "zeroth-korean/test-00000-of-00001.parquet"
    table = pq.read_table(shard).set_column(0, "id", pa.array(["id_1", "id_1"]))
    pq.write_table(table, shard)
    config["local_parquet_sha256"][shard.name] = manifest.file_sha256(shard)
    monkeypatch.setattr(manifest, "flac_streaminfo", lambda payload: (16_000, 1, 16, 2))
    monkeypatch.setattr(manifest, "decode_flac", lambda payload: b"\x01\x00\x02\x00")
    with pytest.raises(ValueError, match="duplicate"):
        manifest.zeroth_records(root, "test", config)


def test_zeroth_decoded_sample_count_mismatch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config = zeroth_fixture(tmp_path)
    monkeypatch.setattr(manifest, "flac_streaminfo", lambda payload: (16_000, 1, 16, 2))
    monkeypatch.setattr(manifest, "decode_flac", lambda payload: b"\x01\x00")
    with pytest.raises(ValueError, match="decoded sample count"):
        manifest.zeroth_records(root, "test", config)
