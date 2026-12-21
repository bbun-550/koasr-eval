"""Read the three pinned evaluation splits without modifying source data."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import yaml

from koasr_eval.data.adapters.ksponspeech_pcm import SAMPLE_RATE_HZ, decode_s16le_mono
from koasr_eval.data.adapters.zeroth_flac import decode_flac, flac_streaminfo

SCHEMA_VERSION = "0.1.0"
EVALUATION_SPLITS = {
    "ksponspeech": ("eval_clean", "eval_other"),
    "zeroth-korean": ("test",),
}
CONFIG_NAMES = {
    "ksponspeech": "ksponspeech.yaml",
    "zeroth-korean": "zeroth-korean-v2.yaml",
}


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> str:
    actual_sha256 = file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"source checksum mismatch: {path.name}")
    return actual_sha256


def locate_unique(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {filename}; found {len(matches)}")
    return matches[0]


def _kspon_ids(split: str, count: int) -> list[str]:
    start = 1 if split == "eval_clean" else 3001
    return [f"KsponSpeech_E{number:05d}" for number in range(start, start + count)]


def _kspon_references(payload: bytes, split: str, expected_ids: set[str]) -> dict[str, str]:
    references: dict[str, str] = {}
    for line in payload.decode("utf-8-sig").splitlines():
        locator, separator, text = line.partition(" :: ")
        sample_id = Path(locator).stem
        if (
            not separator
            or not text
            or sample_id not in expected_ids
            or locator != f"KsponSpeech_eval/{split}/{sample_id}.pcm"
            or sample_id in references
        ):
            raise ValueError(f"invalid or duplicate {split} transcript entry: {sample_id}")
        references[sample_id] = text
    if set(references) != expected_ids:
        raise ValueError(f"missing {split} transcript IDs")
    return references


def kspon_records(data_root: Path, split: str, config: dict) -> list[dict]:
    if split not in EVALUATION_SPLITS["ksponspeech"]:
        raise ValueError(f"unsupported KsponSpeech evaluation split: {split}")
    split_config = config["splits"][split]
    if split_config["pcm_trailing_byte_expected"] is not True:
        raise ValueError("evaluation PCM trailing-byte policy changed")
    count = split_config["rows"]
    ids = _kspon_ids(split, count)
    expected_ids = set(ids)
    root = data_root / "ksponspeech"
    archive = locate_unique(root, split_config["pcm_archive"])
    scripts = locate_unique(root, "KsponSpeech_scripts.zip")
    archive_hash = verify_file(archive, config["local_archive_sha256"][archive.name])
    verify_file(scripts, config["local_archive_sha256"][scripts.name])
    with ZipFile(scripts) as transcript_zip:
        references = _kspon_references(
            transcript_zip.read(split_config["transcript"]), split, expected_ids
        )
    with ZipFile(archive) as audio_zip:
        audio_names = [name for name in audio_zip.namelist() if name.endswith(".pcm")]
        expected_names = {f"{split}/{sample_id}.pcm" for sample_id in ids}
        selected_names = [name for name in audio_names if name.startswith(f"{split}/")]
        if len(selected_names) != count or set(selected_names) != expected_names:
            raise ValueError(f"{split} ZIP entries differ from expected IDs")
        records = []
        for sample_id in ids:
            locator = f"{split}/{sample_id}.pcm"
            decoded = decode_s16le_mono(audio_zip.read(locator), expect_trailing_byte=True)
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset_id": "ksponspeech",
                    "split": split,
                    "sample_id": sample_id,
                    "source_fingerprint": {"kind": "archive-sha256", "value": archive_hash},
                    "source_audio_sha256": decoded.original_sha256,
                    "decoded_pcm_sha256": decoded.decoded_sha256,
                    "sampling_rate_hz": SAMPLE_RATE_HZ,
                    "channels": 1,
                    "sample_count": decoded.sample_count,
                    "duration_seconds": decoded.duration_seconds,
                    "reference_raw": references[sample_id],
                    "source_locator": locator,
                    "pcm_policy": config["expected"]["evaluation_pcm_policy"],
                }
            )
    return records


def zeroth_records(data_root: Path, split: str, config: dict) -> list[dict]:
    if split != "test":
        raise ValueError(f"unsupported Zeroth-Korean evaluation split: {split}")
    import pyarrow.parquet as pq

    root = data_root / "zeroth-korean"
    shards = sorted(root.glob("test-*.parquet"))
    if len(shards) != config["splits"][split]["files"]:
        raise ValueError("Zeroth-Korean test shard count changed")
    records = []
    seen: set[str] = set()
    for shard in shards:
        expected_hash = config["local_parquet_sha256"].get(shard.name)
        if expected_hash is None:
            raise ValueError(f"unexpected Zeroth-Korean shard: {shard.name}")
        verify_file(shard, expected_hash)
        parquet = pq.ParquetFile(shard)
        for group in range(parquet.num_row_groups):
            rows = parquet.read_row_group(group, columns=["id", "audio", "text"]).to_pylist()
            for row in rows:
                sample_id = row["id"]
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                    raise ValueError("empty or duplicate Zeroth-Korean test ID")
                seen.add(sample_id)
                source = row["audio"]["bytes"]
                reference = row["text"]
                if not isinstance(source, bytes) or not isinstance(reference, str) or not reference:
                    raise ValueError(f"missing Zeroth-Korean audio or transcript: {sample_id}")
                rate, channels, bits, count = flac_streaminfo(source)
                if (rate, channels, bits) != (16_000, 1, 16) or count <= 0:
                    raise ValueError(f"Zeroth-Korean FLAC contract changed: {sample_id}")
                decoded = decode_flac(source)
                if len(decoded) != count * 2:
                    raise ValueError(f"Zeroth-Korean decoded sample count changed: {sample_id}")
                records.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "dataset_id": "zeroth-korean",
                        "split": split,
                        "sample_id": sample_id,
                        "source_fingerprint": {
                            "kind": "parquet-revision",
                            "value": config["source"]["revision"],
                        },
                        "source_audio_sha256": sha256(source),
                        "decoded_pcm_sha256": sha256(decoded),
                        "sampling_rate_hz": rate,
                        "channels": channels,
                        "sample_count": count,
                        "duration_seconds": count / rate,
                        "reference_raw": reference,
                        "source_locator": shard.name,
                    }
                )
    records.sort(key=lambda record: record["sample_id"])
    return records


def build_records(data_root: Path, dataset_id: str, split: str, config_dir: Path) -> list[dict]:
    if split not in EVALUATION_SPLITS.get(dataset_id, ()):
        raise ValueError(f"unsupported evaluation dataset/split: {dataset_id}/{split}")
    config = yaml.safe_load((config_dir / CONFIG_NAMES[dataset_id]).read_text(encoding="utf-8"))
    if config["dataset_id"] != dataset_id:
        raise ValueError("dataset config ID mismatch")
    if dataset_id == "ksponspeech":
        records = kspon_records(data_root, split, config)
    else:
        records = zeroth_records(data_root, split, config)
    if len(records) != config["splits"][split]["rows"]:
        raise ValueError(f"{dataset_id}/{split} row count changed")
    if len({record["sample_id"] for record in records}) != len(records):
        raise ValueError(f"{dataset_id}/{split} duplicate IDs")
    for record in records:
        if record["duration_seconds"] != record["sample_count"] / record["sampling_rate_hz"]:
            raise ValueError(f"{dataset_id}/{split} duration mismatch")
    return records
