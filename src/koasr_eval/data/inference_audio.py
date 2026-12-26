"""Read and verify the audio referenced by a prepared manifest."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

from koasr_eval.data.adapters.ksponspeech_pcm import decode_s16le_mono
from koasr_eval.data.adapters.zeroth_flac import decode_flac, flac_streaminfo
from koasr_eval.data.manifest import locate_unique, sha256


def audio_payloads(
    data_root: Path, rows: dict[str, dict], contract: dict
) -> Iterator[tuple[dict, bytes | None]]:
    first = next(iter(rows.values()))
    root = data_root / first["dataset_id"]
    if first["dataset_id"] == "ksponspeech":
        name = contract["splits"][first["split"]]["pcm_archive"]
        with ZipFile(locate_unique(root, name)) as archive:
            names = set(archive.namelist())
            for row in rows.values():
                locator = row["source_locator"]
                yield row, archive.read(locator) if locator in names else None
        return

    import pyarrow.parquet as pq

    by_shard: dict[str, dict[str, dict]] = defaultdict(dict)
    for key, row in rows.items():
        locator = row["source_locator"]
        if locator not in contract["local_parquet_sha256"]:
            raise ValueError("manifest references a shard outside the dataset contract")
        by_shard[locator][key] = row
    for locator, wanted in by_shard.items():
        found = set()
        with pq.ParquetFile(root / locator) as parquet:
            for index in range(parquet.num_row_groups):
                ids = parquet.read_row_group(index, columns=["id"]).column("id").to_pylist()
                if not wanted.keys() & set(ids):
                    continue
                for item in parquet.read_row_group(index, columns=["id", "audio"]).to_pylist():
                    key = item["id"]
                    if key not in wanted:
                        continue
                    if key in found:
                        raise ValueError("duplicate source audio ID in Parquet")
                    found.add(key)
                    audio = item["audio"]
                    yield wanted[key], audio.get("bytes") if isinstance(audio, dict) else None
        for key in wanted.keys() - found:
            yield wanted[key], None


def verified_pcm(row: dict, payload: bytes) -> bytes:
    if sha256(payload) != row["source_audio_sha256"]:
        raise ValueError("source audio checksum mismatch")
    count = row["sample_count"]
    if row["sampling_rate_hz"] != 16_000 or row["channels"] != 1:
        raise ValueError("inference requires 16 kHz mono audio")
    if row["duration_seconds"] != count / 16_000:
        raise ValueError("manifest audio duration mismatch")
    if row["dataset_id"] == "ksponspeech":
        decoded = decode_s16le_mono(payload, expect_trailing_byte=row["split"] != "dev")
        pcm = payload[: decoded.decoded_bytes]
    else:
        if flac_streaminfo(payload) != (16_000, 1, 16, count):
            raise ValueError("FLAC metadata differs from manifest")
        pcm = decode_flac(payload)
    if len(pcm) != count * 2 or sha256(pcm) != row["decoded_pcm_sha256"]:
        raise ValueError("decoded PCM differs from manifest")
    return pcm
