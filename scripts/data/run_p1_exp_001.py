"""Read fixed development samples and write a local, uncommitted smoke manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
import yaml

from koasr_eval.data.adapters.ksponspeech_pcm import decode_s16le_mono

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/datasets"


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def ids_from(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if len(ids) != 16 or len(set(ids)) != 16 or any(not item for item in ids):
        raise ValueError(f"expected 16 unique nonempty IDs in {path.name}")
    return ids


def locate_unique(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {filename}; found {len(matches)}")
    return matches[0]


def flac_streaminfo(payload: bytes) -> tuple[int, int, int, int]:
    if len(payload) < 42 or payload[:4] != b"fLaC" or payload[4] & 0x7F != 0:
        raise ValueError("missing FLAC STREAMINFO")
    block_length = int.from_bytes(payload[5:8], "big")
    if block_length != 34:
        raise ValueError("unexpected FLAC STREAMINFO length")
    packed = int.from_bytes(payload[18:26], "big")
    sample_rate = (packed >> 44) & 0xFFFFF
    channels = ((packed >> 41) & 0x7) + 1
    bit_depth = ((packed >> 36) & 0x1F) + 1
    total_samples = packed & ((1 << 36) - 1)
    return sample_rate, channels, bit_depth, total_samples


def decode_flac(payload: bytes) -> bytes:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for the local FLAC smoke run")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "flac", "-i", "pipe:0",
         "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"],
        input=payload,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("FLAC decode failed")
    return result.stdout


def zeroth_records(data_root: Path, config: dict) -> list[dict]:
    selected = ids_from(REPO / config["splits"]["train"]["ids_file"])
    wanted = set(selected)
    found: dict[str, dict] = {}
    shards = sorted((data_root / "zeroth-korean").glob("train-*.parquet"))
    if len(shards) != config["splits"]["train"]["files"]:
        raise ValueError("Zeroth-Korean train shard count changed")
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for group in range(parquet.num_row_groups):
            ids = parquet.read_row_group(group, columns=["id"]).column("id").to_pylist()
            if not wanted.intersection(ids):
                continue
            rows = parquet.read_row_group(group, columns=["id", "audio", "text"]).to_pylist()
            for row in rows:
                sample_id = row["id"]
                if sample_id not in wanted:
                    continue
                if sample_id in found:
                    raise ValueError("duplicate Zeroth-Korean smoke ID")
                source = row["audio"]["bytes"]
                reference = row["text"]
                rate, channels, bits, count = flac_streaminfo(source)
                if (rate, channels, bits) != (16_000, 1, 16) or count <= 0:
                    raise ValueError("Zeroth-Korean audio contract changed")
                decoded = decode_flac(source)
                if len(decoded) != count * 2 or not reference:
                    raise ValueError("Zeroth-Korean decode or transcript mismatch")
                found[sample_id] = {
                    "dataset_id": "zeroth-korean",
                    "dataset_revision": config["source"]["revision"],
                    "split": "train",
                    "sample_id": sample_id,
                    "source_shard": shard.name,
                    "source_audio_sha256": sha256(source),
                    "decoded_pcm_sha256": sha256(decoded),
                    "sampling_rate_hz": rate,
                    "channels": channels,
                    "sample_count": count,
                    "duration_seconds": count / rate,
                    "reference_raw": reference,
                }
    if set(found) != wanted:
        raise ValueError("missing Zeroth-Korean smoke IDs")
    return [found[item] for item in selected]


def kspon_records(data_root: Path, config: dict) -> list[dict]:
    selected = ids_from(REPO / config["splits"]["dev"]["ids_file"])
    wanted = set(selected)
    transcript = locate_unique(data_root / "ksponspeech", "dev.trn")
    archive = locate_unique(data_root / "ksponspeech", "KsponSpeech_05.zip")
    references: dict[str, tuple[str, str]] = {}
    for line in transcript.read_text(encoding="utf-8").splitlines():
        path, separator, text = line.partition(" :: ")
        if not separator:
            raise ValueError("invalid dev.trn delimiter")
        sample_id = Path(path).stem
        if sample_id in wanted:
            if sample_id in references:
                raise ValueError("duplicate KsponSpeech dev smoke ID")
            references[sample_id] = (path, text)
    if set(references) != wanted:
        raise ValueError("missing KsponSpeech dev transcripts")
    records = []
    with ZipFile(archive) as source:
        for sample_id in selected:
            entry, reference = references[sample_id]
            if not entry.startswith("KsponSpeech_05/") or not reference:
                raise ValueError("unexpected KsponSpeech dev entry or empty transcript")
            payload = source.read(entry)
            decoded = decode_s16le_mono(payload, expect_trailing_byte=False)
            records.append({
                "dataset_id": "ksponspeech",
                "split": "dev",
                "sample_id": sample_id,
                "source_archive": archive.name,
                "source_entry": entry,
                "source_audio_sha256": decoded.original_sha256,
                "decoded_pcm_sha256": decoded.decoded_sha256,
                "sampling_rate_hz": 16_000,
                "channels": 1,
                "sample_count": decoded.sample_count,
                "duration_seconds": decoded.duration_seconds,
                "reference_raw": reference,
            })
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    zeroth = yaml.safe_load((CONFIG / "zeroth-korean-v2.yaml").read_text(encoding="utf-8"))
    kspon = yaml.safe_load((CONFIG / "ksponspeech.yaml").read_text(encoding="utf-8"))
    records = zeroth_records(args.data_root, zeroth) + kspon_records(args.data_root, kspon)
    with args.manifest.open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"result": "pass", "zeroth_train": 16, "kspon_dev": 16,
                      "manifest_sha256": sha256(args.manifest.read_bytes())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
