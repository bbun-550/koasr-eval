"""Validate all KsponSpeech evaluation PCM entries without changing the ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from koasr_eval.data.adapters.ksponspeech_pcm import SAMPLE_RATE_HZ, decode_s16le_mono

EXPECTED_COUNTS = {"eval_clean": 3_000, "eval_other": 3_000}


def archive_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(archive: Path, expected_archive_sha256: str) -> tuple[dict, list[dict]]:
    actual_sha256 = archive_sha256(archive)
    if actual_sha256 != expected_archive_sha256.lower():
        raise ValueError("evaluation ZIP SHA-256 differs from the recorded source")

    records: list[dict] = []
    split_summaries: dict[str, dict] = {}
    with ZipFile(archive) as source:
        entries = [name for name in source.namelist() if name.endswith(".pcm")]
        expected_names = {
            f"eval_clean/KsponSpeech_E{number:05d}.pcm" for number in range(1, 3001)
        } | {
            f"eval_other/KsponSpeech_E{number:05d}.pcm" for number in range(3001, 6001)
        }
        if len(entries) != len(expected_names) or set(entries) != expected_names:
            raise ValueError("evaluation ZIP PCM entries do not match the official split IDs")

        for split, expected_count in EXPECTED_COUNTS.items():
            split_records = []
            for name in sorted(entry for entry in entries if entry.startswith(f"{split}/")):
                decoded = decode_s16le_mono(source.read(name), expect_trailing_byte=True)
                record = {
                    "split": split,
                    "sample_id": Path(name).stem,
                    "source_entry": name,
                    "original_bytes": decoded.original_bytes,
                    "decoded_bytes": decoded.decoded_bytes,
                    "trailing_bytes_excluded": decoded.trailing_bytes_excluded,
                    "original_sha256": decoded.original_sha256,
                    "decoded_sha256": decoded.decoded_sha256,
                    "sample_count": decoded.sample_count,
                    "sampling_rate_hz": SAMPLE_RATE_HZ,
                    "duration_seconds": decoded.duration_seconds,
                    "minimum_sample": decoded.minimum_sample,
                    "maximum_sample": decoded.maximum_sample,
                }
                split_records.append(record)
            if len(split_records) != expected_count:
                raise ValueError(
                    f"{split} has {len(split_records)} entries, expected {expected_count}"
                )
            split_summaries[split] = {
                "files": len(split_records),
                "original_bytes": sum(r["original_bytes"] for r in split_records),
                "decoded_bytes": sum(r["decoded_bytes"] for r in split_records),
                "trailing_bytes_excluded": sum(
                    r["trailing_bytes_excluded"] for r in split_records
                ),
                "samples": sum(r["sample_count"] for r in split_records),
                "duration_seconds": sum(r["sample_count"] for r in split_records)
                / SAMPLE_RATE_HZ,
                "peak_absolute_sample": max(
                    max(abs(r["minimum_sample"]), abs(r["maximum_sample"]))
                    for r in split_records
                ),
            }
            records.extend(split_records)

    summary = {
        "dataset": "KsponSpeech",
        "source_archive_sha256": actual_sha256,
        "pcm_policy": "s16le_mono_16000_exclude_one_unmatched_eval_trailing_byte_v1",
        "splits": split_summaries,
    }
    return summary, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-archive-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    summary, records = validate(args.archive, args.expected_archive_sha256)
    with args.manifest.open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
