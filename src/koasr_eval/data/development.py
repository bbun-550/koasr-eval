"""Convert the pinned Run 001 development manifest into the current schema."""

import json
from pathlib import Path

from koasr_eval.data.manifest import file_sha256

DEV_SPLITS = {"ksponspeech": "dev", "zeroth-korean": "train"}
DEV_MANIFEST_SHA256 = "b9f8c306cf7fd99fbb45a0db2da590de183b765e75c3484d2a1031c5c8fdb72f"


def development_records(source: Path, dataset: str, contract: dict) -> list[dict]:
    if file_sha256(source) != DEV_MANIFEST_SHA256:
        raise ValueError("development input must match the pinned Run 001 manifest hash")
    records = []
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["dataset_id"] != dataset:
            continue
        if dataset == "ksponspeech":
            archive = contract["splits"]["dev"]["pcm_archive"]
            fingerprint = {
                "kind": "archive-sha256",
                "value": contract["local_archive_sha256"][archive],
            }
            locator = row["source_entry"]
        else:
            fingerprint = {"kind": "parquet-revision", "value": row["dataset_revision"]}
            locator = row["source_shard"]
        records.append(
            {
                "schema_version": "0.1.0",
                "source_locator": locator,
                "source_fingerprint": fingerprint,
                **{
                    key: row[key]
                    for key in (
                        "dataset_id",
                        "split",
                        "sample_id",
                        "source_audio_sha256",
                        "decoded_pcm_sha256",
                        "sampling_rate_hz",
                        "channels",
                        "sample_count",
                        "duration_seconds",
                        "reference_raw",
                    )
                },
            }
        )
    if len(records) != 16 or {row["split"] for row in records} != {DEV_SPLITS[dataset]}:
        raise ValueError("unexpected Run 001 development selection")
    return records
