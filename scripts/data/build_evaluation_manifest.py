"""Create one local, Git-ignored manifest for one complete evaluation split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from koasr_eval.data.manifest import EVALUATION_SPLITS, build_records, file_sha256

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.getenv("KOASR_DATA_ROOT"))
    parser.add_argument("--dataset", choices=EVALUATION_SPLITS, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("--data-root or KOASR_DATA_ROOT is required")
    if args.split not in EVALUATION_SPLITS[args.dataset]:
        parser.error(f"unsupported split for {args.dataset}: {args.split}")
    output = args.manifest.resolve()
    if not output.is_relative_to(REPO / "outputs/data-prep"):
        parser.error("manifest must be inside the Git-ignored outputs/data-prep directory")
    if output.exists():
        parser.error(f"refusing to overwrite existing manifest: {output}")
    records = build_records(args.data_root, args.dataset, args.split, REPO / "configs/datasets")
    with output.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "result": "pass",
                "dataset_id": args.dataset,
                "split": args.split,
                "records": len(records),
                "samples": sum(record["sample_count"] for record in records),
                "manifest_sha256": file_sha256(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
