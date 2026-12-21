"""Verify only the pinned Run 001 development IDs with the current normalizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from koasr_eval.text.normalizer import NORMALIZER_VERSION, analysis_sets, normalize_reference
from koasr_eval.text.units import UNIT_LEXICON_VERSION

REPO = Path(__file__).resolve().parents[2]
DEV_IDS = {
    ("ksponspeech", "dev"): "ksponspeech-dev-smoke-ids.txt",
    ("zeroth-korean", "train"): "zeroth-korean-v2-smoke-ids.txt",
}


def verify(source: Path) -> tuple[dict, str]:
    expected = {
        (dataset, split, sample_id)
        for (dataset, split), filename in DEV_IDS.items()
        for sample_id in (REPO / "configs/datasets" / filename).read_text().splitlines()
    }
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    keys = [(row["dataset_id"], row["split"], row["sample_id"]) for row in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("input must contain exactly the pinned Run 001 development samples")
    output = []
    statuses: Counter[str] = Counter()
    units: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    subsets: Counter[str] = Counter()
    for row in sorted(records, key=lambda item: (item["dataset_id"], item["sample_id"])):
        result = normalize_reference(row["reference_raw"], row["dataset_id"])
        statuses[result.status] += 1
        units[result.unit_status] += 1
        if result.exclusion_reason:
            exclusions[result.exclusion_reason] += 1
        sets = sorted(analysis_sets(result))
        subsets.update(sets)
        serialized = asdict(result)
        serialized["flags"] = sorted(result.flags)
        serialized.update(sample_id=row["sample_id"], split=row["split"], analysis_sets=sets)
        output.append(json.dumps(serialized, ensure_ascii=False, sort_keys=True) + "\n")
    payload = "".join(output)
    return {
        "normalizer_version": NORMALIZER_VERSION,
        "unit_lexicon_version": UNIT_LEXICON_VERSION,
        "records": len(output),
        "statuses": dict(sorted(statuses.items())),
        "unit_statuses": dict(sorted(units.items())),
        "exclusions": dict(sorted(exclusions.items())),
        "analysis_sets": dict(sorted(subsets.items())),
        "normalized_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }, payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        output = args.output.resolve()
        if not output.is_relative_to(REPO / "outputs/data-prep") or output.exists():
            parser.error("output must be a new file in the ignored outputs/data-prep directory")
    summary, payload = verify(args.source)
    if args.output:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
