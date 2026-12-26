"""Compare two official model reports and write the paired RQ1 table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jsonschema import ValidationError

from koasr_eval.analysis.rq1 import compare_split, write_comparison
from koasr_eval.data.manifest import file_sha256

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", type=Path, required=True, help="small scoring directory")
    parser.add_argument("--model-b", type=Path, required=True, help="medium scoring directory")
    parser.add_argument("--speaker-parquet", type=Path, help="pinned Zeroth-Korean test shard")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="new directory for the comparison"
    )
    args = parser.parse_args()
    try:
        result = compare_split(
            args.model_a, args.model_b, REPO, speaker_parquet=args.speaker_parquet
        )
        result["comparison_source_sha256"] = file_sha256(REPO / "src/koasr_eval/analysis/rq1.py")
        write_comparison(result, args.output_dir)
    except ValidationError:
        parser.exit(1, "comparison blocked: invalid official report schema\n")
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"comparison blocked: {error}\n")
    print(
        json.dumps(
            {
                "split": result["split"],
                "primary_samples": result["primary_samples"],
                "resampling_unit": result["bootstrap"]["unit"],
                "output": str(args.output_dir),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
