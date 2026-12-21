"""Score saved predictions for one split; inference and comparison are separate."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from koasr_eval.metrics.scoring import score_files

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="allow small synthetic manifests; label report as synthetic-validation",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(REPO / "outputs/runs"):
        parser.error("output must be a new directory under Git-ignored outputs/runs")
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout
    if dirty:
        parser.error(
            "commit code changes before scoring so the recorded code commit is reproducible"
        )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout.strip()
    result = score_files(
        args.manifest,
        args.run,
        args.predictions,
        args.resolved_config,
        output,
        schema_dir=REPO / "schemas",
        scoring_code_commit=commit,
        synthetic=args.synthetic,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "report_kind",
                    "blocked_reasons",
                    "sample_statuses",
                    "unit_statuses",
                )
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
