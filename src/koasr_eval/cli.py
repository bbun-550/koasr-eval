"""Command-line entry point for koASR Eval."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import ValidationError

from koasr_eval.runner.evaluation import prepare_run, score_run
from koasr_eval.runner.inference import predict_run

REPO = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level command-line parser."""
    parser = argparse.ArgumentParser(
        prog="koasr-eval",
        description="Reproducible, normalization-aware evaluation for Korean ASR.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")
    commands = parser.add_subparsers(dest="command")
    prepare = commands.add_parser("prepare", help="prepare one evaluation split")
    prepare.add_argument("--config", required=True, type=Path, help="evaluation selection YAML")
    prepare.add_argument(
        "--run-dir", required=True, type=Path, help="new directory in outputs/runs"
    )
    prepare.add_argument("--data-root", type=Path, help="defaults to KOASR_DATA_ROOT")
    prepare.add_argument("--model-config", type=Path, help="pin an inference model in the run")
    prepare.add_argument("--development-manifest", type=Path, help="pinned Run 001 manifest")

    predict = commands.add_parser("predict", help="transcribe a prepared split")
    predict.add_argument("--run-dir", required=True, type=Path, help="prepared directory")
    predict.add_argument("--data-root", type=Path, help="defaults to KOASR_DATA_ROOT")
    predict.add_argument("--model-dir", required=True, type=Path, help="pinned local checkpoint")

    score = commands.add_parser("score", help="score saved predictions for a prepared run")
    score.add_argument(
        "--run-dir", required=True, type=Path, help="prepared directory in outputs/runs"
    )
    score.add_argument("--attempt", default="001", help="new scoring attempt name (default: 001)")
    score.add_argument("--run-json", type=Path, help="alternative terminal run metadata")
    score.add_argument("--predictions", type=Path, help="alternative prediction JSONL")
    score.add_argument(
        "--synthetic", action="store_true", help="label small fixture scores as synthetic"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command in {"prepare", "predict"}:
            data_root = args.data_root or os.environ.get("KOASR_DATA_ROOT")
            if not data_root:
                raise ValueError("provide --data-root or set KOASR_DATA_ROOT")
            if args.command == "prepare":
                result = prepare_run(
                    REPO,
                    args.config,
                    Path(data_root),
                    args.run_dir,
                    model_config=args.model_config,
                    development_manifest=args.development_manifest,
                )
            else:
                result = predict_run(REPO, args.run_dir, Path(data_root), args.model_dir)
        else:
            result = score_run(
                REPO,
                args.run_dir,
                attempt=args.attempt,
                run_json=args.run_json,
                predictions=args.predictions,
                synthetic=args.synthetic,
            )
    except ValidationError as error:
        field = ".".join(map(str, error.absolute_path)) or "<record>"
        print(f"error: artifact schema violation at {field} ({error.validator})", file=sys.stderr)
        return 1
    except yaml.YAMLError:
        print("error: invalid YAML configuration", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError:
        print("error: could not determine Git scoring provenance", file=sys.stderr)
        return 1
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 3 if result["status"] in {"blocked", "failed"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
