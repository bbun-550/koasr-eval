"""Compare complete data-smoke predictions on the two frozen Run 001 manifests."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from koasr_eval.data.development import DEV_MANIFEST_SHA256
from koasr_eval.data.manifest import file_sha256
from koasr_eval.metrics.scoring import (
    NUMBERS,
    PROTOCOLS,
    _load_records,
    _sample_scores,
    _validator,
    validate_scoring_config,
)
from koasr_eval.models.mlx_asr import COHERE, QWEN

PINS = {
    ("ksponspeech", "dev"): "c4dade83ca2b0e31fbf0238842d0cd92d8098e84f542a5dae1cd52a6ae815503",
    ("zeroth-korean", "train"): "15b88021a43e44eb82e376923ef0a1d59a8a536aa1eae44f7672607c219b9c80",
}
MODELS = ("mlx-community/whisper-small-mlx", "mlx-community/whisper-medium-mlx", QWEN, COHERE)


def summarize(path, schemas):
    run = json.loads((path / "run.json").read_text())
    _validator(schemas, "run").validate(run)
    split = (run["dataset_id"], run["split"])
    config_path = path / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    validate_scoring_config(config)
    manifest = path / "manifest.jsonl"
    if (
        split not in PINS
        or run["status"] != "completed"
        or run["run_kind"] != "data-smoke"
        or file_sha256(manifest) != PINS[split]
        or run["manifest_sha256"] != PINS[split]
        or config.get("development_manifest_sha256") != DEV_MANIFEST_SHA256
        or file_sha256(config_path) != run["resolved_config_sha256"]
        or any(config["model"][k] != run[k] for k in ("model_id", "model_revision"))
    ):
        raise ValueError("expected a completed pinned development run")
    refs = _load_records(manifest, _validator(schemas, "manifest"))
    predictions = _load_records(path / "predictions.jsonl", _validator(schemas, "prediction"))
    if len(refs) != 16 or refs.keys() != predictions.keys():
        raise ValueError("unpaired development samples")
    counters = {code: Counter() for code in PROTOCOLS}
    for key, row in refs.items():
        pred = predictions[key]
        if (
            pred["run_id"] != run["run_id"]
            or pred["status"] != "ok"
            or pred["audio_seconds"] != row["duration_seconds"]
        ):
            raise ValueError("incomplete or mismatched prediction")
        for score in _sample_scores(row, pred, run):
            if "Primary" in score["analysis_sets"]:
                totals = counters[score["protocol_code"]]
                totals.update({k: score[k] for k in NUMBERS})
                totals["included"] += 1
    result = []
    for protocol, t in counters.items():
        result.append(
            {
                "dataset": split[0],
                "split": split[1],
                "model": run["model_id"],
                "revision": run["model_revision"],
                "manifest_sha256": PINS[split],
                "total": len(refs),
                "primary": t["included"],
                "protocol": protocol,
                **{k: t[k] for k in NUMBERS},
                "error_pct": 100 * sum(t[k] for k in NUMBERS[:3]) / t["reference_units"],
            }
        )
    return result


def compare(paths, schemas):
    rows = [r for path in paths for r in summarize(path, schemas)]
    expected = {(ds, split, m, p) for ds, split in PINS for m in MODELS for p in PROTOCOLS}
    if (
        len(rows) != len(expected)
        or {(r["dataset"], r["split"], r["model"], r["protocol"]) for r in rows} != expected
    ):
        raise ValueError("requires four distinct models for each pinned split")
    return sorted(rows, key=lambda r: (r["dataset"], MODELS.index(r["model"]), r["protocol"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=8, type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.runs, Path(__file__).resolve().parents[2] / "schemas")
    with args.csv.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
