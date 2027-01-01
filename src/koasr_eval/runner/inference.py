"""Run one pinned inference split and publish schema-checked predictions."""

from __future__ import annotations

import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from zipfile import BadZipFile

import yaml

from koasr_eval.data.development import DEV_MANIFEST_SHA256, DEV_SPLITS
from koasr_eval.data.inference_audio import audio_payloads, verified_pcm
from koasr_eval.data.manifest import CONFIG_NAMES, file_sha256
from koasr_eval.metrics.scoring import COUNTS, _load_records, _validator, validate_scoring_config
from koasr_eval.models.mlx_asr import MlxAsr, validate_model
from koasr_eval.models.mlx_whisper import WINDOW_RECOVERY, MlxWhisper
from koasr_eval.runner.evaluation import _local_run_dir, _scoring_commit


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _line(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def _predict_one(model: MlxWhisper | MlxAsr, row: dict, payload: bytes | None, run_id: str) -> dict:
    prediction = {
        "schema_version": "0.1.0",
        "run_id": run_id,
        "sample_id": row["sample_id"],
        "audio_seconds": row["duration_seconds"],
    }
    if payload is None:
        return {**prediction, "status": "failed", "error_code": "audio_missing"}
    try:
        pcm = verified_pcm(row, payload)
    except (OSError, RuntimeError, ValueError):
        return {**prediction, "status": "failed", "error_code": "audio_validation_failed"}
    start = perf_counter()
    try:
        text = model.transcribe(pcm)
    except (KeyError, OSError, RuntimeError, ValueError):
        return {**prediction, "status": "failed", "error_code": "inference_failed"}
    return {
        **prediction,
        "status": "ok",
        "hypothesis_raw": text,
        "inference_seconds": perf_counter() - start,
    }


def predict_run(repo: Path, run_path: Path, data_root: Path, model_dir: Path) -> dict:
    run_dir = _local_run_dir(repo, run_path)
    paths = {
        name: run_dir / name
        for name in (
            "manifest.jsonl",
            "resolved-config.yaml",
            "predictions.jsonl",
            "run.json",
            "inference-environment.json",
        )
    }
    if any(
        paths[name].exists() or paths[name].is_symlink()
        for name in (
            "predictions.jsonl",
            "run.json",
            "inference-environment.json",
        )
    ):
        raise FileExistsError("refusing to overwrite inference artifacts")
    manifest_path, config_path = paths["manifest.jsonl"], paths["resolved-config.yaml"]
    manifest_hash, config_hash = file_sha256(manifest_path), file_sha256(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("evaluation_input"), dict):
        raise ValueError("predict requires a prepared run directory")
    validate_scoring_config(config)
    model_config = validate_model(config.get("model"))
    selected = config["evaluation_input"]
    dataset, split = selected.get("dataset_id"), selected.get("split")
    if not isinstance(dataset, str) or not isinstance(split, str):
        raise ValueError("prepared dataset and split must be strings")
    is_dev = DEV_SPLITS.get(dataset) == split
    if is_dev and config.get("development_manifest_sha256") != DEV_MANIFEST_SHA256:
        raise ValueError("development manifest provenance does not match Run 001")
    count = 16 if is_dev else COUNTS.get((dataset, split))
    if count is None:
        raise ValueError("unsupported inference dataset/split")
    schema_dir = repo / "schemas"
    rows = _load_records(manifest_path, _validator(schema_dir, "manifest"))
    if len(rows) != count or any(
        (row["dataset_id"], row["split"]) != (dataset, split) for row in rows.values()
    ):
        raise ValueError("manifest differs from the prepared split or expected count")
    contract_path = repo / "configs" / "datasets" / CONFIG_NAMES[dataset]
    contract_hash = file_sha256(contract_path)
    if contract_hash != config.get("dataset_contract_sha256"):
        raise ValueError("dataset contract differs from the prepared config")
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    commit = _scoring_commit(repo)
    started_at = _now()
    whisper = model_config["backend"] == "mlx-whisper"
    model = (MlxWhisper if whisper else MlxAsr)(model_config, model_dir)
    run_id = uuid4().hex
    totals: Counter[str] = Counter()
    failure = None
    prediction_schema = _validator(schema_dir, "prediction")
    with paths["predictions.jsonl"].open("x", encoding="utf-8") as output:
        with paths["inference-environment.json"].open("x", encoding="utf-8") as environment:
            environment.write(
                _line(
                    {
                        "packages": model.versions,
                        "platform": platform.platform(),
                        "python_version": platform.python_version(),
                        "device": model_config["device"],
                        "window_recovery": WINDOW_RECOVERY if whisper else None,
                    }
                )
            )
        try:
            for row, payload in audio_payloads(data_root, rows, contract):
                prediction = _predict_one(model, row, payload, run_id)
                prediction_schema.validate(prediction)
                output.write(_line(prediction))
                totals[prediction["status"]] += 1
        except (BadZipFile, OSError, RuntimeError, ValueError):
            failure = "source_read_failed"

    if (file_sha256(manifest_path), file_sha256(config_path), file_sha256(contract_path)) != (
        manifest_hash,
        config_hash,
        contract_hash,
    ):
        failure = "prepared_inputs_changed"
    if totals["ok"] != count and failure is None:
        failure = "incomplete_predictions"
    run = {
        "schema_version": "0.1.0",
        "run_id": run_id,
        "experiment_id": run_dir.name,
        "run_kind": "data-smoke" if is_dev else "evaluation",
        "status": "failed" if failure else "completed",
        "dataset_id": dataset,
        "split": split,
        "manifest_sha256": manifest_hash,
        "resolved_config_sha256": config_hash,
        "code_commit": commit,
        "protocol_version": config["protocol"]["protocol_version"],
        "normalizer_version": config["protocol"]["normalizer_version"],
        "model_id": model_config["model_id"],
        "model_revision": model_config["model_revision"],
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "started_at": started_at,
        "completed_at": _now(),
        "failure_reason": failure,
    }
    _validator(schema_dir, "run").validate(run)
    with paths["run.json"].open("x", encoding="utf-8") as output:
        output.write(_line(run))
    return {
        "run_dir": str(run_dir),
        "run_id": run_id,
        "status": run["status"],
        "run_kind": run["run_kind"],
        "prediction_statuses": dict(totals),
        "recovered_windows": model.recovered_windows if whisper else 0,
        "failure_reason": failure,
    }
