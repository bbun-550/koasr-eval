"""Prepare a single split and score a saved prediction bundle."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import yaml

from koasr_eval.data.development import DEV_SPLITS, development_records
from koasr_eval.data.manifest import CONFIG_NAMES, EVALUATION_SPLITS, build_records, file_sha256
from koasr_eval.metrics.scoring import PROTOCOL_VERSION, score_files, validate_scoring_config
from koasr_eval.models.mlx_whisper import validate_model


def _local_run_dir(repo: Path, path: Path) -> Path:
    run_dir = path.resolve()
    runs = repo / "outputs" / "runs"
    if run_dir == runs or not run_dir.is_relative_to(runs):
        raise ValueError("run directory must be inside outputs/runs")
    return run_dir


def prepare_run(
    repo: Path,
    config_path: Path,
    data_root: Path,
    run_path: Path,
    *,
    model_config: Path | None = None,
    development_manifest: Path | None = None,
) -> dict:
    """Prepare manifest and resolved configuration and return their handoff hashes."""
    run_dir = _local_run_dir(repo, run_path)
    if run_dir.exists():
        raise FileExistsError("refusing to overwrite an existing run directory")

    selection = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    fields = {"dataset_id", "split", "protocol_version"}
    if (
        not isinstance(selection, dict)
        or set(selection) != fields
        or not all(isinstance(value, str) for value in selection.values())
    ):
        raise ValueError("config requires string fields dataset_id, split and protocol_version")
    dataset, split = selection["dataset_id"], selection["split"]
    allowed = (
        split in EVALUATION_SPLITS.get(dataset, ())
        if development_manifest is None
        else (DEV_SPLITS.get(dataset) == split)
    )
    if not allowed:
        raise ValueError("unsupported evaluation dataset/split")
    if selection["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError(f"supported protocol_version is {PROTOCOL_VERSION}")

    configs = repo / "configs"
    protocol_path = configs / "protocols" / "rq1" / f"{PROTOCOL_VERSION}.yaml"
    dataset_config_dir = configs / "datasets"
    dataset_config = dataset_config_dir / CONFIG_NAMES[dataset]
    contract_hash = file_sha256(dataset_config)
    resolved = {
        "evaluation_input": {"dataset_id": dataset, "split": split},
        "dataset_contract_sha256": contract_hash,
        "protocol": yaml.safe_load(protocol_path.read_text(encoding="utf-8")),
    }
    validate_scoring_config(resolved)
    if model_config is not None:
        resolved["model"] = validate_model(yaml.safe_load(model_config.read_text(encoding="utf-8")))
    if development_manifest is None:
        records = build_records(data_root, dataset, split, dataset_config_dir)
    else:
        resolved["development_manifest_sha256"] = file_sha256(development_manifest)
        records = development_records(
            development_manifest,
            dataset,
            yaml.safe_load(dataset_config.read_text(encoding="utf-8")),
        )
    if file_sha256(dataset_config) != contract_hash:
        raise ValueError("dataset contract changed during manifest preparation")

    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = run_dir / "manifest.jsonl"
    with manifest.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    resolved_config = run_dir / "resolved-config.yaml"
    with resolved_config.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(resolved, stream, allow_unicode=True, sort_keys=True)
    return {
        "status": "prepared",
        "run_dir": str(run_dir),
        "dataset_id": dataset,
        "split": split,
        "records": len(records),
        "manifest_sha256": file_sha256(manifest),
        "resolved_config_sha256": file_sha256(resolved_config),
    }


def _scoring_commit(repo: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain"):
        raise ValueError("commit code changes before scoring to record a reproducible Git SHA")
    return git("rev-parse", "HEAD")


def score_run(
    repo: Path,
    run_path: Path,
    *,
    attempt: str,
    run_json: Path | None = None,
    predictions: Path | None = None,
    synthetic: bool = False,
) -> dict:
    """Score saved predictions into a new attempt under the prepared run."""
    run_dir = _local_run_dir(repo, run_path)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", attempt):
        raise ValueError("attempt must be 1–64 ASCII letters, digits, underscores or hyphens")
    output = run_dir / f"score-{attempt}"
    if output.is_symlink() or output.exists():
        raise FileExistsError("refusing to overwrite an existing scoring attempt")
    result = score_files(
        run_dir / "manifest.jsonl",
        run_json if run_json is not None else run_dir / "run.json",
        predictions if predictions is not None else run_dir / "predictions.jsonl",
        run_dir / "resolved-config.yaml",
        output,
        schema_dir=repo / "schemas",
        scoring_code_commit=_scoring_commit(repo),
        synthetic=synthetic,
    )
    return {
        "output_dir": str(output),
        **{
            key: result[key]
            for key in (
                "status",
                "report_kind",
                "blocked_reasons",
                "sample_statuses",
                "retry_samples",
            )
        },
    }
