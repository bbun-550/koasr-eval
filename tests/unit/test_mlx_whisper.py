from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from koasr_eval.models import mlx_whisper

MODELS = Path(__file__).resolve().parents[2] / "configs/models/whisper"


def test_medium_reuses_small_inference_settings() -> None:
    small, medium = (
        mlx_whisper.validate_model(yaml.safe_load((MODELS / f"mlx-{size}.yaml").read_text()))
        for size in ("small", "medium")
    )
    for key in ("backend", "backend_version", "device", "precision", "decoding"):
        assert medium[key] == small[key]
    for key in ("model_id", "model_revision", "model_files"):
        assert medium[key] != small[key]


def test_medium_rejects_small_weights_before_importing_mlx(tmp_path, monkeypatch) -> None:
    small, medium = (
        yaml.safe_load((MODELS / f"mlx-{size}.yaml").read_text()) for size in ("small", "medium")
    )
    hashes = {**medium["model_files"], "weights.npz": small["model_files"]["weights.npz"]}
    monkeypatch.setattr(mlx_whisper, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(mlx_whisper, "platform", SimpleNamespace(machine=lambda: "arm64"))
    monkeypatch.setattr(mlx_whisper, "file_sha256", lambda path: hashes[path.name])

    with pytest.raises(ValueError, match=r"checkpoint checksum mismatch: weights\.npz"):
        mlx_whisper.MlxWhisper(medium, tmp_path)
