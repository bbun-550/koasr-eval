from dataclasses import dataclass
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


@pytest.mark.parametrize(
    ("tokens", "stalls"),
    [
        ([100, 100], True),
        ([100, 101, 7], True),
        ([100, 1, 100], False),
        ([100, 100, 2, 101], False),
        ([100, 102, 103, 2], False),
        ([], False),
    ],
)
def test_nonadvancing_timestamp_detection(tokens, stalls) -> None:
    assert mlx_whisper._nonadvancing_timestamps(tokens, timestamp_begin=100) is stalls


@dataclass(frozen=True)
class Options:
    without_timestamps: bool = False
    temperature: float = 0.0


@pytest.mark.parametrize(("probability", "expected_retry"), [(0.0, True), (0.9, False)])
def test_retry_only_for_window_that_would_stall(probability, expected_retry) -> None:
    calls = []

    def decode(mel, options):
        calls.append((mel, options))
        return SimpleNamespace(
            tokens=[5] if options.without_timestamps else [100, 100],
            no_speech_prob=probability,
            avg_logprob=-2.0,
        )

    result, recovered = mlx_whisper._retry_stalled_window(
        decode,
        "same window",
        Options(),
        100,
        mlx_whisper.DECODING,
    )
    assert recovered is expected_retry
    assert len(calls) == (2 if expected_retry else 1)
    if expected_retry:
        assert calls[1] == ("same window", Options(without_timestamps=True))
        assert result.tokens == [5]
