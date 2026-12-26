"""Apple Silicon Whisper inference with a pinned local checkpoint."""

from __future__ import annotations

import platform
import re
import sys
from dataclasses import replace
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from koasr_eval.data.manifest import file_sha256

DECODING = {
    "language": "ko",
    "task": "transcribe",
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "no_speech_threshold": 0.6,
    "logprob_threshold": -1.0,
    "compression_ratio_threshold": 2.4,
}
WINDOW_RECOVERY = "retry-without-timestamps-on-zero-advance-v1"


def _nonadvancing_timestamps(tokens: list[int], timestamp_begin: int) -> bool:
    """Identify the upstream consecutive-timestamp branch with a zero seek step."""
    if len(tokens) < 2 or tokens[-2] < timestamp_begin <= tokens[-1]:
        return False
    for index in range(len(tokens) - 2, -1, -1):
        if tokens[index] >= timestamp_begin and tokens[index + 1] >= timestamp_begin:
            return tokens[index] == timestamp_begin
    return False


def _retry_stalled_window(decode, mel, options, timestamp_begin: int, decoding: dict):
    result = decode(mel, options)
    skipped_as_silence = (
        result.no_speech_prob > decoding["no_speech_threshold"]
        and result.avg_logprob <= decoding["logprob_threshold"]
    )
    if skipped_as_silence or not _nonadvancing_timestamps(result.tokens, timestamp_begin):
        return result, False

    retry = decode(mel, replace(options, without_timestamps=True))
    if _nonadvancing_timestamps(retry.tokens, timestamp_begin):
        raise RuntimeError("Whisper decoder cannot advance the audio window")
    return retry, True


def validate_model(config: object) -> dict:
    if not isinstance(config, dict):
        raise ValueError("model config must be a mapping")
    fields = {
        "backend",
        "backend_version",
        "device",
        "model_id",
        "model_revision",
        "model_files",
        "precision",
        "decoding",
    }
    if set(config) != fields or (config["backend"], config["device"], config["precision"]) != (
        "mlx-whisper",
        "gpu",
        "float16",
    ):
        raise ValueError("model config must select mlx-whisper GPU float16")
    for key, pattern in {
        "backend_version": r"\d+\.\d+\.\d+",
        "model_id": r"[\w.-]+/[\w.-]+",
        "model_revision": r"[a-f0-9]{40}",
    }.items():
        if not isinstance(config[key], str) or not re.fullmatch(pattern, config[key]):
            raise ValueError(f"invalid model {key}")
    files = config["model_files"]
    if (
        not isinstance(files, dict)
        or set(files) != {"config.json", "weights.npz"}
        or any(
            not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in files.values()
        )
    ):
        raise ValueError("config.json and weights.npz require SHA-256 pins")
    if config["decoding"] != DECODING:
        raise ValueError("model decoding settings differ from the supported Korean smoke policy")
    return config


class MlxWhisper:
    def __init__(self, config: dict, model_dir: Path):
        self.config = validate_model(config)
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("mlx-whisper requires Apple Silicon macOS")
        for filename, digest in self.config["model_files"].items():
            if file_sha256(model_dir / filename) != digest:
                raise ValueError(f"checkpoint checksum mismatch: {filename}")

        import mlx.core as mx
        import numpy as np
        from mlx_whisper.tokenizer import get_tokenizer

        self.versions = {name: version(name) for name in ("mlx-whisper", "mlx", "numpy")}
        if self.versions["mlx-whisper"] != self.config["backend_version"]:
            raise ValueError("installed mlx-whisper version differs from the model config")
        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal GPU is unavailable")
        mx.set_default_device(mx.gpu)
        self._numpy = np
        self._model_dir = str(model_dir.resolve())
        backend = import_module("mlx_whisper.transcribe")
        self._transcribe = backend.transcribe
        self._model = backend.ModelHolder.get_model(self._model_dir, mx.float16)
        self._timestamp_begin = get_tokenizer(
            self._model.is_multilingual,
            num_languages=self._model.num_languages,
            language=self.config["decoding"]["language"],
            task=self.config["decoding"]["task"],
        ).timestamp_begin
        self.recovered_windows = 0

    def transcribe(self, pcm: bytes) -> str:
        audio = self._numpy.frombuffer(pcm, dtype="<i2").astype(self._numpy.float32) / 32_768.0
        # The pinned backend reuses this model and delegates each window through its decoder.
        decode = self._model.decode

        def guarded(mel, options):
            result, recovered = _retry_stalled_window(
                decode, mel, options, self._timestamp_begin, self.config["decoding"]
            )
            self.recovered_windows += recovered
            return result

        self._model.decode = guarded
        try:
            result = self._transcribe(
                audio,
                path_or_hf_repo=self._model_dir,
                fp16=True,
                verbose=None,
                **self.config["decoding"],
            )
        finally:
            self._model.decode = decode
        text = result["text"]
        if not isinstance(text, str):
            raise ValueError("backend did not return text")
        return text
