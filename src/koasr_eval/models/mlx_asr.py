"""Pinned Korean Qwen3-ASR and Cohere Transcribe 2 Nano via mlx-audio."""

import re
from importlib.metadata import version
from pathlib import Path

from koasr_eval.data.manifest import file_sha256
from koasr_eval.models.mlx_whisper import validate_model as validate_whisper

QWEN = "mlx-community/Qwen3-ASR-0.6B-bf16"
COHERE = "orangepark/cohere-transcribe-2.0-nano-mlx-bf16"
OPTIONS = {
    QWEN: {"language": "Korean", "temperature": 0.0, "max_tokens": 1024},
    COHERE: {"language": "ko", "transcript_mode": "verbatim", "max_tokens": 1024},
}


def validate_model(config):
    if not isinstance(config, dict) or config.get("backend") != "mlx-audio":
        return validate_whisper(config)
    model = config.get("model_id")
    if (
        model not in OPTIONS
        or config.get("decoding") != OPTIONS[model]
        or config.get("device") != "gpu"
        or config.get("precision") != "bfloat16"
        or config.get("backend_version") != "0.6.13"
        or not re.fullmatch(r"[a-f0-9]{40}", config.get("model_revision", ""))
    ):
        raise ValueError("unsupported mlx-audio model or decoding settings")
    files = config.get("model_files", {})
    if not {"config.json", "model.safetensors"} <= files.keys() or any(
        Path(k).is_absolute() or ".." in Path(k).parts or not re.fullmatch(r"[a-f0-9]{64}", v)
        for k, v in files.items()
    ):
        raise ValueError("invalid checkpoint file pins")
    return config


class MlxAsr:
    def __init__(self, config, model_dir):
        self.config = validate_model(config)
        self.versions = {k: version(k) for k in ("mlx-audio", "mlx", "numpy", "transformers")}
        if self.versions["mlx-audio"] != config["backend_version"]:
            raise ValueError("mlx-audio version mismatch")
        for name, expected in config["model_files"].items():
            if file_sha256(model_dir / name) != expected:
                raise ValueError(f"checkpoint mismatch: {name}")
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model

        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal GPU required")
        mx.set_default_device(mx.gpu)
        self.model = load_model(str(model_dir.resolve()), strict=True)

    def transcribe(self, pcm):
        import numpy as np

        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        result = self.model.generate(waveform, **self.config["decoding"])
        if not isinstance(result.text, str):
            raise ValueError("backend returned no transcript")
        return result.text
