"""Validate and decode the embedded Zeroth-Korean FLAC audio contract."""

from __future__ import annotations

import shutil
import subprocess


def flac_streaminfo(payload: bytes) -> tuple[int, int, int, int]:
    if len(payload) < 42 or payload[:4] != b"fLaC" or payload[4] & 0x7F != 0:
        raise ValueError("missing FLAC STREAMINFO")
    block_length = int.from_bytes(payload[5:8], "big")
    if block_length != 34:
        raise ValueError("unexpected FLAC STREAMINFO length")
    packed = int.from_bytes(payload[18:26], "big")
    sample_rate = (packed >> 44) & 0xFFFFF
    channels = ((packed >> 41) & 0x7) + 1
    bit_depth = ((packed >> 36) & 0x1F) + 1
    total_samples = packed & ((1 << 36) - 1)
    return sample_rate, channels, bit_depth, total_samples


def decode_flac(payload: bytes) -> bytes:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode embedded FLAC")
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "flac",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ],
        input=payload,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("FLAC decode failed")
    return result.stdout
