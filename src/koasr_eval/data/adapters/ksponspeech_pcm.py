"""Decode KsponSpeech headerless, signed 16-bit little-endian mono PCM."""

from __future__ import annotations

import hashlib
import sys
from array import array
from dataclasses import dataclass

SAMPLE_RATE_HZ = 16_000
SAMPLE_WIDTH_BYTES = 2


@dataclass(frozen=True)
class PcmDecode:
    samples: array
    original_bytes: int
    decoded_bytes: int
    trailing_bytes_excluded: int
    original_sha256: str
    decoded_sha256: str
    minimum_sample: int
    maximum_sample: int

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / SAMPLE_RATE_HZ


def decode_s16le_mono(payload: bytes, *, expect_trailing_byte: bool) -> PcmDecode:
    """Decode PCM with a split-specific, exact trailing-byte contract.

    The published eval ZIP has one unmatched byte in every PCM entry. The
    matched prefix is decoded; the archive bytes themselves are untouched.
    """
    if not isinstance(payload, bytes):
        raise TypeError("PCM payload must be bytes")
    if len(payload) < SAMPLE_WIDTH_BYTES:
        raise ValueError("PCM payload contains no complete 16-bit sample")

    trailing = len(payload) % SAMPLE_WIDTH_BYTES
    expected = int(expect_trailing_byte)
    if trailing != expected:
        raise ValueError(
            f"expected {expected} unmatched trailing byte(s); found {trailing}"
        )

    decoded = payload[: len(payload) - trailing] if trailing else payload
    samples = array("h")
    if samples.itemsize != SAMPLE_WIDTH_BYTES:
        raise RuntimeError("this Python platform does not have a 16-bit array('h')")
    samples.frombytes(decoded)
    if sys.byteorder != "little":
        samples.byteswap()

    return PcmDecode(
        samples=samples,
        original_bytes=len(payload),
        decoded_bytes=len(decoded),
        trailing_bytes_excluded=trailing,
        original_sha256=hashlib.sha256(payload).hexdigest(),
        decoded_sha256=hashlib.sha256(decoded).hexdigest(),
        minimum_sample=min(samples),
        maximum_sample=max(samples),
    )
