"""Tests for the exact KsponSpeech PCM byte contract."""

from __future__ import annotations

import hashlib
import struct

import pytest

from koasr_eval.data.adapters.ksponspeech_pcm import decode_s16le_mono


def test_eval_decode_excludes_only_the_unmatched_byte() -> None:
    valid = struct.pack("<4h", 0, -2, 32767, -32768)
    payload = valid + b"\x7f"

    result = decode_s16le_mono(payload, expect_trailing_byte=True)

    assert result.samples.tolist() == [0, -2, 32767, -32768]
    assert result.original_bytes == 9
    assert result.decoded_bytes == 8
    assert result.trailing_bytes_excluded == 1
    assert result.original_sha256 == hashlib.sha256(payload).hexdigest()
    assert result.decoded_sha256 == hashlib.sha256(valid).hexdigest()
    assert result.sample_count == 4
    assert result.minimum_sample == -32768
    assert result.maximum_sample == 32767


def test_dev_decode_requires_complete_samples() -> None:
    payload = struct.pack("<2h", 1234, -1234)
    assert decode_s16le_mono(payload, expect_trailing_byte=False).samples.tolist() == [1234, -1234]


@pytest.mark.parametrize(
    ("payload", "expect_trailing_byte"),
    [(b"\x00", True), (b"\x00\x00", True), (b"\x00\x00\x01", False)],
)
def test_unexpected_byte_contract_fails(payload: bytes, expect_trailing_byte: bool) -> None:
    with pytest.raises(ValueError):
        decode_s16le_mono(payload, expect_trailing_byte=expect_trailing_byte)
