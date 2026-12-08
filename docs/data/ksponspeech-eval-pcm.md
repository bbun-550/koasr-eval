# KsponSpeech evaluation PCM byte policy

The [KsponSpeech paper](https://doi.org/10.3390/app10196936) describes 16 kHz,
16-bit linear, little-endian PCM. The `.pcm` files are headerless mono sample
streams. Each signed sample therefore needs exactly two bytes; the sample rate
is an interpretation supplied by the paper, not metadata stored in the file.

The locally verified `KsponSpeech_eval.zip` contains 3,000 `eval_clean` and
3,000 `eval_other` PCM entries. Every entry has `2N+1` bytes. The final byte
cannot form a complete 16-bit sample. Its exact provenance is unknown; neither
ZIP CRC nor the files alone can establish whether it is padding, part of a
truncated last sample, or another packaging artifact. A comparison of byte-0
and byte-1 sample alignment supports decoding from byte 0.

Policy `s16le_mono_16000_exclude_one_unmatched_eval_trailing_byte_v1`:

- Leave the source ZIP and PCM bytes unchanged.
- For **evaluation entries only**, decode complete two-byte pairs from byte 0
  and exclude exactly one unmatched last byte in memory. For train/dev entries,
  require an even byte count and exclude nothing.
- Fail on any unexpected parity, missing ID, zero complete samples, or source
  archive checksum mismatch. Do not silently repair a different anomaly.
- Record source and decoded SHA-256, byte counts, excluded-byte count, sample
  count, and duration for each entry. Keep the local audit manifest out of Git.

The read-only, full-archive audit can be reproduced with:

```sh
uv run python scripts/verify_kspon_eval_pcm.py \
  --archive "$KOASR_KSPON_EVAL_ZIP" \
  --expected-archive-sha256 ccdd11ac6e3fc35e5d1d610782f5ee8433c1d21c8926db68194c7ec2cffccf79 \
  --manifest outputs/data-prep/kspon-eval-pcm-audit.jsonl
```

Set `KOASR_KSPON_EVAL_ZIP` to the absolute path of the local evaluation ZIP.
The manifest path must not already exist; this avoids
accidentally overwriting a prior audit. It contains IDs and technical metadata,
not audio or transcripts. The source ZIP hash is a recorded **local baseline**,
not an official publisher checksum.

On 2026-12-08, all 6,000 entries passed. `eval_clean` yielded 152,293,904
samples (9,518.369 s); `eval_other` yielded 219,034,096 samples (13,689.631 s).
Exactly 6,000 bytes were excluded in total. This establishes a repeatable
parsing rule, not speech quality, transcript accuracy, or ASR performance.
