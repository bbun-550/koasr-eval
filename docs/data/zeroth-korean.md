# Zeroth-Korean data contract

The canonical corpus is [OpenSLR SLR40](https://www.openslr.org/40), licensed
CC BY 4.0. Credit the Zeroth-Korean creators and OpenSLR when publishing
results. The local Parquet files come from the convenience mirror
[`kresnik/zeroth_korean`](https://huggingface.co/datasets/kresnik/zeroth_korean),
conversion revision `02c8ba72e8837f464c46074c0b40a947f14884a8`.
The local seven-file sizes and SHA-256s were checked against that revision;
their baseline hashes are pinned in `configs/datasets/zeroth-korean-v2.yaml`.

The official `train` rows are for development only; the fixed 16 IDs in
`configs/datasets/zeroth-korean-v2-smoke-ids.txt` are the loader smoke sample.
The entire official `test` split is reserved for external validation, reported
separately from KsponSpeech. Do not use test transcripts to tune loading,
normalization, or post-processing rules.

Set `KOASR_DATA_ROOT` to a local directory containing `zeroth-korean/` and its
six `train-*.parquet` and one `test-*.parquet` files. Acquisition is manual;
the repository does not download or redistribute the data. Verify the pinned
revision and hashes before changing the local copy. A mirror update requires a
new config version and research decision, not an in-place edit of the current
revision.

Raw audio, transcripts, Parquet files, and local run manifests must not be
committed. The smoke manifest is written under the ignored `outputs/data-prep/`.
