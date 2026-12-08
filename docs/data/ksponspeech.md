# KsponSpeech data contract

The source is [AI Hub KsponSpeech](https://aihub.or.kr/aihubdata/data/view.do?aihubDataSe=extrldata&dataSetSn=123).
Credit the dataset name and AI Hub in published results. Do not redistribute
the original audio, transcripts, ZIPs, or simple processed copies. Acquisition
is manual; there is no automatic downloader in this repository.

The local ZIP SHA-256 values in `configs/datasets/ksponspeech.yaml` are baselines
for this copy, **not** official publisher checksums. The official
`eval_clean` and `eval_other` contain 3,000 utterances each. Evaluate all of
each split and report them separately. The 16 fixed `dev` IDs in
`configs/datasets/ksponspeech-dev-smoke-ids.txt` are for loader development;
no evaluation transcript is used in that smoke run.

The `dev` PCM entries must contain complete 16-bit samples. The evaluation
archive has one unmatched final byte in every PCM entry; its exact cause is
unknown. See [the evaluation PCM policy](ksponspeech-eval-pcm.md) for the
strict, read-only parser rule and full-archive audit.

Set `KOASR_DATA_ROOT` to a local directory containing `ksponspeech/` and the
original archives and transcripts. The smoke script discovers the unique
`KsponSpeech_05.zip` and `dev.trn` below that directory. Keep paths in local
environment settings only; never commit the raw data or local manifests.
