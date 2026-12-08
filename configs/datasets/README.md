# Dataset configurations

Add one YAML file per dataset. Record the upstream version, split, manifest
identifier, expected checksum, and local root through environment variables.

- `zeroth-korean-v2.yaml`: pinned mirror revision, local Parquet hashes, fixed
  train smoke IDs, and whole-test external-validation contract.
- `ksponspeech.yaml`: local ZIP hashes, fixed dev smoke IDs, and distinct
  `eval_clean`/`eval_other` contracts with the evaluation PCM parser policy.
