# Reproducibility

Each run records code commit, resolved config, environment, hardware, dataset
manifest checksum, model revision, seed, and execution status.

The five v0.1 structural contracts are documented in `schemas/README.md`.
Schema, protocol, normalizer, and report versions are independent. The
resolved run configuration is saved under ignored `outputs/runs/` and its
checksum is recorded in the run artifact. Raw predictions remain separate
from derived scores so they can be rescored without rerunning inference.
