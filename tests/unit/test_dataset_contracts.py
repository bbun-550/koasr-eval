"""Static checks for versioned dataset contracts and development IDs."""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[2] / "configs/datasets"


def load(name: str) -> dict:
    result = yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))
    assert isinstance(result, dict)
    return result


def test_zeroth_contract() -> None:
    config = load("zeroth-korean-v2.yaml")
    assert len(config["source"]["revision"]) == 40
    assert config["source"]["revision"] != "main"
    assert config["canonical_source"]["resource_id"] == "SLR40"
    assert config["license"]["spdx"] == "CC-BY-4.0"
    assert config["splits"]["train"]["rows"] == 22_263
    assert config["splits"]["test"]["rows"] == 457
    assert len(config["local_parquet_sha256"]) == 7
    assert all(len(value) == 64 for value in config["local_parquet_sha256"].values())


def test_kspon_contract() -> None:
    config = load("ksponspeech.yaml")
    assert config["splits"]["dev"]["pcm_trailing_byte_expected"] is False
    for split in ("eval_clean", "eval_other"):
        assert config["splits"][split]["pcm_trailing_byte_expected"] is True
        assert config["splits"][split]["rows"] == 3_000
    assert config["expected"]["evaluation_pcm_policy"].endswith("_v1")
    assert all(len(value) == 64 for value in config["local_archive_sha256"].values())


def test_smoke_ids_are_fixed_and_disjoint_from_evaluation() -> None:
    for name in ("zeroth-korean-v2-smoke-ids.txt", "ksponspeech-dev-smoke-ids.txt"):
        ids = (CONFIG / name).read_text(encoding="utf-8").splitlines()
        assert len(ids) == 16
        assert len(set(ids)) == 16
    kspon = (CONFIG / "ksponspeech-dev-smoke-ids.txt").read_text(encoding="utf-8")
    assert "KsponSpeech_E" not in kspon
