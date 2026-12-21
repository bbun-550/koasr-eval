"""Validate the five v0.1 artifact contracts with synthetic records."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("manifest", "run", "prediction", "score", "report")
EXAMPLES = json.loads(
    (ROOT / "examples/artifacts/v0.1/sample-bundle.json").read_text(encoding="utf-8")
)


def validator(kind: str) -> Draft202012Validator:
    schema = json.loads((ROOT / "schemas" / f"{kind}.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


@pytest.mark.parametrize("kind", KINDS)
def test_synthetic_example_matches_schema(kind: str) -> None:
    validator(kind).validate(EXAMPLES[kind])


def test_example_artifact_links_and_versions_are_consistent() -> None:
    run = EXAMPLES["run"]
    manifest = EXAMPLES["manifest"]
    report = EXAMPLES["report"]
    assert {EXAMPLES[k]["run_id"] for k in ("prediction", "score", "report")} == {run["run_id"]}
    assert EXAMPLES["prediction"]["sample_id"] == manifest["sample_id"]
    assert EXAMPLES["score"]["sample_id"] == manifest["sample_id"]
    assert (run["dataset_id"], run["split"]) == (manifest["dataset_id"], manifest["split"])
    assert (report["dataset_id"], report["split"]) == (run["dataset_id"], run["split"])
    assert {EXAMPLES[k]["schema_version"] for k in KINDS} == {"0.1.0"}


def test_empty_raw_reference_can_be_retained_for_exclusion_review() -> None:
    record = copy.deepcopy(EXAMPLES["manifest"])
    record["reference_raw"] = ""
    record["exclusion_reason"] = "empty_reference"
    validator("manifest").validate(record)


@pytest.mark.parametrize(
    ("kind", "updates"),
    [
        ("manifest", {"split": "eval_clean"}),
        ("manifest", {"source_locator": "/Users/example/audio.flac"}),
        ("manifest", {"source_locator": "../audio.flac"}),
        ("run", {"model_revision": ""}),
        ("run", {"completed_at": None}),
        ("prediction", {"status": "failed", "error_code": "decode-error"}),
        ("score", {"evaluation_unit": "eojeol"}),
        ("report", {"split": "eval_other"}),
    ],
)
def test_invalid_artifact_is_rejected(kind: str, updates: dict) -> None:
    record = copy.deepcopy(EXAMPLES[kind])
    record.update(updates)
    with pytest.raises(ValidationError):
        validator(kind).validate(record)


def test_missing_primary_report_protocol_is_rejected() -> None:
    record = copy.deepcopy(EXAMPLES["report"])
    del record["protocol_results"]["P2"]
    with pytest.raises(ValidationError):
        validator("report").validate(record)


def test_rq1_protocol_yaml_matches_pilot_decisions() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/protocols/rq1/v0.2-pilot.yaml").read_text(encoding="utf-8")
    )
    assert config["protocol_version"] == "v0.2-pilot"
    assert config["normalizer_version"] == "v0.2-pilot"
    assert config["artifact_schema_version"] == "0.1.0"
    assert set(config["primary_protocols"]) == {"P1", "P2", "P3"}
    assert config["exploratory_protocols"]["P4"]["enabled"] is False
    assert config["primary_contrast"] == ["P2", "P3"]
    assert config["aggregation"] == "corpus-micro"
    assert config["output_policy"]["combine_evaluation_splits"] is False


def test_current_pilot_matches_executable_normalizer_and_eligibility() -> None:
    from koasr_eval.text.normalizer import NORMALIZER_VERSION
    from koasr_eval.text.units import UNIT_LEXICON_VERSION

    config = yaml.safe_load(
        (ROOT / "configs/protocols/rq1/v0.3-pilot.yaml").read_text(encoding="utf-8")
    )
    assert config["normalizer_version"] == NORMALIZER_VERSION == "v0.3-pilot"
    assert config["unit_lexicon_version"] == UNIT_LEXICON_VERSION
    assert config["eligibility"]["source"] == "reference-only"
    assert config["eligibility"]["hypothesis_review_changes_eligibility"] is False
    assert config["primary_contrast"] == ["P2", "P3"]
    assert config["output_policy"]["combine_evaluation_splits"] is False
