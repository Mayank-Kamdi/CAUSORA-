"""Unit tests for Phase 2 incident schemas, CSV/JSON parsing, validation, and isolation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import ValidationError
import pytest

from src.ingestion.parser import (
    EmptyIncidentFileError,
    GroundTruthLeakageError,
    IncidentFileNotFoundError,
    IncidentValidationError,
    MalformedIncidentDataError,
    UnsupportedFileFormatError,
    load_ground_truth,
    load_incident_file,
)
from src.ingestion.schemas import (
    EventType,
    EvidenceRecord,
    GroundTruthRecord,
    IncidentInput,
)
from src.ingestion.validator import validate_incident_data

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "data" / "samples"


def _valid_payload() -> dict:
    return {
        "incident_id": "INC-TEST-001",
        "description": "API errors after configuration deploy",
        "services_involved": ["deployment", "database"],
        "evidence": [
            {
                "id": "E001",
                "timestamp": "2026-01-10T10:00:00Z",
                "service": "deployment",
                "event_type": "config_change",
                "description": "Pool max_size reduced from 50 to 5",
                "severity": "info",
                "source": "deploy-audit",
            },
            {
                "id": "E002",
                "timestamp": "2026-01-10T10:00:20Z",
                "service": "database",
                "event_type": "log",
                "description": "Pool exhausted after 5000ms wait",
                "severity": "error",
            },
        ],
    }


def test_load_valid_sample_json_incident() -> None:
    """Valid sample JSON incident ingests cleanly with raw_timestamp preserved."""
    result = load_incident_file(SAMPLES_DIR / "sample_incident.json")
    assert result.is_valid is True
    assert result.source_format == "json"
    assert result.incident is not None
    assert result.incident.incident_id == "INC-SAMPLE-001"
    assert result.total_records == 4
    assert result.valid_count == 4
    assert result.rejected_count == 0
    assert result.issue_count == 0
    assert result.valid_records[0].raw_timestamp == "2026-01-10T10:00:00Z"
    assert result.valid_records[0].event_type == EventType.CONFIG_CHANGE


def test_load_valid_sample_csv_incident() -> None:
    """Valid sample CSV incident ingests cleanly into IncidentInput."""
    result = load_incident_file(SAMPLES_DIR / "sample_incident.csv")
    assert result.is_valid is True
    assert result.source_format == "csv"
    assert result.incident is not None
    assert result.incident.incident_id == "INC-SAMPLE-002"
    assert result.total_records == 4
    assert result.valid_count == 4
    assert result.rejected_count == 0
    assert "payment-worker" in result.incident.services_involved


def test_load_separate_ground_truth_record() -> None:
    """Separate evaluator-only ground-truth JSON validates as GroundTruthRecord."""
    gt = load_ground_truth(SAMPLES_DIR / "ground_truth" / "sample_incident_gt.json")
    assert isinstance(gt, GroundTruthRecord)
    assert gt.incident_id == "INC-SAMPLE-001"
    assert gt.root_cause == "database_pool_misconfiguration"
    assert gt.critical_evidence_ids == ["E001", "E002"]
    assert gt.expected_abstain is False


def test_ground_truth_leakage_rejected_by_pydantic_and_validator() -> None:
    """IncidentInput and validate_incident_data must reject root_cause inside incident payloads."""
    leaked_payload = _valid_payload()
    leaked_payload["root_cause"] = "database_pool_misconfiguration"

    with pytest.raises(ValidationError):
        IncidentInput.model_validate(leaked_payload)

    result = validate_incident_data(leaked_payload, source_format="dict")
    assert result.is_valid is False
    assert result.incident is None
    assert any(issue.issue_type == "ground_truth_leakage" and issue.field == "root_cause" for issue in result.issues)


def test_ground_truth_leakage_raises_in_strict_file_load(tmp_path: Path) -> None:
    """Strict file ingestion raises GroundTruthLeakageError if root_cause is present."""
    leaked = _valid_payload()
    leaked["root_cause"] = "memory_exhaustion"
    bad_file = tmp_path / "leaked.json"
    bad_file.write_text(json.dumps(leaked), encoding="utf-8")

    with pytest.raises(GroundTruthLeakageError):
        load_incident_file(bad_file, strict=True)


def test_evidence_record_rejects_extra_fields() -> None:
    """EvidenceRecord forbids unknown fields due to ConfigDict(extra='forbid')."""
    with pytest.raises(ValidationError):
        EvidenceRecord.model_validate(
            {
                "id": "E999",
                "timestamp": "2026-01-10T10:00:00Z",
                "service": "api",
                "event_type": "log",
                "description": "Something failed",
                "root_cause": "leak",
            }
        )


def test_validator_flags_invalid_timestamp_and_preserves_rejected_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid ISO-8601 timestamps are flagged explicitly rather than silently dropped."""
    payload = _valid_payload()
    payload["evidence"].append(
        {
            "id": "E003",
            "timestamp": "not-a-timestamp",
            "service": "api",
            "event_type": "log",
            "description": "Error logged with broken timestamp",
        }
    )

    with caplog.at_level(logging.WARNING):
        result = validate_incident_data(payload)

    assert result.is_valid is False
    assert result.incident is None
    assert result.total_records == 3
    assert result.valid_count == 2
    assert result.rejected_count == 1
    assert result.rejected_records[0].evidence_id == "E003"
    assert any(issue.issue_type == "invalid_timestamp" and issue.evidence_id == "E003" for issue in result.issues)
    assert "row_rejected" in caplog.text


def test_validator_flags_numeric_timestamp_string() -> None:
    """Pure numeric values must not be silently coerced into epoch datetimes."""
    payload = _valid_payload()
    payload["evidence"][0]["timestamp"] = "1700000000"

    result = validate_incident_data(payload)
    assert result.is_valid is False
    assert result.rejected_count == 1
    assert any(issue.issue_type == "invalid_timestamp" for issue in result.issues)


def test_validator_flags_duplicate_evidence_ids() -> None:
    """Duplicate evidence IDs are caught explicitly and rejected."""
    payload = _valid_payload()
    payload["evidence"].append(
        {
            "id": "E001",
            "timestamp": "2026-01-10T10:01:00Z",
            "service": "database",
            "event_type": "alert",
            "description": "Duplicate ID test event",
        }
    )

    result = validate_incident_data(payload)
    assert result.is_valid is False
    assert result.valid_count == 2
    assert result.rejected_count == 1
    assert result.rejected_records[0].evidence_id == "E001"
    assert any(issue.issue_type == "duplicate_id" and issue.record_index == 2 for issue in result.issues)


def test_validator_flags_invalid_event_type_and_empty_values() -> None:
    """Invalid event_type and empty/null required fields are flagged accurately."""
    payload = _valid_payload()
    payload["evidence"][0]["event_type"] = "magic_event"
    payload["evidence"][1]["service"] = "   "

    result = validate_incident_data(payload)
    assert result.is_valid is False
    assert result.valid_count == 0
    assert result.rejected_count == 2
    issue_types = {issue.issue_type for issue in result.issues}
    assert "invalid_event_type" in issue_types
    assert "missing_or_empty_value" in issue_types


def test_csv_missing_required_column_flagged(tmp_path: Path) -> None:
    """CSV missing required columns reports missing_required_column explicitly."""
    csv_path = tmp_path / "missing_col.csv"
    csv_path.write_text(
        "id,service,event_type,description\n"
        "E001,api,log,Missing timestamp column\n",
        encoding="utf-8",
    )

    result = load_incident_file(csv_path)
    assert result.is_valid is False
    assert any(
        issue.issue_type == "missing_required_column" and issue.field == "timestamp"
        for issue in result.issues
    )


def test_csv_null_string_tokens_flagged(tmp_path: Path) -> None:
    """CSV cells containing 'null'/'nan'/empty strings are rejected rather than accepted."""
    csv_path = tmp_path / "bad_values.csv"
    csv_path.write_text(
        "id,timestamp,service,event_type,description\n"
        "E001,2026-01-10T10:00:00Z,null,log,Service is literal null\n"
        "E002,2026-01-10T10:00:10Z,api,log,\n",
        encoding="utf-8",
    )

    result = load_incident_file(csv_path)
    assert result.is_valid is False
    assert result.valid_count == 0
    assert result.rejected_count == 2


def test_missing_required_top_level_fields() -> None:
    """Missing top-level incident_id or evidence is flagged clearly."""
    result = validate_incident_data({"description": "Missing incident_id and evidence"})
    assert result.is_valid is False
    fields = {issue.field for issue in result.issues}
    assert "incident_id" in fields
    assert "evidence" in fields


def test_parser_file_error_cases(tmp_path: Path) -> None:
    """Parser raises explicit custom errors for missing, unsupported, empty, and malformed files."""
    with pytest.raises(IncidentFileNotFoundError):
        load_incident_file(tmp_path / "does_not_exist.json")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("plain text", encoding="utf-8")
    with pytest.raises(UnsupportedFileFormatError):
        load_incident_file(txt_file)

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("   ", encoding="utf-8")
    with pytest.raises(EmptyIncidentFileError):
        load_incident_file(empty_json)

    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{not: valid json", encoding="utf-8")
    with pytest.raises(MalformedIncidentDataError):
        load_incident_file(broken_json)

    header_only_csv = tmp_path / "header_only.csv"
    header_only_csv.write_text("id,timestamp,service,event_type,description\n", encoding="utf-8")
    with pytest.raises(EmptyIncidentFileError):
        load_incident_file(header_only_csv)

    bad_gt = tmp_path / "bad_gt.json"
    bad_gt.write_text(json.dumps({"incident_id": "INC-1"}), encoding="utf-8")
    with pytest.raises(IncidentValidationError):
        load_ground_truth(bad_gt)

    malformed_csv = tmp_path / "malformed.csv"
    malformed_csv.write_text(
        "id,timestamp,service,event_type,description\n"
        "E001,2026-01-10T10:00:00Z,api,log,unquoted,extra,column\n",
        encoding="utf-8",
    )
    with pytest.raises(MalformedIncidentDataError):
        load_incident_file(malformed_csv)


def test_nested_ground_truth_and_csv_alias(tmp_path: Path) -> None:
    """Nested ground-truth fields fail validation while evidence_id CSV alias works."""
    nested_leaked = _valid_payload()
    nested_leaked["evidence"][0]["root_cause"] = "db_pool"
    result = validate_incident_data(nested_leaked)
    assert result.is_valid is False
    assert any(issue.issue_type == "ground_truth_leakage" for issue in result.issues)

    alias_csv = tmp_path / "alias.csv"
    alias_csv.write_text(
        "evidence_id,timestamp,service,event_type,description\n"
        "E201,2026-01-10T10:00:00Z,cache,metric,Cache hit ratio dropped to 12%\n",
        encoding="utf-8",
    )
    csv_result = load_incident_file(alias_csv)
    assert csv_result.is_valid is True
    assert csv_result.valid_records[0].id == "E201"

