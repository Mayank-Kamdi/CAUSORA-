"""Deterministic validation for incident inputs, columns, IDs, timestamps, and isolation."""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import ValidationError

from src.ingestion.schemas import (
    GROUND_TRUTH_FORBIDDEN_FIELDS,
    EvidenceRecord,
    IncidentInput,
    IngestionResult,
    RejectedRecord,
    ValidationIssue,
)

logger = logging.getLogger(__name__)

REQUIRED_EVIDENCE_FIELDS: tuple[str, ...] = ("timestamp", "service", "event_type", "description")
NULL_STRING_TOKENS: frozenset[str] = frozenset({"null", "none", "nan", "n/a", "na"})


def _normalize_null_like(value: Any) -> Any:
    """Convert blank or string-null placeholders (e.g. CSV 'nan'/'null') to None."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in NULL_STRING_TOKENS:
            return None
        return stripped
    return value


def _classify_pydantic_error(err: dict[str, Any], field_name: str | None) -> str:
    """Map a Pydantic error dict into a clear, stable Causora validation issue type."""
    err_type = str(err.get("type", ""))
    msg_lower = str(err.get("msg", "")).lower()

    if field_name in GROUND_TRUTH_FORBIDDEN_FIELDS:
        return "ground_truth_leakage"
    if err_type == "missing" or "must be a non-empty string" in msg_lower:
        return "missing_or_empty_value"
    if err_type == "extra_forbidden":
        return "unexpected_field"
    if field_name == "timestamp" or "iso-8601" in msg_lower:
        return "invalid_timestamp"
    if field_name == "event_type":
        return "invalid_event_type"
    if field_name == "severity":
        return "invalid_severity"
    return "schema_validation_error"


def _prepare_row_for_validation(raw_row: dict[str, Any]) -> dict[str, Any]:
    """Normalize string nulls across scalar evidence fields without mutating caller data."""
    prepared = dict(raw_row)
    for key in ("id", "evidence_id", "timestamp", "service", "event_type", "description", "severity", "source"):
        if key in prepared:
            prepared[key] = _normalize_null_like(prepared[key])
    return prepared


def _extract_raw_evidence_id(raw_row: dict[str, Any]) -> str | None:
    """Safely extract raw id or evidence_id for diagnostic reporting."""
    raw_id = raw_row.get("id") if "id" in raw_row else raw_row.get("evidence_id")
    normalized = _normalize_null_like(raw_id)
    return str(normalized) if normalized is not None else None


def _validate_csv_headers(
    csv_headers: list[str],
    issues: list[ValidationIssue],
) -> None:
    """Check required evidence columns and forbid ground-truth columns in CSV headers."""
    header_set = set(csv_headers)
    if "id" not in header_set and "evidence_id" not in header_set:
        msg = "Missing required CSV column 'id' (or alias 'evidence_id')."
        logger.error("validation_error issue_type=missing_required_column field=id msg=%s", msg)
        issues.append(
            ValidationIssue(
                level="error",
                issue_type="missing_required_column",
                field="id",
                message=msg,
            )
        )

    for col in REQUIRED_EVIDENCE_FIELDS:
        if col not in header_set:
            msg = f"Missing required CSV column '{col}'."
            logger.error("validation_error issue_type=missing_required_column field=%s msg=%s", col, msg)
            issues.append(
                ValidationIssue(
                    level="error",
                    issue_type="missing_required_column",
                    field=col,
                    message=msg,
                )
            )

    for leaked_col in sorted(header_set & GROUND_TRUTH_FORBIDDEN_FIELDS):
        msg = f"Forbidden ground-truth column '{leaked_col}' is not allowed in incident CSV input."
        logger.error("validation_error issue_type=ground_truth_leakage field=%s msg=%s", leaked_col, msg)
        issues.append(
            ValidationIssue(
                level="error",
                issue_type="ground_truth_leakage",
                field=leaked_col,
                message=msg,
            )
        )


def _check_top_level_leakage(
    payload: dict[str, Any],
    issues: list[ValidationIssue],
) -> None:
    """Reject any ground-truth fields accidentally included at top level."""
    leaked_keys = sorted(set(payload.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS)
    for key in leaked_keys:
        msg = f"Forbidden ground-truth field '{key}' is not allowed in IncidentInput."
        logger.error("validation_error issue_type=ground_truth_leakage field=%s msg=%s", key, msg)
        issues.append(
            ValidationIssue(
                level="error",
                issue_type="ground_truth_leakage",
                field=key,
                message=msg,
            )
        )


def _validate_evidence_rows(
    raw_evidence: Any,
    issues: list[ValidationIssue],
) -> tuple[list[EvidenceRecord], list[RejectedRecord]]:
    """Validate every evidence record individually without silently dropping bad rows."""
    valid_records: list[EvidenceRecord] = []
    rejected_records: list[RejectedRecord] = []

    if raw_evidence is None:
        msg = "Missing required top-level field 'evidence'."
        logger.error("validation_error issue_type=missing_required_field field=evidence msg=%s", msg)
        issues.append(
            ValidationIssue(
                level="error",
                issue_type="missing_required_field",
                field="evidence",
                message=msg,
            )
        )
        return valid_records, rejected_records

    if not isinstance(raw_evidence, list):
        msg = "Top-level field 'evidence' must be a list of evidence records."
        logger.error("validation_error issue_type=invalid_type field=evidence msg=%s", msg)
        issues.append(
            ValidationIssue(
                level="error",
                issue_type="invalid_type",
                field="evidence",
                message=msg,
            )
        )
        return valid_records, rejected_records

    if len(raw_evidence) == 0:
        msg = "Incident input contains zero evidence records."
        logger.error("validation_error issue_type=empty_evidence field=evidence msg=%s", msg)
        issues.append(
            ValidationIssue(
                level="error",
                issue_type="empty_evidence",
                field="evidence",
                message=msg,
            )
        )
        return valid_records, rejected_records

    seen_ids: dict[str, int] = {}

    for idx, raw_row in enumerate(raw_evidence):
        if not isinstance(raw_row, dict):
            msg = "Evidence entry must be a JSON object/dictionary."
            logger.warning("row_rejected record_index=%d reason=%s", idx, msg)
            issues.append(
                ValidationIssue(
                    level="error",
                    issue_type="invalid_record_type",
                    record_index=idx,
                    message=msg,
                )
            )
            rejected_records.append(
                RejectedRecord(
                    record_index=idx,
                    evidence_id=None,
                    raw_record={"value": raw_row},
                    reasons=[msg],
                )
            )
            continue

        evidence_id = _extract_raw_evidence_id(raw_row)
        prepared_row = _prepare_row_for_validation(raw_row)

        try:
            record = EvidenceRecord.model_validate(prepared_row)
        except ValidationError as exc:
            row_reasons: list[str] = []
            for err in exc.errors():
                loc = err.get("loc", ())
                field_name = str(loc[0]) if loc else None
                issue_type = _classify_pydantic_error(err, field_name)
                reason = f"{field_name or 'record'}: {err.get('msg')}"
                row_reasons.append(reason)
                issues.append(
                    ValidationIssue(
                        level="error",
                        issue_type=issue_type,
                        field=field_name,
                        record_index=idx,
                        evidence_id=evidence_id,
                        message=reason,
                    )
                )
            logger.warning(
                "row_rejected record_index=%d evidence_id=%s reasons=%s",
                idx,
                evidence_id,
                row_reasons,
            )
            rejected_records.append(
                RejectedRecord(
                    record_index=idx,
                    evidence_id=evidence_id,
                    raw_record=dict(raw_row),
                    reasons=row_reasons,
                )
            )
            continue

        if record.id in seen_ids:
            first_idx = seen_ids[record.id]
            dup_msg = (
                f"Duplicate evidence id '{record.id}' "
                f"(first seen at record index {first_idx})."
            )
            logger.warning(
                "duplicate_evidence_id record_index=%d evidence_id=%s first_index=%d",
                idx,
                record.id,
                first_idx,
            )
            issues.append(
                ValidationIssue(
                    level="error",
                    issue_type="duplicate_id",
                    field="id",
                    record_index=idx,
                    evidence_id=record.id,
                    message=dup_msg,
                )
            )
            rejected_records.append(
                RejectedRecord(
                    record_index=idx,
                    evidence_id=record.id,
                    raw_record=dict(raw_row),
                    reasons=[dup_msg],
                )
            )
            continue

        seen_ids[record.id] = idx
        valid_records.append(record)

    return valid_records, rejected_records


def validate_incident_data(
    payload: dict[str, Any],
    *,
    source_format: Literal["json", "csv", "dict"] = "dict",
    source_path: str | None = None,
    csv_headers: list[str] | None = None,
    extra_issues: list[ValidationIssue] | None = None,
) -> IngestionResult:
    """Validate an incident dictionary and return a complete IngestionResult report."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary")

    issues: list[ValidationIssue] = list(extra_issues or [])

    if csv_headers is not None:
        _validate_csv_headers(csv_headers, issues)

    _check_top_level_leakage(payload, issues)

    valid_records, rejected_records = _validate_evidence_rows(payload.get("evidence"), issues)

    # Validate top-level incident fields independently using a shallow bundle with valid evidence
    # so top-level errors are always captured even when some evidence rows were rejected.
    incident_obj: IncidentInput | None = None
    top_level_candidate = dict(payload)
    if not top_level_candidate.get("services_involved") and valid_records:
        top_level_candidate["services_involved"] = [rec.service for rec in valid_records]
    top_level_candidate["evidence"] = [rec.model_dump() for rec in valid_records]

    try:
        candidate_incident = IncidentInput.model_validate(top_level_candidate)
        if not issues and not rejected_records:
            incident_obj = candidate_incident
    except ValidationError as exc:
        for err in exc.errors():
            loc = err.get("loc", ())
            field_name = str(loc[0]) if loc else None
            # Ground-truth top-level keys are already recorded with specific issue_type above.
            if field_name in GROUND_TRUTH_FORBIDDEN_FIELDS:
                continue
            issue_type = _classify_pydantic_error(err, field_name)
            msg = f"{field_name or 'incident'}: {err.get('msg')}"
            logger.error(
                "incident_validation_error issue_type=%s field=%s msg=%s",
                issue_type,
                field_name,
                msg,
            )
            issues.append(
                ValidationIssue(
                    level="error",
                    issue_type=issue_type,
                    field=field_name,
                    message=msg,
                )
            )

    raw_evidence = payload.get("evidence")
    total_records = len(raw_evidence) if isinstance(raw_evidence, list) else 0
    valid_count = len(valid_records)
    rejected_count = len(rejected_records)
    issue_count = len(issues)
    is_valid = (issue_count == 0) and (rejected_count == 0) and (incident_obj is not None)

    logger.info(
        "ingestion_summary source=%s format=%s valid=%s total=%d valid_count=%d rejected=%d issues=%d",
        source_path or "<in-memory>",
        source_format,
        is_valid,
        total_records,
        valid_count,
        rejected_count,
        issue_count,
    )

    return IngestionResult(
        is_valid=is_valid,
        source_path=source_path,
        source_format=source_format,
        incident=incident_obj,
        valid_records=valid_records,
        rejected_records=rejected_records,
        issues=issues,
        total_records=total_records,
        valid_count=valid_count,
        rejected_count=rejected_count,
        issue_count=issue_count,
    )
