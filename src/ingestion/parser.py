"""CSV and JSON file parsers and isolated ground-truth loader using pathlib.Path."""

from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.ingestion.schemas import (
    GROUND_TRUTH_FORBIDDEN_FIELDS,
    GroundTruthRecord,
    IngestionResult,
    ValidationIssue,
)
from src.ingestion.validator import NULL_STRING_TOKENS, validate_incident_data

logger = logging.getLogger(__name__)

SUPPORTED_INCIDENT_EXTENSIONS: frozenset[str] = frozenset({".json", ".csv"})
SUPPORTED_GROUND_TRUTH_EXTENSIONS: frozenset[str] = frozenset({".json"})


class IngestionError(Exception):
    """Base exception for Causora file parsing and ingestion failures."""


class IncidentFileNotFoundError(IngestionError, FileNotFoundError):
    """Raised when an incident or ground-truth file path does not exist."""


class UnsupportedFileFormatError(IngestionError, ValueError):
    """Raised when a file extension is not supported by the requested loader."""


class EmptyIncidentFileError(IngestionError, ValueError):
    """Raised when an input file is empty or contains no evidence rows."""


class MalformedIncidentDataError(IngestionError, ValueError):
    """Raised when JSON/CSV syntax or top-level structure cannot be parsed."""


class GroundTruthLeakageError(IngestionError, ValueError):
    """Raised in strict mode if ground-truth keys appear in an incident input."""


class IncidentValidationError(IngestionError, ValueError):
    """Raised in strict mode when incident or ground-truth validation fails."""


def _read_validated_text_file(
    file_path: str | Path,
    allowed_extensions: frozenset[str],
) -> tuple[Path, str]:
    """Resolve a Path safely on Windows, verify existence/extension, and read UTF-8 text."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise IncidentFileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in allowed_extensions:
        allowed_display = ", ".join(sorted(allowed_extensions))
        raise UnsupportedFileFormatError(
            f"Unsupported file extension '{suffix or '<none>'}' for '{path.name}'. "
            f"Allowed extensions: {allowed_display}."
        )

    raw_text = path.read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        raise EmptyIncidentFileError(f"Input file is empty: {path}")

    return path, raw_text


def _parse_json_object(raw_text: str, path: Path) -> dict[str, Any]:
    """Decode JSON text and require a top-level JSON object."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MalformedIncidentDataError(
            f"Malformed JSON in '{path.name}' at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(parsed, dict):
        raise MalformedIncidentDataError(
            f"Top-level JSON in '{path.name}' must be an object, got {type(parsed).__name__}."
        )
    return parsed


def parse_incident_json(file_path: str | Path) -> dict[str, Any]:
    """Parse an incident JSON file into a raw dictionary without dropping bad fields."""
    path, raw_text = _read_validated_text_file(file_path, SUPPORTED_INCIDENT_EXTENSIONS & {".json"})
    payload = _parse_json_object(raw_text, path)
    logger.info("parsed_incident_json path=%s keys=%s", path, sorted(payload.keys()))
    return payload


def _parse_csv_metadata_cell(raw_value: Any) -> Any:
    """Parse an optional CSV metadata cell from JSON string into a dict when possible."""
    if raw_value is None:
        return {}
    if not isinstance(raw_value, str):
        return raw_value
    cleaned = raw_value.strip()
    if not cleaned or cleaned.lower() in NULL_STRING_TOKENS:
        return {}
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Leave invalid metadata string intact so validator flags the row instead of crashing.
        return cleaned


def parse_incident_csv(
    file_path: str | Path,
    *,
    incident_id: str | None = None,
    description: str | None = None,
) -> tuple[dict[str, Any], list[str], list[ValidationIssue]]:
    """Parse a CSV incident file into an unvalidated incident payload and header list."""
    path, raw_text = _read_validated_text_file(file_path, SUPPORTED_INCIDENT_EXTENSIONS & {".csv"})
    extra_issues: list[ValidationIssue] = []

    try:
        reader = csv.DictReader(io.StringIO(raw_text, newline=""))
        raw_headers = reader.fieldnames
        if not raw_headers:
            raise MalformedIncidentDataError(f"CSV file '{path.name}' is missing a header row.")

        headers = [h.strip() if isinstance(h, str) else "" for h in raw_headers]
        if any(not h for h in headers):
            raise MalformedIncidentDataError(f"CSV file '{path.name}' contains an empty column header.")
        if len(set(headers)) != len(headers):
            raise MalformedIncidentDataError(f"CSV file '{path.name}' contains duplicate column headers.")

        reader.fieldnames = headers
        raw_rows: list[dict[str, Any]] = []
        for row_idx, row in enumerate(reader):
            if None in row:
                raise MalformedIncidentDataError(
                    f"Malformed CSV row {row_idx + 2} in '{path.name}': extra columns found."
                )
            raw_rows.append(dict(row))
    except csv.Error as exc:
        raise MalformedIncidentDataError(f"Malformed CSV syntax in '{path.name}': {exc}") from exc

    if not raw_rows:
        raise EmptyIncidentFileError(f"CSV file '{path.name}' contains headers but zero data rows.")

    observed_incident_ids: list[str] = []
    observed_descriptions: list[str] = []
    observed_services: list[str] = []
    evidence_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        row_incident_id = row.pop("incident_id", None)
        if isinstance(row_incident_id, str) and row_incident_id.strip():
            cleaned_inc = row_incident_id.strip()
            if cleaned_inc.lower() not in NULL_STRING_TOKENS and cleaned_inc not in observed_incident_ids:
                observed_incident_ids.append(cleaned_inc)

        row_desc = row.pop("incident_description", None)
        if isinstance(row_desc, str) and row_desc.strip():
            cleaned_desc = row_desc.strip()
            if cleaned_desc.lower() not in NULL_STRING_TOKENS and cleaned_desc not in observed_descriptions:
                observed_descriptions.append(cleaned_desc)

        if "metadata" in row:
            row["metadata"] = _parse_csv_metadata_cell(row["metadata"])

        # Drop optional empty/null-like optional columns only if blank? No—keep explicit keys,
        # while converting blank/null optional 'source'/'severity' cleanly in validator.
        svc = row.get("service")
        if isinstance(svc, str):
            svc_clean = svc.strip()
            if svc_clean and svc_clean.lower() not in NULL_STRING_TOKENS and svc_clean not in observed_services:
                observed_services.append(svc_clean)

        # Remove leaked ground-truth columns from rows only after recording them via csv_headers,
        # or keep them in row so both header and row checks flag leakage cleanly.
        for leaked_key in sorted(GROUND_TRUTH_FORBIDDEN_FIELDS & set(row.keys())):
            logger.warning(
                "csv_ground_truth_column_detected path=%s row_index=%d column=%s",
                path.name,
                idx,
                leaked_key,
            )

        evidence_rows.append(row)

    if len(observed_incident_ids) > 1 and incident_id is None:
        extra_issues.append(
            ValidationIssue(
                level="error",
                issue_type="inconsistent_incident_id",
                field="incident_id",
                message=(
                    f"Multiple incident_id values found in '{path.name}': {observed_incident_ids}."
                ),
            )
        )

    resolved_incident_id = incident_id or (observed_incident_ids[0] if observed_incident_ids else path.stem)
    resolved_description = (
        description
        or (observed_descriptions[0] if observed_descriptions else f"Incident ingested from CSV file {path.name}")
    )

    payload: dict[str, Any] = {
        "incident_id": resolved_incident_id,
        "description": resolved_description,
        "services_involved": observed_services,
        "evidence": evidence_rows,
    }
    logger.info("parsed_incident_csv path=%s rows=%d headers=%s", path, len(evidence_rows), headers)
    return payload, headers, extra_issues


def load_incident_file(
    file_path: str | Path,
    *,
    incident_id: str | None = None,
    description: str | None = None,
    strict: bool = False,
) -> IngestionResult:
    """Load and validate an incident CSV or JSON file and return an IngestionResult."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise IncidentFileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_INCIDENT_EXTENSIONS:
        raise UnsupportedFileFormatError(
            f"Unsupported incident file extension '{suffix or '<none>'}' for '{path.name}'. "
            "Supported formats: .csv, .json."
        )

    if suffix == ".json":
        payload = parse_incident_json(path)
        result = validate_incident_data(
            payload,
            source_format="json",
            source_path=str(path),
        )
    else:
        payload, headers, extra_issues = parse_incident_csv(
            path,
            incident_id=incident_id,
            description=description,
        )
        result = validate_incident_data(
            payload,
            source_format="csv",
            source_path=str(path),
            csv_headers=headers,
            extra_issues=extra_issues,
        )

    if strict and not result.is_valid:
        if any(issue.issue_type == "ground_truth_leakage" for issue in result.issues):
            raise GroundTruthLeakageError(
                f"Ground-truth leakage detected in incident file '{path.name}': "
                f"{[i.message for i in result.issues if i.issue_type == 'ground_truth_leakage']}"
            )
        raise IncidentValidationError(
            f"Incident validation failed for '{path.name}' with {result.issue_count} issue(s): "
            f"{[i.message for i in result.issues]}"
        )

    return result


def load_ground_truth(file_path: str | Path) -> GroundTruthRecord:
    """Load an evaluator-only ground-truth JSON file strictly separate from LLM inputs."""
    path, raw_text = _read_validated_text_file(file_path, SUPPORTED_GROUND_TRUTH_EXTENSIONS)
    payload = _parse_json_object(raw_text, path)
    try:
        record = GroundTruthRecord.model_validate(payload)
    except ValidationError as exc:
        raise IncidentValidationError(
            f"Invalid ground-truth record in '{path.name}': {exc}"
        ) from exc

    logger.info(
        "loaded_ground_truth path=%s incident_id=%s expected_abstain=%s",
        path,
        record.incident_id,
        record.expected_abstain,
    )
    return record
