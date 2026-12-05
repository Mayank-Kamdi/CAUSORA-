"""Incident schema definitions, parsing, and validation for Causora."""

import logging

from src.ingestion.parser import (
    EmptyIncidentFileError,
    GroundTruthLeakageError,
    IncidentFileNotFoundError,
    IncidentValidationError,
    IngestionError,
    MalformedIncidentDataError,
    UnsupportedFileFormatError,
    load_ground_truth,
    load_incident_file,
    parse_incident_csv,
    parse_incident_json,
)
from src.ingestion.schemas import (
    GROUND_TRUTH_FORBIDDEN_FIELDS,
    EventType,
    EvidenceRecord,
    GroundTruthRecord,
    IncidentInput,
    IngestionResult,
    RejectedRecord,
    SeverityLevel,
    ValidationIssue,
)
from src.ingestion.validator import validate_incident_data


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured console logging for CLI scripts and manual runs."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


__all__ = [
    "EmptyIncidentFileError",
    "EventType",
    "EvidenceRecord",
    "GROUND_TRUTH_FORBIDDEN_FIELDS",
    "GroundTruthLeakageError",
    "GroundTruthRecord",
    "IncidentFileNotFoundError",
    "IncidentInput",
    "IncidentValidationError",
    "IngestionError",
    "IngestionResult",
    "MalformedIncidentDataError",
    "RejectedRecord",
    "SeverityLevel",
    "UnsupportedFileFormatError",
    "ValidationIssue",
    "configure_logging",
    "load_ground_truth",
    "load_incident_file",
    "parse_incident_csv",
    "parse_incident_json",
    "validate_incident_data",
]
