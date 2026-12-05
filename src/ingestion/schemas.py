"""Canonical Pydantic v2 schemas for incident inputs, validation results, and ground truth."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

GROUND_TRUTH_FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "root_cause",
        "expected_evidence",
        "expected_evidence_ids",
        "critical_evidence_ids",
        "supporting_evidence_ids",
        "contradictory_evidence_ids",
        "expected_abstain",
        "expected_abstention_under_insufficient",
        "ground_truth",
        "ground_truth_confidence",
    }
)


class EventType(str, Enum):
    """Allowed telemetry event categories for evidence records."""

    LOG = "log"
    METRIC = "metric"
    DEPLOYMENT = "deployment"
    ALERT = "alert"
    TRACE = "trace"
    HEALTH_CHECK = "health_check"
    NETWORK = "network"
    CONFIG_CHANGE = "config_change"


class SeverityLevel(str, Enum):
    """Allowed severity tags for evidence records and incidents."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    WARNING = "warning"
    HIGH = "high"
    ERROR = "error"
    CRITICAL = "critical"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that a value is a string with non-whitespace characters."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def _parse_iso_datetime(value: Any, field_name: str = "timestamp") -> datetime:
    """Parse strict ISO-8601 date+time strings without silently coercing numbers."""
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO-8601 datetime string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be an ISO-8601 datetime string")
    # Reject bare dates or compact digits (e.g., "20260110") that Python 3.11+ fromisoformat accepts.
    has_date_sep = "-" in cleaned
    has_time_part = ("T" in cleaned or "t" in cleaned or " " in cleaned) and ":" in cleaned
    if not (has_date_sep and has_time_part):
        raise ValueError(
            f"{field_name} '{cleaned}' is not a valid ISO-8601 datetime with date and time"
        )
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} '{cleaned}' is not a valid ISO-8601 datetime") from exc


def _normalize_optional_enum_str(value: Any) -> Any:
    """Lowercase and strip string inputs before Enum validation."""
    if isinstance(value, str):
        cleaned = value.strip().lower()
        return cleaned if cleaned else None
    return value


def _clean_string_list(values: Any, field_name: str) -> list[str]:
    """Validate a list of non-empty strings while deduplicating and preserving order."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of strings")
    cleaned_items: list[str] = []
    seen: set[str] = set()
    for item in values:
        cleaned = _require_non_empty_str(item, f"{field_name} item")
        if cleaned not in seen:
            seen.add(cleaned)
            cleaned_items.append(cleaned)
    return cleaned_items


class EvidenceRecord(BaseModel):
    """Single LLM-visible telemetry evidence item belonging to an incident."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(validation_alias=AliasChoices("id", "evidence_id"))
    timestamp: datetime
    raw_timestamp: str | None = None
    service: str
    event_type: EventType
    description: str
    severity: SeverityLevel | None = None
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _preserve_raw_timestamp(cls, data: Any) -> Any:
        """Capture the original raw timestamp string before datetime parsing."""
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if copied.get("raw_timestamp") is None:
            raw_ts = copied.get("timestamp")
            if isinstance(raw_ts, str):
                stripped = raw_ts.strip()
                if stripped:
                    copied["raw_timestamp"] = stripped
            elif isinstance(raw_ts, datetime):
                copied["raw_timestamp"] = raw_ts.isoformat()
        return copied

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, value: Any) -> str:
        return _require_non_empty_str(value, "id")

    @field_validator("service", mode="before")
    @classmethod
    def _validate_service(cls, value: Any) -> str:
        return _require_non_empty_str(value, "service")

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: Any) -> str:
        return _require_non_empty_str(value, "description")

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_timestamp(cls, value: Any) -> datetime:
        return _parse_iso_datetime(value, "timestamp")

    @field_validator("event_type", mode="before")
    @classmethod
    def _normalize_event_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> Any:
        return _normalize_optional_enum_str(value)

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("source must be a string")
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("metadata must be a JSON object/dictionary")
        return value


class IncidentInput(BaseModel):
    """LLM-visible incident bundle; strictly forbids ground-truth attributes."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    title: str | None = None
    description: str
    reported_at: datetime | None = None
    severity: SeverityLevel | None = None
    services_involved: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRecord]

    @field_validator("incident_id", mode="before")
    @classmethod
    def _validate_incident_id(cls, value: Any) -> str:
        return _require_non_empty_str(value, "incident_id")

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: Any) -> str:
        return _require_non_empty_str(value, "description")

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "title")

    @field_validator("reported_at", mode="before")
    @classmethod
    def _validate_reported_at(cls, value: Any) -> datetime | None:
        if value is None:
            return None
        return _parse_iso_datetime(value, "reported_at")

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> Any:
        return _normalize_optional_enum_str(value)

    @field_validator("services_involved", mode="before")
    @classmethod
    def _validate_services_involved(cls, value: Any) -> list[str]:
        return _clean_string_list(value, "services_involved")

    @model_validator(mode="after")
    def _ensure_unique_evidence_ids(self) -> IncidentInput:
        seen: set[str] = set()
        for record in self.evidence:
            if record.id in seen:
                raise ValueError(f"Duplicate evidence id found in incident: '{record.id}'")
            seen.add(record.id)
        return self


class GroundTruthRecord(BaseModel):
    """Evaluator-only ground-truth record kept strictly isolated from LLM inputs."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    root_cause: str
    critical_evidence_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)
    expected_abstain: bool = False
    category: str | None = None
    notes: str | None = None

    @field_validator("incident_id", mode="before")
    @classmethod
    def _validate_incident_id(cls, value: Any) -> str:
        return _require_non_empty_str(value, "incident_id")

    @field_validator("root_cause", mode="before")
    @classmethod
    def _validate_root_cause(cls, value: Any) -> str:
        return _require_non_empty_str(value, "root_cause")

    @field_validator(
        "critical_evidence_ids",
        "supporting_evidence_ids",
        "contradictory_evidence_ids",
        mode="before",
    )
    @classmethod
    def _validate_id_lists(cls, value: Any, info: Any) -> list[str]:
        return _clean_string_list(value, info.field_name)

    @field_validator("category", "notes", mode="before")
    @classmethod
    def _validate_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Optional text field must be a string")
        cleaned = value.strip()
        return cleaned if cleaned else None


class ValidationIssue(BaseModel):
    """Structured diagnostic describing a single ingestion or validation error/warning."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["error", "warning"] = "error"
    issue_type: str
    field: str | None = None
    record_index: int | None = None
    evidence_id: str | None = None
    message: str


class RejectedRecord(BaseModel):
    """Preserves an invalid raw evidence row alongside the exact rejection reasons."""

    model_config = ConfigDict(extra="forbid")

    record_index: int
    evidence_id: str | None = None
    raw_record: dict[str, Any]
    reasons: list[str]


class IngestionResult(BaseModel):
    """Complete validation outcome so bad rows are reported instead of silently dropped."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    source_path: str | None = None
    source_format: Literal["json", "csv", "dict"]
    incident: IncidentInput | None = None
    valid_records: list[EvidenceRecord] = Field(default_factory=list)
    rejected_records: list[RejectedRecord] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    total_records: int = 0
    valid_count: int = 0
    rejected_count: int = 0
    issue_count: int = 0
