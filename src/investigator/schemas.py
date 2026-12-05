"""Shared root-cause taxonomy and strict Pydantic output schemas for all RCA configurations."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RootCauseCategory(str, Enum):
    """Canonical root-cause taxonomy shared across Baseline A, Baseline B, System C, and System D."""

    DATABASE_POOL_MISCONFIGURATION = "database_pool_misconfiguration"
    MEMORY_EXHAUSTION = "memory_exhaustion"
    CPU_SATURATION = "cpu_saturation"
    NETWORK_CONNECTIVITY_FAILURE = "network_connectivity_failure"
    DEPLOYMENT_REGRESSION = "deployment_regression"
    CACHE_FAILURE = "cache_failure"
    DISK_CAPACITY_EXHAUSTION = "disk_capacity_exhaustion"
    SERVICE_DEPENDENCY_TIMEOUT = "service_dependency_timeout"
    AUTH_PERMISSION_MISCONFIGURATION = "auth_permission_misconfiguration"
    QUEUE_BACKLOG = "queue_backlog"
    UNKNOWN = "unknown"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


_NON_EVIDENCE_ID_SENTINELS = frozenset(
    {
        "none",
        "null",
        "nil",
        "n/a",
        "na",
        "no contradictions",
        "none detected",
        "(none)",
        "unknown",
        "-",
    }
)


def _dedupe_clean_ids(values: Any) -> list[str]:
    """Strip whitespace, drop non-ID sentinels (e.g. 'None'), and deduplicate preserving order."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("Evidence ID list must be a list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise ValueError("Evidence ID must be a string")
        token = item.strip()
        if not token or token.lower() in _NON_EVIDENCE_ID_SENTINELS:
            continue
        if token not in seen:
            seen.add(token)
            cleaned.append(token)
    return cleaned


def _dedupe_clean_strings(values: Any) -> list[str]:
    """Strip whitespace and deduplicate non-empty string lists while preserving order."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("Expected a list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise ValueError("List items must be strings")
        token = item.strip()
        if token and token not in seen:
            seen.add(token)
            cleaned.append(token)
    return cleaned


class CandidateCause(BaseModel):
    """Ranked candidate root cause with a heuristic score (NOT a calibrated probability)."""

    model_config = ConfigDict(extra="forbid")

    cause: RootCauseCategory
    score: float = Field(
        ge=0.0,
        description="Unbounded heuristic rule/ranking weight; NOT a calibrated probability.",
    )
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    rationale: str

    @field_validator("cause", mode="before")
    @classmethod
    def _normalize_cause(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("supporting_evidence_ids", mode="before")
    @classmethod
    def _clean_ids(cls, value: Any) -> list[str]:
        return _dedupe_clean_ids(value)

    @field_validator("rationale", mode="before")
    @classmethod
    def _require_rationale(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("rationale must be a non-empty string")
        return value.strip()


class DiagnosisResult(BaseModel):
    """Canonical structured RCA report returned by rule-based and LLM investigators."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    system_config: str
    incident_summary: str
    candidate_causes: list[CandidateCause] = Field(default_factory=list)
    selected_root_cause: RootCauseCategory
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    explanation: str
    uncertainty: str
    suggested_next_steps: list[str] = Field(default_factory=list)
    abstained: bool = False
    processing_time_ms: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("incident_id", "system_config", "incident_summary", "explanation", "uncertainty", mode="before")
    @classmethod
    def _require_non_empty_text(cls, value: Any, info: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return value.strip()

    @field_validator("selected_root_cause", mode="before")
    @classmethod
    def _normalize_selected_cause(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("supporting_evidence_ids", "contradictory_evidence_ids", mode="before")
    @classmethod
    def _clean_evidence_lists(cls, value: Any) -> list[str]:
        return _dedupe_clean_ids(value)

    @field_validator("missing_evidence", "suggested_next_steps", mode="before")
    @classmethod
    def _clean_text_lists(cls, value: Any) -> list[str]:
        return _dedupe_clean_strings(value)
