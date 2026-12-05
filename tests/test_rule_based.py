"""Unit tests for Phase 4 shared diagnosis schemas and Baseline A rule-based investigator."""

from __future__ import annotations

from pydantic import ValidationError
import pytest

from src.data_gen.synthetic_generator import load_synthetic_incidents
from src.ingestion.schemas import EventType, EvidenceRecord, IncidentInput
from src.investigator.rule_based import SYSTEM_CONFIG_NAME, investigate_with_rules
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)
from src.reconstruction.timeline import reconstruct_timeline


def _timeline_from_events(
    incident_id: str,
    events: list[tuple[str, str, str, EventType, str]],
) -> tuple[IncidentInput, set[str]]:
    records = [
        EvidenceRecord.model_validate(
            {
                "id": ev_id,
                "timestamp": ts,
                "service": svc,
                "event_type": ev_type.value,
                "description": desc,
            }
        )
        for ev_id, ts, svc, ev_type, desc in events
    ]
    incident = IncidentInput(
        incident_id=incident_id,
        description=f"Test incident {incident_id}",
        services_involved=sorted({svc for _, _, svc, _, _ in events}),
        evidence=records,
    )
    return incident, {r.id for r in records}


def test_diagnosis_schema_rejects_extra_fields_and_negative_score() -> None:
    """Shared DiagnosisResult and CandidateCause enforce strict Pydantic validation."""
    with pytest.raises(ValidationError):
        CandidateCause(
            cause=RootCauseCategory.CPU_SATURATION,
            score=-1.0,
            supporting_evidence_ids=["E001"],
            rationale="Negative score should fail",
        )

    with pytest.raises(ValidationError):
        DiagnosisResult(
            incident_id="INC-X",
            system_config=SYSTEM_CONFIG_NAME,
            incident_summary="Summary",
            candidate_causes=[],
            selected_root_cause=RootCauseCategory.UNKNOWN,
            explanation="No rules matched",
            uncertainty="High uncertainty",
            extra_unexpected_field="nope",
        )


@pytest.mark.parametrize(
    ("incident_id", "events", "expected_cause"),
    [
        (
            "INC-RB-DB",
            [
                ("E001", "2026-02-01T10:00:00Z", "config", EventType.CONFIG_CHANGE, "Connection pool max_size reduced from 60 to 3"),
                ("E002", "2026-02-01T10:00:20Z", "db", EventType.LOG, "Connection acquisition timeout; pool exhausted"),
                ("E003", "2026-02-01T10:00:45Z", "api", EventType.ALERT, "HTTP 500 error spike on checkout"),
            ],
            RootCauseCategory.DATABASE_POOL_MISCONFIGURATION,
        ),
        (
            "INC-RB-MEM",
            [
                ("E001", "2026-02-01T11:00:00Z", "worker", EventType.METRIC, "RSS memory usage climbed to 2048MiB limit"),
                ("E002", "2026-02-01T11:00:25Z", "worker", EventType.LOG, "Kernel OOM killer terminated worker (exit code 137)"),
            ],
            RootCauseCategory.MEMORY_EXHAUSTION,
        ),
        (
            "INC-RB-DISK",
            [
                ("E001", "2026-02-01T12:00:00Z", "storage", EventType.METRIC, "Disk usage on /data reached 100.0% used"),
                ("E002", "2026-02-01T12:00:15Z", "db", EventType.LOG, "Write failed with No space left on device (ENOSPC)"),
            ],
            RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
        ),
        (
            "INC-RB-AUTH",
            [
                ("E001", "2026-02-01T13:00:00Z", "iam", EventType.CONFIG_CHANGE, "Rotated JWT signing key without updating JWKS"),
                ("E002", "2026-02-01T13:00:10Z", "gateway", EventType.LOG, "Signature verification failed returning 401 Unauthorized"),
            ],
            RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION,
        ),
    ],
)
def test_rule_based_diagnoses_distinct_categories_and_cites_real_ids(
    incident_id: str,
    events: list[tuple[str, str, str, EventType, str]],
    expected_cause: RootCauseCategory,
) -> None:
    """Baseline A selects expected categories and cites only IDs present in the timeline."""
    incident, valid_ids = _timeline_from_events(incident_id, events)
    timeline = reconstruct_timeline(incident)

    result = investigate_with_rules(timeline)
    assert isinstance(result, DiagnosisResult)
    assert result.system_config == SYSTEM_CONFIG_NAME
    assert result.selected_root_cause == expected_cause
    assert len(result.supporting_evidence_ids) >= 1
    assert set(result.supporting_evidence_ids).issubset(valid_ids)
    for cand in result.candidate_causes:
        assert set(cand.supporting_evidence_ids).issubset(valid_ids)
    assert result.processing_time_ms >= 0.0


def test_rule_based_deterministic_repeatability() -> None:
    """Running Baseline A twice on the same timeline produces identical output except timing."""
    incident, _ = _timeline_from_events(
        "INC-REPEAT",
        [
            ("E001", "2026-02-01T10:00:00Z", "redis", EventType.LOG, "Redis FLUSHALL executed; 500000 keys purged"),
            ("E002", "2026-02-01T10:00:20Z", "api", EventType.METRIC, "Cache hit ratio dropped from 95% to 2%"),
        ],
    )
    timeline = reconstruct_timeline(incident)

    first = investigate_with_rules(timeline).model_dump(exclude={"processing_time_ms"})
    second = investigate_with_rules(timeline).model_dump(exclude={"processing_time_ms"})
    assert first == second


def test_rule_based_generic_symptoms_only_returns_unknown() -> None:
    """Generic symptom telemetry without root-cause signals returns UNKNOWN cleanly."""
    incident, _ = _timeline_from_events(
        "INC-GENERIC",
        [
            ("E001", "2026-02-01T10:00:00Z", "api", EventType.METRIC, "P99 request latency increased from 100ms to 3200ms"),
            ("E002", "2026-02-01T10:00:20Z", "api", EventType.ALERT, "HTTP 500 error rate exceeded 15%"),
            ("E003", "2026-02-01T10:00:40Z", "api", EventType.HEALTH_CHECK, "Readiness check returned HTTP 503"),
        ],
    )
    timeline = reconstruct_timeline(incident)

    result = investigate_with_rules(timeline)
    assert result.selected_root_cause == RootCauseCategory.UNKNOWN
    assert result.supporting_evidence_ids == []
    assert result.abstained is False
    assert "uncertainty" in result.uncertainty.lower()


def test_rule_based_empty_timeline_handled_gracefully() -> None:
    """Empty timelines return a valid UNKNOWN DiagnosisResult without crashing."""
    empty_timeline = reconstruct_timeline([], incident_id="INC-EMPTY")
    result = investigate_with_rules(empty_timeline)
    assert result.selected_root_cause == RootCauseCategory.UNKNOWN
    assert result.candidate_causes == []
    assert result.supporting_evidence_ids == []


def test_rule_based_multi_signal_timeline_ranks_competing_candidates() -> None:
    """Competing anomalies surface in candidate_causes rather than being silently ignored."""
    incident, valid_ids = _timeline_from_events(
        "INC-MULTI",
        [
            ("E001", "2026-02-01T10:00:00Z", "config", EventType.CONFIG_CHANGE, "Updated connection pool max_size to 4"),
            ("E002", "2026-02-01T10:00:15Z", "db", EventType.LOG, "Connection acquisition timeout; pool exhausted"),
            ("E003", "2026-02-01T10:00:30Z", "worker", EventType.METRIC, "CPU utilization at 99.5% with CFS CPU throttling"),
        ],
    )
    timeline = reconstruct_timeline(incident)

    result = investigate_with_rules(timeline)
    causes = [cand.cause for cand in result.candidate_causes]
    assert RootCauseCategory.DATABASE_POOL_MISCONFIGURATION in causes
    assert RootCauseCategory.CPU_SATURATION in causes
    assert len(result.candidate_causes) >= 2
    assert result.candidate_causes[0].score >= result.candidate_causes[1].score
    assert set(result.supporting_evidence_ids).issubset(valid_ids)


def test_rule_based_smoke_run_across_all_30_synthetic_incidents() -> None:
    """All 30 synthetic incidents run cleanly through Baseline A with valid cited IDs."""
    incidents = load_synthetic_incidents()
    assert len(incidents) == 30

    for incident in incidents:
        timeline = reconstruct_timeline(incident)
        result = investigate_with_rules(timeline)
        valid_ids = {entry.id for entry in timeline.entries}

        assert isinstance(result, DiagnosisResult)
        assert result.incident_id == incident.incident_id
        assert result.system_config == SYSTEM_CONFIG_NAME
        assert set(result.supporting_evidence_ids).issubset(valid_ids)
        for cand in result.candidate_causes:
            assert set(cand.supporting_evidence_ids).issubset(valid_ids)
