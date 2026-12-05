"""Unit tests for Phase 6 deterministic evidence verification, contradiction checks, and System C."""

from __future__ import annotations

import json

from src.ingestion.parser import load_incident_file
from src.ingestion.schemas import EventType, EvidenceRecord, IncidentInput
from src.investigator.llm_client import OllamaInvestigatorConfig
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)
from src.reconstruction.timeline import reconstruct_timeline
from src.verification.contradiction_checker import check_contradictions
from src.verification.evidence_checker import (
    EvidenceClassification,
    check_evidence,
)
from src.verification.verifier import SYSTEM_C_CONFIG_NAME, run_system_c, verify_diagnosis


def _db_incident_timeline():
    records = [
        EvidenceRecord.model_validate(
            {
                "id": "E001",
                "timestamp": "2026-01-16T01:40:01Z",
                "service": "catalog-sync",
                "event_type": EventType.LOG.value,
                "description": "Scheduled hourly product index delta sync completed in 1.4s.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E002",
                "timestamp": "2026-01-16T01:40:30Z",
                "service": "deployment",
                "event_type": EventType.CONFIG_CHANGE.value,
                "description": "Updated DB_POOL_MAX_SIZE from 80 to 4 in checkout-api release v4.11.2.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E003",
                "timestamp": "2026-01-16T01:40:50Z",
                "service": "postgres-primary",
                "event_type": EventType.LOG.value,
                "description": "Connection acquisition wait timed out after 5000ms; active pool connections 4/4.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E004",
                "timestamp": "2026-01-16T01:41:06Z",
                "service": "checkout-api",
                "event_type": EventType.METRIC.value,
                "description": "P99 HTTP request latency rose from 110ms to 4920ms on /v1/checkout.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E005",
                "timestamp": "2026-01-16T01:41:23Z",
                "service": "checkout-api",
                "event_type": EventType.ALERT.value,
                "description": "HTTP 500 error rate reached 21.4% across checkout-api pods.",
            }
        ),
    ]
    return reconstruct_timeline(
        IncidentInput(
            incident_id="INC-VER-001",
            description="Checkout API errors after pool configuration deploy.",
            services_involved=["catalog-sync", "deployment", "postgres-primary", "checkout-api"],
            evidence=records,
        )
    )


def _make_diagnosis(
    *,
    incident_id: str = "INC-VER-001",
    cause: RootCauseCategory = RootCauseCategory.DATABASE_POOL_MISCONFIGURATION,
    supporting_ids: list[str] | None = None,
    contradictory_ids: list[str] | None = None,
    cand_score: float = 8.0,
    cand_ids: list[str] | None = None,
) -> DiagnosisResult:
    supp = supporting_ids if supporting_ids is not None else ["E002", "E003"]
    return DiagnosisResult(
        incident_id=incident_id,
        system_config="baseline_b_llm",
        incident_summary="Checkout API failed after DB pool size reduction.",
        candidate_causes=[
            CandidateCause(
                cause=cause,
                score=cand_score,
                supporting_evidence_ids=cand_ids if cand_ids is not None else supp,
                rationale="Candidate rationale.",
            )
        ],
        selected_root_cause=cause,
        supporting_evidence_ids=supp,
        contradictory_evidence_ids=contradictory_ids or [],
        missing_evidence=[],
        explanation="Deterministic test diagnosis.",
        uncertainty="Test uncertainty.",
        suggested_next_steps=["Verify DB_POOL_MAX_SIZE."],
    )


def test_well_supported_diagnosis_passes_verification() -> None:
    """Valid direct + supporting citations in chronological order pass deterministic verification."""
    timeline = _db_incident_timeline()
    diagnosis = _make_diagnosis(supporting_ids=["E002", "E003"])

    report = verify_diagnosis(diagnosis, timeline)
    assert report.verification_passed is True
    assert report.overall_support_score == 1.0
    assert report.evidence_check.has_direct_support is True
    assert report.evidence_check.has_invalid_references is False
    assert report.evidence_check.has_temporal_inconsistency is False
    assert report.evidence_check.has_unsupported_causal_claim is False
    assert set(report.evidence_check.direct_evidence_ids) == {"E002", "E003"}
    assert report.contradiction_check.has_contradictions is False
    assert report.summary_flags == []


def test_fabricated_evidence_ids_caught_everywhere() -> None:
    """Non-existent IDs in supporting, contradictory, or candidate lists are flagged."""
    timeline = _db_incident_timeline()
    diagnosis = _make_diagnosis(
        supporting_ids=["E002", "E999"],
        contradictory_ids=["E888"],
        cand_ids=["E002", "E777"],
    )

    ev_res = check_evidence(diagnosis, timeline)
    assert ev_res.has_invalid_references is True
    assert set(ev_res.invalid_cited_ids) == {"E999", "E888", "E777"}
    assert ev_res.valid_cited_ids == ["E002"]
    assert any(
        a.evidence_id == "E999" and a.classification == EvidenceClassification.INVALID_REFERENCE
        for a in ev_res.assessments
    )

    report = verify_diagnosis(diagnosis, timeline)
    assert report.verification_passed is False
    assert "invalid_evidence_references" in report.summary_flags
    assert report.overall_support_score < 0.7


def test_generic_symptoms_only_classified_correlation_only_and_unsupported() -> None:
    """Citing only HTTP 500 and latency as proof of a root cause fails causal verification."""
    timeline = _db_incident_timeline()
    diagnosis = _make_diagnosis(supporting_ids=["E004", "E005"])

    ev_res = check_evidence(diagnosis, timeline)
    assert ev_res.has_direct_support is False
    assert ev_res.has_unsupported_causal_claim is True
    assert set(ev_res.correlation_only_ids) == {"E004", "E005"}
    assert "E002" in ev_res.uncited_relevant_ids
    assert "E003" in ev_res.uncited_relevant_ids
    assert ev_res.evidence_support_score <= 0.4

    report = verify_diagnosis(diagnosis, timeline)
    assert report.verification_passed is False
    assert "missing_direct_support" in report.summary_flags
    assert "unsupported_causal_claim" in report.summary_flags


def test_temporal_inversion_flagged_when_cause_occurs_after_symptom() -> None:
    """Claiming an event that occurred strictly after cited symptoms caused them is flagged."""
    records = [
        EvidenceRecord.model_validate(
            {
                "id": "E001",
                "timestamp": "2026-01-16T01:40:00Z",
                "service": "checkout-api",
                "event_type": EventType.ALERT.value,
                "description": "HTTP 500 error rate spiked to 25%.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E002",
                "timestamp": "2026-01-16T01:42:00Z",
                "service": "postgres-primary",
                "event_type": EventType.LOG.value,
                "description": "Connection acquisition timeout; database pool exhausted.",
            }
        ),
    ]
    timeline = reconstruct_timeline(
        IncidentInput(
            incident_id="INC-INV",
            description="Inverted cause and symptom",
            services_involved=["checkout-api", "postgres-primary"],
            evidence=records,
        )
    )
    diagnosis = _make_diagnosis(incident_id="INC-INV", supporting_ids=["E001", "E002"])

    report = verify_diagnosis(diagnosis, timeline)
    assert report.evidence_check.has_temporal_inconsistency is True
    assert "temporal_inconsistency" in report.summary_flags
    assert "120.0s AFTER" in report.evidence_check.temporal_issues[0]
    assert report.verification_passed is False


def test_contradiction_checker_distinguishes_acknowledged_unacknowledged_and_benign() -> None:
    """Healthy DB evidence is flagged while unrelated benign services are ignored."""
    records = [
        EvidenceRecord.model_validate(
            {
                "id": "E001",
                "timestamp": "2026-01-16T01:40:00Z",
                "service": "static-cdn",
                "event_type": EventType.HEALTH_CHECK.value,
                "description": "Edge asset CDN health check passed with 200 OK.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E002",
                "timestamp": "2026-01-16T01:40:20Z",
                "service": "deployment",
                "event_type": EventType.CONFIG_CHANGE.value,
                "description": "Updated DB_POOL_MAX_SIZE from 80 to 4.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E003",
                "timestamp": "2026-01-16T01:40:40Z",
                "service": "postgres-primary",
                "event_type": EventType.LOG.value,
                "description": "Database pool exhausted after 5000ms wait.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E004",
                "timestamp": "2026-01-16T01:40:55Z",
                "service": "postgres-primary",
                "event_type": EventType.HEALTH_CHECK.value,
                "description": "Database pool healthy and connections succeeding with 0 errors during window.",
            }
        ),
    ]
    timeline = reconstruct_timeline(
        IncidentInput(
            incident_id="INC-CONTRA",
            description="DB errors with conflicting healthy report",
            services_involved=["static-cdn", "deployment", "postgres-primary"],
            evidence=records,
        )
    )

    # Case 1: Investigator ignores E004 contradiction
    unack_diag = _make_diagnosis(
        incident_id="INC-CONTRA",
        supporting_ids=["E002", "E003"],
        contradictory_ids=[],
    )
    unack_report = verify_diagnosis(unack_diag, timeline)
    assert unack_report.contradiction_check.detected_contradiction_ids == ["E004"]
    assert unack_report.contradiction_check.unacknowledged_contradiction_ids == ["E004"]
    assert unack_report.contradiction_check.acknowledged_contradiction_ids == []
    assert "E001" not in unack_report.contradiction_check.detected_contradiction_ids
    assert "unacknowledged_contradictions" in unack_report.summary_flags
    assert unack_report.verification_passed is False

    # Case 2: Investigator explicitly acknowledges E004 contradiction
    ack_diag = _make_diagnosis(
        incident_id="INC-CONTRA",
        supporting_ids=["E002", "E003"],
        contradictory_ids=["E004"],
    )
    ack_res = check_contradictions(ack_diag, timeline)
    assert ack_res.acknowledged_contradiction_ids == ["E004"]
    assert ack_res.unacknowledged_contradiction_ids == []


def test_phase5_inc001_regression_caught_deterministically() -> None:
    """Reproduces the real Phase 5 INC-001 LLM failure and verifies the checker catches it."""
    res = load_incident_file("data/synthetic/incidents/INC-001.json", strict=True)
    assert res.incident is not None
    timeline = reconstruct_timeline(res.incident)

    # Exact failure pattern observed from qwen2.5:3b in Phase 5:
    # misclassified as deployment_regression, score=0.0, cited only E002, missed E003.
    flawed_diagnosis = _make_diagnosis(
        incident_id="INC-001",
        cause=RootCauseCategory.DEPLOYMENT_REGRESSION,
        supporting_ids=["E002"],
        cand_score=0.0,
        cand_ids=["E002"],
    )

    report = verify_diagnosis(flawed_diagnosis, timeline)
    assert report.verification_passed is False
    assert report.evidence_check.has_direct_support is False
    assert report.evidence_check.has_unsupported_causal_claim is True
    assert "E003" in report.evidence_check.uncited_relevant_ids
    assert "missing_direct_support" in report.summary_flags
    assert "internal_score_contradiction" in report.summary_flags
    assert report.overall_support_score <= 0.25


def test_run_system_c_end_to_end_with_mocked_llm() -> None:
    """System C chains Retrieval -> LLM -> Verification cleanly with system_config set."""
    res = load_incident_file("data/synthetic/incidents/INC-001.json", strict=True)
    assert res.incident is not None
    timeline = reconstruct_timeline(res.incident)

    class _FakeClient:
        def chat(self, **kwargs):
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "incident_summary": "DB pool size changed to 4 causing pool exhaustion.",
                            "candidate_causes": [
                                {
                                    "cause": "database_pool_misconfiguration",
                                    "score": 9.0,
                                    "supporting_evidence_ids": ["E002", "E003"],
                                    "rationale": "E002 lowered DB_POOL_MAX_SIZE and E003 exhausted pool.",
                                }
                            ],
                            "selected_root_cause": "database_pool_misconfiguration",
                            "supporting_evidence_ids": ["E002", "E003"],
                            "contradictory_evidence_ids": [],
                            "missing_evidence": [],
                            "explanation": "E002 reduced pool max size to 4 causing E003 timeouts.",
                            "uncertainty": "Moderate.",
                            "suggested_next_steps": ["Restore DB_POOL_MAX_SIZE to 80."],
                        }
                    )
                },
                "prompt_eval_count": 500,
                "eval_count": 150,
            }

    sys_c = run_system_c(
        timeline,
        incident_description=res.incident.description,
        top_k=4,
        llm_config=OllamaInvestigatorConfig(model="qwen2.5:3b"),
        client=_FakeClient(),
    )
    assert sys_c.diagnosis.system_config == SYSTEM_C_CONFIG_NAME
    assert len(sys_c.retrieval.items) == 4
    assert sys_c.verification.verification_passed is True
    assert sys_c.verification.overall_support_score == 1.0
