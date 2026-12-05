"""Unit tests for Phase 6 hybrid keyword and TF-IDF evidence retrieval."""

from __future__ import annotations

import json
import pytest

from src.ingestion.schemas import EventType, EvidenceRecord, IncidentInput
from src.investigator.llm_client import OllamaInvestigatorConfig, investigate_with_llm
from src.investigator.prompts import build_investigation_prompt
from src.investigator.schemas import RootCauseCategory
from src.reconstruction.timeline import reconstruct_timeline
from src.retrieval.retriever import retrieve_evidence


def _sample_incident_timeline():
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
                "description": "Updated DB_POOL_MAX_SIZE from 80 to 4 in checkout-api release.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E003",
                "timestamp": "2026-01-16T01:40:50Z",
                "service": "postgres-primary",
                "event_type": EventType.LOG.value,
                "description": "Connection acquisition timeout after 5000ms; database pool exhausted.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E004",
                "timestamp": "2026-01-16T01:41:10Z",
                "service": "checkout-api",
                "event_type": EventType.ALERT.value,
                "description": "HTTP 500 error rate spiked across checkout-api endpoints.",
            }
        ),
    ]
    incident = IncidentInput(
        incident_id="INC-RET-001",
        description="Checkout API database pool exhaustion and HTTP 500 errors after deploy",
        services_involved=["catalog-sync", "deployment", "postgres-primary", "checkout-api"],
        evidence=records,
    )
    return incident, reconstruct_timeline(incident)


def test_retrieval_ranks_relevant_records_and_respects_top_k() -> None:
    """Hybrid keyword + TF-IDF retriever ranks relevant DB pool events above background logs."""
    incident, timeline = _sample_incident_timeline()

    res = retrieve_evidence(
        timeline,
        incident_description=incident.description,
        top_k=2,
    )

    assert res.incident_id == "INC-RET-001"
    assert res.total_timeline_events == 4
    assert res.top_k_requested == 2
    assert len(res.items) == 2
    assert [item.rank for item in res.items] == [1, 2]
    top_ids = {item.entry.id for item in res.items}
    assert "E001" not in top_ids
    assert res.items[0].combined_score >= res.items[1].combined_score > 0.0
    assert len(res.items[0].matched_terms) >= 1


def test_retrieval_deterministic_tie_breaking_and_chronological_conversion() -> None:
    """Identical scores break ties deterministically and export chronologically."""
    records = [
        EvidenceRecord.model_validate(
            {
                "id": "E002",
                "timestamp": "2026-01-16T01:40:10Z",
                "service": "worker",
                "event_type": EventType.LOG.value,
                "description": "Worker timeout waiting for lock",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E001",
                "timestamp": "2026-01-16T01:40:00Z",
                "service": "worker",
                "event_type": EventType.LOG.value,
                "description": "Worker timeout waiting for lock",
            }
        ),
    ]
    timeline = reconstruct_timeline(records, incident_id="INC-TIE")
    first = retrieve_evidence(timeline, query="worker timeout")
    second = retrieve_evidence(timeline, query="worker timeout")

    assert [i.entry.id for i in first.items] == [i.entry.id for i in second.items]
    assert first.items[0].entry.id == "E001"

    chronological = first.to_timeline_entries(chronological=True)
    assert [e.id for e in chronological] == ["E001", "E002"]


def test_retrieval_handles_edge_cases_gracefully() -> None:
    """Empty timeline, single event, empty query, stopword-only query, and zero overlap never crash."""
    empty_tl = reconstruct_timeline([], incident_id="INC-EMPTY")
    empty_res = retrieve_evidence(empty_tl, query="database error")
    assert empty_res.items == []
    assert empty_res.warnings

    single_tl = reconstruct_timeline(
        [
            EvidenceRecord.model_validate(
                {
                    "id": "E001",
                    "timestamp": "2026-01-16T01:40:00Z",
                    "service": "api",
                    "event_type": EventType.LOG.value,
                    "description": "the and or",
                }
            )
        ],
        incident_id="INC-ONE",
    )
    stopword_res = retrieve_evidence(single_tl, query="the and of")
    assert len(stopword_res.items) == 1
    assert stopword_res.items[0].tfidf_score == 0.0
    assert stopword_res.items[0].keyword_score == 0.0

    _, timeline = _sample_incident_timeline()
    blank_res = retrieve_evidence(timeline, query="   ")
    assert len(blank_res.items) == 4
    assert all(item.combined_score == 0.0 for item in blank_res.items)

    no_overlap = retrieve_evidence(timeline, query="quantum_flux_capacitor")
    assert len(no_overlap.items) == 4
    assert all(item.combined_score == 0.0 for item in no_overlap.items)
    assert any("No lexical or TF-IDF overlap" in w for w in no_overlap.warnings)

    zero_k = retrieve_evidence(timeline, query="database", top_k=0)
    assert zero_k.items == []

    with pytest.raises(ValueError):
        retrieve_evidence(timeline, query="database", top_k=-1)


def test_retrieved_entries_integrate_into_prompt_and_baseline_b() -> None:
    """Retrieved subset plugs straight into build_investigation_prompt and investigate_with_llm."""
    incident, timeline = _sample_incident_timeline()
    retrieval = retrieve_evidence(
        timeline,
        incident_description=incident.description,
        top_k=2,
    )
    entries = retrieval.to_timeline_entries(chronological=True)

    prompt = build_investigation_prompt(
        timeline,
        retrieved_entries=entries,
        incident_description=incident.description,
    )
    assert "Evidence items shown: 2 (of 4 unique timeline events)" in prompt

    class _FakeClient:
        def chat(self, **kwargs):
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "incident_summary": "DB pool exhausted after max_size change.",
                            "candidate_causes": [
                                {
                                    "cause": "database_pool_misconfiguration",
                                    "score": 8.5,
                                    "supporting_evidence_ids": [e.id for e in entries],
                                    "rationale": "Retrieved pool signals confirm pool exhaustion.",
                                }
                            ],
                            "selected_root_cause": "database_pool_misconfiguration",
                            "supporting_evidence_ids": [e.id for e in entries],
                            "contradictory_evidence_ids": [],
                            "missing_evidence": [],
                            "explanation": f"Grounded in retrieved IDs {[e.id for e in entries]}.",
                            "uncertainty": "Moderate.",
                            "suggested_next_steps": ["Restore DB_POOL_MAX_SIZE."],
                        }
                    )
                },
                "prompt_eval_count": 300,
                "eval_count": 100,
            }

    diagnosis = investigate_with_llm(
        timeline,
        retrieved_entries=entries,
        incident_description=incident.description,
        config=OllamaInvestigatorConfig(model="qwen2.5:3b"),
        client=_FakeClient(),
    )
    assert diagnosis.selected_root_cause == RootCauseCategory.DATABASE_POOL_MISCONFIGURATION
    assert diagnosis.metadata["input_evidence_count"] == 2
