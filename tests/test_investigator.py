"""Unit tests for Phase 5 versioned prompts and local Ollama LLM investigator."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import ollama
import pytest

from src.ingestion.schemas import GROUND_TRUTH_FORBIDDEN_FIELDS, EventType, EvidenceRecord, IncidentInput
from src.investigator.llm_client import (
    LLMEmptyResponseError,
    LLMMalformedJSONError,
    LLMSchemaValidationError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaInvestigatorConfig,
    investigate_with_llm,
)
from src.investigator.prompts import (
    PROMPT_VERSION,
    build_investigation_prompt,
    build_system_prompt,
)
from src.investigator.schemas import DiagnosisResult, RootCauseCategory
from src.reconstruction.timeline import reconstruct_timeline


def _sample_timeline():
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
                "event_type": EventType.ALERT.value,
                "description": "HTTP 500 error rate reached 21.4% across checkout-api pods.",
            }
        ),
    ]
    incident = IncidentInput(
        incident_id="INC-LLM-TEST",
        description="Checkout API failing with HTTP 500s after deploy.",
        services_involved=["catalog-sync", "deployment", "postgres-primary", "checkout-api"],
        evidence=records,
    )
    return reconstruct_timeline(incident)


def _valid_llm_json_payload() -> dict[str, Any]:
    return {
        "incident_summary": "Checkout API experienced HTTP 500s after DB_POOL_MAX_SIZE was lowered to 4.",
        "candidate_causes": [
            {
                "cause": "database_pool_misconfiguration",
                "score": 9.0,
                "supporting_evidence_ids": ["E002", "E003"],
                "rationale": "Pool size reduced to 4 in E002 followed by pool exhaustion in E003.",
            }
        ],
        "selected_root_cause": "database_pool_misconfiguration",
        "supporting_evidence_ids": ["E002", "E003", "E004"],
        "contradictory_evidence_ids": [],
        "missing_evidence": [],
        "explanation": "E002 reduced DB_POOL_MAX_SIZE to 4, causing pool timeouts in E003 and 500s in E004.",
        "uncertainty": "Moderate confidence pending rollback verification.",
        "suggested_next_steps": ["Restore DB_POOL_MAX_SIZE to 80 and monitor pool wait time."],
    }


class _FakeOllamaClient:
    """Deterministic fake client mimicking ollama.Client.chat."""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_prompts_include_evidence_subset_and_exclude_ground_truth() -> None:
    """Prompt builder includes evidence details, supports retrieved subset, and never leaks GT."""
    timeline = _sample_timeline()
    timeline.entries[1].metadata["root_cause"] = "leaked_secret_cause"
    subset = [timeline.entries[1], timeline.entries[2]]

    sys_prompt = build_system_prompt()
    user_prompt = build_investigation_prompt(
        timeline,
        retrieved_entries=subset,
        incident_description="Checkout errors post deployment",
    )

    assert "database_pool_misconfiguration" in sys_prompt
    assert "insufficient_evidence" in sys_prompt
    assert "[E002]" in user_prompt
    assert "[E003]" in user_prompt
    assert "[E001]" not in user_prompt
    assert "[E004]" not in user_prompt
    assert "Evidence items shown: 2 (of 4 unique timeline events)" in user_prompt
    assert "leaked_secret_cause" not in user_prompt

    gt_only_keys = GROUND_TRUTH_FORBIDDEN_FIELDS - {
        "supporting_evidence_ids",
        "contradictory_evidence_ids",
    }
    for forbidden in gt_only_keys:
        assert f'"{forbidden}"' not in user_prompt
        assert f"'{forbidden}'" not in user_prompt


def test_investigate_with_llm_valid_mock_response_and_telemetry() -> None:
    """Valid mocked Ollama JSON maps into DiagnosisResult with latency and token metadata."""
    timeline = _sample_timeline()
    payload_str = json.dumps(_valid_llm_json_payload())
    fake_client = _FakeOllamaClient(
        outcomes=[
            {
                "message": {"content": payload_str},
                "prompt_eval_count": 412,
                "eval_count": 148,
            }
        ]
    )
    config = OllamaInvestigatorConfig(model="qwen2.5:3b", temperature=0.0, num_gpu=1)

    result = investigate_with_llm(timeline, config=config, client=fake_client)

    assert isinstance(result, DiagnosisResult)
    assert result.incident_id == "INC-LLM-TEST"
    assert result.system_config == "baseline_b_llm"
    assert result.selected_root_cause == RootCauseCategory.DATABASE_POOL_MISCONFIGURATION
    assert result.supporting_evidence_ids == ["E002", "E003", "E004"]
    assert result.abstained is False
    assert result.processing_time_ms >= 0.0
    assert result.metadata["model_name"] == "qwen2.5:3b"
    assert result.metadata["prompt_version"] == PROMPT_VERSION
    assert result.metadata["prompt_tokens"] == 412
    assert result.metadata["completion_tokens"] == 148
    assert result.metadata["input_evidence_count"] == 4
    assert result.metadata["attempts"] == 1
    assert fake_client.calls[0]["options"] == {"temperature": 0.0, "num_gpu": 1}


def test_investigate_with_llm_retries_once_on_malformed_json_then_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bounded retry recovers from a transient malformed JSON response."""
    timeline = _sample_timeline()
    fake_client = _FakeOllamaClient(
        outcomes=[
            {"message": {"content": "{broken json"}, "prompt_eval_count": 100, "eval_count": 5},
            {
                "message": {"content": f"```json\n{json.dumps(_valid_llm_json_payload())}\n```"},
                "prompt_eval_count": 410,
                "eval_count": 140,
            },
        ]
    )

    with caplog.at_level(logging.WARNING):
        result = investigate_with_llm(
            timeline,
            config=OllamaInvestigatorConfig(max_retries=1),
            client=fake_client,
        )

    assert result.selected_root_cause == RootCauseCategory.DATABASE_POOL_MISCONFIGURATION
    assert result.metadata["attempts"] == 2
    assert "llm_attempt_failed" in caplog.text


def test_investigate_with_llm_raises_explicit_errors_on_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed JSON, empty response, schema violations, timeouts, and connect errors never fake success."""
    timeline = _sample_timeline()
    no_retry = OllamaInvestigatorConfig(max_retries=0)

    # 1. Malformed JSON
    with pytest.raises(LLMMalformedJSONError):
        investigate_with_llm(
            timeline,
            config=no_retry,
            client=_FakeOllamaClient([{"message": {"content": "not json at all"}}]),
        )

    # 2. Empty response
    with pytest.raises(LLMEmptyResponseError):
        investigate_with_llm(
            timeline,
            config=no_retry,
            client=_FakeOllamaClient([{"message": {"content": "   "}}]),
        )

    # 3. Schema violation: invalid category + missing required field
    bad_schema = _valid_llm_json_payload()
    bad_schema["selected_root_cause"] = "cosmic_ray_bitflip"
    with pytest.raises(LLMSchemaValidationError):
        investigate_with_llm(
            timeline,
            config=no_retry,
            client=_FakeOllamaClient([{"message": {"content": json.dumps(bad_schema)}}]),
        )

    missing_field = _valid_llm_json_payload()
    del missing_field["explanation"]
    with pytest.raises(LLMSchemaValidationError):
        investigate_with_llm(
            timeline,
            config=no_retry,
            client=_FakeOllamaClient([{"message": {"content": json.dumps(missing_field)}}]),
        )

    # 4. Timeout error
    with pytest.raises(LLMTimeoutError):
        investigate_with_llm(
            timeline,
            config=no_retry,
            client=_FakeOllamaClient([httpx.ReadTimeout("timed out")]),
        )

    # 5. Connection/model unavailable via monkeypatched ollama.Client
    class _BrokenOllamaClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def chat(self, **kwargs: Any) -> Any:
            raise ollama.ResponseError("model 'missing:3b' not found", status_code=404)

    monkeypatch.setattr(ollama, "Client", _BrokenOllamaClient)
    with pytest.raises(LLMUnavailableError):
        investigate_with_llm(
            timeline,
            config=OllamaInvestigatorConfig(model="missing:3b", max_retries=1),
        )


def test_investigate_with_llm_handles_empty_retrieved_subset() -> None:
    """Zero retrieved evidence entries return explicit insufficient_evidence without calling LLM."""
    timeline = _sample_timeline()
    fake_client = _FakeOllamaClient(outcomes=[])

    result = investigate_with_llm(timeline, retrieved_entries=[], client=fake_client)
    assert result.selected_root_cause == RootCauseCategory.INSUFFICIENT_EVIDENCE
    assert result.abstained is True
    assert result.metadata["attempts"] == 0
    assert fake_client.calls == []


@pytest.mark.live_llm
def test_live_ollama_investigation_on_synthetic_incidents() -> None:
    """Live RTX 4050 Ollama smoke test on INC-001 and INC-004 (skipped in offline runs)."""
    from src.ingestion.parser import load_incident_file

    for inc_id in ("INC-001", "INC-004"):
        res = load_incident_file(f"data/synthetic/incidents/{inc_id}.json", strict=True)
        assert res.incident is not None
        timeline = reconstruct_timeline(res.incident)
        diagnosis = investigate_with_llm(
            timeline,
            config=OllamaInvestigatorConfig(model="qwen2.5:3b", temperature=0.0, timeout_seconds=60.0),
        )
        assert isinstance(diagnosis, DiagnosisResult)
        assert diagnosis.incident_id == inc_id
        assert len(diagnosis.supporting_evidence_ids) >= 1
        assert diagnosis.metadata["model_name"] == "qwen2.5:3b"
        assert diagnosis.metadata["prompt_version"] == PROMPT_VERSION
