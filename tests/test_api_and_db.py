"""Unit and integration tests for Phase 9 SQLite persistence, FastAPI endpoints, and UI import."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.data_gen.synthetic_generator import load_synthetic_incidents
from src.database.db import CausoraDatabase
from src.evaluation.metrics import aggregate_evaluation_results
from src.main import create_app


class _FakeLLMClient:
    """Deterministic offline mock mimicking ollama.Client.chat for API endpoint tests."""

    def __init__(self, *, mode: str = "generic_guess") -> None:
        self.mode = mode

    def chat(self, **kwargs):
        if self.mode == "unavailable":
            raise ConnectionError("Ollama daemon offline")
        if self.mode == "generic_guess":
            # Cites only generic alert/metric (E005) -> System D should abstain!
            payload = {
                "incident_summary": "API errors observed.",
                "candidate_causes": [
                    {
                        "cause": "deployment_regression",
                        "score": 4.0,
                        "supporting_evidence_ids": ["E005"],
                        "rationale": "HTTP 500 error spike.",
                    }
                ],
                "selected_root_cause": "deployment_regression",
                "supporting_evidence_ids": ["E005"],
                "contradictory_evidence_ids": ["None"],
                "missing_evidence": [],
                "explanation": "HTTP 500 error spike indicates regression.",
                "uncertainty": "Limited direct evidence.",
                "suggested_next_steps": ["Revert the deployment immediately."],
            }
        else:
            payload = {
                "incident_summary": "DB pool misconfigured.",
                "candidate_causes": [
                    {
                        "cause": "database_pool_misconfiguration",
                        "score": 9.0,
                        "supporting_evidence_ids": ["E002", "E003"],
                        "rationale": "Pool size reduced and pool exhausted.",
                    }
                ],
                "selected_root_cause": "database_pool_misconfiguration",
                "supporting_evidence_ids": ["E002", "E003"],
                "contradictory_evidence_ids": [],
                "missing_evidence": [],
                "explanation": "E002 reduced DB_POOL_MAX_SIZE leading to E003 timeouts.",
                "uncertainty": "Low.",
                "suggested_next_steps": ["Restore DB_POOL_MAX_SIZE."],
            }
        return {
            "message": {"content": json.dumps(payload)},
            "prompt_eval_count": 300,
            "eval_count": 110,
        }


def test_sqlite_database_crud_and_overview_stats(tmp_path: Path) -> None:
    """CausoraDatabase persists incidents, investigations, evaluation runs, and stats cleanly."""
    db = CausoraDatabase(tmp_path / "test_causora.db")
    assert db.health_check() is True

    inc = load_synthetic_incidents()[0]
    saved_inc = db.save_incident(inc, source_type="uploaded_json")
    assert saved_inc["incident_id"] == inc.incident_id
    assert db.get_incident(inc.incident_id).model_dump() == inc.model_dump()
    assert len(db.list_incidents()) == 1

    db.save_investigation(
        run_id="RUN-001",
        incident_id=inc.incident_id,
        perturbation_condition="complete",
        system_config="system_d_llm_verified_abstain",
        model_name="qwen2.5:3b",
        selected_root_cause="database_pool_misconfiguration",
        abstained=False,
        verification_passed=True,
        overall_support_score=0.95,
        unsupported_claim=False,
        processing_time_ms=120.5,
        report_payload={"run_id": "RUN-001", "incident_id": inc.incident_id},
    )
    db.save_investigation(
        run_id="RUN-002",
        incident_id=inc.incident_id,
        perturbation_condition="insufficient",
        system_config="system_d_llm_verified_abstain",
        model_name="qwen2.5:3b",
        selected_root_cause="insufficient_evidence",
        abstained=True,
        verification_passed=False,
        overall_support_score=0.2,
        unsupported_claim=False,
        processing_time_ms=80.5,
        report_payload={"run_id": "RUN-002", "incident_id": inc.incident_id},
    )

    stats = db.get_overview_stats()
    assert stats["total_investigations"] == 2
    assert stats["unique_incidents_investigated"] == 1
    assert stats["verified_supported_count"] == 1
    assert stats["abstention_count"] == 1
    assert stats["unsupported_diagnosis_count"] == 0
    assert stats["average_processing_time_ms"] == 100.5
    assert db.get_investigation("RUN-001")["run_id"] == "RUN-001"
    assert len(db.list_investigations()) == 2

    empty_summary = aggregate_evaluation_results([]).model_dump(mode="json")
    db.save_evaluation_run(
        run_name="eval_test",
        model_name="qwen2.5:3b",
        dataset_version="1.0.0",
        seed=42,
        summary_payload=empty_summary,
    )
    latest = db.get_latest_evaluation_run()
    assert latest is not None
    assert latest["run_name"] == "eval_test"


def test_fastapi_health_incidents_upload_and_timeline(tmp_path: Path) -> None:
    """FastAPI serves health, incident lists, timelines, and strict upload validation."""
    app = create_app(db_path=tmp_path / "api.db", llm_client=_FakeLLMClient())
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["synthetic_incident_count"] == 30

    inc_list = client.get("/incidents")
    assert inc_list.status_code == 200
    assert inc_list.json()["count"] == 30

    tl = client.get("/incidents/INC-001/timeline")
    assert tl.status_code == 200
    assert tl.json()["incident_id"] == "INC-001"
    assert tl.json()["unique_event_count"] == 6

    # Valid JSON upload
    sample_json = Path("data/samples/sample_incident.json").read_bytes()
    up_ok = client.post(
        "/incidents/upload",
        files={"file": ("sample_incident.json", sample_json, "application/json")},
    )
    assert up_ok.status_code == 200
    assert up_ok.json()["status"] == "saved"
    assert up_ok.json()["saved_record"]["incident_id"] == "INC-SAMPLE-001"

    # Valid CSV upload
    sample_csv = Path("data/samples/sample_incident.csv").read_bytes()
    up_csv = client.post(
        "/incidents/upload",
        files={"file": ("sample_incident.csv", sample_csv, "text/csv")},
    )
    assert up_csv.status_code == 200
    assert up_csv.json()["saved_record"]["incident_id"] == "INC-SAMPLE-002"

    # Ground-truth leakage rejected cleanly with 422
    leaked_payload = json.loads(sample_json.decode("utf-8"))
    leaked_payload["root_cause"] = "database_pool_misconfiguration"
    up_leaked = client.post(
        "/incidents/upload",
        files={"file": ("leaked.json", json.dumps(leaked_payload).encode("utf-8"), "application/json")},
    )
    assert up_leaked.status_code == 422
    assert up_leaked.json()["status"] == "rejected"


def test_fastapi_investigate_perturb_compare_and_ollama_error_handling(tmp_path: Path) -> None:
    """FastAPI runs Baseline A, System D abstention, perturbation diff, overview, and 503 errors."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline A + System D (with mocked generic guess -> System D must abstain!)
    app = create_app(
        db_path=tmp_path / "api_eval.db",
        llm_client=_FakeLLMClient(mode="generic_guess"),
        results_dir=results_dir,
    )
    client = TestClient(app)

    inv_a = client.post(
        "/investigate",
        json={"incident_id": "INC-001", "system_config": "baseline_a_rule_based"},
    )
    assert inv_a.status_code == 200
    assert inv_a.json()["diagnosis"]["selected_root_cause"] == "database_pool_misconfiguration"

    inv_d = client.post(
        "/investigate",
        json={
            "incident_id": "INC-001",
            "system_config": "system_d_llm_verified_abstain",
            "model_name": "qwen2.5:3b",
        },
    )
    assert inv_d.status_code == 200
    d_body = inv_d.json()
    assert d_body["diagnosis"]["abstained"] is True
    assert d_body["diagnosis"]["selected_root_cause"] == "insufficient_evidence"
    assert d_body["decision_status"] == "abstained_by_verifier"
    assert d_body["diagnosis"]["contradictory_evidence_ids"] == []
    assert all("Revert the deployment" not in step for step in d_body["diagnosis"]["suggested_next_steps"])

    # Persisted investigation retrievable via GET /investigations/{run_id}
    run_id = d_body["run_id"]
    fetched = client.get(f"/investigations/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["run_id"] == run_id
    assert all("Revert the deployment" not in s for s in fetched.json()["diagnosis"]["suggested_next_steps"])

    # Perturbation comparison (Baseline A: Complete A vs Insufficient E)
    comp = client.post(
        "/perturb/compare",
        json={
            "incident_id": "INC-001",
            "condition": "insufficient",
            "system_config": "baseline_a_rule_based",
        },
    )
    assert comp.status_code == 200
    diff = comp.json()["evaluator_diff"]
    assert diff["root_cause_before"] == "database_pool_misconfiguration"
    assert diff["root_cause_after"] == "unknown"
    assert diff["expected_abstain"] is True

    # Overview reflects all 4 saved runs
    ov = client.get("/overview")
    assert ov.status_code == 200
    assert ov.json()["stats"]["total_investigations"] == 4

    # Real evaluation JSON loader when artifact exists
    dummy_eval = {
        "config": {"run_name": "smoke", "model_name": "qwen2.5:3b", "dataset_version": "1.0.0", "seed": 42},
        "views_evaluated": 5,
        "total_views_available": 5,
        "summary": aggregate_evaluation_results([]).model_dump(mode="json"),
    }
    (results_dir / "smoke_results.json").write_text(json.dumps(dummy_eval), encoding="utf-8")
    ev_resp = client.get("/evaluation/latest")
    assert ev_resp.status_code == 200
    assert ev_resp.json()["config"]["run_name"] == "smoke"

    # 2. Ollama unavailable returns explicit HTTP 503 instead of fake success
    broken_app = create_app(
        db_path=tmp_path / "broken.db",
        llm_client=_FakeLLMClient(mode="unavailable"),
    )
    broken_client = TestClient(broken_app)
    err_resp = broken_client.post(
        "/investigate",
        json={"incident_id": "INC-001", "system_config": "system_d_llm_verified_abstain"},
    )
    assert err_resp.status_code == 503
    assert err_resp.json()["detail"]["error_type"] == "LLMUnavailableError"


def test_streamlit_dashboard_imports_and_markdown_formatter() -> None:
    """Dashboard module imports cleanly and formats Markdown reports without a live server."""
    dashboard = importlib.import_module("app.dashboard")
    assert hasattr(dashboard, "main")
    md = dashboard.format_report_markdown(
        {
            "run_id": "RUN-TEST",
            "incident_id": "INC-001",
            "created_at": "2026-12-02T00:00:00Z",
            "system_config": "system_d_llm_verified_abstain",
            "model_name": "qwen2.5:3b",
            "perturbation_condition": "complete",
            "abstention_reasons": ["Missing direct support"],
            "timeline": {"ordering_note": "Order != causation"},
            "diagnosis": {
                "selected_root_cause": "insufficient_evidence",
                "abstained": True,
                "incident_summary": "Summary",
                "explanation": "Abstained.",
                "uncertainty": "High",
                "candidate_causes": [],
                "missing_evidence": ["No direct mechanism support.", "Unique note B"],
                "suggested_next_steps": ["Inspect Evidence Explorer before remediation."],
                "processing_time_ms": 10.0,
                "metadata": {"pre_abstention_root_cause": "deployment_regression"},
            },
            "verification": {
                "verification_passed": False,
                "overall_support_score": 0.25,
                "evidence_check": {"assessments": []},
                "contradiction_check": {"detected_contradiction_ids": ["None"], "findings": []},
                "verification_notes": ["No direct mechanism support."],
            },
        }
    )
    assert "Causora Investigation Report — INC-001" in md
    assert "Pre-Abstention Candidate" in md
    assert md.count("- No direct mechanism support.") == 1
    assert "- Unique note B" in md
    assert "- None detected." in md
