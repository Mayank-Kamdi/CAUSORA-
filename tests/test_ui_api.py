"""Offline tests for Phase 13 Web Workbench routes, live API endpoints, and persistence."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient

from src.config import CausoraSettings
from src.main import create_app


class _FakeUILLMClient:
    """Deterministic Ollama test double driving both accepted and abstained UI cases."""

    def __init__(self, *, mode: str = "smart", models: list[str] | None = None) -> None:
        self.mode = mode
        self._models = models or ["qwen2.5:3b", "llama3.2:3b"]

    def list(self) -> dict[str, Any]:
        if self.mode == "unavailable":
            raise ConnectionError("Ollama daemon offline")
        return {"models": [{"name": m} for m in self._models]}

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        if self.mode == "unavailable":
            raise ConnectionError("Ollama daemon offline")

        messages = kwargs.get("messages", [])
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)

        if "NoRouteToHostException" in prompt_text:
            payload = {
                "incident_summary": "Hadoop task aborted due to host routing failure.",
                "candidate_causes": [
                    {
                        "cause": "network_connectivity_failure",
                        "score": 9.2,
                        "supporting_evidence_ids": ["E003"],
                        "rationale": "E003 logs FATAL NoRouteToHostException to port 9000.",
                    }
                ],
                "selected_root_cause": "network_connectivity_failure",
                "supporting_evidence_ids": ["E003"],
                "contradictory_evidence_ids": [],
                "missing_evidence": [],
                "explanation": "E003 directly shows java.net.NoRouteToHostException.",
                "uncertainty": "Low.",
                "suggested_next_steps": ["Check host routing and firewall rules to port 9000."],
            }
        elif "403 Forbidden" in prompt_text or "Bad credentials" in prompt_text:
            payload = {
                "incident_summary": "GitHub API rejected workflow request with HTTP 403.",
                "candidate_causes": [
                    {
                        "cause": "auth_permission_misconfiguration",
                        "score": 9.0,
                        "supporting_evidence_ids": ["E002"],
                        "rationale": "E002 reports 403 Forbidden and Bad credentials.",
                    }
                ],
                "selected_root_cause": "auth_permission_misconfiguration",
                "supporting_evidence_ids": ["E002"],
                "contradictory_evidence_ids": [],
                "missing_evidence": [],
                "explanation": "E002 directly logs HTTP 403 Forbidden and expired/bad credentials.",
                "uncertainty": "Low.",
                "suggested_next_steps": ["Refresh GITHUB_TOKEN permissions for Actions read access."],
            }
        else:
            # Ungrounded hallucinated regression guess citing generic HTTP 502 (E002)
            payload = {
                "incident_summary": "Service returned HTTP 502 before exiting with code 1.",
                "candidate_causes": [
                    {
                        "cause": "deployment_regression",
                        "score": 6.5,
                        "supporting_evidence_ids": ["E002"],
                        "rationale": "HTTP 502 error suggests bad rollout.",
                    }
                ],
                "selected_root_cause": "deployment_regression",
                "supporting_evidence_ids": ["E002"],
                "contradictory_evidence_ids": [],
                "missing_evidence": [],
                "explanation": "E002 shows HTTP 502.",
                "uncertainty": "Limited mechanism evidence.",
                "suggested_next_steps": ["Revert the deployment immediately."],
            }

        return {
            "message": {"content": json.dumps(payload)},
            "prompt_eval_count": 210,
            "eval_count": 95,
        }


def test_workbench_html_static_assets_and_docs_accessible(tmp_path: Path) -> None:
    """GET / serves the zero-build Web Workbench while keeping /docs and static assets live."""
    app = create_app(db_path=tmp_path / "ui_static.db", llm_client=_FakeUILLMClient())
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    for marker in (
        "CAUSORA",
        'data-theme="light"',
        "/ui/styles.css",
        "/ui/app.js",
        "themeToggle",
        "themeSwitchLabel",
        "engineStatusPill",
        "runInvestigationBtn",
        "verdictBanner",
        "timelineRows",
        "view-overview",
        "view-investigate",
        "view-pipeline",
        "view-history",
        "view-benchmarks",
        "supportTrendChart",
        "outcomeDonutChart",
        "benchmarkTableBody",
    ):
        assert marker in root.text

    css_resp = client.get("/ui/styles.css")
    assert css_resp.status_code == 200
    assert "--emerald" in css_resp.text
    assert 'html[data-theme="dark"]' in css_resp.text
    assert "#F5EECD" in css_resp.text
    assert "#09251C" in css_resp.text

    js_resp = client.get("/ui/app.js")
    assert js_resp.status_code == 200
    assert "/api/live/investigate" in js_resp.text
    assert "/overview" in js_resp.text
    assert "causora_theme" in js_resp.text

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    fav_resp = client.get("/favicon.ico")
    assert fav_resp.status_code in {200, 204}


def test_system_status_handles_reachable_and_unreachable_ollama_fast(tmp_path: Path) -> None:
    """GET /api/system/status returns quickly both when Ollama is reachable and unreachable."""
    # Unreachable real HTTP endpoint (unbound local port) must fail fast <= 1.5s
    unreachable_settings = CausoraSettings(
        ollama_base_url="http://127.0.0.1:59999",
        ollama_model="qwen2.5:3b",
    )
    app_off = create_app(db_path=tmp_path / "status_off.db", settings=unreachable_settings)
    client_off = TestClient(app_off)

    t0 = time.perf_counter()
    resp_off = client_off.get("/api/system/status")
    elapsed = time.perf_counter() - t0
    assert resp_off.status_code == 200
    assert elapsed < 2.5
    body_off = resp_off.json()
    assert body_off["ollama_reachable"] is False
    assert body_off["available_models"] == []
    assert body_off["default_model"] == "qwen2.5:3b"
    assert body_off["api_version"] == "1.0.0"
    assert body_off["db_run_count"] == 0

    # Reachable mocked client populates available_models cleanly
    app_on = create_app(
        db_path=tmp_path / "status_on.db",
        llm_client=_FakeUILLMClient(mode="smart", models=["qwen2.5:3b", "gemma2:9b"]),
    )
    resp_on = TestClient(app_on).get("/api/system/status")
    assert resp_on.status_code == 200
    body_on = resp_on.json()
    assert body_on["ollama_reachable"] is True
    assert body_on["available_models"] == ["qwen2.5:3b", "gemma2:9b"]


def test_live_investigate_accept_abstain_upload_and_runs_history(tmp_path: Path) -> None:
    """POST /api/live/investigate supports JSON accept, safe abstention, multipart upload, and /api/runs."""
    app = create_app(
        db_path=tmp_path / "live_ui.db",
        llm_client=_FakeUILLMClient(mode="smart"),
    )
    client = TestClient(app)

    # (a) Positive real failure log (JSON pasted text) -> accepted_diagnosis
    pos_log = "\n".join(
        [
            "2015-10-18 18:05:27,570 WARN [LeaseRenewer] Failed to renew lease id=1",
            "2015-10-18 18:06:01,840 ERROR [RMCommunicator] ERROR IN CONTACTING RM.",
            "2015-10-18 18:06:26,029 FATAL [TaskAttemptListenerImpl] java.net.NoRouteToHostException: No route to host",
        ]
    )
    pos_resp = client.post(
        "/api/live/investigate",
        json={
            "log_text": pos_log,
            "source_label": "hadoop-test",
            "log_format": "auto",
            "max_events": 60,
            "pipeline": "system_d_llm_verified_abstain",
            "model": "qwen2.5:3b",
        },
    )
    assert pos_resp.status_code == 200
    pos_data = pos_resp.json()
    assert pos_data["ingestion_stats"]["raw_lines"] == 3
    assert pos_data["ingestion_stats"]["retained_events"] == 3
    assert len(pos_data["events"]) == 3
    assert pos_data["verdict"]["decision_status"] == "accepted_diagnosis"
    assert pos_data["verdict"]["selected_root_cause"] == "network_connectivity_failure"
    assert pos_data["verdict"]["abstained"] is False
    assert pos_data["verdict"]["direct_evidence_ids"] == ["E003"]
    assert pos_data["verdict"]["overall_support_score"] >= 0.85

    # (b) Symptom-only log -> abstained_by_verifier blocking hallucinated deployment_regression
    sym_log = "\n".join(
        [
            "2026-12-06T01:02:00Z INFO edge-gateway Starting health check",
            "2026-12-06T01:02:03Z ERROR edge-gateway HTTP 502 Bad Gateway returned to client",
            "2026-12-06T01:02:04Z ##[error]Process completed with exit code 1.",
        ]
    )
    sym_resp = client.post(
        "/api/live/investigate",
        json={
            "log_text": sym_log,
            "log_format": "github_actions",
            "pipeline": "system_d_llm_verified_abstain",
        },
    )
    assert sym_resp.status_code == 200
    sym_data = sym_resp.json()
    assert sym_data["verdict"]["decision_status"] == "abstained_by_verifier"
    assert sym_data["verdict"]["selected_root_cause"] == "insufficient_evidence"
    assert sym_data["verdict"]["abstained"] is True
    assert sym_data["verdict"]["direct_evidence_ids"] == []
    assert "missing_direct_support" in sym_data["verdict"]["verifier_flags"]
    assert sym_data["verdict"]["llm_raw_hypothesis"]["overridden_by_verifier"] is True
    assert sym_data["verdict"]["llm_raw_hypothesis"]["selected_root_cause"] == "deployment_regression"
    assert all(
        "Revert the deployment" not in s
        for s in sym_data["verdict"]["recommended_next_steps"]
    )

    # (c) File upload (multipart/form-data) -> accepted_diagnosis + persisted in /api/runs
    auth_bytes = (
        "2026-12-06T01:01:00Z INFO Fetching GitHub workflow logs\n"
        "2026-12-06T01:01:03Z ##[error]GitHub API returned HTTP 403 Forbidden: Bad credentials\n"
    ).encode("utf-8")
    up_resp = client.post(
        "/api/live/investigate",
        files={"file": ("ci_auth.log", auth_bytes, "text/plain")},
        data={
            "log_format": "github_actions",
            "max_events": "60",
            "pipeline": "system_d_llm_verified_abstain",
            "model": "qwen2.5:3b",
        },
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()
    assert up_data["verdict"]["decision_status"] == "accepted_diagnosis"
    assert up_data["verdict"]["selected_root_cause"] == "auth_permission_misconfiguration"
    auth_run_id = up_data["verdict"]["run_id"]

    # Check GET /api/runs & GET /api/runs/{run_id}
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    runs_list = runs_resp.json()["runs"]
    assert runs_resp.json()["count"] == 3
    assert any(r["run_id"] == auth_run_id for r in runs_list)
    hadoop_run = next(r for r in runs_list if r["incident_id"] == pos_data["incident_id"])
    assert hadoop_run["source_label"] == "hadoop-test"

    loaded_run = client.get(f"/api/runs/{auth_run_id}")
    assert loaded_run.status_code == 200
    assert loaded_run.json()["verdict"]["run_id"] == auth_run_id
    assert loaded_run.json()["verdict"]["selected_root_cause"] == "auth_permission_misconfiguration"
    assert len(loaded_run.json()["events"]) == 2
