"""Phase 10 tests for Drain3 normalization, live connectors, DB v1->v2 migration, and API routes."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from docker.errors import DockerException
from fastapi.testclient import TestClient
import pytest
import requests

from src.config import get_settings
from src.connectors import (
    ConnectorParseError,
    DockerLogsClient,
    GitHubActionsClient,
    LogNormalizer,
    MAX_LOG_BYTES,
)
from src.database.db import CausoraDatabase
from src.ingestion.schemas import GROUND_TRUTH_FORBIDDEN_FIELDS, EventType, IncidentInput, SeverityLevel
from src.main import create_app


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        *,
        json_data: Any = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text if text else (json.dumps(json_data) if json_data is not None else "")
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("No JSON body")
        return self._json_data


class _FakeGitHubSession:
    """Offline HTTP transport simulating GitHub Actions REST API + 302 Azure blob redirect."""

    def __init__(self, *, mode: str = "step_redirect") -> None:
        self.mode = mode
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float = 20.0,
        allow_redirects: bool = True,
    ) -> _FakeResponse:
        req_headers = dict(headers or {})
        self.calls.append((url, req_headers))

        if self.mode == "unreachable":
            raise requests.ConnectionError("DNS resolution failed")

        if self.mode == "rate_limited":
            return _FakeResponse(
                403,
                json_data={"message": "API rate limit exceeded"},
                headers={"X-RateLimit-Remaining": "0"},
            )

        if url.endswith("/actions/runs"):
            return _FakeResponse(
                200,
                json_data={
                    "workflow_runs": [
                        {
                            "id": 901,
                            "run_number": 42,
                            "name": "CI Build & Test",
                            "display_title": "fix: pool config",
                            "status": "completed",
                            "conclusion": "failure",
                            "head_branch": "main",
                            "head_sha": "abc123def",
                            "event": "push",
                            "html_url": "https://github.com/acme/api/actions/runs/901",
                            "created_at": "2026-12-05T08:00:00Z",
                            "updated_at": "2026-12-05T08:05:00Z",
                        }
                    ]
                },
            )

        if url.endswith("/actions/runs/901/jobs"):
            return _FakeResponse(
                200,
                json_data={
                    "jobs": [
                        {
                            "id": 5001,
                            "name": "pytest-unit",
                            "conclusion": "failure",
                            "started_at": "2026-12-05T08:01:00Z",
                            "completed_at": "2026-12-05T08:04:00Z",
                            "html_url": "https://github.com/acme/api/actions/runs/901/job/5001",
                            "steps": [
                                {"number": 1, "name": "Checkout", "conclusion": "success"},
                                {
                                    "number": 3,
                                    "name": "Run pytest",
                                    "conclusion": "failure",
                                    "started_at": "2026-12-05T08:02:00Z",
                                    "completed_at": "2026-12-05T08:03:55Z",
                                },
                            ],
                        }
                    ]
                },
            )

        if "/steps/3/logs" in url:
            if self.mode == "fallback_to_job":
                return _FakeResponse(404, json_data={"message": "Step log unavailable"})
            return _FakeResponse(
                302,
                headers={
                    "Location": "https://pipelines.actions.githubusercontent.com/blob/step3?sig=ok"
                },
            )

        if "pipelines.actions.githubusercontent.com/blob/step3" in url:
            # Verify Authorization header was NOT leaked to external signed blob URL
            assert "Authorization" not in req_headers
            step_log = (
                "2026-12-05T08:02:01.1234567Z \x1b[36;1mCollecting tests...\x1b[0m\n"
                "2026-12-05T08:02:02.0000000Z INFO Worker 1 ready on 10.1.0.5\n"
                "2026-12-05T08:02:03.0000000Z INFO Worker 2 ready on 10.1.0.6\n"
                "2026-12-05T08:03:50.1000000Z Traceback (most recent call last):\n"
                "2026-12-05T08:03:50.1000000Z   File \"tests/test_db.py\", line 14, in test_conn\n"
                "2026-12-05T08:03:50.1000000Z     raise RuntimeError(\"DB_POOL_MAX_SIZE exhausted\")\n"
                "2026-12-05T08:03:54.5000000Z \x1b[31;1m##[error]Process completed with exit code 1.\x1b[0m\n"
            )
            return _FakeResponse(200, text=step_log)

        if url.endswith("/actions/jobs/5001/logs"):
            return _FakeResponse(
                302,
                headers={"Location": "https://pipelines.actions.githubusercontent.com/blob/job5001"},
            )

        if "pipelines.actions.githubusercontent.com/blob/job5001" in url:
            assert "Authorization" not in req_headers
            return _FakeResponse(
                200,
                text=(
                    "2026-12-05T08:02:10Z INFO Starting job\n"
                    "2026-12-05T08:03:54Z ##[error]Job failed with exit code 2\n"
                ),
            )

        return _FakeResponse(404, json_data={"message": "Not Found"})


class _FakeDockerContainer:
    def __init__(self) -> None:
        self.id = "abcdef1234567890abcdef1234567890"
        self.short_id = "abcdef123456"
        self.name = "/payments-worker"
        self.status = "exited"
        self.image = type("Img", (), {"tags": ["acme/payments:1.4.2"]})()
        self.attrs = {
            "RestartCount": 3,
            "Config": {"Image": "acme/payments:1.4.2"},
            "State": {
                "Status": "exited",
                "ExitCode": 137,
                "OOMKilled": True,
                "Error": "Container killed due to memory limit",
                "StartedAt": "2026-12-05T07:00:00.000000000Z",
                "FinishedAt": "2026-12-05T07:12:45.123456789Z",
            },
        }

    def logs(self, *, stdout: bool = True, stderr: bool = True, **kwargs: Any) -> bytes:
        if stdout and not stderr:
            return (
                b"2026-12-05T07:10:01.000000000Z INFO Heartbeat ok worker=1\n"
                b"2026-12-05T07:10:02.000000000Z INFO Heartbeat ok worker=2\n"
                b"2026-12-05T07:10:03.000000000Z INFO Heartbeat ok worker=3\n"
            )
        if stderr and not stdout:
            return (
                b"2026-12-05T07:12:40.000000000Z \x1b[33mWARNING Heap usage reached 96%\x1b[0m\n"
                b"2026-12-05T07:12:44.500000000Z CRITICAL Cannot allocate memory: out of memory\n"
            )
        return b""


class _FakeDockerClient:
    def __init__(self, *, offline: bool = False) -> None:
        self.offline = offline
        self._container = _FakeDockerContainer()
        self.containers = self

    def ping(self) -> bool:
        if self.offline:
            raise DockerException("Error while fetching server API version: pipe missing")
        return True

    def list(self, *, all: bool = True) -> list[_FakeDockerContainer]:
        return [self._container]

    def get(self, container_id: str) -> _FakeDockerContainer:
        return self._container


class _MockSymptomGuessLLM:
    """Offline LLM double returning a symptom-only guess so System D must abstain."""

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        payload = {
            "incident_summary": "Upstream errors seen in logs.",
            "candidate_causes": [
                {
                    "cause": "deployment_regression",
                    "score": 4.0,
                    "supporting_evidence_ids": ["E001"],
                    "rationale": "HTTP 502 error observed.",
                }
            ],
            "selected_root_cause": "deployment_regression",
            "supporting_evidence_ids": ["E001"],
            "contradictory_evidence_ids": [],
            "missing_evidence": [],
            "explanation": "E001 shows HTTP 502 response.",
            "uncertainty": "Uncertain.",
            "suggested_next_steps": ["Inspect recent deploys."],
        }
        return {
            "message": {"content": json.dumps(payload)},
            "prompt_eval_count": 200,
            "eval_count": 80,
        }


def test_normalizer_ansi_utc_stacktrace_drain3_and_priority_window() -> None:
    raw_lines = [
        "2026-12-05T09:00:00.123456789Z \x1b[32mINFO Healthcheck ok from 10.0.0.1 port 8001\x1b[0m",
        "2026-12-05T09:00:01.000000000Z INFO Healthcheck ok from 10.0.0.2 port 8002",
        "2026-12-05T09:00:02.000000000Z INFO Healthcheck ok from 10.0.0.3 port 8003",
        "2026-12-05T09:00:03.000000000Z INFO Healthcheck ok from 10.0.0.4 port 8004",
        "2026-12-05T09:00:04.000000000Z WARNING Cache eviction delay exceeded 300ms",
        "2026-12-05T09:00:05.000000000Z Traceback (most recent call last):",
        '  File "app/worker.py", line 88, in handle_batch',
        "    raise MemoryError(\"Cannot allocate buffer\")",
        "2026-12-05T09:00:06.000000000Z \x1b[31;1m##[error]Process completed with exit code 137\x1b[0m",
    ]
    normalizer = LogNormalizer()
    result = normalizer.normalize_raw_text(
        "\n".join(raw_lines),
        incident_id="LIVE-NORM-001",
        title="Worker crash log",
        description="Normalized test raw stream",
        default_service="worker",
        source_name="test:raw",
        max_events=25,
    )

    inc = result.incident
    assert result.stats.dropped_info_repeats == 3
    assert result.stats.unique_templates >= 3
    assert all("\x1b[" not in ev.description for ev in inc.evidence)

    # Drain3 repeat metadata strictly nested inside EvidenceRecord.metadata (extra="forbid" stays intact)
    health_ev = next(ev for ev in inc.evidence if "Healthcheck ok" in ev.description)
    assert health_ev.metadata["repeat_count"] == 4
    assert isinstance(health_ev.metadata["template_id"], int)
    assert "[x4]" in health_ev.description

    trace_ev = next(ev for ev in inc.evidence if ev.event_type == EventType.TRACE)
    assert "MemoryError" in trace_ev.description
    assert trace_ev.timestamp.tzinfo == timezone.utc

    gh_err = next(ev for ev in inc.evidence if "exit code 137" in ev.description)
    assert gh_err.severity == SeverityLevel.ERROR


def test_normalizer_tail_truncation_guardrail_and_empty_error() -> None:
    normalizer = LogNormalizer(max_bytes=512, max_raw_lines=10)
    big_log = "\n".join(
        [f"2026-12-05T09:00:{i:02d}Z INFO noise line {i} payload padding xxxx" for i in range(40)]
        + ["2026-12-05T09:00:59Z CRITICAL Disk quota exceeded on /var/lib/data"]
    )
    result = normalizer.normalize_raw_text(
        big_log,
        incident_id="LIVE-TRUNC-001",
        title="Truncated test",
        description="Tail truncation check",
        default_service="storage",
        source_name="test:trunc",
    )
    assert result.stats.truncated is True
    assert result.stats.dropped_prefix_lines > 0
    assert any("Disk quota exceeded" in ev.description for ev in result.incident.evidence)

    with pytest.raises(ConnectorParseError):
        normalizer.normalize_raw_text(
            "   \n\n  ",
            incident_id="EMPTY-001",
            title="Empty",
            description="Empty",
            default_service="svc",
            source_name="test:empty",
        )


def test_github_actions_step_log_302_redirect_auth_and_fallback(tmp_path: Path) -> None:
    fake_session = _FakeGitHubSession(mode="step_redirect")
    gh_client = GitHubActionsClient(token="ghp_test_token_123", session=fake_session)
    app = create_app(db_path=tmp_path / "gh.db", github_client=gh_client)
    client = TestClient(app)

    runs_resp = client.get("/connectors/github/runs?owner=acme&repo=api&status=failure")
    assert runs_resp.status_code == 200
    assert runs_resp.json()["runs"][0]["run_id"] == 901

    ingest_resp = client.post(
        "/connectors/github/ingest",
        json={"owner": "acme", "repo": "api", "run_id": 901, "max_events": 40},
    )
    assert ingest_resp.status_code == 200
    body = ingest_resp.json()
    assert body["source_type"] == "github_actions"
    assert body["saved_record"]["external_ref"] == "github:acme/api#run_901"

    inc = IncidentInput.model_validate(body["incident"])
    assert any(ev.metadata.get("step_number") == 3 for ev in inc.evidence)
    assert any("DB_POOL_MAX_SIZE exhausted" in ev.description for ev in inc.evidence)

    # Confirm Authorization sent ONLY to api.github.com, never to redirected blob URL
    api_calls = [hdrs for url, hdrs in fake_session.calls if "api.github.com" in url]
    assert api_calls and all(h.get("Authorization") == "Bearer ghp_test_token_123" for h in api_calls)

    # Step 404 fallback to job log
    fallback_client = GitHubActionsClient(session=_FakeGitHubSession(mode="fallback_to_job"))
    fb_res = fallback_client.ingest_failed_run("acme", "api", 901)
    assert any("Job failed with exit code 2" in ev.description for ev in fb_res.normalization.incident.evidence)

    # Rate limit -> HTTP 429 and unreachable -> HTTP 503
    rl_app = create_app(
        db_path=tmp_path / "gh_rl.db",
        github_client=GitHubActionsClient(session=_FakeGitHubSession(mode="rate_limited")),
    )
    assert TestClient(rl_app).get("/connectors/github/runs?owner=acme&repo=api").status_code == 429

    down_app = create_app(
        db_path=tmp_path / "gh_down.db",
        github_client=GitHubActionsClient(session=_FakeGitHubSession(mode="unreachable")),
    )
    assert TestClient(down_app).get("/connectors/github/runs?owner=acme&repo=api").status_code == 503


def test_docker_connector_exit_code_oom_killed_and_daemon_503(tmp_path: Path) -> None:
    from docker.errors import ImageNotFound

    class _DanglingImageContainer(_FakeDockerContainer):
        @property
        def image(self) -> Any:
            raise ImageNotFound("No such image: sha256:dangling")

        @image.setter
        def image(self, value: Any) -> None:
            pass

    fake_client = _FakeDockerClient(offline=False)
    fake_client._container = _DanglingImageContainer()
    dk_client = DockerLogsClient(client_factory=lambda: fake_client)
    app = create_app(db_path=tmp_path / "docker.db", docker_client=dk_client)
    client = TestClient(app)

    list_resp = client.get("/connectors/docker/containers")
    assert list_resp.status_code == 200
    c_item = list_resp.json()["containers"][0]
    assert c_item["exit_code"] == 137
    assert c_item["oom_killed"] is True

    ing_resp = client.post(
        "/connectors/docker/ingest",
        json={"container_id": "abcdef123456", "tail": 200, "max_events": 40},
    )
    assert ing_resp.status_code == 200
    body = ing_resp.json()
    assert body["source_type"] == "docker"
    assert body["normalization_stats"]["dropped_info_repeats"] == 2
    state_evs = [
        ev for ev in body["incident"]["evidence"]
        if ev["metadata"].get("oom_killed") is True and ev["metadata"].get("exit_code") == 137
    ]
    assert state_evs, "Expected explicit Docker OOMKilled / ExitCode=137 event"

    # Unreachable Docker daemon must return HTTP 503
    offline_app = create_app(
        db_path=tmp_path / "docker_off.db",
        docker_client=DockerLogsClient(client_factory=lambda: _FakeDockerClient(offline=True)),
    )
    offline_client = TestClient(offline_app)
    err_list = offline_client.get("/connectors/docker/containers")
    assert err_list.status_code == 503
    assert err_list.json()["detail"]["error_type"] == "ConnectorUnavailableError"


def test_loghub_openstack_hdfs_zero_leakage_and_413_limit(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "loghub.db")
    client = TestClient(app)

    hdfs_raw = (
        "label,content\n"
        "- 081109 203615 148 INFO dfs.DataNode$DataXceiver: Receiving block blk_101 src: 10.251.43.11\n"
        "- 081109 203616 148 INFO dfs.DataNode$DataXceiver: Receiving block blk_102 src: 10.251.43.12\n"
        "1 081109 203620 148 ERROR dfs.DataNode$DataXceiver: IOException reading block blk_999: Disk read error\n"
    ).encode("utf-8")

    resp = client.post(
        "/connectors/loghub/ingest",
        files={"file": ("HDFS_sample.log", hdfs_raw, "text/plain")},
        data={"log_format": "auto", "max_events": "40"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_type"] == "loghub"
    assert body["saved_record"]["connector_metadata"]["detected_format"] == "hdfs"
    assert body["saved_record"]["connector_metadata"]["stripped_label_lines"] >= 2

    # Confirm no ground-truth keys leaked into IncidentInput or metadata
    raw_json_str = json.dumps(body["incident"])
    for forbidden in GROUND_TRUTH_FORBIDDEN_FIELDS:
        assert forbidden not in raw_json_str

    # Oversized upload (>5 MB) must return HTTP 413
    too_big = b"081109 203615 148 INFO dfs.DataNode: pad\n" * ((MAX_LOG_BYTES // 35) + 50)
    assert len(too_big) > MAX_LOG_BYTES
    resp_413 = client.post(
        "/connectors/loghub/ingest",
        files={"file": ("huge.log", too_big, "text/plain")},
    )
    assert resp_413.status_code == 413
    assert resp_413.json()["detail"]["error_type"] == "ConnectorPayloadTooLargeError"


def test_sqlite_v1_to_v2_migration_check_constraint_and_data_preservation(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1_checked.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE incidents (
            incident_id TEXT PRIMARY KEY,
            title TEXT,
            description TEXT NOT NULL,
            evidence_count INTEGER NOT NULL,
            source_type TEXT NOT NULL CHECK (source_type IN ('synthetic', 'uploaded')),
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    legacy_inc = IncidentInput(
        incident_id="INC-LEGACY-1",
        title="Legacy Incident",
        description="Pre-migration DB row",
        services_involved=["api"],
        evidence=[
            {
                "id": "E001",
                "timestamp": "2026-12-01T10:00:00Z",
                "service": "api",
                "event_type": "log",
                "description": "Legacy log entry",
            }
        ],
    )
    conn.execute(
        "INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            legacy_inc.incident_id,
            legacy_inc.title,
            legacy_inc.description,
            1,
            "uploaded",
            legacy_inc.model_dump_json(),
            "2026-12-01T10:00:00Z",
        ),
    )
    conn.commit()
    conn.close()

    # Instantiate CausoraDatabase -> must rebuild table safely, drop CHECK, preserve data
    db = CausoraDatabase(db_path)
    assert db.get_incident("INC-LEGACY-1") is not None

    with sqlite3.connect(db_path) as check_conn:
        version = check_conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == 2
        cols = {row[1] for row in check_conn.execute("PRAGMA table_info(incidents)").fetchall()}
        assert {"external_ref", "connector_metadata_json"}.issubset(cols)

    # New source_type values must now insert cleanly without IntegrityError
    saved = db.save_incident(
        legacy_inc.model_copy(update={"incident_id": "INC-DOCKER-NEW"}),
        source_type="docker",
        external_ref="docker:abc123:web",
        connector_metadata={"exit_code": 137},
    )
    assert saved["source_type"] == "docker"


def test_causora_settings_from_env_and_symptom_only_system_d_abstention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "env_gh_secret")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11499")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "135")
    monkeypatch.setenv("CAUSORA_DB_PATH", str(tmp_path / "env.db"))

    settings = get_settings()
    assert settings.cleaned_github_token == "env_gh_secret"
    assert settings.ollama_base_url == "http://127.0.0.1:11499"
    assert settings.ollama_model == "llama3.2:3b"
    assert settings.ollama_timeout_seconds == 135.0
    assert settings.causora_db_path == tmp_path / "env.db"

    app = create_app(db_path=tmp_path / "abstain.db", llm_client=_MockSymptomGuessLLM(), settings=settings)
    client = TestClient(app)

    symptom_log = (
        "2026-12-05T10:00:00Z ERROR edge-gateway HTTP 502 Bad Gateway returned to client\n"
        "2026-12-05T10:00:02Z WARNING edge-gateway P99 latency spiked above SLO\n"
    ).encode("utf-8")
    up = client.post(
        "/connectors/loghub/ingest",
        files={"file": ("gateway.log", symptom_log, "text/plain")},
    )
    assert up.status_code == 200
    inc_id = up.json()["saved_record"]["incident_id"]

    inv = client.post(
        "/investigate",
        json={"incident_id": inc_id, "system_config": "system_d_llm_verified_abstain"},
    )
    assert inv.status_code == 200
    bundle = inv.json()
    assert bundle["diagnosis"]["abstained"] is True
    assert bundle["diagnosis"]["selected_root_cause"] == "insufficient_evidence"
    assert bundle["decision_status"] == "abstained_by_verifier"


def test_severity_prioritized_bounding_retains_deep_failure_in_chronological_order(
    tmp_path: Path,
) -> None:
    """Deep line-1500 FATAL failures are never evicted by earlier INFO/WARN noise under max_events=60."""
    from src.reconstruction.timeline import reconstruct_timeline
    from src.retrieval.retriever import retrieve_evidence

    alpha_vocab = [
        f"mod{a}{b}{c}" for a in "abcdefghij" for b in "klmno" for c in "pqrst"
    ]
    lines: list[str] = []
    # Mix >80 distinct Drain3 templates (varying token counts + pure-alpha vocabulary) and repeated
    # early WARN/ERROR lines across 2,000 lines so FIFO capping at 60 would evict line 1,500.
    for i in range(1, 2001):
        sec = (i - 1) % 60
        minute = ((i - 1) // 60) % 60
        ts = f"2026-12-06 01:{minute:02d}:{sec:02d},{i % 1000:03d}"
        if i == 1500:
            lines.append(
                f"{ts} FATAL [worker-main] java.lang.OutOfMemoryError: Java heap space exhausted at batch {i}"
            )
        elif i in {20, 45, 80, 110, 140}:
            lines.append(f"{ts} ERROR [rm-client] ERROR IN CONTACTING RM attempt={i}")
        elif i <= 160:
            # Interleaved distinct pure-alpha WARN templates of varying token length (never merged)
            base_idx = i * 3
            extra = " ".join(alpha_vocab[(base_idx + k) % len(alpha_vocab)] for k in range(2 + (i % 10)))
            lines.append(f"{ts} WARN {alpha_vocab[i]} {extra} retry notice")
        elif i % 25 == 0:
            lines.append(f"{ts} WARN [lease-renewer] Failed to renew lease id={i}")
        else:
            w = alpha_vocab[i % 40]
            lines.append(f"{ts} INFO [worker] {w} processed batch event cleanly")

    app = create_app(db_path=tmp_path / "deep_fail.db")
    client = TestClient(app)
    resp = client.post(
        "/connectors/loghub/ingest",
        files={"file": ("deep_fail.log", "\n".join(lines).encode("utf-8"), "text/plain")},
        data={"log_format": "auto", "max_events": "60"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["normalization_stats"]["parsed_line_count"] == 2000
    assert body["normalization_stats"]["final_event_count"] == 60

    inc = IncidentInput.model_validate(body["incident"])
    oom_events = [ev for ev in inc.evidence if "OutOfMemoryError" in ev.description]
    assert len(oom_events) == 1
    assert oom_events[0].severity == SeverityLevel.CRITICAL
    assert oom_events[0].metadata["line_numbers"] == [1500]

    # Chronological ordering must remain strictly non-decreasing across E001..E060
    timestamps = [ev.timestamp for ev in inc.evidence]
    assert timestamps == sorted(timestamps)
    early_err = next(ev for ev in inc.evidence if "ERROR IN CONTACTING RM" in ev.description)
    assert early_err.timestamp < oom_events[0].timestamp

    # Severity-prioritized retrieval surfaces the deep CRITICAL event inside top_k=5
    tl = reconstruct_timeline(inc)
    ret = retrieve_evidence(
        tl,
        incident_description=inc.description,
        top_k=5,
        prioritize_severity=True,
    )
    assert any("OutOfMemoryError" in item.entry.description for item in ret.items)


@pytest.mark.live_connector
def test_live_github_public_actions_connector() -> None:
    """Opt-in live check querying a public repository's GitHub Actions runs."""
    settings = get_settings()
    client = GitHubActionsClient(token=settings.cleaned_github_token)
    runs = client.list_workflow_runs("octocat", "Hello-World", status="all", limit=3)
    assert isinstance(runs, list)
