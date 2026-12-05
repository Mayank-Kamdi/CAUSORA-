"""Live GitHub Actions failed workflow/job/step log connector."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
import requests

from src.connectors.errors import (
    ConnectorAuthError,
    ConnectorNotFoundError,
    ConnectorParseError,
    ConnectorRateLimitError,
    ConnectorTimeoutError,
    ConnectorUnavailableError,
)
from src.connectors.normalizer import (
    DEFAULT_WINDOW_EVENTS,
    MAX_LOG_BYTES,
    MAX_RAW_LINES,
    LogNormalizer,
    NormalizationResult,
    RawLogLine,
    parse_timestamp_utc,
    strip_ansi,
    truncate_log_tail,
)
from src.ingestion.schemas import EventType, SeverityLevel

logger = logging.getLogger(__name__)

_GH_LOG_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\s*(?P<msg>.*)$"
)
_FAIL_CONCLUSIONS = frozenset({"failure", "timed_out", "action_required", "startup_failure"})


class GitHubRunSummary(BaseModel):
    """Metadata summary for a GitHub Actions workflow run."""

    model_config = ConfigDict(extra="forbid")

    run_id: int
    run_number: int | None = None
    workflow_name: str
    display_title: str | None = None
    status: str | None = None
    conclusion: str | None = None
    head_branch: str | None = None
    head_sha: str | None = None
    event: str | None = None
    html_url: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class GitHubIngestResult(BaseModel):
    """Normalized GitHub Actions incident paired with connector metadata."""

    model_config = ConfigDict(extra="forbid")

    normalization: NormalizationResult
    external_ref: str
    connector_metadata: dict[str, Any] = Field(default_factory=dict)


class GitHubActionsClient:
    """Client fetching GitHub Actions workflow runs, failing steps, and 302-redirected logs."""

    def __init__(
        self,
        *,
        token: str | None = None,
        base_url: str = "https://api.github.com",
        timeout_seconds: float = 20.0,
        session: requests.Session | Any | None = None,
        normalizer: LogNormalizer | None = None,
    ) -> None:
        self.token = token.strip() if isinstance(token, str) and token.strip() else None
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()
        self.normalizer = normalizer or LogNormalizer(
            max_bytes=MAX_LOG_BYTES,
            max_raw_lines=MAX_RAW_LINES,
            default_max_events=DEFAULT_WINDOW_EVENTS,
        )

    def _api_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Causora-RCA/1.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        include_auth: bool = True,
        allow_redirects: bool = True,
    ) -> requests.Response:
        headers = self._api_headers() if include_auth else {"User-Agent": "Causora-RCA/1.0"}
        try:
            return self.session.get(
                url,
                headers=headers,
                params=params,
                timeout=self.timeout_seconds,
                allow_redirects=allow_redirects,
            )
        except requests.Timeout as exc:
            raise ConnectorTimeoutError(f"GitHub API request timed out: {url}") from exc
        except requests.RequestException as exc:
            raise ConnectorUnavailableError(f"GitHub API unreachable ({url}): {exc}") from exc

    def _raise_for_status(self, resp: requests.Response, *, context: str) -> None:
        if 200 <= resp.status_code < 400:
            return
        msg = ""
        try:
            body = resp.json()
            if isinstance(body, dict):
                msg = str(body.get("message") or "")
        except ValueError:
            msg = (resp.text or "")[:200]

        if resp.status_code == 404:
            raise ConnectorNotFoundError(
                f"GitHub resource not found for {context}"
                + (" (if repository is private, set GITHUB_TOKEN in .env)." if not self.token else ".")
            )
        if resp.status_code == 401:
            raise ConnectorAuthError(
                f"GitHub authentication failed for {context}: {msg or 'invalid GITHUB_TOKEN'}."
            )
        if resp.status_code == 403:
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining == "0" or "rate limit" in msg.lower():
                raise ConnectorRateLimitError(
                    "GitHub API rate limit exceeded. Configure GITHUB_TOKEN in .env for higher limits."
                )
            raise ConnectorAuthError(
                f"GitHub API forbidden for {context}: {msg or 'check GITHUB_TOKEN repository permissions'}."
            )
        if resp.status_code == 429:
            raise ConnectorRateLimitError("GitHub API rate limit (HTTP 429) exceeded.")
        raise ConnectorUnavailableError(
            f"GitHub API error HTTP {resp.status_code} for {context}: {msg}"
        )

    def _fetch_redirected_log_text(self, url: str, *, context: str) -> str:
        """Follow GitHub Actions 302 redirect cleanly without leaking Authorization cross-origin."""
        resp = self._request(url, include_auth=True, allow_redirects=False)
        if resp.status_code in {301, 302, 303, 307, 308}:
            location = resp.headers.get("Location")
            if not location:
                raise ConnectorUnavailableError(
                    f"GitHub returned HTTP {resp.status_code} without Location header for {context}."
                )
            # Never forward Bearer token to signed blob storage redirect URLs.
            blob_resp = self._request(location, include_auth=False, allow_redirects=True)
            self._raise_for_status(blob_resp, context=f"{context} redirect target")
            return blob_resp.text
        self._raise_for_status(resp, context=context)
        return resp.text

    def list_workflow_runs(
        self,
        owner: str,
        repo: str,
        *,
        status: str | None = "failure",
        limit: int = 10,
    ) -> list[GitHubRunSummary]:
        """List recent GitHub Actions workflow runs (defaulting to failed runs)."""
        url = f"{self.base_url}/repos/{owner}/{repo}/actions/runs"
        params: dict[str, Any] = {"per_page": max(1, min(50, limit))}
        if status and status != "all":
            params["status"] = status

        resp = self._request(url, params=params)
        self._raise_for_status(resp, context=f"{owner}/{repo} workflow runs")
        payload = resp.json()
        raw_runs = payload.get("workflow_runs", []) if isinstance(payload, dict) else []

        return [
            GitHubRunSummary(
                run_id=int(r["id"]),
                run_number=r.get("run_number"),
                workflow_name=str(r.get("name") or r.get("display_title") or "Workflow"),
                display_title=r.get("display_title"),
                status=r.get("status"),
                conclusion=r.get("conclusion"),
                head_branch=r.get("head_branch"),
                head_sha=r.get("head_sha"),
                event=r.get("event"),
                html_url=r.get("html_url"),
                created_at=r.get("created_at"),
                updated_at=r.get("updated_at"),
            )
            for r in raw_runs
        ]

    def get_run_jobs(self, owner: str, repo: str, run_id: int) -> list[dict[str, Any]]:
        """Fetch jobs (and step details) for a GitHub Actions workflow run."""
        url = f"{self.base_url}/repos/{owner}/{repo}/actions/runs/{run_id}/jobs"
        resp = self._request(url, params={"filter": "latest", "per_page": 50})
        self._raise_for_status(resp, context=f"{owner}/{repo} run {run_id} jobs")
        payload = resp.json()
        jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
        return list(jobs)

    def _parse_job_log_lines(
        self,
        raw_text: str,
        *,
        service: str,
        job_id: int,
        step_number: int | None,
        step_name: str | None,
        fallback_ts: datetime,
    ) -> tuple[list[RawLogLine], dict[str, Any]]:
        cleaned_raw = strip_ansi(raw_text)
        bounded_text, trunc_stats = truncate_log_tail(
            cleaned_raw,
            max_bytes=MAX_LOG_BYTES,
            max_lines=MAX_RAW_LINES,
        )
        lines: list[RawLogLine] = []
        for idx, line in enumerate(bounded_text.splitlines(), start=1):
            if not line.strip():
                continue
            m = _GH_LOG_LINE_RE.match(line.lstrip())
            if m:
                raw_ts = m.group("ts")
                ts = parse_timestamp_utc(raw_ts, default_year=fallback_ts.year)
                msg = m.group("msg")
            else:
                raw_ts = None
                ts = None
                msg = line
            if not msg.strip():
                continue
            meta: dict[str, Any] = {"job_id": job_id}
            if step_number is not None:
                meta["step_number"] = step_number
            if step_name:
                meta["step_name"] = step_name
            lines.append(
                RawLogLine(
                    message=msg,
                    timestamp=ts,
                    raw_timestamp=raw_ts,
                    service=service,
                    source="github_actions",
                    line_number=idx,
                    metadata=meta,
                )
            )
        return lines, trunc_stats

    def ingest_failed_run(
        self,
        owner: str,
        repo: str,
        run_id: int,
        *,
        job_id: int | None = None,
        max_events: int = DEFAULT_WINDOW_EVENTS,
        incident_id: str | None = None,
    ) -> GitHubIngestResult:
        """Fetch failing jobs/steps + plain-text logs and normalize into IncidentInput."""
        jobs = self.get_run_jobs(owner, repo, run_id)
        if not jobs:
            raise ConnectorParseError(
                f"GitHub run {run_id} in {owner}/{repo} returned no jobs to inspect."
            )

        if job_id is not None:
            target_jobs = [j for j in jobs if int(j["id"]) == int(job_id)]
            if not target_jobs:
                raise ConnectorNotFoundError(
                    f"Job {job_id} was not found in workflow run {run_id}."
                )
        else:
            target_jobs = [
                j for j in jobs
                if str(j.get("conclusion") or "").lower() in _FAIL_CONCLUSIONS
            ]
            if not target_jobs:
                target_jobs = [jobs[-1]]

        collected_lines: list[RawLogLine] = []
        agg_raw_bytes = 0
        agg_retained_bytes = 0
        agg_raw_lines = 0
        agg_retained_lines = 0
        agg_dropped_lines = 0
        any_truncated = False
        failing_steps_meta: list[dict[str, Any]] = []
        job_urls: list[str] = []

        anchor_now = datetime.now(timezone.utc)
        for job in target_jobs[:3]:
            jid = int(job["id"])
            jname = str(job.get("name") or f"job-{jid}")
            if job.get("html_url"):
                job_urls.append(str(job["html_url"]))
            job_ts = (
                parse_timestamp_utc(str(job.get("completed_at") or ""))
                or parse_timestamp_utc(str(job.get("started_at") or ""))
                or anchor_now
            )

            steps = job.get("steps") or []
            failed_steps = [
                s for s in steps
                if str(s.get("conclusion") or "").lower() in _FAIL_CONCLUSIONS
            ]

            used_step_logs = False
            if failed_steps:
                for step in failed_steps[:3]:
                    snum = int(step["number"])
                    sname = str(step.get("name") or f"step-{snum}")
                    sconc = str(step.get("conclusion") or "failure")
                    s_ts = (
                        parse_timestamp_utc(str(step.get("completed_at") or ""))
                        or parse_timestamp_utc(str(step.get("started_at") or ""))
                        or job_ts
                    )
                    failing_steps_meta.append(
                        {"job_id": jid, "job_name": jname, "step_number": snum, "step_name": sname, "conclusion": sconc}
                    )
                    collected_lines.append(
                        RawLogLine(
                            message=f"GitHub Actions step '{sname}' (#{snum}) concluded with status '{sconc}'",
                            timestamp=s_ts,
                            raw_timestamp=s_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            service=f"{jname}::{sname}",
                            source="github_actions:step",
                            severity=SeverityLevel.ERROR,
                            event_type=EventType.ALERT,
                            line_number=0,
                            force_priority=True,
                            metadata={
                                "job_id": jid,
                                "step_number": snum,
                                "step_name": sname,
                                "conclusion": sconc,
                            },
                        )
                    )
                    step_url = (
                        f"{self.base_url}/repos/{owner}/{repo}/actions/jobs/{jid}/steps/{snum}/logs"
                    )
                    try:
                        step_log_text = self._fetch_redirected_log_text(
                            step_url, context=f"{owner}/{repo} job {jid} step {snum} logs"
                        )
                    except ConnectorNotFoundError:
                        step_log_text = ""
                    if step_log_text.strip():
                        used_step_logs = True
                        parsed_lines, t_stats = self._parse_job_log_lines(
                            step_log_text,
                            service=f"{jname}::{sname}",
                            job_id=jid,
                            step_number=snum,
                            step_name=sname,
                            fallback_ts=s_ts,
                        )
                        collected_lines.extend(parsed_lines)
                        agg_raw_bytes += t_stats["raw_bytes"]
                        agg_retained_bytes += t_stats["retained_bytes"]
                        agg_raw_lines += t_stats["raw_line_count"]
                        agg_retained_lines += t_stats["retained_line_count"]
                        agg_dropped_lines += t_stats["dropped_prefix_lines"]
                        any_truncated = any_truncated or t_stats["truncated"]

            if not used_step_logs:
                job_log_url = f"{self.base_url}/repos/{owner}/{repo}/actions/jobs/{jid}/logs"
                job_log_text = self._fetch_redirected_log_text(
                    job_log_url, context=f"{owner}/{repo} job {jid} logs"
                )
                parsed_lines, t_stats = self._parse_job_log_lines(
                    job_log_text,
                    service=jname,
                    job_id=jid,
                    step_number=failed_steps[0]["number"] if failed_steps else None,
                    step_name=failed_steps[0].get("name") if failed_steps else None,
                    fallback_ts=job_ts,
                )
                collected_lines.extend(parsed_lines)
                agg_raw_bytes += t_stats["raw_bytes"]
                agg_retained_bytes += t_stats["retained_bytes"]
                agg_raw_lines += t_stats["raw_line_count"]
                agg_retained_lines += t_stats["retained_line_count"]
                agg_dropped_lines += t_stats["dropped_prefix_lines"]
                any_truncated = any_truncated or t_stats["truncated"]

        resolved_id = incident_id or f"GH-{owner}-{repo}-{run_id}"
        resolved_id = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved_id).strip("-")
        first_job = target_jobs[0]
        title = f"GitHub Actions Failure: {owner}/{repo} run #{run_id} ({first_job.get('name', 'job')})"
        description = (
            f"Live workflow failure logs fetched from GitHub repository '{owner}/{repo}', "
            f"run ID {run_id}, targeting {len(target_jobs)} failing job(s)."
        )
        trunc_summary = {
            "raw_bytes": agg_raw_bytes,
            "retained_bytes": agg_retained_bytes,
            "raw_line_count": agg_raw_lines,
            "retained_line_count": agg_retained_lines,
            "dropped_prefix_lines": agg_dropped_lines,
            "truncated": any_truncated,
        }
        norm = self.normalizer.normalize_lines(
            collected_lines,
            incident_id=resolved_id,
            title=title,
            description=description,
            max_events=max_events,
            fallback_timestamp=anchor_now,
            truncation_stats=trunc_summary,
        )
        ext_ref = f"github:{owner}/{repo}#run_{run_id}"
        conn_meta = {
            "connector": "github_actions",
            "owner": owner,
            "repo": repo,
            "run_id": run_id,
            "target_job_ids": [int(j["id"]) for j in target_jobs[:3]],
            "failing_steps": failing_steps_meta,
            "job_urls": job_urls,
            "normalization": norm.stats.model_dump(mode="json"),
        }
        return GitHubIngestResult(
            normalization=norm,
            external_ref=ext_ref,
            connector_metadata=conn_meta,
        )
