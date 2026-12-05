"""Live local Docker container logs and state connector using the Python docker SDK."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
from typing import Any, Callable

import docker
from docker.errors import APIError, DockerException, NotFound
from pydantic import BaseModel, ConfigDict, Field

from src.connectors.errors import (
    ConnectorNotFoundError,
    ConnectorParseError,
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

_DOCKER_TS_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+(?P<msg>.*)$"
)


class DockerContainerSummary(BaseModel):
    """Metadata summary for a local Docker container."""

    model_config = ConfigDict(extra="forbid")

    container_id: str
    short_id: str
    name: str
    image: str
    status: str
    exit_code: int | None = None
    oom_killed: bool = False
    restart_count: int = 0
    started_at: str | None = None
    finished_at: str | None = None


class DockerIngestResult(BaseModel):
    """Normalized Docker container incident paired with connector metadata."""

    model_config = ConfigDict(extra="forbid")

    normalization: NormalizationResult
    external_ref: str
    connector_metadata: dict[str, Any] = Field(default_factory=dict)


def _decode_logs_output(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        return raw
    # Generator / stream fallback
    chunks: list[str] = []
    for item in raw:
        chunks.append(item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item))
    return "".join(chunks)


def _extract_image_name(container: Any) -> str:
    attrs = getattr(container, "attrs", None) or {}
    cfg_image = attrs.get("Config", {}).get("Image")
    if cfg_image:
        return str(cfg_image)
    try:
        image_obj = getattr(container, "image", None)
        tags = getattr(image_obj, "tags", None) or []
        if tags:
            return str(tags[0])
    except (DockerException, OSError, AttributeError):
        pass
    image_id = attrs.get("Image")
    if image_id:
        return str(image_id)[:19]
    return "unknown"


def _is_zero_docker_ts(ts_str: str | None) -> bool:
    return not ts_str or ts_str.startswith("0001-01-01")


class DockerLogsClient:
    """Connector listing local Docker containers and normalizing stdout/stderr + container state."""

    def __init__(
        self,
        *,
        client_factory: Callable[[], Any] | None = None,
        normalizer: LogNormalizer | None = None,
    ) -> None:
        self._client_factory = client_factory or docker.from_env
        self.normalizer = normalizer or LogNormalizer(
            max_bytes=MAX_LOG_BYTES,
            max_raw_lines=MAX_RAW_LINES,
            default_max_events=DEFAULT_WINDOW_EVENTS,
        )

    def _connect(self) -> Any:
        try:
            client = self._client_factory()
            client.ping()
            return client
        except (DockerException, OSError, ConnectionError) as exc:
            raise ConnectorUnavailableError(
                f"Docker daemon is unreachable ({exc}). Ensure Docker Desktop / dockerd is running."
            ) from exc

    def _summarize_container(self, container: Any) -> DockerContainerSummary:
        attrs = getattr(container, "attrs", None) or {}
        state = attrs.get("State", {})
        cid = str(getattr(container, "id", ""))
        short_id = str(getattr(container, "short_id", cid[:12]))
        name = str(getattr(container, "name", short_id)).lstrip("/")
        status = str(getattr(container, "status", state.get("Status", "unknown")))
        exit_code = state.get("ExitCode")
        oom_killed = bool(state.get("OOMKilled", False))
        restart_count = int(attrs.get("RestartCount", 0) or 0)
        started_at = None if _is_zero_docker_ts(state.get("StartedAt")) else state.get("StartedAt")
        finished_at = None if _is_zero_docker_ts(state.get("FinishedAt")) else state.get("FinishedAt")
        return DockerContainerSummary(
            container_id=cid,
            short_id=short_id,
            name=name,
            image=_extract_image_name(container),
            status=status,
            exit_code=int(exit_code) if exit_code is not None else None,
            oom_killed=oom_killed,
            restart_count=restart_count,
            started_at=started_at,
            finished_at=finished_at,
        )

    def list_containers(self, *, all_containers: bool = True) -> list[DockerContainerSummary]:
        """List local Docker containers (running + exited by default)."""
        client = self._connect()
        try:
            containers = client.containers.list(all=all_containers)
            return [self._summarize_container(c) for c in containers]
        except (DockerException, OSError, ConnectionError) as exc:
            raise ConnectorUnavailableError(
                f"Failed to list Docker containers: {exc}"
            ) from exc

    def _parse_stream_lines(
        self,
        raw_text: str,
        *,
        stream_name: str,
        service_name: str,
        short_id: str,
        fallback_ts: datetime,
    ) -> tuple[list[RawLogLine], dict[str, Any]]:
        cleaned = strip_ansi(raw_text)
        bounded_text, trunc_stats = truncate_log_tail(
            cleaned,
            max_bytes=MAX_LOG_BYTES,
            max_lines=MAX_RAW_LINES,
        )
        parsed: list[RawLogLine] = []
        for idx, raw_line in enumerate(bounded_text.splitlines(), start=1):
            if not raw_line.strip():
                continue
            m = _DOCKER_TS_RE.match(raw_line.lstrip())
            if m:
                raw_ts = m.group("ts")
                ts = parse_timestamp_utc(raw_ts, default_year=fallback_ts.year)
                msg = m.group("msg")
            else:
                raw_ts = None
                ts = None
                msg = raw_line
            if not msg.strip():
                continue
            parsed.append(
                RawLogLine(
                    message=msg,
                    timestamp=ts,
                    raw_timestamp=raw_ts,
                    service=service_name,
                    source=f"docker:{stream_name}",
                    line_number=idx,
                    metadata={"stream": stream_name, "container_id": short_id},
                )
            )
        return parsed, trunc_stats

    def ingest_container_logs(
        self,
        container_id: str,
        *,
        tail: int = 500,
        since_seconds: int | None = None,
        max_events: int = DEFAULT_WINDOW_EVENTS,
        incident_id: str | None = None,
    ) -> DockerIngestResult:
        """Pull container stdout/stderr + State.ExitCode/OOMKilled and normalize into IncidentInput."""
        client = self._connect()
        try:
            container = client.containers.get(container_id)
        except NotFound as exc:
            raise ConnectorNotFoundError(f"Docker container '{container_id}' not found.") from exc
        except (DockerException, OSError, ConnectionError) as exc:
            raise ConnectorUnavailableError(
                f"Failed to inspect Docker container '{container_id}': {exc}"
            ) from exc

        summary = self._summarize_container(container)
        attrs = getattr(container, "attrs", None) or {}
        state = attrs.get("State", {})
        state_error = str(state.get("Error") or "").strip()

        log_kwargs: dict[str, Any] = {"timestamps": True, "tail": tail}
        if since_seconds is not None:
            log_kwargs["since"] = max(1, int(since_seconds))

        try:
            stdout_raw = _decode_logs_output(
                container.logs(stdout=True, stderr=False, **log_kwargs)
            )
            stderr_raw = _decode_logs_output(
                container.logs(stdout=False, stderr=True, **log_kwargs)
            )
        except (APIError, DockerException, OSError, ConnectionError) as exc:
            raise ConnectorUnavailableError(
                f"Failed to read logs from container '{summary.name}': {exc}"
            ) from exc

        anchor_now = datetime.now(timezone.utc)
        state_ts = (
            parse_timestamp_utc(summary.finished_at or "")
            or parse_timestamp_utc(summary.started_at or "")
            or anchor_now
        )

        stdout_lines, out_trunc = self._parse_stream_lines(
            stdout_raw,
            stream_name="stdout",
            service_name=summary.name,
            short_id=summary.short_id,
            fallback_ts=state_ts,
        )
        stderr_lines, err_trunc = self._parse_stream_lines(
            stderr_raw,
            stream_name="stderr",
            service_name=summary.name,
            short_id=summary.short_id,
            fallback_ts=state_ts,
        )

        # Inject explicit factual container state evidence events (never hidden or guessed)
        state_events: list[RawLogLine] = []
        if summary.oom_killed or (summary.exit_code is not None and summary.exit_code != 0) or state_error:
            err_suffix = f" | State.Error={state_error}" if state_error else ""
            state_desc = (
                f"Container '{summary.name}' ({summary.short_id}, image={summary.image}) "
                f"reported status={summary.status}, ExitCode={summary.exit_code}, "
                f"OOMKilled={summary.oom_killed}, RestartCount={summary.restart_count}{err_suffix}"
            )
            state_events.append(
                RawLogLine(
                    message=state_desc,
                    timestamp=state_ts,
                    raw_timestamp=state_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    service=summary.name,
                    source="docker:state",
                    severity=SeverityLevel.CRITICAL if summary.oom_killed else SeverityLevel.ERROR,
                    event_type=EventType.HEALTH_CHECK,
                    line_number=0,
                    force_priority=True,
                    metadata={
                        "container_id": summary.short_id,
                        "exit_code": summary.exit_code,
                        "oom_killed": summary.oom_killed,
                        "restart_count": summary.restart_count,
                        "container_status": summary.status,
                    },
                )
            )
        elif stdout_lines or stderr_lines:
            state_events.append(
                RawLogLine(
                    message=(
                        f"Container '{summary.name}' ({summary.short_id}, image={summary.image}) "
                        f"state: status={summary.status}, ExitCode={summary.exit_code}, "
                        f"OOMKilled={summary.oom_killed}"
                    ),
                    timestamp=state_ts,
                    raw_timestamp=state_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    service=summary.name,
                    source="docker:state",
                    severity=SeverityLevel.INFO,
                    event_type=EventType.HEALTH_CHECK,
                    line_number=0,
                    force_priority=True,
                    metadata={
                        "container_id": summary.short_id,
                        "exit_code": summary.exit_code,
                        "oom_killed": summary.oom_killed,
                        "restart_count": summary.restart_count,
                        "container_status": summary.status,
                    },
                )
            )

        combined_lines = stdout_lines + stderr_lines + state_events
        if not combined_lines:
            raise ConnectorParseError(
                f"Docker container '{summary.name}' ({summary.short_id}) emitted no logs or termination state."
            )

        resolved_id = incident_id or f"DOCKER-{summary.name}-{summary.short_id}"
        resolved_id = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved_id).strip("-")
        title = f"Docker Container Incident: {summary.name} ({summary.image})"
        description = (
            f"Live logs and container state fetched from Docker container '{summary.name}' "
            f"(id={summary.short_id}, status={summary.status}, ExitCode={summary.exit_code}, "
            f"OOMKilled={summary.oom_killed})."
        )
        trunc_summary = {
            "raw_bytes": out_trunc["raw_bytes"] + err_trunc["raw_bytes"],
            "retained_bytes": out_trunc["retained_bytes"] + err_trunc["retained_bytes"],
            "raw_line_count": out_trunc["raw_line_count"] + err_trunc["raw_line_count"],
            "retained_line_count": out_trunc["retained_line_count"] + err_trunc["retained_line_count"],
            "dropped_prefix_lines": out_trunc["dropped_prefix_lines"] + err_trunc["dropped_prefix_lines"],
            "truncated": bool(out_trunc["truncated"] or err_trunc["truncated"]),
        }
        norm = self.normalizer.normalize_lines(
            combined_lines,
            incident_id=resolved_id,
            title=title,
            description=description,
            max_events=max_events,
            fallback_timestamp=state_ts,
            truncation_stats=trunc_summary,
        )
        ext_ref = f"docker:{summary.short_id}:{summary.name}"
        conn_meta = {
            "connector": "docker",
            "container_id": summary.container_id,
            "short_id": summary.short_id,
            "container_name": summary.name,
            "image": summary.image,
            "status": summary.status,
            "exit_code": summary.exit_code,
            "oom_killed": summary.oom_killed,
            "restart_count": summary.restart_count,
            "normalization": norm.stats.model_dump(mode="json"),
        }
        return DockerIngestResult(
            normalization=norm,
            external_ref=ext_ref,
            connector_metadata=conn_meta,
        )
