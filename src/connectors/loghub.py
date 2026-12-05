"""Raw Loghub / server .log file adapter with Drain3 parsing and zero GT leakage."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.connectors.errors import ConnectorParseError
from src.connectors.normalizer import (
    DEFAULT_WINDOW_EVENTS,
    MAX_LOG_BYTES,
    MAX_RAW_LINES,
    LogNormalizer,
    NormalizationResult,
    RawLogLine,
    enforce_upload_size_limit,
    parse_timestamp_utc,
    strip_ansi,
    truncate_log_tail,
)
from src.ingestion.schemas import EventType, SeverityLevel

LoghubFormatChoice = Literal["auto", "openstack", "hdfs", "linux", "generic"]

# Loghub anomaly-detection label prefixes (must be stripped to prevent leakage)
_LOGHUB_LABEL_PREFIX_RE = re.compile(r"^(?:[-+]|[01])\s+(?=\d)")

_OPENSTACK_RE = re.compile(
    r"^(?P<logfile>\S+\.log(?:\.\d+)?)\s+"
    r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>CRITICAL|FATAL|ERROR|WARNING|WARN|INFO|DEBUG)\s+"
    r"(?P<service>\S+)\s+"
    r"(?:\[(?P<req_ctx>[^\]]*)\]\s*)?"
    r"(?P<msg>.*)$"
)
_HDFS_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+"
    r"(?P<level>FATAL|CRITICAL|ERROR|WARN|WARNING|INFO|DEBUG)\s+"
    r"(?P<service>[^:\s]+):\s*(?P<msg>.*)$"
)
_LINUX_SYSLOG_RE = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?P<host>\S+)\s+"
    r"(?P<service>[^\[:\s]+)(?:\[(?P<pid>\d+)\])?:\s*"
    r"(?P<msg>.*)$"
)


class LoghubIngestResult(BaseModel):
    """Normalized Loghub / raw server log incident paired with connector metadata."""

    model_config = ConfigDict(extra="forbid")

    normalization: NormalizationResult
    detected_format: str
    external_ref: str
    connector_metadata: dict[str, Any] = Field(default_factory=dict)


def _map_level(raw_level: str) -> SeverityLevel:
    token = raw_level.strip().upper()
    if token in {"FATAL", "CRITICAL", "CRIT"}:
        return SeverityLevel.CRITICAL
    if token in {"ERROR", "ERR"}:
        return SeverityLevel.ERROR
    if token in {"WARN", "WARNING"}:
        return SeverityLevel.WARNING
    return SeverityLevel.INFO


def _detect_log_format(lines: list[str]) -> str:
    sample = [ln for ln in lines if ln.strip()][:25]
    if not sample:
        return "generic"
    openstack_hits = sum(1 for ln in sample if _OPENSTACK_RE.match(ln))
    hdfs_hits = sum(1 for ln in sample if _HDFS_RE.match(ln))
    linux_hits = sum(1 for ln in sample if _LINUX_SYSLOG_RE.match(ln))
    best_fmt, best_score = max(
        [("openstack", openstack_hits), ("hdfs", hdfs_hits), ("linux", linux_hits)],
        key=lambda item: item[1],
    )
    return best_fmt if best_score >= max(1, len(sample) // 4) else "generic"


def _strip_loghub_labels(line: str) -> tuple[str, bool]:
    """Remove leading Loghub anomaly labels (e.g., '- 1117838570 ...' or '1 ...')."""
    stripped = line.lstrip()
    cleaned = _LOGHUB_LABEL_PREFIX_RE.sub("", stripped)
    return cleaned, cleaned != stripped


def ingest_raw_log_bytes(
    raw_bytes: bytes,
    *,
    filename: str = "raw.log",
    incident_id: str | None = None,
    title: str | None = None,
    log_format: LoghubFormatChoice = "auto",
    max_events: int = DEFAULT_WINDOW_EVENTS,
    max_bytes: int = MAX_LOG_BYTES,
    normalizer: LogNormalizer | None = None,
) -> LoghubIngestResult:
    """Parse raw .log bytes (OpenStack/HDFS/Linux/generic) cleanly with zero GT leakage."""
    enforce_upload_size_limit(raw_bytes, max_bytes=max_bytes)
    if not raw_bytes.strip():
        raise ConnectorParseError("Uploaded raw .log file is empty.")

    raw_text = strip_ansi(raw_bytes.decode("utf-8", errors="replace"))
    bounded_text, trunc_stats = truncate_log_tail(
        raw_text,
        max_bytes=max_bytes,
        max_lines=MAX_RAW_LINES,
    )

    cleaned_lines: list[str] = []
    stripped_labels_count = 0
    for ln in bounded_text.splitlines():
        if not ln.strip():
            continue
        # Skip CSV-style header lines if someone exports structured labels alongside raw logs
        if ln.strip().lower().startswith(("label,", "anomaly,", "ground_truth,")):
            stripped_labels_count += 1
            continue
        cleaned, was_stripped = _strip_loghub_labels(ln)
        if was_stripped:
            stripped_labels_count += 1
        cleaned_lines.append(cleaned)

    if not cleaned_lines:
        raise ConnectorParseError("No log lines remained after cleaning.")

    active_format = _detect_log_format(cleaned_lines) if log_format == "auto" else log_format
    anchor_ts = datetime.now(timezone.utc)
    norm_tool = normalizer or LogNormalizer(
        max_bytes=max_bytes,
        max_raw_lines=MAX_RAW_LINES,
        default_max_events=DEFAULT_WINDOW_EVENTS,
    )

    digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
    resolved_id = incident_id or f"LOGHUB-{active_format.upper()}-{digest}"
    resolved_id = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved_id).strip("-")
    resolved_title = title or f"Raw Log Investigation ({active_format}): {filename}"
    description = (
        f"Normalized raw server log '{filename}' (detected format: {active_format}, "
        f"{trunc_stats['raw_line_count']} input lines)."
    )

    if active_format == "generic":
        norm = norm_tool.normalize_raw_text(
            "\n".join(cleaned_lines),
            incident_id=resolved_id,
            title=resolved_title,
            description=description,
            default_service=filename.rsplit(".", 1)[0] or "raw-log",
            source_name=f"loghub:{active_format}",
            max_events=max_events,
            fallback_timestamp=anchor_ts,
        )
        # Preserve byte/line truncation accounting against original raw upload
        norm.stats.raw_bytes = trunc_stats["raw_bytes"]
        norm.stats.retained_bytes = trunc_stats["retained_bytes"]
        norm.stats.raw_line_count = trunc_stats["raw_line_count"]
        norm.stats.retained_line_count = trunc_stats["retained_line_count"]
        norm.stats.dropped_prefix_lines = trunc_stats["dropped_prefix_lines"]
        norm.stats.truncated = trunc_stats["truncated"]
    else:
        parsed_entries: list[RawLogLine] = []
        for idx, ln in enumerate(cleaned_lines, start=1):
            if active_format == "openstack":
                m = _OPENSTACK_RE.match(ln)
                if m:
                    raw_ts = m.group("ts")
                    parsed_entries.append(
                        RawLogLine(
                            message=m.group("msg"),
                            timestamp=parse_timestamp_utc(raw_ts),
                            raw_timestamp=raw_ts,
                            service=m.group("service"),
                            source=f"loghub:openstack:{m.group('logfile')}",
                            severity=_map_level(m.group("level")),
                            line_number=idx,
                            metadata={"pid": m.group("pid")},
                        )
                    )
                    continue
            elif active_format == "hdfs":
                m = _HDFS_RE.match(ln)
                if m:
                    d_str, t_str = m.group("date"), m.group("time")
                    iso_str = (
                        f"20{d_str[0:2]}-{d_str[2:4]}-{d_str[4:6]} "
                        f"{t_str[0:2]}:{t_str[2:4]}:{t_str[4:6]}"
                    )
                    parsed_entries.append(
                        RawLogLine(
                            message=m.group("msg"),
                            timestamp=parse_timestamp_utc(iso_str),
                            raw_timestamp=f"{d_str} {t_str}",
                            service=m.group("service"),
                            source="loghub:hdfs",
                            severity=_map_level(m.group("level")),
                            line_number=idx,
                            metadata={"pid": m.group("pid")},
                        )
                    )
                    continue
            elif active_format == "linux":
                m = _LINUX_SYSLOG_RE.match(ln)
                if m:
                    raw_ts = m.group("ts")
                    meta: dict[str, Any] = {"host": m.group("host")}
                    if m.group("pid"):
                        meta["pid"] = m.group("pid")
                    parsed_entries.append(
                        RawLogLine(
                            message=m.group("msg"),
                            timestamp=parse_timestamp_utc(raw_ts, default_year=anchor_ts.year),
                            raw_timestamp=raw_ts,
                            service=m.group("service"),
                            source="loghub:linux",
                            line_number=idx,
                            metadata=meta,
                        )
                    )
                    continue

            # Unmatched continuation / stack trace frame inside structured log
            parsed_entries.append(
                RawLogLine(
                    message=ln,
                    timestamp=None,
                    raw_timestamp=None,
                    service=parsed_entries[-1].service if parsed_entries else active_format,
                    source=f"loghub:{active_format}",
                    line_number=idx,
                )
            )

        norm = norm_tool.normalize_lines(
            parsed_entries,
            incident_id=resolved_id,
            title=resolved_title,
            description=description,
            max_events=max_events,
            fallback_timestamp=anchor_ts,
            truncation_stats=dict(trunc_stats),
        )

    conn_meta = {
        "connector": "loghub",
        "filename": filename,
        "detected_format": active_format,
        "stripped_label_lines": stripped_labels_count,
        "normalization": norm.stats.model_dump(mode="json"),
    }
    return LoghubIngestResult(
        normalization=norm,
        detected_format=active_format,
        external_ref=f"loghub:{active_format}:{digest}",
        connector_metadata=conn_meta,
    )



