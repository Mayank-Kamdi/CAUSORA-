"""Shared deterministic log normalizer using ANSI stripping, UTC timestamps, and Drain3."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import re
from typing import Any, Sequence

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig
from pydantic import BaseModel, ConfigDict, Field

from src.connectors.errors import ConnectorParseError, ConnectorPayloadTooLargeError
from src.ingestion.schemas import (
    GROUND_TRUTH_FORBIDDEN_FIELDS,
    EventType,
    EvidenceRecord,
    IncidentInput,
    SeverityLevel,
)

logger = logging.getLogger(__name__)

MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MiB guardrail before Drain3 / HTTP 413 check
MAX_RAW_LINES = 20_000
DEFAULT_WINDOW_EVENTS = 60
MIN_WINDOW_EVENTS = 1
MAX_WINDOW_EVENTS = 80

_ANSI_ESCAPE_RE = re.compile(
    r"\x1B(?:\][^\x07\x1B]*(?:\x07|\x1B\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])"
)
_FRACTIONAL_SEC_RE = re.compile(r"\.(\d{6})\d+")
_GITHUB_ERROR_RE = re.compile(r"##\[error\]\s*", re.IGNORECASE)
_GITHUB_WARNING_RE = re.compile(r"##\[warning\]\s*", re.IGNORECASE)
_GITHUB_GROUP_RE = re.compile(r"^##\[(group|endgroup|section)\]\s*", re.IGNORECASE)
_GITHUB_COMMAND_NOISE_RE = re.compile(r"^##\[(debug|command)\]", re.IGNORECASE)

_TRACE_START_RE = re.compile(
    r"(Traceback \(most recent call last\):|^\s*Caused by:|^\s*panic:|"
    r"\b(?:Exception|Error):\s+.+$)",
    re.IGNORECASE,
)
_TRACE_CONT_RE = re.compile(
    r"^(?:\s+at\s+|\s+File\s+\"|\s{2,}(?:in\s+|\.\.\.\s*\d+\s+more|[A-Za-z_]\w*(?:Error|Exception):|\^+|~+|\|)|\t+)"
)
_EXIT_CODE_ERROR_RE = re.compile(
    r"\b(?:exit(?:ed)?\s+(?:with\s+)?code\s+[1-9]\d*|oom[-_\s]?killed|out\s+of\s+memory|killed\s+process)\b",
    re.IGNORECASE,
)
_SEV_CRITICAL_RE = re.compile(r"\b(?:FATAL|CRITICAL|CRIT|PANIC|EMERG)\b")
_SEV_ERROR_RE = re.compile(r"\b(?:ERROR|ERR|EXCEPTION|FAILED|FAILURE|TRACEBACK)\b", re.IGNORECASE)
_SEV_WARN_RE = re.compile(r"\b(?:WARN|WARNING)\b", re.IGNORECASE)
_SEV_INFO_RE = re.compile(r"\b(?:INFO|NOTICE|DEBUG|TRACE)\b")
_EXPLICIT_LEVEL_RE = re.compile(
    r"^(?:[-|]\s*)?(?:\[)?(?P<lvl>FATAL|CRITICAL|CRIT|PANIC|EMERG|ERROR|ERR|WARN|WARNING|INFO|DEBUG|TRACE)"
    r"(?:\])?(?=[\s:\]|])",
    re.IGNORECASE,
)
_EXCEPTION_SIGNAL_RE = re.compile(
    r"\b(?:[A-Za-z_]\w*(?:Error|Exception)|Traceback|Out\s+of\s+Memory|Segmentation\s+fault|"
    r"DataStreamer\s+Exception)\b"
)

_NETWORK_EVENT_RE = re.compile(
    r"\b(?:connection\s+refused|timed?\s*out|econnrefused|dns|resolve\s+host|socket|tls|ssl|502|504)\b",
    re.IGNORECASE,
)
_CONFIG_EVENT_RE = re.compile(
    r"\b(?:config|env\s+var|secret|permission\s+denied|unauthorized|401|403|token|invalid\s+argument)\b",
    re.IGNORECASE,
)
_HEALTH_EVENT_RE = re.compile(
    r"\b(?:health\s*check|readiness|liveness|exit\s+code|oom|container\s+state|restart)\b",
    re.IGNORECASE,
)
_DEPLOY_EVENT_RE = re.compile(
    r"\b(?:deploy|rollout|checkout|install|build|docker\s+build|pulling\s+image)\b",
    re.IGNORECASE,
)

# Leading timestamp extraction patterns
_ISO_LEADING_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+(?P<rest>.*)$"
)
_SYSLOG_LEADING_RE = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(?P<rest>.*)$"
)


def strip_ansi(text: str) -> str:
    """Strip ANSI escape codes and carriage returns cleanly."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    return cleaned.replace("\r", "")


def enforce_upload_size_limit(raw_bytes: bytes, *, max_bytes: int = MAX_LOG_BYTES) -> None:
    """Raise HTTP 413-mapped error if an uploaded raw log exceeds the size cap."""
    if len(raw_bytes) > max_bytes:
        raise ConnectorPayloadTooLargeError(
            f"Uploaded raw log is {len(raw_bytes)} bytes, exceeding the {max_bytes} byte limit."
        )


def truncate_log_tail(
    raw_text: str,
    *,
    max_bytes: int = MAX_LOG_BYTES,
    max_lines: int = MAX_RAW_LINES,
) -> tuple[str, dict[str, Any]]:
    """Tail-truncate huge fetched logs safely before Drain3 while recording truncation stats."""
    encoded = raw_text.encode("utf-8", errors="replace")
    raw_byte_count = len(encoded)
    all_lines = raw_text.splitlines()
    raw_line_count = len(all_lines)
    truncated = False

    working_text = raw_text
    if raw_byte_count > max_bytes:
        truncated = True
        tail_bytes = encoded[-max_bytes:]
        decoded_tail = tail_bytes.decode("utf-8", errors="replace")
        # Drop likely split partial first line after slicing mid-stream
        newline_idx = decoded_tail.find("\n")
        if newline_idx != -1:
            decoded_tail = decoded_tail[newline_idx + 1 :]
        working_text = decoded_tail

    working_lines = working_text.splitlines()
    if len(working_lines) > max_lines:
        truncated = True
        working_lines = working_lines[-max_lines:]
        working_text = "\n".join(working_lines)

    retained_line_count = len(working_lines)
    dropped_prefix_lines = max(0, raw_line_count - retained_line_count)
    stats = {
        "raw_bytes": raw_byte_count,
        "retained_bytes": len(working_text.encode("utf-8", errors="replace")),
        "raw_line_count": raw_line_count,
        "retained_line_count": retained_line_count,
        "dropped_prefix_lines": dropped_prefix_lines,
        "truncated": truncated,
    }
    return working_text, stats


def parse_timestamp_utc(
    raw_value: str,
    *,
    default_year: int | None = None,
) -> datetime | None:
    """Parse ISO-8601, Docker RFC3339Nano, or syslog timestamps into UTC datetimes."""
    token = raw_value.strip()
    if not token:
        return None

    iso_candidate = _FRACTIONAL_SEC_RE.sub(r".\1", token)
    if iso_candidate.endswith("Z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    year = default_year or datetime.now(timezone.utc).year
    for fmt in ("%b %d %H:%M:%S", "%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            dt = datetime.strptime(token, fmt)
            if fmt == "%b %d %H:%M:%S":
                dt = dt.replace(year=year)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


@dataclass
class RawLogLine:
    """Intermediate log item emitted by live connectors before Drain3 normalization."""

    message: str
    timestamp: datetime | None = None
    raw_timestamp: str | None = None
    service: str = "service"
    source: str | None = None
    severity: SeverityLevel | None = None
    event_type: EventType | None = None
    line_number: int = 1
    force_priority: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class NormalizationStats(BaseModel):
    """Summary of raw log truncation, Drain3 deduplication, and windowing."""

    model_config = ConfigDict(extra="forbid")

    raw_bytes: int = Field(ge=0)
    retained_bytes: int = Field(ge=0)
    raw_line_count: int = Field(ge=0)
    retained_line_count: int = Field(ge=0)
    dropped_prefix_lines: int = Field(ge=0)
    truncated: bool = False
    parsed_line_count: int = Field(ge=0)
    unique_templates: int = Field(ge=0)
    deduplicated_event_count: int = Field(ge=0)
    dropped_info_repeats: int = Field(ge=0)
    final_event_count: int = Field(ge=0)
    max_events_cap: int = Field(ge=1)


class NormalizationResult(BaseModel):
    """Canonical validated IncidentInput paired with non-LLM normalization stats."""

    model_config = ConfigDict(extra="forbid")

    incident: IncidentInput
    stats: NormalizationStats


def _build_drain3_miner() -> TemplateMiner:
    """Create a fresh programmatic Drain3 TemplateMiner (no ini/state files required)."""
    cfg = TemplateMinerConfig()
    cfg.drain_depth = 4
    cfg.drain_sim_th = 0.4
    cfg.drain_max_children = 100
    cfg.drain_max_clusters = 1024
    cfg.profiling_enabled = False
    cfg.parametrize_numeric_tokens = True
    cfg.masking_instructions = [
        MaskingInstruction(
            r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})((?=[^A-Za-z0-9])|$)",
            "IP",
        ),
        MaskingInstruction(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
            "UUID",
        ),
        MaskingInstruction(
            r"\b(?:0x[0-9a-fA-F]+|[0-9a-fA-F]{12,})\b",
            "HEX",
        ),
        MaskingInstruction(
            r"((?<=[^A-Za-z0-9])|^)([-+]?\d+(?:\.\d+)?)((?=[^A-Za-z0-9])|$)",
            "NUM",
        ),
    ]
    return TemplateMiner(config=cfg)


def _infer_severity_and_clean_message(
    raw_message: str,
    explicit_severity: SeverityLevel | None = None,
) -> tuple[str, SeverityLevel, bool]:
    """Infer severity and preserve GitHub ##[error]/##[warning] signals cleanly."""
    text = strip_ansi(raw_message).strip()
    is_gh_error = bool(_GITHUB_ERROR_RE.search(text))
    is_gh_warn = bool(_GITHUB_WARNING_RE.search(text))

    text = _GITHUB_ERROR_RE.sub("[ERROR] ", text)
    text = _GITHUB_WARNING_RE.sub("[WARNING] ", text)
    text = _GITHUB_GROUP_RE.sub("", text).strip()

    if explicit_severity is not None and not is_gh_error:
        high_prio = explicit_severity in {
            SeverityLevel.CRITICAL,
            SeverityLevel.HIGH,
            SeverityLevel.ERROR,
        } or bool(_EXCEPTION_SIGNAL_RE.search(text) or _EXIT_CODE_ERROR_RE.search(text))
        return text, explicit_severity, high_prio

    if is_gh_error:
        return text, SeverityLevel.ERROR, True

    explicit_hdr = _EXPLICIT_LEVEL_RE.match(text)
    if explicit_hdr:
        lvl = explicit_hdr.group("lvl").upper()
        if lvl in {"FATAL", "CRITICAL", "CRIT", "PANIC", "EMERG"}:
            return text, SeverityLevel.CRITICAL, True
        if lvl in {"ERROR", "ERR"}:
            if _SEV_CRITICAL_RE.search(text) or _EXIT_CODE_ERROR_RE.search(text):
                return text, SeverityLevel.CRITICAL, True
            return text, SeverityLevel.ERROR, True
        if lvl in {"WARN", "WARNING"}:
            if _EXIT_CODE_ERROR_RE.search(text):
                return text, SeverityLevel.CRITICAL, True
            return text, SeverityLevel.WARNING, bool(
                _EXCEPTION_SIGNAL_RE.search(text) or _TRACE_START_RE.search(text)
            )
        if _EXIT_CODE_ERROR_RE.search(text):
            return text, SeverityLevel.CRITICAL, True
        if _EXCEPTION_SIGNAL_RE.search(text):
            return text, SeverityLevel.INFO, True
        return text, SeverityLevel.INFO, False

    if _SEV_CRITICAL_RE.search(text) or _EXIT_CODE_ERROR_RE.search(text):
        return text, SeverityLevel.CRITICAL, True
    if _SEV_ERROR_RE.search(text) or _TRACE_START_RE.search(text):
        return text, SeverityLevel.ERROR, True
    if is_gh_warn or _SEV_WARN_RE.search(text):
        return text, SeverityLevel.WARNING, False
    if _SEV_INFO_RE.search(text):
        return text, SeverityLevel.INFO, False
    return text, SeverityLevel.INFO, False


def _infer_event_type(
    message: str,
    *,
    severity: SeverityLevel,
    explicit_type: EventType | None = None,
    is_trace: bool = False,
) -> EventType:
    """Classify log line into canonical EventType deterministically."""
    if explicit_type is not None:
        return explicit_type
    if is_trace or "traceback" in message.lower():
        return EventType.TRACE
    if _HEALTH_EVENT_RE.search(message):
        return EventType.HEALTH_CHECK
    if _NETWORK_EVENT_RE.search(message):
        return EventType.NETWORK
    if _CONFIG_EVENT_RE.search(message):
        return EventType.CONFIG_CHANGE
    if _DEPLOY_EVENT_RE.search(message):
        return EventType.DEPLOYMENT
    if severity in {SeverityLevel.CRITICAL, SeverityLevel.ERROR}:
        return EventType.ALERT if "##[" in message or "alert" in message.lower() else EventType.LOG
    return EventType.LOG


def _trim_description(text: str, limit: int = 1200) -> str:
    cleaned = " ".join(text.splitlines()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Strip any keys matching GROUND_TRUTH_FORBIDDEN_FIELDS defensively."""
    return {
        k: v
        for k, v in metadata.items()
        if k not in GROUND_TRUTH_FORBIDDEN_FIELDS
    }


def _fold_stack_traces(entries: Sequence[RawLogLine], *, fallback_ts: datetime) -> list[dict[str, Any]]:
    """Resolve timestamps cleanly and fold multi-line stack traces onto parent failure."""
    normalized_items: list[dict[str, Any]] = []
    last_ts = fallback_ts

    for idx, raw in enumerate(entries):
        cleaned_msg, severity, is_high_prio = _infer_severity_and_clean_message(
            raw.message,
            explicit_severity=raw.severity,
        )
        if not cleaned_msg or _GITHUB_COMMAND_NOISE_RE.match(cleaned_msg):
            continue

        ts = raw.timestamp
        raw_ts = raw.raw_timestamp
        inherited_ts = False
        if ts is None and raw_ts:
            ts = parse_timestamp_utc(raw_ts, default_year=fallback_ts.year)
        if ts is None:
            ts = last_ts
            inherited_ts = True
            raw_ts = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            ts = ts.astimezone(timezone.utc)
            last_ts = ts
            if not raw_ts:
                raw_ts = ts.strftime("%Y-%m-%dT%H:%M:%SZ")

        parent = normalized_items[-1] if normalized_items else None
        in_active_trace = bool(
            parent is not None
            and parent["is_trace"]
            and not raw.force_priority
            and raw.service.strip() == parent["service"]
            and not _GITHUB_ERROR_RE.search(raw.message)
            and not _GITHUB_WARNING_RE.search(raw.message)
        )
        is_trace_exception_tail = bool(
            in_active_trace
            and re.match(r"^(?:[A-Za-z_][\w.]*(?:Error|Exception|Fault)|Caused by:)\b", cleaned_msg)
        )
        is_indented_cont = bool(
            in_active_trace and raw.message.startswith(("  ", "\t"))
        )
        is_cont = (
            bool(_TRACE_CONT_RE.match(raw.message)) or is_indented_cont or is_trace_exception_tail
        ) and not raw.force_priority
        if is_cont and parent is not None:
            if len(parent["lines"]) < 12 and len(parent["message"]) < 1000:
                parent["message"] = f"{parent['message']} | {cleaned_msg}"
                parent["lines"].append(raw.line_number)
                parent["is_trace"] = True
                parent["severity"] = (
                    SeverityLevel.CRITICAL
                    if parent["severity"] == SeverityLevel.CRITICAL
                    else SeverityLevel.ERROR
                )
                parent["event_type"] = EventType.TRACE
                parent["is_high_priority"] = True
            continue

        is_trace = bool(_TRACE_START_RE.search(cleaned_msg))
        ev_type = _infer_event_type(
            cleaned_msg,
            severity=severity,
            explicit_type=raw.event_type,
            is_trace=is_trace,
        )
        normalized_items.append(
            {
                "order_index": idx,
                "timestamp": ts,
                "raw_timestamp": raw_ts,
                "inherited_timestamp": inherited_ts,
                "service": raw.service.strip() or "service",
                "source": raw.source,
                "severity": severity,
                "event_type": ev_type,
                "message": cleaned_msg,
                "lines": [raw.line_number],
                "force_priority": raw.force_priority,
                "is_high_priority": bool(is_high_prio or raw.force_priority),
                "is_trace": is_trace,
                "extra_metadata": _sanitize_metadata(raw.metadata),
            }
        )

    return normalized_items


class LogNormalizer:
    """Drain3 + priority-windowing normalizer producing strict IncidentInput payloads."""

    def __init__(
        self,
        *,
        max_bytes: int = MAX_LOG_BYTES,
        max_raw_lines: int = MAX_RAW_LINES,
        default_max_events: int = DEFAULT_WINDOW_EVENTS,
    ) -> None:
        self.max_bytes = max_bytes
        self.max_raw_lines = max_raw_lines
        self.default_max_events = default_max_events

    def normalize_raw_text(
        self,
        raw_text: str,
        *,
        incident_id: str,
        title: str,
        description: str,
        default_service: str,
        source_name: str,
        max_events: int | None = None,
        fallback_timestamp: datetime | None = None,
    ) -> NormalizationResult:
        """Parse timestamped/plain log text directly into canonical IncidentInput."""
        cleaned_text = strip_ansi(raw_text)
        bounded_text, trunc_stats = truncate_log_tail(
            cleaned_text,
            max_bytes=self.max_bytes,
            max_lines=self.max_raw_lines,
        )
        anchor_ts = (fallback_timestamp or datetime.now(timezone.utc)).astimezone(timezone.utc)
        raw_lines: list[RawLogLine] = []

        for line_no, raw_line in enumerate(bounded_text.splitlines(), start=1):
            line = raw_line.rstrip()
            if not line.strip():
                continue
            parsed_ts: datetime | None = None
            raw_ts_str: str | None = None
            msg_body = line

            iso_match = _ISO_LEADING_RE.match(line.lstrip())
            if iso_match:
                raw_ts_str = iso_match.group("ts")
                parsed_ts = parse_timestamp_utc(raw_ts_str, default_year=anchor_ts.year)
                msg_body = iso_match.group("rest")
            else:
                sys_match = _SYSLOG_LEADING_RE.match(line.lstrip())
                if sys_match:
                    raw_ts_str = sys_match.group("ts")
                    parsed_ts = parse_timestamp_utc(raw_ts_str, default_year=anchor_ts.year)
                    msg_body = sys_match.group("rest")

            raw_lines.append(
                RawLogLine(
                    message=msg_body,
                    timestamp=parsed_ts,
                    raw_timestamp=raw_ts_str,
                    service=default_service,
                    source=source_name,
                    line_number=line_no,
                )
            )

        return self.normalize_lines(
            raw_lines,
            incident_id=incident_id,
            title=title,
            description=description,
            max_events=max_events,
            fallback_timestamp=anchor_ts,
            truncation_stats=trunc_stats,
        )

    def normalize_lines(
        self,
        lines: Sequence[RawLogLine],
        *,
        incident_id: str,
        title: str,
        description: str,
        max_events: int | None = None,
        fallback_timestamp: datetime | None = None,
        truncation_stats: dict[str, Any] | None = None,
    ) -> NormalizationResult:
        """Deduplicate INFO noise via Drain3, prioritize failures/context, and validate."""
        target_cap = max(
            MIN_WINDOW_EVENTS,
            min(MAX_WINDOW_EVENTS, max_events if max_events is not None else self.default_max_events),
        )
        anchor_ts = (fallback_timestamp or datetime.now(timezone.utc)).astimezone(timezone.utc)
        folded = _fold_stack_traces(lines, fallback_ts=anchor_ts)
        if not folded:
            raise ConnectorParseError("No normalizable log events found in input stream.")

        miner = _build_drain3_miner()
        for item in folded:
            drain_res = miner.add_log_message(item["message"])
            item["template_id"] = int(drain_res["cluster_id"])
            item["template_mined"] = str(drain_res["template_mined"])

        # Deduplicate noisy INFO globally by (service, template_id), and collapse consecutive
        # identical Tier-1/Tier-2 floods so one repeated error loop never crowds out causal context.
        deduped: list[dict[str, Any]] = []
        info_clusters: dict[tuple[str, int], dict[str, Any]] = {}
        dropped_info_repeats = 0

        for item in folded:
            sev: SeverityLevel = item["severity"]
            key = (item["service"], item["template_id"])
            if sev == SeverityLevel.INFO and not item["force_priority"]:
                existing = info_clusters.get(key)
                if existing is not None:
                    existing["repeat_count"] += 1
                    existing["lines"].extend(item["lines"])
                    dropped_info_repeats += 1
                    continue
                item["repeat_count"] = 1
                info_clusters[key] = item
                deduped.append(item)
                continue

            if (
                deduped
                and not item["force_priority"]
                and deduped[-1]["service"] == item["service"]
                and deduped[-1]["template_id"] == item["template_id"]
                and deduped[-1]["severity"] == sev
                and not deduped[-1]["force_priority"]
            ):
                deduped[-1]["repeat_count"] += 1
                deduped[-1]["lines"].extend(item["lines"])
                continue

            item["repeat_count"] = 1
            deduped.append(item)

        # Severity-aware & template-diverse priority windowing:
        # 1. forced events -> 2. unique CRITICAL/FATAL -> 3. unique ERROR/Exception ->
        # 4. unique Exception-bearing WARN -> 5. remaining CRITICAL/ERROR ->
        # 6. unique WARN -> 7. +/-2 context neighbors -> 8. remaining WARN -> 9. INFO noise.
        forced_indices = [i for i, x in enumerate(deduped) if x["force_priority"]]
        forced_set = set(forced_indices)

        seen_high_templates: set[tuple[str, int]] = set()
        critical_first_indices: list[int] = []
        critical_repeat_indices: list[int] = []
        error_first_indices: list[int] = []
        error_repeat_indices: list[int] = []
        warn_exc_first_indices: list[int] = []

        for i, x in enumerate(deduped):
            if i in forced_set:
                continue
            sev: SeverityLevel = x["severity"]
            tpl_key = (x["service"], x["template_id"])
            if sev in {SeverityLevel.CRITICAL, SeverityLevel.HIGH}:
                if tpl_key not in seen_high_templates:
                    seen_high_templates.add(tpl_key)
                    critical_first_indices.append(i)
                else:
                    critical_repeat_indices.append(i)
            elif sev == SeverityLevel.ERROR or (x["is_high_priority"] and sev != SeverityLevel.WARNING):
                if tpl_key not in seen_high_templates:
                    seen_high_templates.add(tpl_key)
                    error_first_indices.append(i)
                else:
                    error_repeat_indices.append(i)
            elif sev == SeverityLevel.WARNING and x["is_high_priority"]:
                if tpl_key not in seen_high_templates:
                    seen_high_templates.add(tpl_key)
                    warn_exc_first_indices.append(i)
                else:
                    error_repeat_indices.append(i)

        high_prio_set = set(
            forced_indices
            + critical_first_indices
            + critical_repeat_indices
            + error_first_indices
            + error_repeat_indices
            + warn_exc_first_indices
        )
        context_set: set[int] = set()
        for fail_idx in forced_indices + critical_first_indices + error_first_indices + warn_exc_first_indices:
            for offset in (-2, -1, 1, 2):
                ctx = fail_idx + offset
                if 0 <= ctx < len(deduped):
                    context_set.add(ctx)

        seen_warn_templates: set[tuple[str, int]] = set()
        warn_first_indices: list[int] = []
        warn_repeat_indices: list[int] = []
        for i, x in enumerate(deduped):
            if i in high_prio_set or x["severity"] != SeverityLevel.WARNING:
                continue
            tpl_key = (x["service"], x["template_id"])
            if tpl_key not in seen_warn_templates:
                seen_warn_templates.add(tpl_key)
                warn_first_indices.append(i)
            else:
                warn_repeat_indices.append(i)

        warn_set = set(warn_first_indices + warn_repeat_indices)
        context_indices = [
            i for i in sorted(context_set)
            if i not in high_prio_set and i not in warn_set
        ]
        info_indices = [
            i for i in range(len(deduped))
            if i not in high_prio_set
            and i not in warn_set
            and i not in context_set
        ]

        selected: set[int] = set()
        for bucket in (
            forced_indices,
            critical_first_indices,
            error_first_indices,
            warn_exc_first_indices,
            critical_repeat_indices,
            error_repeat_indices,
            warn_first_indices,
            context_indices,
            warn_repeat_indices,
            info_indices,
        ):
            for idx in bucket:
                if len(selected) >= target_cap:
                    break
                selected.add(idx)
            if len(selected) >= target_cap:
                break

        ordered_selected = [deduped[i] for i in sorted(selected)]
        ordered_selected.sort(key=lambda item: (item["timestamp"], item["order_index"]))

        evidence_records: list[EvidenceRecord] = []
        services_seen: list[str] = []
        highest_sev = SeverityLevel.INFO

        for pos, item in enumerate(ordered_selected, start=1):
            eid = f"E{pos:03d}"
            repeat = item["repeat_count"]
            desc = _trim_description(item["message"])
            if repeat > 1:
                desc = f"[x{repeat}] {desc}"

            if item["service"] not in services_seen:
                services_seen.append(item["service"])
            if item["severity"] == SeverityLevel.CRITICAL:
                highest_sev = SeverityLevel.CRITICAL
            elif item["severity"] == SeverityLevel.ERROR and highest_sev != SeverityLevel.CRITICAL:
                highest_sev = SeverityLevel.ERROR
            elif item["severity"] == SeverityLevel.WARNING and highest_sev == SeverityLevel.INFO:
                highest_sev = SeverityLevel.WARNING

            ev_meta: dict[str, Any] = {
                "repeat_count": repeat,
                "template_id": item["template_id"],
                "template_mined": item["template_mined"],
                "line_numbers": item["lines"][:25],
            }
            if item["inherited_timestamp"]:
                ev_meta["inherited_timestamp"] = True
            ev_meta.update(item["extra_metadata"])
            ev_meta = _sanitize_metadata(ev_meta)

            evidence_records.append(
                EvidenceRecord(
                    id=eid,
                    timestamp=item["timestamp"],
                    raw_timestamp=item["raw_timestamp"],
                    service=item["service"],
                    event_type=item["event_type"],
                    description=desc,
                    severity=item["severity"],
                    source=item["source"],
                    metadata=ev_meta,
                )
            )

        incident = IncidentInput(
            incident_id=incident_id,
            title=title,
            description=description,
            reported_at=ordered_selected[-1]["timestamp"],
            severity=highest_sev,
            services_involved=services_seen,
            evidence=evidence_records,
        )

        trunc = truncation_stats or {
            "raw_bytes": sum(len(x.message.encode("utf-8", errors="replace")) for x in lines),
            "retained_bytes": sum(len(x.message.encode("utf-8", errors="replace")) for x in lines),
            "raw_line_count": len(lines),
            "retained_line_count": len(lines),
            "dropped_prefix_lines": 0,
            "truncated": False,
        }
        stats = NormalizationStats(
            raw_bytes=int(trunc["raw_bytes"]),
            retained_bytes=int(trunc["retained_bytes"]),
            raw_line_count=int(trunc["raw_line_count"]),
            retained_line_count=int(trunc["retained_line_count"]),
            dropped_prefix_lines=int(trunc["dropped_prefix_lines"]),
            truncated=bool(trunc["truncated"]),
            parsed_line_count=len(folded),
            unique_templates=len(miner.drain.clusters),
            deduplicated_event_count=len(deduped),
            dropped_info_repeats=dropped_info_repeats,
            final_event_count=len(evidence_records),
            max_events_cap=target_cap,
        )
        logger.info(
            "log_normalized incident_id=%s parsed=%d templates=%d final=%d truncated=%s",
            incident_id,
            stats.parsed_line_count,
            stats.unique_templates,
            stats.final_event_count,
            stats.truncated,
        )
        return NormalizationResult(incident=incident, stats=stats)
