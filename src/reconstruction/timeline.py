"""Chronological timeline reconstruction preserving original timestamps and event lineage."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.ingestion.schemas import EventType, EvidenceRecord, IncidentInput, SeverityLevel
from src.ingestion.validator import _prepare_row_for_validation

logger = logging.getLogger(__name__)

NON_CAUSAL_ORDERING_NOTE = (
    "Chronological precedence (t_A < t_B) provides temporal ordering only and "
    "does NOT by itself establish causation."
)


class TimelineEntry(BaseModel):
    """Single chronologically ordered event inside a reconstructed incident timeline."""

    model_config = ConfigDict(extra="forbid")

    position: int
    id: str
    normalized_timestamp_utc: datetime
    raw_timestamp: str
    was_naive_timestamp: bool = False
    was_out_of_order: bool = False
    original_index: int
    service: str
    event_type: EventType
    description: str
    severity: SeverityLevel | None = None
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    seconds_from_start: float
    delta_prev_seconds: float | None = None


class DuplicateEventRecord(BaseModel):
    """Audit record of a duplicate event dropped during timeline deduplication."""

    model_config = ConfigDict(extra="forbid")

    kept_evidence_id: str
    removed_evidence_id: str
    normalized_timestamp_utc: datetime
    service: str
    event_type: EventType
    description: str
    reason: str


class SkippedTimelineRecord(BaseModel):
    """Audit record for unparseable raw items caught by the defensive timeline entrypoint."""

    model_config = ConfigDict(extra="forbid")

    raw_index: int
    evidence_id: str | None = None
    raw_record: dict[str, Any]
    reason: str


class ReconstructedTimeline(BaseModel):
    """Structured chronological timeline with audit metadata and explicit non-causality note."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    entries: list[TimelineEntry] = Field(default_factory=list)
    total_input_records: int = 0
    unique_event_count: int = 0
    out_of_order_count: int = 0
    duplicate_count: int = 0
    duplicates_removed: list[DuplicateEventRecord] = Field(default_factory=list)
    mixed_timezones_detected: bool = False
    naive_timestamp_count: int = 0
    skipped_invalid_records: list[SkippedTimelineRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    start_time_utc: datetime | None = None
    end_time_utc: datetime | None = None
    duration_seconds: float = 0.0
    ordering_note: str = NON_CAUSAL_ORDERING_NOTE


def _normalize_to_utc(ts: datetime, assumed_naive_tz: timezone) -> tuple[datetime, bool]:
    """Convert aware datetimes to UTC and attach assumed_naive_tz to naive datetimes."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        aware_ts = ts.replace(tzinfo=assumed_naive_tz)
        return aware_ts.astimezone(timezone.utc), True
    return ts.astimezone(timezone.utc), False


def _dedup_signature(record: EvidenceRecord, utc_ts: datetime) -> tuple[datetime, str, str, str]:
    """Build a canonical fingerprint to detect duplicate events even when IDs differ."""
    normalized_desc = " ".join(record.description.split())
    return (
        utc_ts,
        record.service.strip().lower(),
        record.event_type.value,
        normalized_desc,
    )


def _build_timeline_from_records(
    records: Sequence[EvidenceRecord],
    *,
    incident_id: str,
    assumed_naive_tz: timezone = timezone.utc,
    skipped_records: list[SkippedTimelineRecord] | None = None,
    total_input_override: int | None = None,
) -> ReconstructedTimeline:
    """Sort, normalize, and deduplicate validated EvidenceRecords into a ReconstructedTimeline."""
    skipped = list(skipped_records or [])
    warnings: list[str] = []
    total_input = total_input_override if total_input_override is not None else len(records)

    if skipped:
        warnings.append(
            f"Skipped {len(skipped)} invalid/unparseable record(s) during timeline reconstruction."
        )

    if not records:
        logger.warning("timeline_empty incident_id=%s skipped=%d", incident_id, len(skipped))
        return ReconstructedTimeline(
            incident_id=incident_id,
            total_input_records=total_input,
            skipped_invalid_records=skipped,
            warnings=warnings,
        )

    # First pass in original arrival order: normalize timestamps and flag late arrivals
    # (an event whose UTC timestamp is strictly earlier than the running max timestamp).
    prepared: list[tuple[int, EvidenceRecord, datetime, str, bool, bool]] = []
    naive_count = 0
    aware_count = 0
    running_max_ts: datetime | None = None

    for orig_idx, rec in enumerate(records):
        utc_ts, was_naive = _normalize_to_utc(rec.timestamp, assumed_naive_tz)
        if was_naive:
            naive_count += 1
        else:
            aware_count += 1

        was_out_of_order = running_max_ts is not None and utc_ts < running_max_ts
        if running_max_ts is None or utc_ts > running_max_ts:
            running_max_ts = utc_ts

        raw_ts = rec.raw_timestamp or rec.timestamp.isoformat()
        prepared.append((orig_idx, rec, utc_ts, raw_ts, was_naive, was_out_of_order))

    mixed_timezones = naive_count > 0 and aware_count > 0
    if mixed_timezones:
        msg = (
            f"Mixed timezone-aware ({aware_count}) and timezone-naive ({naive_count}) "
            f"timestamps normalized using {assumed_naive_tz}."
        )
        warnings.append(msg)
        logger.warning("timeline_mixed_timezones incident_id=%s %s", incident_id, msg)
    elif naive_count > 0:
        msg = f"Normalized {naive_count} timezone-naive timestamp(s) assuming {assumed_naive_tz}."
        warnings.append(msg)
        logger.info("timeline_naive_timestamps incident_id=%s %s", incident_id, msg)

    # Sort deterministically by normalized UTC timestamp, preserving original arrival tie-breaks.
    prepared.sort(key=lambda item: (item[2], item[0]))

    # Deduplicate identical events while retaining an explicit audit trail of removed IDs.
    deduped: list[tuple[int, EvidenceRecord, datetime, str, bool, bool]] = []
    seen_events: dict[tuple[datetime, str, str, str], str] = {}
    duplicates_removed: list[DuplicateEventRecord] = []

    for item in prepared:
        orig_idx, rec, utc_ts, raw_ts, was_naive, was_out_of_order = item
        sig = _dedup_signature(rec, utc_ts)
        if sig in seen_events:
            kept_id = seen_events[sig]
            reason = (
                f"Duplicate event matching '{kept_id}' "
                f"(same UTC timestamp, service, event_type, and description)."
            )
            logger.info(
                "timeline_duplicate_removed incident_id=%s kept_id=%s removed_id=%s ts=%s",
                incident_id,
                kept_id,
                rec.id,
                utc_ts.isoformat(),
            )
            duplicates_removed.append(
                DuplicateEventRecord(
                    kept_evidence_id=kept_id,
                    removed_evidence_id=rec.id,
                    normalized_timestamp_utc=utc_ts,
                    service=rec.service,
                    event_type=rec.event_type,
                    description=rec.description,
                    reason=reason,
                )
            )
            continue

        seen_events[sig] = rec.id
        deduped.append(item)

    if duplicates_removed:
        warnings.append(
            f"Removed {len(duplicates_removed)} duplicate event(s): "
            f"{[dup.removed_evidence_id for dup in duplicates_removed]}."
        )

    start_ts = deduped[0][2]
    end_ts = deduped[-1][2]
    duration_seconds = round((end_ts - start_ts).total_seconds(), 6)

    entries: list[TimelineEntry] = []
    prev_ts: datetime | None = None
    out_of_order_count = 0

    for pos, (orig_idx, rec, utc_ts, raw_ts, was_naive, was_out_of_order) in enumerate(
        deduped, start=1
    ):
        if was_out_of_order:
            out_of_order_count += 1
        seconds_from_start = round((utc_ts - start_ts).total_seconds(), 6)
        delta_prev = round((utc_ts - prev_ts).total_seconds(), 6) if prev_ts is not None else None
        prev_ts = utc_ts

        entries.append(
            TimelineEntry(
                position=pos,
                id=rec.id,
                normalized_timestamp_utc=utc_ts,
                raw_timestamp=raw_ts,
                was_naive_timestamp=was_naive,
                was_out_of_order=was_out_of_order,
                original_index=orig_idx,
                service=rec.service,
                event_type=rec.event_type,
                description=rec.description,
                severity=rec.severity,
                source=rec.source,
                metadata=dict(rec.metadata),
                seconds_from_start=seconds_from_start,
                delta_prev_seconds=delta_prev,
            )
        )

    logger.info(
        "timeline_reconstructed incident_id=%s input=%d unique=%d out_of_order=%d duplicates=%d duration_s=%.3f",
        incident_id,
        total_input,
        len(entries),
        out_of_order_count,
        len(duplicates_removed),
        duration_seconds,
    )

    return ReconstructedTimeline(
        incident_id=incident_id,
        entries=entries,
        total_input_records=total_input,
        unique_event_count=len(entries),
        out_of_order_count=out_of_order_count,
        duplicate_count=len(duplicates_removed),
        duplicates_removed=duplicates_removed,
        mixed_timezones_detected=mixed_timezones,
        naive_timestamp_count=naive_count,
        skipped_invalid_records=skipped,
        warnings=warnings,
        start_time_utc=start_ts,
        end_time_utc=end_ts,
        duration_seconds=duration_seconds,
    )


def reconstruct_timeline(
    source: IncidentInput | Sequence[EvidenceRecord],
    *,
    incident_id: str | None = None,
    assumed_naive_tz: timezone = timezone.utc,
) -> ReconstructedTimeline:
    """Reconstruct a chronological timeline from a validated IncidentInput or EvidenceRecord sequence."""
    if isinstance(source, IncidentInput):
        resolved_id = incident_id or source.incident_id
        return _build_timeline_from_records(
            source.evidence,
            incident_id=resolved_id,
            assumed_naive_tz=assumed_naive_tz,
        )

    resolved_id = incident_id or "INC-SEQUENCE"
    return _build_timeline_from_records(
        list(source),
        incident_id=resolved_id,
        assumed_naive_tz=assumed_naive_tz,
    )


def reconstruct_timeline_from_raw(
    raw_records: Sequence[dict[str, Any]],
    *,
    incident_id: str = "INC-RAW",
    assumed_naive_tz: timezone = timezone.utc,
) -> ReconstructedTimeline:
    """Defensive entrypoint that parses raw dicts, skipping invalid rows with an explicit audit log."""
    valid_records: list[EvidenceRecord] = []
    skipped_records: list[SkippedTimelineRecord] = []
    seen_ids: set[str] = set()

    for idx, raw_item in enumerate(raw_records):
        if not isinstance(raw_item, dict):
            reason = f"Expected dictionary record, got {type(raw_item).__name__}."
            logger.warning("timeline_raw_skipped index=%d reason=%s", idx, reason)
            skipped_records.append(
                SkippedTimelineRecord(
                    raw_index=idx,
                    raw_record={"value": raw_item},
                    reason=reason,
                )
            )
            continue

        prepared = _prepare_row_for_validation(raw_item)
        raw_id = prepared.get("id") or prepared.get("evidence_id")
        evidence_id = str(raw_id) if raw_id is not None else None

        try:
            record = EvidenceRecord.model_validate(prepared)
        except ValidationError as exc:
            reason = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            logger.warning(
                "timeline_raw_skipped index=%d evidence_id=%s reason=%s",
                idx,
                evidence_id,
                reason,
            )
            skipped_records.append(
                SkippedTimelineRecord(
                    raw_index=idx,
                    evidence_id=evidence_id,
                    raw_record=dict(raw_item),
                    reason=reason,
                )
            )
            continue

        if record.id in seen_ids:
            reason = f"Duplicate evidence id '{record.id}' in raw input."
            logger.warning("timeline_raw_skipped index=%d evidence_id=%s reason=%s", idx, record.id, reason)
            skipped_records.append(
                SkippedTimelineRecord(
                    raw_index=idx,
                    evidence_id=record.id,
                    raw_record=dict(raw_item),
                    reason=reason,
                )
            )
            continue

        seen_ids.add(record.id)
        valid_records.append(record)

    return _build_timeline_from_records(
        valid_records,
        incident_id=incident_id,
        assumed_naive_tz=assumed_naive_tz,
        skipped_records=skipped_records,
        total_input_override=len(raw_records),
    )


def format_timeline_for_display(timeline: ReconstructedTimeline) -> str:
    """Format a ReconstructedTimeline into a clean, readable text table for CLI and reports."""
    lines = [
        f"Incident Timeline: {timeline.incident_id}",
        (
            f"Events: {timeline.unique_event_count} unique / {timeline.total_input_records} input | "
            f"Out-of-order: {timeline.out_of_order_count} | "
            f"Duplicates removed: {timeline.duplicate_count} | "
            f"Duration: {timeline.duration_seconds:.2f}s"
        ),
        f"Note: {timeline.ordering_note}",
    ]

    if timeline.warnings:
        lines.append("Warnings: " + " | ".join(timeline.warnings))

    if not timeline.entries:
        lines.append("(No valid timeline entries to display)")
        return "\n".join(lines)

    header = (
        f"{'#':<3} {'UTC Timestamp':<26} {'+Start(s)':<9} {'Delta(s)':<9} "
        f"{'ID':<6} {'Service':<18} {'Type':<14} {'OOO':<4} {'Description'}"
    )
    lines.append("-" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    for entry in timeline.entries:
        delta_str = "-" if entry.delta_prev_seconds is None else f"+{entry.delta_prev_seconds:.1f}"
        ooo_str = "yes" if entry.was_out_of_order else "no"
        ts_str = entry.normalized_timestamp_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        lines.append(
            f"{entry.position:<3} {ts_str:<26} {entry.seconds_from_start:<9.1f} {delta_str:<9} "
            f"{entry.id:<6} {entry.service[:18]:<18} {entry.event_type.value:<14} {ooo_str:<4} "
            f"{entry.description}"
        )

    return "\n".join(lines)
