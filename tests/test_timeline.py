"""Unit tests for Phase 3 timeline reconstruction and deterministic synthetic dataset."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from src.data_gen.synthetic_generator import (
    INCIDENT_CATEGORIES,
    generate_synthetic_dataset,
    load_synthetic_ground_truth,
    load_synthetic_incidents,
    verify_dataset_integrity,
)
from src.ingestion.parser import load_incident_file
from src.ingestion.schemas import (
    GROUND_TRUTH_FORBIDDEN_FIELDS,
    EventType,
    EvidenceRecord,
    IncidentInput,
)
from src.reconstruction.timeline import (
    NON_CAUSAL_ORDERING_NOTE,
    format_timeline_for_display,
    reconstruct_timeline,
    reconstruct_timeline_from_raw,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_record(
    ev_id: str,
    timestamp: str,
    service: str = "api",
    event_type: EventType = EventType.LOG,
    description: str = "Event happened",
) -> EvidenceRecord:
    return EvidenceRecord.model_validate(
        {
            "id": ev_id,
            "timestamp": timestamp,
            "service": service,
            "event_type": event_type.value,
            "description": description,
        }
    )


def test_out_of_order_sorting_and_field_preservation() -> None:
    """Out-of-order records sort chronologically while preserving raw_timestamp and service."""
    incident = IncidentInput(
        incident_id="INC-TL-001",
        description="Out-of-order test",
        services_involved=["checkout-api", "database", "deployment"],
        evidence=[
            _make_record("E001", "2026-01-10T10:01:15Z", "checkout-api", EventType.ALERT, "HTTP 500 alert"),
            _make_record("E002", "2026-01-10T10:00:00Z", "deployment", EventType.CONFIG_CHANGE, "Pool changed"),
            _make_record("E003", "2026-01-10T10:00:30Z", "database", EventType.LOG, "Pool exhausted"),
        ],
    )

    timeline = reconstruct_timeline(incident)
    assert timeline.incident_id == "INC-TL-001"
    assert [entry.id for entry in timeline.entries] == ["E002", "E003", "E001"]
    assert [entry.position for entry in timeline.entries] == [1, 2, 3]
    assert timeline.entries[0].raw_timestamp == "2026-01-10T10:00:00Z"
    assert timeline.entries[0].service == "deployment"
    assert timeline.entries[0].was_out_of_order is True  # 10:00:00 arrived after 10:01:15
    assert timeline.entries[1].was_out_of_order is True  # 10:00:30 arrived after 10:01:15
    assert timeline.entries[2].was_out_of_order is False
    assert timeline.out_of_order_count == 2
    assert timeline.ordering_note == NON_CAUSAL_ORDERING_NOTE


def test_mixed_timezone_aware_and_naive_timestamps_no_typeerror(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mixed UTC, offset (+05:30), and naive timestamps normalize cleanly without TypeError."""
    records = [
        _make_record("E001", "2026-01-10T10:00:00", "api", EventType.LOG, "Naive UTC assumed"),
        _make_record("E002", "2026-01-10T15:29:30+05:30", "db", EventType.METRIC, "IST offset (09:59:30Z)"),
        _make_record("E003", "2026-01-10T10:01:00Z", "gateway", EventType.ALERT, "Aware Z timestamp"),
    ]

    with caplog.at_level(logging.WARNING):
        timeline = reconstruct_timeline(records, incident_id="INC-TZ")

    assert [entry.id for entry in timeline.entries] == ["E002", "E001", "E003"]
    assert timeline.mixed_timezones_detected is True
    assert timeline.naive_timestamp_count == 1
    assert timeline.entries[0].raw_timestamp == "2026-01-10T15:29:30+05:30"
    assert timeline.entries[1].was_naive_timestamp is True
    assert timeline.entries[0].was_naive_timestamp is False
    assert any("Mixed timezone-aware" in w for w in timeline.warnings)
    assert "timeline_mixed_timezones" in caplog.text


def test_duplicate_event_deduplication_and_audit_trail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Duplicate events with different IDs are deduplicated and explicitly logged/recorded."""
    records = [
        _make_record("E001", "2026-01-10T10:00:00Z", "database", EventType.LOG, "Connection pool full"),
        _make_record("E002", "2026-01-10T15:30:00+05:30", "database", EventType.LOG, "Connection   pool full"),
        _make_record("E003", "2026-01-10T10:00:45Z", "api", EventType.ALERT, "HTTP 500 threshold breached"),
    ]

    with caplog.at_level(logging.INFO):
        timeline = reconstruct_timeline(records, incident_id="INC-DUP")

    assert timeline.total_input_records == 3
    assert timeline.unique_event_count == 2
    assert timeline.duplicate_count == 1
    assert [e.id for e in timeline.entries] == ["E001", "E003"]
    assert timeline.duplicates_removed[0].kept_evidence_id == "E001"
    assert timeline.duplicates_removed[0].removed_evidence_id == "E002"
    assert "E002" in timeline.warnings[0]
    assert "timeline_duplicate_removed" in caplog.text


def test_seconds_from_start_and_delta_prev_seconds() -> None:
    """Elapsed seconds and inter-event deltas calculate accurately."""
    records = [
        _make_record("E001", "2026-01-10T10:00:00Z", "deploy", EventType.DEPLOYMENT, "Deploy started"),
        _make_record("E002", "2026-01-10T10:00:15Z", "db", EventType.LOG, "DB errors"),
        _make_record("E003", "2026-01-10T10:01:00Z", "api", EventType.ALERT, "Latency high"),
    ]

    timeline = reconstruct_timeline(records, incident_id="INC-DELTA")
    assert timeline.duration_seconds == 60.0
    assert [e.seconds_from_start for e in timeline.entries] == [0.0, 15.0, 60.0]
    assert [e.delta_prev_seconds for e in timeline.entries] == [None, 15.0, 45.0]

    rendered = format_timeline_for_display(timeline)
    assert "INC-DELTA" in rendered
    assert "does NOT by itself establish causation" in rendered
    assert "E002" in rendered


def test_reconstruct_timeline_from_raw_handles_invalid_records_safely() -> None:
    """Defensive raw entrypoint skips bad rows with audit entries instead of crashing."""
    raw = [
        {
            "id": "E001",
            "timestamp": "2026-01-10T10:00:00Z",
            "service": "api",
            "event_type": "log",
            "description": "Valid event",
        },
        {
            "id": "E002",
            "timestamp": "bad-timestamp",
            "service": "api",
            "event_type": "log",
            "description": "Bad timestamp event",
        },
    ]

    timeline = reconstruct_timeline_from_raw(raw, incident_id="INC-RAW-01")
    assert timeline.total_input_records == 2
    assert timeline.unique_event_count == 1
    assert len(timeline.skipped_invalid_records) == 1
    assert timeline.skipped_invalid_records[0].evidence_id == "E002"
    assert timeline.entries[0].id == "E001"


def test_deterministic_synthetic_generation_and_isolation(tmp_path: Path) -> None:
    """Running seed=42 twice produces byte-for-byte identical isolated dataset files."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    manifest_a = generate_synthetic_dataset(dir_a, seed=42)
    manifest_b = generate_synthetic_dataset(dir_b, seed=42)

    assert manifest_a.model_dump() == manifest_b.model_dump()
    assert manifest_a.total_incidents == 30
    assert len(manifest_a.shuffled_incident_ids) > 0
    assert set(manifest_a.category_counts.keys()) == set(INCIDENT_CATEGORIES)
    assert all(count == 3 for count in manifest_a.category_counts.values())

    # Check byte-for-byte reproducibility across incidents and ground truths
    for idx in range(1, 31):
        inc_name = f"INC-{idx:03d}.json"
        gt_name = f"INC-{idx:03d}_gt.json"
        assert (dir_a / "incidents" / inc_name).read_text(encoding="utf-8") == (
            dir_b / "incidents" / inc_name
        ).read_text(encoding="utf-8")
        assert (dir_a / "ground_truth" / gt_name).read_text(encoding="utf-8") == (
            dir_b / "ground_truth" / gt_name
        ).read_text(encoding="utf-8")

    # Verify strict validation, ground-truth isolation, and cross-references
    summary = verify_dataset_integrity(dir_a)
    assert summary.all_valid is True
    assert summary.incident_count == 30
    assert summary.ground_truth_count == 30
    assert summary.errors == []

    incidents = load_synthetic_incidents(dir_a / "incidents")
    gts = load_synthetic_ground_truth(dir_a / "ground_truth")
    assert len(incidents) == 30
    assert len(gts) == 30

    for inc in incidents:
        assert 6 <= len(inc.evidence) <= 9
        # Reconstructing timeline on every synthetic incident succeeds cleanly
        timeline = reconstruct_timeline(inc)
        assert timeline.unique_event_count == len(inc.evidence)
        if inc.incident_id in manifest_a.shuffled_incident_ids:
            assert timeline.out_of_order_count > 0


def test_committed_synthetic_dataset_integrity() -> None:
    """Verify the generated dataset in data/synthetic/ passes strict Phase 2+3 checks."""
    synthetic_dir = ROOT_DIR / "data" / "synthetic"
    incidents_dir = synthetic_dir / "incidents"
    gt_dir = synthetic_dir / "ground_truth"

    incident_files = sorted(incidents_dir.glob("INC-*.json"))
    gt_files = sorted(gt_dir.glob("INC-*_gt.json"))
    assert len(incident_files) == 30
    assert len(gt_files) == 30

    for inc_path in incident_files:
        raw = json.loads(inc_path.read_text(encoding="utf-8"))
        assert not (set(raw.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS)
        for ev in raw["evidence"]:
            assert not (set(ev.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS)
        res = load_incident_file(inc_path, strict=True)
        assert res.is_valid is True

    summary = verify_dataset_integrity(synthetic_dir)
    assert summary.all_valid is True
    assert summary.errors == []
