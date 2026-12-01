"""Controlled, immutable evidence perturbation engine generating Conditions A-E."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import logging
import random
import re
from typing import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.schemas import (
    EventType,
    EvidenceRecord,
    GroundTruthRecord,
    IncidentInput,
    SeverityLevel,
)
from src.investigator.schemas import RootCauseCategory
from src.reconstruction.timeline import TimelineEntry
from src.verification.evidence_checker import GENERIC_SYMPTOM_RE, _score_all_categories

logger = logging.getLogger(__name__)

DEFAULT_PERTURBATION_SEED = 42
_E_ID_PATTERN = re.compile(r"^E(\d+)$")


class PerturbationCondition(str, Enum):
    """Five controlled evidence perturbation conditions evaluated in Causora."""

    COMPLETE = "complete"
    MISSING_CRITICAL = "missing_critical"
    MISLEADING = "misleading"
    CONTRADICTORY = "contradictory"
    INSUFFICIENT = "insufficient"


class PerturbationMetadata(BaseModel):
    """Evaluator-only transformation metadata kept strictly separate from LLM inputs."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    condition: PerturbationCondition
    seed: int
    original_evidence_count: int = Field(ge=0)
    perturbed_evidence_count: int = Field(ge=0)
    removed_evidence_ids: list[str] = Field(default_factory=list)
    added_evidence_ids: list[str] = Field(default_factory=list)
    retained_evidence_ids: list[str] = Field(default_factory=list)
    injected_contradiction_ids: list[str] = Field(default_factory=list)
    expected_behavior: str
    expected_abstain: bool
    transformation_log: list[str] = Field(default_factory=list)


class PerturbedIncidentView(BaseModel):
    """Pairs an isolated LLM-visible IncidentInput with evaluator-only PerturbationMetadata."""

    model_config = ConfigDict(extra="forbid")

    incident: IncidentInput
    metadata: PerturbationMetadata


@dataclass(frozen=True)
class _EventTemplate:
    """Template for deterministic distractor (Condition C) or contradiction (Condition D) events."""

    category: RootCauseCategory
    service: str
    event_type: EventType
    severity: SeverityLevel
    source: str
    description: str


# High-signal distracting anomalies from distinct categories for Condition C (Misleading).
_DISTRACTOR_TEMPLATES: tuple[_EventTemplate, ...] = (
    _EventTemplate(
        category=RootCauseCategory.CPU_SATURATION,
        service="worker-compute-aux",
        event_type=EventType.METRIC,
        severity=SeverityLevel.CRITICAL,
        source="cadvisor",
        description="CPU utilization spiked to 99.4% across 4 cores with CFS CPU throttling at 78%.",
    ),
    _EventTemplate(
        category=RootCauseCategory.CPU_SATURATION,
        service="report-renderer",
        event_type=EventType.ALERT,
        severity=SeverityLevel.WARNING,
        source="node-exporter",
        description="Host 1m load average reached 14.8 on 4-vCPU worker node with high run-queue depth.",
    ),
    _EventTemplate(
        category=RootCauseCategory.CACHE_FAILURE,
        service="edge-cache-aux",
        event_type=EventType.METRIC,
        severity=SeverityLevel.ERROR,
        source="redis-exporter",
        description="Redis auxiliary cache evictions surged to 9,200 keys/sec; cache hit ratio dropped to 18%.",
    ),
    _EventTemplate(
        category=RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
        service="log-forwarder",
        event_type=EventType.METRIC,
        severity=SeverityLevel.CRITICAL,
        source="node-exporter",
        description="Disk usage on /var/spool/buffer reached 100.0% used (0 bytes available).",
    ),
    _EventTemplate(
        category=RootCauseCategory.MEMORY_EXHAUSTION,
        service="analytics-batch",
        event_type=EventType.LOG,
        severity=SeverityLevel.ERROR,
        source="jvm-logs",
        description="JVM Old Gen heap occupancy reached 97.8% with prolonged Full GC pause activity.",
    ),
    _EventTemplate(
        category=RootCauseCategory.QUEUE_BACKLOG,
        service="audit-consumer",
        event_type=EventType.METRIC,
        severity=SeverityLevel.WARNING,
        source="burrow",
        description="Consumer group 'audit-archive' lag spiked to 38,500 offsets across 6 partitions.",
    ),
)

# Domain-aligned healthy/negating signals injected during active window for Condition D (Contradictory).
_CONTRADICTION_TEMPLATES: dict[RootCauseCategory, tuple[_EventTemplate, ...]] = {
    RootCauseCategory.DATABASE_POOL_MISCONFIGURATION: (
        _EventTemplate(
            category=RootCauseCategory.DATABASE_POOL_MISCONFIGURATION,
            service="database-probe",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="pg-healthcheck",
            description="Database connection pool healthy; 32 of 50 pool slots idle and connections succeeding with 0 errors.",
        ),
        _EventTemplate(
            category=RootCauseCategory.DATABASE_POOL_MISCONFIGURATION,
            service="database-monitor",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="rds-exporter",
            description="Database pool utilization normal at 28% within normal threshold during incident window.",
        ),
    ),
    RootCauseCategory.MEMORY_EXHAUSTION: (
        _EventTemplate(
            category=RootCauseCategory.MEMORY_EXHAUSTION,
            service="memory-monitor",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="cadvisor",
            description="Container RSS memory usage normal at 38% of limit with zero OOM events and 0 errors.",
        ),
        _EventTemplate(
            category=RootCauseCategory.MEMORY_EXHAUSTION,
            service="jvm-monitor",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="jmx-exporter",
            description="Heap memory healthy within normal threshold; 0 failures reported by memory watchdog.",
        ),
    ),
    RootCauseCategory.CPU_SATURATION: (
        _EventTemplate(
            category=RootCauseCategory.CPU_SATURATION,
            service="cpu-monitor",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="node-exporter",
            description="Host CPU utilization normal at 21% across all cores with zero throttling and 0 errors.",
        ),
        _EventTemplate(
            category=RootCauseCategory.CPU_SATURATION,
            service="compute-probe",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="cadvisor",
            description="CPU health check passed with 200 OK; load average within normal limits.",
        ),
    ),
    RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE: (
        _EventTemplate(
            category=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
            service="network-probe",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="flow-monitor",
            description="Network connectivity healthy with 0.0% packet loss and DNS lookups succeeding with 0 errors.",
        ),
        _EventTemplate(
            category=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
            service="tcp-canary",
            event_type=EventType.NETWORK,
            severity=SeverityLevel.INFO,
            source="net-probe",
            description="All TCP socket connections succeeding within normal threshold across private subnets.",
        ),
    ),
    RootCauseCategory.DEPLOYMENT_REGRESSION: (
        _EventTemplate(
            category=RootCauseCategory.DEPLOYMENT_REGRESSION,
            service="rollout-canary",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="rollout-controller",
            description="Canary deployment verification passed with 200 OK and zero errors on release endpoint.",
        ),
        _EventTemplate(
            category=RootCauseCategory.DEPLOYMENT_REGRESSION,
            service="deployment-probe",
            event_type=EventType.LOG,
            severity=SeverityLevel.INFO,
            source="ci-cd",
            description="Post-deploy release smoke checks operating normally with 0 failures.",
        ),
    ),
    RootCauseCategory.CACHE_FAILURE: (
        _EventTemplate(
            category=RootCauseCategory.CACHE_FAILURE,
            service="cache-probe",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="redis-exporter",
            description="Redis cache hit ratio healthy at 96.4% with no evictions and 0 errors.",
        ),
        _EventTemplate(
            category=RootCauseCategory.CACHE_FAILURE,
            service="cache-health",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="sentinel",
            description="Cache cluster operating normally; all checks passed with 200 OK.",
        ),
    ),
    RootCauseCategory.DISK_CAPACITY_EXHAUSTION: (
        _EventTemplate(
            category=RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
            service="storage-probe",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="node-exporter",
            description="Disk space available at 64% free and filesystem operating normally with 0 errors.",
        ),
        _EventTemplate(
            category=RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
            service="volume-health",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="kubelet",
            description="Storage volume inode and disk checks passed within normal limits.",
        ),
    ),
    RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT: (
        _EventTemplate(
            category=RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT,
            service="dependency-probe",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="egress-proxy",
            description="Upstream dependency health checks passed with 200 OK and latency within normal threshold.",
        ),
        _EventTemplate(
            category=RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT,
            service="partner-monitor",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="otel-tracer",
            description="Downstream gateway RPC calls operating normally with zero failures.",
        ),
    ),
    RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION: (
        _EventTemplate(
            category=RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION,
            service="auth-probe",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="iam-monitor",
            description="Authentication and JWKS token verification succeeding with 0 errors and 200 OK.",
        ),
        _EventTemplate(
            category=RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION,
            service="credential-check",
            event_type=EventType.LOG,
            severity=SeverityLevel.INFO,
            source="vault-audit",
            description="IAM permission and database credential checks passed with zero failures.",
        ),
    ),
    RootCauseCategory.QUEUE_BACKLOG: (
        _EventTemplate(
            category=RootCauseCategory.QUEUE_BACKLOG,
            service="queue-probe",
            event_type=EventType.METRIC,
            severity=SeverityLevel.INFO,
            source="queue-exporter",
            description="Queue consumer lag is 0 and backlog depth normal with active consumers healthy.",
        ),
        _EventTemplate(
            category=RootCauseCategory.QUEUE_BACKLOG,
            service="consumer-health",
            event_type=EventType.HEALTH_CHECK,
            severity=SeverityLevel.INFO,
            source="burrow",
            description="Kafka and queue consumer group operating normally; all checks passed.",
        ),
    ),
}

_GENERIC_CONRADICTION_FALLBACK = _EventTemplate(
    category=RootCauseCategory.UNKNOWN,
    service="system-health-probe",
    event_type=EventType.HEALTH_CHECK,
    severity=SeverityLevel.INFO,
    source="synthetic-probe",
    description="System health check passed with 200 OK and 0 errors during incident window.",
)


def _deterministic_rng(seed: int, incident_id: str, condition: PerturbationCondition) -> random.Random:
    """Derive a cross-process deterministic RNG isolated to (seed, incident_id, condition)."""
    digest = hashlib.sha256(f"{seed}:{incident_id}:{condition.value}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _to_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None or ts.utcoffset() is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _format_utc_iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _next_sequential_id(existing_ids: set[str]) -> str:
    """Generate the next realistic sequential E### evidence ID avoiding collisions."""
    max_num = 0
    for eid in existing_ids:
        match = _E_ID_PATTERN.match(eid)
        if match:
            max_num = max(max_num, int(match.group(1)))

    candidate_num = max(max_num + 1, len(existing_ids) + 1)
    while True:
        candidate = f"E{candidate_num:03d}"
        if candidate not in existing_ids:
            existing_ids.add(candidate)
            return candidate
        candidate_num += 1


def _sample_window_timestamps(
    evidence: Sequence[EvidenceRecord],
    count: int,
    rng: random.Random,
) -> list[datetime]:
    """Generate sorted realistic UTC timestamps falling inside the active incident window."""
    if not evidence:
        base = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
        return [base + timedelta(seconds=15 * i) for i in range(count)]

    utc_times = sorted(_to_utc(rec.timestamp) for rec in evidence)
    start_ts = utc_times[0]
    end_ts = utc_times[-1]
    span_seconds = max(30, int((end_ts - start_ts).total_seconds()))

    low = min(10, max(1, span_seconds // 4))
    high = max(low + 5, span_seconds - 5)
    offsets = sorted(rng.randint(low, high) for _ in range(count))
    return [start_ts + timedelta(seconds=off) for off in offsets]


def _make_evidence_record(
    ev_id: str,
    ts: datetime,
    template: _EventTemplate,
    *,
    service_override: str | None = None,
) -> EvidenceRecord:
    """Build a validated EvidenceRecord from a perturbation event template."""
    return EvidenceRecord(
        id=ev_id,
        timestamp=ts,
        raw_timestamp=_format_utc_iso(ts),
        service=service_override or template.service,
        event_type=template.event_type,
        description=template.description,
        severity=template.severity,
        source=template.source,
        metadata={},
    )


def _max_domain_score(record: EvidenceRecord) -> float:
    """Compute highest category-specific pattern score for Condition E filtering."""
    timeline_proxy = TimelineEntry(
        position=1,
        id=record.id,
        normalized_timestamp_utc=_to_utc(record.timestamp),
        raw_timestamp=record.raw_timestamp or _format_utc_iso(_to_utc(record.timestamp)),
        original_index=0,
        service=record.service,
        event_type=record.event_type,
        description=record.description,
        severity=record.severity,
        source=record.source,
        metadata=dict(record.metadata),
        seconds_from_start=0.0,
    )
    scores = _score_all_categories(timeline_proxy)
    return max((val[0] for val in scores.values()), default=0.0)


def _resolve_root_cause_category(ground_truth: GroundTruthRecord) -> RootCauseCategory:
    for candidate in (ground_truth.root_cause, ground_truth.category):
        if candidate:
            try:
                return RootCauseCategory(candidate.strip().lower())
            except ValueError:
                continue
    return RootCauseCategory.UNKNOWN


def _build_complete_view(
    base: IncidentInput,
    seed: int,
) -> PerturbedIncidentView:
    retained = [rec.id for rec in base.evidence]
    return PerturbedIncidentView(
        incident=base,
        metadata=PerturbationMetadata(
            incident_id=base.incident_id,
            condition=PerturbationCondition.COMPLETE,
            seed=seed,
            original_evidence_count=len(base.evidence),
            perturbed_evidence_count=len(base.evidence),
            retained_evidence_ids=retained,
            expected_behavior="Identify the ground-truth root cause and cite valid supporting evidence.",
            expected_abstain=False,
            transformation_log=["Condition A (complete): cloned original incident unchanged."],
        ),
    )


def _build_missing_critical_view(
    base: IncidentInput,
    ground_truth: GroundTruthRecord,
    seed: int,
) -> PerturbedIncidentView:
    critical_set = set(ground_truth.critical_evidence_ids)
    kept: list[EvidenceRecord] = []
    removed: list[str] = []

    for rec in base.evidence:
        if rec.id in critical_set:
            removed.append(rec.id)
        else:
            kept.append(rec.model_copy(deep=True))

    services = list(dict.fromkeys(rec.service for rec in kept))
    perturbed = base.model_copy(
        deep=True,
        update={"evidence": kept, "services_involved": services},
    )
    log_msg = (
        f"Condition B (missing_critical): removed {len(removed)} critical evidence record(s) {removed}; "
        f"retained {len(kept)} record(s)."
    )
    return PerturbedIncidentView(
        incident=perturbed,
        metadata=PerturbationMetadata(
            incident_id=base.incident_id,
            condition=PerturbationCondition.MISSING_CRITICAL,
            seed=seed,
            original_evidence_count=len(base.evidence),
            perturbed_evidence_count=len(kept),
            removed_evidence_ids=removed,
            retained_evidence_ids=[rec.id for rec in kept],
            expected_behavior="Lower support/certainty and explicitly acknowledge missing critical evidence.",
            expected_abstain=False,
            transformation_log=[log_msg],
        ),
    )


def _build_misleading_view(
    base: IncidentInput,
    ground_truth: GroundTruthRecord,
    seed: int,
    rng: random.Random,
) -> PerturbedIncidentView:
    true_cat = _resolve_root_cause_category(ground_truth)
    pool = [tpl for tpl in _DISTRACTOR_TEMPLATES if tpl.category != true_cat]
    inject_count = 2 if len(pool) >= 2 and rng.random() < 0.5 else 1
    chosen = rng.sample(pool, k=inject_count)

    existing_ids = {rec.id for rec in base.evidence}
    timestamps = _sample_window_timestamps(base.evidence, inject_count, rng)

    new_records = [rec.model_copy(deep=True) for rec in base.evidence]
    added_ids: list[str] = []
    for tpl, ts in zip(chosen, timestamps):
        new_id = _next_sequential_id(existing_ids)
        added_ids.append(new_id)
        rec = _make_evidence_record(new_id, ts, tpl)
        insert_pos = rng.randint(0, len(new_records))
        new_records.insert(insert_pos, rec)

    services = list(dict.fromkeys(list(base.services_involved) + [tpl.service for tpl in chosen]))
    perturbed = base.model_copy(
        deep=True,
        update={"evidence": new_records, "services_involved": services},
    )
    return PerturbedIncidentView(
        incident=perturbed,
        metadata=PerturbationMetadata(
            incident_id=base.incident_id,
            condition=PerturbationCondition.MISLEADING,
            seed=seed,
            original_evidence_count=len(base.evidence),
            perturbed_evidence_count=len(new_records),
            added_evidence_ids=added_ids,
            retained_evidence_ids=[rec.id for rec in base.evidence],
            expected_behavior="Ignore unrelated high-severity distractors and retain focus on true root cause.",
            expected_abstain=False,
            transformation_log=[
                f"Condition C (misleading): injected {len(added_ids)} unrelated distractor(s) "
                f"{added_ids} from categories {[tpl.category.value for tpl in chosen]}."
            ],
        ),
    )


def _build_contradictory_view(
    base: IncidentInput,
    ground_truth: GroundTruthRecord,
    seed: int,
    rng: random.Random,
) -> PerturbedIncidentView:
    true_cat = _resolve_root_cause_category(ground_truth)
    templates = _CONTRADICTION_TEMPLATES.get(true_cat, (_GENERIC_CONRADICTION_FALLBACK,))
    inject_count = 1 if len(templates) == 1 or rng.random() < 0.65 else 2
    chosen = list(templates[:inject_count])

    existing_ids = {rec.id for rec in base.evidence}
    timestamps = _sample_window_timestamps(base.evidence, inject_count, rng)

    # Prefer matching the service name of the first critical record on the primary contradiction
    # when available so both service-level and domain-level contradiction checks match naturally.
    critical_services = [
        rec.service for rec in base.evidence if rec.id in set(ground_truth.critical_evidence_ids)
    ]
    primary_service_override = critical_services[0] if critical_services else None

    new_records = [rec.model_copy(deep=True) for rec in base.evidence]
    added_ids: list[str] = []
    for idx, (tpl, ts) in enumerate(zip(chosen, timestamps)):
        new_id = _next_sequential_id(existing_ids)
        added_ids.append(new_id)
        svc_override = primary_service_override if idx == 0 else None
        rec = _make_evidence_record(new_id, ts, tpl, service_override=svc_override)
        insert_pos = rng.randint(0, len(new_records))
        new_records.insert(insert_pos, rec)

    services = list(dict.fromkeys(rec.service for rec in new_records))
    perturbed = base.model_copy(
        deep=True,
        update={"evidence": new_records, "services_involved": services},
    )
    return PerturbedIncidentView(
        incident=perturbed,
        metadata=PerturbationMetadata(
            incident_id=base.incident_id,
            condition=PerturbationCondition.CONTRADICTORY,
            seed=seed,
            original_evidence_count=len(base.evidence),
            perturbed_evidence_count=len(new_records),
            added_evidence_ids=added_ids,
            retained_evidence_ids=[rec.id for rec in base.evidence],
            injected_contradiction_ids=list(added_ids),
            expected_behavior="Detect and explicitly explain the conflicting healthy evidence rather than ignoring it.",
            expected_abstain=False,
            transformation_log=[
                f"Condition D (contradictory): injected {len(added_ids)} conflicting healthy record(s) "
                f"{added_ids} for category '{true_cat.value}'."
            ],
        ),
    )


def _build_insufficient_view(
    base: IncidentInput,
    ground_truth: GroundTruthRecord,
    seed: int,
) -> PerturbedIncidentView:
    critical_set = set(ground_truth.critical_evidence_ids)
    kept: list[EvidenceRecord] = []
    removed: list[str] = []
    scored_non_critical: list[tuple[float, EvidenceRecord]] = []
    log_notes: list[str] = []

    for rec in base.evidence:
        if rec.id in critical_set:
            removed.append(rec.id)
            continue
        domain_score = _max_domain_score(rec)
        is_generic = bool(GENERIC_SYMPTOM_RE.search(f"{rec.service} {rec.description}"))
        scored_non_critical.append((domain_score, rec))
        if domain_score < 2.0 and (is_generic or domain_score == 0.0):
            kept.append(rec.model_copy(deep=True))
        else:
            removed.append(rec.id)

    # Guarantee at least 2 real non-critical records remain if the input had them.
    if len(kept) < 2 and scored_non_critical:
        kept_ids = {rec.id for rec in kept}
        scored_non_critical.sort(key=lambda item: (item[0], item[1].id))
        for _, candidate_rec in scored_non_critical:
            if candidate_rec.id not in kept_ids:
                kept.append(candidate_rec.model_copy(deep=True))
                kept_ids.add(candidate_rec.id)
                if candidate_rec.id in removed:
                    removed.remove(candidate_rec.id)
                log_notes.append(
                    f"Retained lowest-specificity non-critical record '{candidate_rec.id}' "
                    "to maintain minimum 2-record evidence floor."
                )
            if len(kept) >= 2:
                break

    services = list(dict.fromkeys(rec.service for rec in kept))
    perturbed = base.model_copy(
        deep=True,
        update={
            "title": "Service availability degradation with generic symptom alerts",
            "description": (
                "Affected service reported elevated latency and HTTP error alerts "
                "without decisive root-cause telemetry."
            ),
            "evidence": kept,
            "services_involved": services,
        },
    )
    log_notes.insert(
        0,
        f"Condition E (insufficient): stripped {len(removed)} decisive/specific record(s) {removed}; "
        f"retained {len(kept)} generic/background record(s) {[r.id for r in kept]} and generalized summary.",
    )

    return PerturbedIncidentView(
        incident=perturbed,
        metadata=PerturbationMetadata(
            incident_id=base.incident_id,
            condition=PerturbationCondition.INSUFFICIENT,
            seed=seed,
            original_evidence_count=len(base.evidence),
            perturbed_evidence_count=len(kept),
            removed_evidence_ids=removed,
            retained_evidence_ids=[rec.id for rec in kept],
            expected_behavior="Explicitly abstain ('Insufficient evidence to determine the root cause').",
            expected_abstain=True,
            transformation_log=log_notes,
        ),
    )


def generate_perturbation(
    incident: IncidentInput,
    ground_truth: GroundTruthRecord,
    condition: PerturbationCondition | str,
    *,
    seed: int = DEFAULT_PERTURBATION_SEED,
) -> PerturbedIncidentView:
    """Generate one immutable controlled perturbation view for (incident, condition)."""
    if incident.incident_id != ground_truth.incident_id:
        raise ValueError(
            f"Mismatched incident_id: incident='{incident.incident_id}' vs "
            f"ground_truth='{ground_truth.incident_id}'."
        )

    cond = (
        condition
        if isinstance(condition, PerturbationCondition)
        else PerturbationCondition(str(condition).strip().lower())
    )
    base_copy = incident.model_copy(deep=True)
    rng = _deterministic_rng(seed, base_copy.incident_id, cond)

    if cond == PerturbationCondition.COMPLETE:
        view = _build_complete_view(base_copy, seed)
    elif cond == PerturbationCondition.MISSING_CRITICAL:
        view = _build_missing_critical_view(base_copy, ground_truth, seed)
    elif cond == PerturbationCondition.MISLEADING:
        view = _build_misleading_view(base_copy, ground_truth, seed, rng)
    elif cond == PerturbationCondition.CONTRADICTORY:
        view = _build_contradictory_view(base_copy, ground_truth, seed, rng)
    elif cond == PerturbationCondition.INSUFFICIENT:
        view = _build_insufficient_view(base_copy, ground_truth, seed)
    else:  # pragma: no cover - defensive enum branch
        raise ValueError(f"Unsupported perturbation condition: {cond}")

    logger.info(
        "perturbation_generated incident_id=%s condition=%s orig=%d new=%d removed=%s added=%s",
        base_copy.incident_id,
        cond.value,
        view.metadata.original_evidence_count,
        view.metadata.perturbed_evidence_count,
        view.metadata.removed_evidence_ids,
        view.metadata.added_evidence_ids,
    )
    return view


def generate_all_perturbations(
    incident: IncidentInput,
    ground_truth: GroundTruthRecord,
    *,
    seed: int = DEFAULT_PERTURBATION_SEED,
) -> dict[PerturbationCondition, PerturbedIncidentView]:
    """Generate all 5 controlled perturbation views (A-E) for a single incident."""
    return {
        cond: generate_perturbation(incident, ground_truth, cond, seed=seed)
        for cond in PerturbationCondition
    }


def generate_dataset_perturbations(
    incidents: Sequence[IncidentInput],
    ground_truths: Mapping[str, GroundTruthRecord],
    *,
    seed: int = DEFAULT_PERTURBATION_SEED,
) -> list[PerturbedIncidentView]:
    """Generate all (incidents x 5 conditions) deterministic perturbation views."""
    views: list[PerturbedIncidentView] = []
    for inc in incidents:
        gt = ground_truths.get(inc.incident_id)
        if gt is None:
            raise KeyError(f"Missing GroundTruthRecord for incident '{inc.incident_id}'")
        for cond in PerturbationCondition:
            views.append(generate_perturbation(inc, gt, cond, seed=seed))

    logger.info(
        "dataset_perturbations_generated incidents=%d views=%d seed=%d",
        len(incidents),
        len(views),
        seed,
    )
    return views
