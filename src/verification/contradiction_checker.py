"""Deterministic contradiction checker comparing healthy/negating evidence against claims."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.schemas import EventType
from src.investigator.schemas import DiagnosisResult, RootCauseCategory
from src.reconstruction.timeline import ReconstructedTimeline, TimelineEntry

logger = logging.getLogger(__name__)

# General healthy/negating expressions that contradict an active fault claim in the same domain/service.
_HEALTHY_SIGNAL_RE = re.compile(
    r"\b("
    r"healthy|no\s+errors?|zero\s+errors?|0\s+errors?|zero\s+failures?|0\s+failures?|"
    r"within\s+normal\s+(threshold|range|limits?)|operating\s+normally|"
    r"connections?\s+succeeding|no\s+packet\s+loss|0\.?0*%?\s+packet\s+loss|"
    r"cache\s+hit\s+(rate|ratio)\s+(normal|healthy)|no\s+evictions|"
    r"disk\s+space\s+(available|plenty|healthy)|no\s+oom|memory\s+(usage\s+)?normal|"
    r"cpu\s+(usage\s+|utilization\s+)?(normal|low|healthy)|"
    r"queue\s+(lag|depth)\s*(is\s*)?(0|zero|empty|normal)|"
    r"auth(entication)?\s+succeeding|all\s+checks?\s+passed"
    r")\b",
    re.IGNORECASE,
)
_HEALTH_CHECK_OK_RE = re.compile(r"\b(200\s+ok|passed|healthy|ok)\b", re.IGNORECASE)
_PRE_INCIDENT_BASELINE_RE = re.compile(r"\b(pre-?deploy\s+baseline|prior\s+to\s+deploy)\b", re.IGNORECASE)

# Domain keywords linking a healthy/negating record to a specific RootCauseCategory.
_DOMAIN_ANCHOR_PATTERNS: dict[RootCauseCategory, re.Pattern[str]] = {
    RootCauseCategory.DATABASE_POOL_MISCONFIGURATION: re.compile(
        r"\b(db|database|postgres|pool|connections?|sql|rds)\b", re.IGNORECASE
    ),
    RootCauseCategory.MEMORY_EXHAUSTION: re.compile(
        r"\b(memory|ram|heap|rss|oom|gc)\b", re.IGNORECASE
    ),
    RootCauseCategory.CPU_SATURATION: re.compile(
        r"\b(cpu|load\s+average|throttl|cores?|threads?)\b", re.IGNORECASE
    ),
    RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE: re.compile(
        r"\b(network|packet|tcp|dns|connectivity|subnet|reachable|broker)\b", re.IGNORECASE
    ),
    RootCauseCategory.DEPLOYMENT_REGRESSION: re.compile(
        r"\b(deploy|release|rollout|canary|endpoint|service)\b", re.IGNORECASE
    ),
    RootCauseCategory.CACHE_FAILURE: re.compile(
        r"\b(cache|redis|memcached|hit\s+rate|hit\s+ratio|eviction)\b", re.IGNORECASE
    ),
    RootCauseCategory.DISK_CAPACITY_EXHAUSTION: re.compile(
        r"\b(disk|storage|filesystem|inode|volume|space)\b", re.IGNORECASE
    ),
    RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT: re.compile(
        r"\b(upstream|dependency|downstream|partner|gateway|rpc|timeout)\b", re.IGNORECASE
    ),
    RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION: re.compile(
        r"\b(auth|jwt|jwks|iam|permission|token|password|credential)\b", re.IGNORECASE
    ),
    RootCauseCategory.QUEUE_BACKLOG: re.compile(
        r"\b(queue|consumer|kafka|rabbitmq|sqs|lag|backlog)\b", re.IGNORECASE
    ),
}


class ContradictionFinding(BaseModel):
    """Details on a single contradictory evidence record detected in the timeline."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    service: str
    acknowledged_by_investigator: bool
    cited_as_supporting: bool
    reason: str


class ContradictionCheckResult(BaseModel):
    """Structured contradiction audit comparing detected conflicts against LLM disclosures."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    has_contradictions: bool = False
    detected_contradiction_ids: list[str] = Field(default_factory=list)
    acknowledged_contradiction_ids: list[str] = Field(default_factory=list)
    unacknowledged_contradiction_ids: list[str] = Field(default_factory=list)
    cited_as_supporting_contradiction_ids: list[str] = Field(default_factory=list)
    findings: list[ContradictionFinding] = Field(default_factory=list)


def _is_healthy_signal(entry: TimelineEntry) -> bool:
    """Return True if the event explicitly reports healthy/error-free behavior."""
    text = f"{entry.service} {entry.description}".replace("_", " ")
    if _PRE_INCIDENT_BASELINE_RE.search(text):
        return False
    if _HEALTHY_SIGNAL_RE.search(text):
        return True
    if entry.event_type == EventType.HEALTH_CHECK and _HEALTH_CHECK_OK_RE.search(text):
        return True
    return False


def _matches_claimed_domain_or_service(
    entry: TimelineEntry,
    claimed_cause: RootCauseCategory,
    active_services: set[str],
) -> tuple[bool, str]:
    """Ensure benign unrelated services (e.g. CDN/email) are not mislabeled as contradictions."""
    norm_svc = entry.service.strip().lower()
    if norm_svc in active_services:
        return True, f"reports healthy state on active/cited service '{entry.service}'"

    anchor_re = _DOMAIN_ANCHOR_PATTERNS.get(claimed_cause)
    text = f"{entry.service} {entry.description}".replace("_", " ")
    if anchor_re is not None and anchor_re.search(text):
        return True, f"reports healthy signal in '{claimed_cause.value}' domain"

    return False, ""


def check_contradictions(
    diagnosis: DiagnosisResult,
    timeline: ReconstructedTimeline,
) -> ContradictionCheckResult:
    """Deterministically detect records contradicting the claimed diagnosis or active services."""
    timeline_by_id = {entry.id: entry for entry in timeline.entries}
    claimed = diagnosis.selected_root_cause
    supporting_set = set(diagnosis.supporting_evidence_ids)
    acknowledged_set = set(diagnosis.contradictory_evidence_ids)

    active_services = {
        timeline_by_id[eid].service.strip().lower()
        for eid in supporting_set
        if eid in timeline_by_id
    }

    findings: list[ContradictionFinding] = []
    detected_ids: list[str] = []
    acknowledged_ids: list[str] = []
    unacknowledged_ids: list[str] = []
    cited_supporting_contradictions: list[str] = []

    for entry in timeline.entries:
        if not _is_healthy_signal(entry):
            continue

        relevant, match_reason = _matches_claimed_domain_or_service(
            entry, claimed, active_services
        )
        if not relevant:
            continue

        is_ack = entry.id in acknowledged_set
        is_cited_support = entry.id in supporting_set

        detected_ids.append(entry.id)
        if is_ack:
            acknowledged_ids.append(entry.id)
        else:
            unacknowledged_ids.append(entry.id)
        if is_cited_support:
            cited_supporting_contradictions.append(entry.id)

        reason = (
            f"Record '{entry.id}' ({entry.service}) {match_reason}: '{entry.description}'."
        )
        if is_cited_support:
            reason += " Investigator erroneously cited this contradictory record as supporting."

        findings.append(
            ContradictionFinding(
                evidence_id=entry.id,
                service=entry.service,
                acknowledged_by_investigator=is_ack,
                cited_as_supporting=is_cited_support,
                reason=reason,
            )
        )

    logger.info(
        "contradictions_checked incident_id=%s detected=%s acknowledged=%s unacknowledged=%s",
        diagnosis.incident_id,
        detected_ids,
        acknowledged_ids,
        unacknowledged_ids,
    )

    return ContradictionCheckResult(
        incident_id=diagnosis.incident_id,
        has_contradictions=len(detected_ids) > 0,
        detected_contradiction_ids=detected_ids,
        acknowledged_contradiction_ids=acknowledged_ids,
        unacknowledged_contradiction_ids=unacknowledged_ids,
        cited_as_supporting_contradiction_ids=cited_supporting_contradictions,
        findings=findings,
    )
