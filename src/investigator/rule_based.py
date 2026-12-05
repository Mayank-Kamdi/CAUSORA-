"""Baseline A: Transparent, domain-rule RCA baseline using weighted regex patterns."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import time

from src.ingestion.schemas import EventType
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)
from src.reconstruction.timeline import ReconstructedTimeline, TimelineEntry

logger = logging.getLogger(__name__)

RULE_ENGINE_VERSION = "baseline_a_rules_v1.0"
SYSTEM_CONFIG_NAME = "baseline_a_rule_based"
MIN_SELECTION_SCORE = 2.0


@dataclass(frozen=True)
class WeightedPattern:
    """Single compiled regex rule representing a general AIOps domain signal."""

    rule_name: str
    pattern: re.Pattern[str]
    weight: float


@dataclass(frozen=True)
class CategoryRuleSpec:
    """Domain rule bundle and remediation hints for one RootCauseCategory."""

    category: RootCauseCategory
    preferred_event_types: frozenset[EventType]
    patterns: tuple[WeightedPattern, ...]
    next_steps: tuple[str, ...]


def _pat(rule_name: str, regex: str, weight: float) -> WeightedPattern:
    """Compile a case-insensitive regex pattern cleanly."""
    return WeightedPattern(
        rule_name=rule_name,
        pattern=re.compile(regex, re.IGNORECASE),
        weight=weight,
    )


# General AIOps domain patterns only—never reference incident IDs, test hostnames, or ground truth.
CATEGORY_RULE_SPECS: tuple[CategoryRuleSpec, ...] = (
    CategoryRuleSpec(
        category=RootCauseCategory.DATABASE_POOL_MISCONFIGURATION,
        preferred_event_types=frozenset({EventType.CONFIG_CHANGE, EventType.LOG, EventType.METRIC}),
        patterns=(
            _pat("db_pool_exhausted", r"\b(pool\s+exhausted|connection\s+pool|hikaripool|db_pool|max_connections|pool\s+slots|connection\s+acquisition)\b", 3.0),
            _pat("db_pool_config", r"\b(pool\s*size|max_size|idle_timeout|max_lifetime|reserved\s+for\s+non-replication)\b", 2.5),
            _pat("db_conn_wait", r"\b(connection\s+is\s+not\s+available|refused\s+new\s+connection|idle-in-transaction)\b", 2.0),
        ),
        next_steps=(
            "Inspect database connection pool sizing (max_size, idle timeout) against active pod replicas.",
            "Check database max_connections utilization and idle-in-transaction sessions.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.MEMORY_EXHAUSTION,
        preferred_event_types=frozenset({EventType.METRIC, EventType.LOG}),
        patterns=(
            _pat(
                "oom_signal",
                r"\b(outofmemoryerror|memoryerror|gc\s+overhead\s+limit\s+exceeded|cannot\s+allocate\s+memory|oom[-\s]?killer|oom[-\s]?kill(?:ed)?(?!\s*=\s*false\b)|exit[-\s]?code\s*=?\s*137|sigkill)\b",
                3.5,
            ),
            _pat("memory_saturation", r"\b(heap\s+(space|occupancy)|direct\s+buffer\s+memory|native\s+memory\s+exhausted|rss\s+memory|free\s+host\s+memory|major\s+page\s+faults|virtual\s+memory|memory\s+pressure|gc\s+pause)\b", 2.5),
            _pat("alloc_failure", r"\b(unable\s+to\s+allocate|failed\s+to\s+allocate\s+memory|buffer\s+allocation|cgroup.*memory|memory\s+limit)\b", 2.0),
        ),
        next_steps=(
            "Capture heap/memory profile to identify unbounded buffers or object leaks.",
            "Compare container RSS usage against memory limits and GC pause overhead.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.CPU_SATURATION,
        preferred_event_types=frozenset({EventType.METRIC, EventType.TRACE, EventType.LOG}),
        patterns=(
            _pat("cpu_pinned", r"\b(cpu\s+utilization.*(9[5-9]|100)|cfs\s+cpu\s+throttl|load\s+average|run-?queue)\b", 3.0),
            _pat("cpu_hotspot", r"\b(regex\s+backtracking|spin\s*lock|busy-?wait|retry\s+loop|thread\s+pool\s+saturated|event\s+loop\s+blocked)\b", 2.5),
            _pat("cpu_compute_load", r"\b(vcpu|cpu\s+cores|hashing|cpu-bound)\b", 1.5),
        ),
        next_steps=(
            "Inspect CPU flamegraphs/thread dumps to isolate hot loops or CPU-intensive calls.",
            "Verify container CPU quotas, CFS throttling rates, and concurrency limits.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
        preferred_event_types=frozenset({EventType.NETWORK, EventType.CONFIG_CHANGE, EventType.LOG}),
        patterns=(
            _pat("packet_or_tcp_drop", r"\b(packet\s+loss|tcp\s+retransmit|tcp\s+syn\s+timeout|ehostunreach|network\s+unreachable|econnrefused|connectionreseterror|connectexception|socketexception|noroutetohostexception|ioexception[^\n]{0,60}connection\s+reset(?:\s+by\s+peer)?|connection\s+refused|broken\s+pipe|no\s+route\s+to\s+host)\b", 3.0),
            _pat("dns_resolution_failure", r"\b(servfail|nxdomain|name\s+resolution|gaierror|dns\s+lookup|unknownhostexception)\b", 3.0),
            _pat("firewall_acl_block", r"\b(nacl|firewall|security\s+group|deny\s+tcp|socket\s+writes\s+dropped|brokers\s+reachable)\b", 2.5),
        ),
        next_steps=(
            "Run traceroute/packet-loss and DNS resolution checks between affected subnets or zones.",
            "Audit recent firewall, NACL, or security group rule changes.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.DEPLOYMENT_REGRESSION,
        preferred_event_types=frozenset({EventType.DEPLOYMENT, EventType.LOG, EventType.TRACE}),
        patterns=(
            _pat("code_rollout", r"\b(rolled\s+out|deployed|promoted|canary|image\s+tag|release\s+v\d+)\b", 2.0),
            _pat("code_defect_post_deploy", r"\b(unhandled\s+typeerror|nullpointer|undefinedcolumn|does\s+not\s+exist|n\+1|sequential\s+select\s+queries|serializer)\b", 3.0),
            _pat("ci_test_or_import_failure", r"\b(modulenotfounderror|importerror|assertionerror)\b|\bFAILED\s+\S+::\S+|=+\s*[1-9]\d*\s+failed\b|\b[1-9]\d*\s+failed,\s+\d+\s+passed\b", 3.0),
            _pat("deploy_regression_hint", r"\b(immediately\s+post-?rollout|introduced\s+in\s+v\d+|after\s+v\d+|commit\s+[0-9a-f]{6,})\b", 2.0),
        ),
        next_steps=(
            "Compare error rates and stack traces before vs. after the latest deployment tag.",
            "Prepare rollback or canary revert to the previous known-good release.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.CACHE_FAILURE,
        preferred_event_types=frozenset({EventType.LOG, EventType.METRIC}),
        patterns=(
            _pat("cache_node_or_flush", r"\b(redis|memcached|flushall|keys\s+purged|cluster\s+state\s+fail|slab\s+class)\b", 3.0),
            _pat("cache_hit_collapse", r"\b(cache\s+hit\s+ratio|cache\s+miss\s+rate|evictions\s+surged|origin\s+fallback|read\s+stampede)\b", 2.5),
        ),
        next_steps=(
            "Verify cache cluster node health, eviction metrics, and maxmemory configuration.",
            "Check recent cache admin commands (e.g., FLUSHALL) and origin fallback load.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
        preferred_event_types=frozenset({EventType.METRIC, EventType.LOG}),
        patterns=(
            _pat("disk_enospc", r"\b(no\s+space\s+left\s+on\s+device|enospc|errno\s+28|diskerrorexception|diskcheckexception|ioexception[^\n]{0,80}(?:no\s+space|enospc|disk|volume|storage|filesystem\s+is\s+full|read-?only\s+file\s+system)|wal|log\s+segment\s+append)\b", 3.5),
            _pat("disk_or_inode_full", r"\b(100\.0%\s+used|0\s+bytes\s+available|inode\s+utilization.*100|disk\s+usage.*100)\b", 3.0),
        ),
        next_steps=(
            "Inspect filesystem and inode utilization (df -h / df -i) on affected hosts.",
            "Check log rotation, temp-file cleanup, and WAL/retention policies.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT,
        preferred_event_types=frozenset({EventType.TRACE, EventType.LOG, EventType.METRIC}),
        patterns=(
            _pat("upstream_timeout", r"\b(deadline_exceeded|readtimeouterror|sockettimeoutexception|connecttimeoutexception|leaseexpiredexception|lease\s+expired|read\s+timed\s+out|rpc\s+timeout|upstream\s+stall|partner\s+dependency|external\s+.*timed\s+out|calling\s+upstream)\b", 3.0),
            _pat("dependency_latency_cb", r"\b(circuit\s+breaker\s+open|outbound\s+https|stalled\s+\d+(\.\d+)?s|dependency\s+response)\b", 2.5),
        ),
        next_steps=(
            "Check latency and error status of external/downstream partner dependencies.",
            "Verify client timeouts, retry budgets, and circuit breaker configuration.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION,
        preferred_event_types=frozenset({EventType.CONFIG_CHANGE, EventType.LOG}),
        patterns=(
            _pat("auth_rejection", r"\b(401\s+unauthorized|403\s+forbidden|http\s*(?:401|403)|status(?:\s+code)?\s*(?::|=)\s*(?:401|403)|(?:token|jwt|oauth|credentials?)\s+(?:has\s+)?expired|expired\s+(?:token|jwt|pat|credentials?)|invalid\s+token|bad\s+credentials|resource\s+not\s+accessible\s+by\s+integration|permission\s+denied|eacces|accessdenied|is\s+not\s+authorized|password\s+authentication\s+failed|28p01|signature\s+verification\s+failed)\b", 3.0),
            _pat("auth_rotation_policy", r"\b(jwt|jwks|iam\s+role|rotated\s+secret|signing\s+key|unknown\s+key\s+id|stale\s+credentials)\b", 2.5),
        ),
        next_steps=(
            "Audit recent IAM policy, secret rotation, and JWKS/signing-key updates.",
            "Verify credential propagation and restart/refresh cycles for dependent pods.",
        ),
    ),
    CategoryRuleSpec(
        category=RootCauseCategory.QUEUE_BACKLOG,
        preferred_event_types=frozenset({EventType.METRIC, EventType.LOG}),
        patterns=(
            _pat("queue_depth_lag", r"\b(queue\s+.*depth|consumer\s+group.*lag|approximatenumberofmessagesvisible|oldest\s+(unacked\s+)?message\s+age|active\s+consumers\s*=\s*0)\b", 3.0),
            _pat("consumer_stall", r"\b(rebalance\s+storm|preparingrebalance|max\.poll\.interval|poison\s+message|dlq\s+redrive|scaled\s+to\s+0\s+replicas)\b", 3.0),
        ),
        next_steps=(
            "Inspect consumer group lag, active worker count, and poison-pill / DLQ redrive behavior.",
            "Check consumer poll intervals, HPA scaling rules, and batch processing throughput.",
        ),
    ),
)

_SPEC_BY_CATEGORY: dict[RootCauseCategory, CategoryRuleSpec] = {
    spec.category: spec for spec in CATEGORY_RULE_SPECS
}


def _evaluate_entry_against_spec(
    entry: TimelineEntry,
    spec: CategoryRuleSpec,
) -> tuple[float, list[str]]:
    """Score one timeline entry against a category's domain patterns without ground truth."""
    searchable_text = f"{entry.service} {entry.description}"
    entry_score = 0.0
    matched_rule_names: list[str] = []

    for pat_rule in spec.patterns:
        if pat_rule.pattern.search(searchable_text):
            entry_score += pat_rule.weight
            matched_rule_names.append(pat_rule.rule_name)

    # Apply event_type bonus ONLY when at least one domain keyword/regex matched.
    if matched_rule_names and entry.event_type in spec.preferred_event_types:
        entry_score += 0.5

    return entry_score, matched_rule_names


def _build_incident_summary(timeline: ReconstructedTimeline) -> str:
    """Create a concise deterministic summary of timeline scope and anomalies."""
    if not timeline.entries:
        return (
            f"Incident {timeline.incident_id} contains zero valid timeline events "
            f"({len(timeline.skipped_invalid_records)} skipped)."
        )

    services = sorted({entry.service for entry in timeline.entries})
    return (
        f"Incident {timeline.incident_id}: {timeline.unique_event_count} unique event(s) "
        f"spanning {timeline.duration_seconds:.1f}s across {len(services)} service(s) "
        f"({', '.join(services)})."
    )


def investigate_with_rules(timeline: ReconstructedTimeline) -> DiagnosisResult:
    """Run Baseline A deterministic domain-rule investigation on a reconstructed timeline."""
    start_clock = time.perf_counter()

    if not timeline.entries:
        elapsed_ms = round((time.perf_counter() - start_clock) * 1000.0, 3)
        logger.warning("baseline_a_empty_timeline incident_id=%s", timeline.incident_id)
        return DiagnosisResult(
            incident_id=timeline.incident_id,
            system_config=SYSTEM_CONFIG_NAME,
            incident_summary=_build_incident_summary(timeline),
            candidate_causes=[],
            selected_root_cause=RootCauseCategory.UNKNOWN,
            supporting_evidence_ids=[],
            contradictory_evidence_ids=[],
            missing_evidence=[],
            explanation="No valid evidence entries were available in the timeline to evaluate rules.",
            uncertainty="High uncertainty: empty timeline; rule scores are uncalibrated heuristics.",
            suggested_next_steps=[
                "Verify incident ingestion and timeline reconstruction produced valid events.",
                "Collect logs, metrics, or deployment events for the incident window.",
            ],
            abstained=False,
            processing_time_ms=elapsed_ms,
            metadata={"rule_engine_version": RULE_ENGINE_VERSION, "min_selection_score": MIN_SELECTION_SCORE},
        )

    candidate_causes: list[CandidateCause] = []
    matched_rules_by_cause: dict[RootCauseCategory, list[str]] = {}

    for spec in CATEGORY_RULE_SPECS:
        total_score = 0.0
        cited_ids: list[str] = []
        rule_hits: list[str] = []

        for entry in timeline.entries:
            entry_score, entry_rules = _evaluate_entry_against_spec(entry, spec)
            if entry_score > 0.0:
                total_score += entry_score
                cited_ids.append(entry.id)
                rule_hits.extend(entry_rules)

        if total_score > 0.0:
            unique_rules = list(dict.fromkeys(rule_hits))
            matched_rules_by_cause[spec.category] = unique_rules
            candidate_causes.append(
                CandidateCause(
                    cause=spec.category,
                    score=round(total_score, 3),
                    supporting_evidence_ids=cited_ids,
                    rationale=(
                        f"Matched domain rules {unique_rules} in evidence {cited_ids} "
                        f"(heuristic rule score={total_score:.2f})."
                    ),
                )
            )

    # Sort deterministically: highest score, then most cited records, then category name.
    candidate_causes.sort(
        key=lambda cand: (-cand.score, -len(cand.supporting_evidence_ids), cand.cause.value)
    )

    if not candidate_causes or candidate_causes[0].score < MIN_SELECTION_SCORE:
        selected = RootCauseCategory.UNKNOWN
        supporting_ids: list[str] = []
        if not candidate_causes:
            explanation = (
                "No category-specific domain rules matched the timeline events "
                "(only generic symptom or background telemetry observed)."
            )
            uncertainty = (
                "High uncertainty: no root-cause rules fired above threshold; Baseline A does "
                "not perform deep semantic reasoning or formal abstention gating."
            )
        else:
            top = candidate_causes[0]
            explanation = (
                f"Top candidate '{top.cause.value}' scored {top.score:.2f}, below minimum "
                f"selection threshold {MIN_SELECTION_SCORE:.2f}; returning '{selected.value}'."
            )
            uncertainty = (
                "High uncertainty: weak keyword/regex evidence only; rule scores are uncalibrated heuristics."
            )
        next_steps = [
            "Collect service-specific logs, resource metrics, and recent deployment/config changes.",
            "Run AI-assisted investigation or verify missing telemetry sources.",
        ]
    else:
        top = candidate_causes[0]
        selected = top.cause
        supporting_ids = list(top.supporting_evidence_ids)
        rules_used = matched_rules_by_cause.get(selected, [])
        competing = [
            f"{cand.cause.value} (score={cand.score:.2f})"
            for cand in candidate_causes[1:]
        ]
        competing_note = (
            f" Competing signals also detected: {', '.join(competing)}."
            if competing
            else ""
        )
        explanation = (
            f"Selected '{selected.value}' with heuristic score {top.score:.2f} based on "
            f"domain rules {rules_used} citing evidence {supporting_ids}.{competing_note}"
        )

        if len(candidate_causes) > 1 and (top.score - candidate_causes[1].score) <= 2.0:
            uncertainty = (
                f"Moderate-to-high uncertainty: close competing candidate "
                f"'{candidate_causes[1].cause.value}' (score={candidate_causes[1].score:.2f}). "
                "Rule scores are uncalibrated heuristics and Baseline A does not check contradictions."
            )
        else:
            uncertainty = (
                "Heuristic rule match only (NOT a calibrated probability); Baseline A relies on "
                "surface domain patterns without causal or contradiction verification."
            )
        next_steps = list(_SPEC_BY_CATEGORY[selected].next_steps)

    elapsed_ms = round((time.perf_counter() - start_clock) * 1000.0, 3)

    logger.info(
        "baseline_a_completed incident_id=%s selected=%s candidates=%d cited=%s time_ms=%.3f",
        timeline.incident_id,
        selected.value,
        len(candidate_causes),
        supporting_ids,
        elapsed_ms,
    )

    return DiagnosisResult(
        incident_id=timeline.incident_id,
        system_config=SYSTEM_CONFIG_NAME,
        incident_summary=_build_incident_summary(timeline),
        candidate_causes=candidate_causes,
        selected_root_cause=selected,
        supporting_evidence_ids=supporting_ids,
        contradictory_evidence_ids=[],
        missing_evidence=[],
        explanation=explanation,
        uncertainty=uncertainty,
        suggested_next_steps=next_steps,
        abstained=False,
        processing_time_ms=elapsed_ms,
        metadata={
            "rule_engine_version": RULE_ENGINE_VERSION,
            "min_selection_score": MIN_SELECTION_SCORE,
            "timeline_event_count": timeline.unique_event_count,
        },
    )
