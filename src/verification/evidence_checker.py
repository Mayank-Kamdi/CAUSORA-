"""Deterministic evidence verification, contradiction checking, and System C entrypoint."""

from __future__ import annotations

from enum import Enum
import logging
import re

from pydantic import BaseModel, ConfigDict, Field

from src.investigator.rule_based import (
    CATEGORY_RULE_SPECS,
    CategoryRuleSpec,
    WeightedPattern,
)
from src.investigator.schemas import DiagnosisResult, RootCauseCategory
from src.reconstruction.timeline import ReconstructedTimeline, TimelineEntry

logger = logging.getLogger(__name__)

VERIFIER_VERSION = "deterministic_verifier_v1.0"

# Generic cross-category failure symptoms that indicate correlation/impact rather than root cause.
GENERIC_SYMPTOM_RE = re.compile(
    r"\b("
    r"http\s*5\d{2}|5xx|error\s+rate|error\s+spike|sla\s+budget|burn\s+rate|"
    r"p9[59]\s+.*latency|request\s+latency|response\s+latency|latency\s+(rose|jumped|spiked|climbed|surged|increased)|"
    r"readiness\s+(probe|check)|liveness\s+(probe|check)|health\s+(probe|check|endpoint)|"
    r"service\s+unavailable|gateway\s+timeout|pod\s+restart|handler\s+saturation"
    r")\b",
    re.IGNORECASE,
)


class EvidenceClassification(str, Enum):
    """Granular deterministic classification of an evidence citation against a claimed cause."""

    DIRECT_EVIDENCE = "direct_evidence"
    SUPPORTING_EVIDENCE = "supporting_evidence"
    CORRELATION_ONLY = "correlation_only"
    UNRELATED = "unrelated"
    INVALID_REFERENCE = "invalid_reference"


class CitedEvidenceAssessment(BaseModel):
    """Per-citation deterministic verification outcome."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    classification: EvidenceClassification
    exists_in_timeline: bool
    matched_claimed_rules: list[str] = Field(default_factory=list)
    claimed_category_score: float = 0.0
    competing_category: RootCauseCategory | None = None
    competing_category_score: float = 0.0
    rationale: str


class EvidenceVerificationResult(BaseModel):
    """Deterministic verification output for citations, support strength, and temporal order."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    claimed_root_cause: RootCauseCategory
    valid_cited_ids: list[str] = Field(default_factory=list)
    invalid_cited_ids: list[str] = Field(default_factory=list)
    assessments: list[CitedEvidenceAssessment] = Field(default_factory=list)
    direct_evidence_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    correlation_only_ids: list[str] = Field(default_factory=list)
    unrelated_ids: list[str] = Field(default_factory=list)
    uncited_relevant_ids: list[str] = Field(default_factory=list)
    has_invalid_references: bool = False
    has_direct_support: bool = False
    has_temporal_inconsistency: bool = False
    has_unsupported_causal_claim: bool = False
    temporal_issues: list[str] = Field(default_factory=list)
    missing_support_notes: list[str] = Field(default_factory=list)
    consistency_notes: list[str] = Field(default_factory=list)
    # Deterministic rule-based support heuristic in [0.0, 1.0]; NOT a calibrated probability.
    evidence_support_score: float = Field(ge=0.0, le=1.0)
    score_breakdown: dict[str, float] = Field(default_factory=dict)


# Expand identifier underscores in copied rule patterns so snake_case configs (e.g., DB_POOL_MAX_SIZE)
# match cleanly against underscore-normalized text without altering Baseline A rules.
_VERIFIER_SPECS: tuple[CategoryRuleSpec, ...] = tuple(
    CategoryRuleSpec(
        category=spec.category,
        preferred_event_types=spec.preferred_event_types,
        patterns=tuple(
            WeightedPattern(
                rule_name=p.rule_name,
                pattern=re.compile(p.pattern.pattern.replace("_", r"[_\s]"), p.pattern.flags),
                weight=p.weight,
            )
            for p in spec.patterns
        ),
        next_steps=spec.next_steps,
    )
    for spec in CATEGORY_RULE_SPECS
)


def _score_entry_for_spec(entry: TimelineEntry, spec: CategoryRuleSpec) -> tuple[float, list[str]]:
    """Evaluate a timeline entry against a category's domain patterns with underscore normalization."""
    raw_text = f"{entry.service} {entry.description}"
    norm_text = raw_text.replace("_", " ")
    score = 0.0
    matched_rules: list[str] = []

    for pat_rule in spec.patterns:
        if pat_rule.pattern.search(raw_text) or pat_rule.pattern.search(norm_text):
            score += pat_rule.weight
            matched_rules.append(pat_rule.rule_name)

    if matched_rules and entry.event_type in spec.preferred_event_types:
        score += 0.5

    return score, matched_rules


def _score_all_categories(entry: TimelineEntry) -> dict[RootCauseCategory, tuple[float, list[str]]]:
    """Score one entry across all 10 domain categories deterministically."""
    return {spec.category: _score_entry_for_spec(entry, spec) for spec in _VERIFIER_SPECS}


def _collect_all_cited_ids(diagnosis: DiagnosisResult) -> list[str]:
    """Collect every evidence ID referenced anywhere in DiagnosisResult while preserving order."""
    ordered: list[str] = []
    seen: set[str] = set()
    for eid in (
        list(diagnosis.supporting_evidence_ids)
        + list(diagnosis.contradictory_evidence_ids)
        + [cid for cand in diagnosis.candidate_causes for cid in cand.supporting_evidence_ids]
    ):
        if eid not in seen:
            seen.add(eid)
            ordered.append(eid)
    return ordered


def _assess_cited_record(
    evidence_id: str,
    entry: TimelineEntry | None,
    claimed_cause: RootCauseCategory,
) -> CitedEvidenceAssessment:
    """Classify one cited ID as direct, supporting, correlation_only, unrelated, or invalid."""
    if entry is None:
        return CitedEvidenceAssessment(
            evidence_id=evidence_id,
            classification=EvidenceClassification.INVALID_REFERENCE,
            exists_in_timeline=False,
            rationale=f"Evidence ID '{evidence_id}' does not exist in the reconstructed timeline.",
        )

    all_scores = _score_all_categories(entry)
    claimed_score, claimed_rules = all_scores.get(claimed_cause, (0.0, []))

    competing_cause: RootCauseCategory | None = None
    competing_score = 0.0
    for cat, (cat_score, _) in all_scores.items():
        if cat != claimed_cause and cat_score > competing_score:
            competing_cause = cat
            competing_score = cat_score

    is_generic = bool(GENERIC_SYMPTOM_RE.search(f"{entry.service} {entry.description}"))

    if claimed_cause in {RootCauseCategory.UNKNOWN, RootCauseCategory.INSUFFICIENT_EVIDENCE}:
        if is_generic:
            classification = EvidenceClassification.CORRELATION_ONLY
            rationale = "Generic symptom telemetry; cannot isolate a specific root cause on its own."
        elif competing_score > 0.0 and competing_cause is not None:
            classification = EvidenceClassification.SUPPORTING_EVIDENCE
            rationale = f"Contains domain signal matching '{competing_cause.value}'."
        else:
            classification = EvidenceClassification.UNRELATED
            rationale = "Benign or non-diagnostic background telemetry."
        return CitedEvidenceAssessment(
            evidence_id=evidence_id,
            classification=classification,
            exists_in_timeline=True,
            matched_claimed_rules=[],
            claimed_category_score=0.0,
            competing_category=competing_cause,
            competing_category_score=competing_score,
            rationale=rationale,
        )

    # Concrete claimed category classification
    if claimed_score >= 2.5 and claimed_score >= competing_score:
        classification = EvidenceClassification.DIRECT_EVIDENCE
        rationale = (
            f"Matches specific '{claimed_cause.value}' mechanism rule(s) {claimed_rules} "
            f"(score={claimed_score:.2f})."
        )
    elif claimed_score > 0.0:
        classification = EvidenceClassification.SUPPORTING_EVIDENCE
        if competing_cause is not None and competing_score > claimed_score:
            rationale = (
                f"Weakly matches '{claimed_cause.value}' ({claimed_rules}, score={claimed_score:.2f}), "
                f"but aligns more strongly with '{competing_cause.value}' (score={competing_score:.2f})."
            )
        else:
            rationale = (
                f"Partially supports '{claimed_cause.value}' via {claimed_rules} "
                f"(score={claimed_score:.2f})."
            )
    elif is_generic:
        classification = EvidenceClassification.CORRELATION_ONLY
        rationale = (
            "Generic error/latency/health symptom; correlated with failure impact "
            "but does not prove the claimed root cause."
        )
    else:
        classification = EvidenceClassification.UNRELATED
        if competing_cause is not None and competing_score > 0.0:
            rationale = (
                f"Does not match '{claimed_cause.value}'; matches unrelated category "
                f"'{competing_cause.value}' (score={competing_score:.2f})."
            )
        else:
            rationale = f"Benign or unrelated event with no domain signal for '{claimed_cause.value}'."

    return CitedEvidenceAssessment(
        evidence_id=evidence_id,
        classification=classification,
        exists_in_timeline=True,
        matched_claimed_rules=claimed_rules,
        claimed_category_score=round(claimed_score, 3),
        competing_category=competing_cause,
        competing_category_score=round(competing_score, 3),
        rationale=rationale,
    )


def check_evidence(
    diagnosis: DiagnosisResult,
    timeline: ReconstructedTimeline,
) -> EvidenceVerificationResult:
    """Deterministically verify cited evidence IDs, causal support, and temporal order."""
    timeline_by_id = {entry.id: entry for entry in timeline.entries}
    claimed = diagnosis.selected_root_cause

    all_cited = _collect_all_cited_ids(diagnosis)
    valid_cited_ids = [eid for eid in all_cited if eid in timeline_by_id]
    invalid_cited_ids = [eid for eid in all_cited if eid not in timeline_by_id]

    # Assess primary supporting_evidence_ids (plus flag any invalid IDs anywhere in the diagnosis).
    assessments: list[CitedEvidenceAssessment] = []
    assessed_ids: set[str] = set()

    for eid in diagnosis.supporting_evidence_ids:
        assessed_ids.add(eid)
        assessments.append(_assess_cited_record(eid, timeline_by_id.get(eid), claimed))

    # Also record invalid IDs that only appeared inside candidate_causes or contradictory_evidence_ids.
    for eid in invalid_cited_ids:
        if eid not in assessed_ids:
            assessed_ids.add(eid)
            assessments.append(_assess_cited_record(eid, None, claimed))

    direct_ids = [a.evidence_id for a in assessments if a.classification == EvidenceClassification.DIRECT_EVIDENCE]
    supporting_ids = [a.evidence_id for a in assessments if a.classification == EvidenceClassification.SUPPORTING_EVIDENCE]
    correlation_ids = [a.evidence_id for a in assessments if a.classification == EvidenceClassification.CORRELATION_ONLY]
    unrelated_ids = [a.evidence_id for a in assessments if a.classification == EvidenceClassification.UNRELATED]

    # Temporal consistency: cited mechanism/direct cause events should not occur strictly AFTER
    # cited downstream symptom/correlation events.
    temporal_issues: list[str] = []
    mechanism_entries = [
        timeline_by_id[eid]
        for eid in (direct_ids + supporting_ids)
        if eid in timeline_by_id
    ]
    symptom_entries = [
        timeline_by_id[eid]
        for eid in correlation_ids
        if eid in timeline_by_id
    ]
    for mech in mechanism_entries:
        for sym in symptom_entries:
            if mech.normalized_timestamp_utc > sym.normalized_timestamp_utc:
                delta = (mech.normalized_timestamp_utc - sym.normalized_timestamp_utc).total_seconds()
                temporal_issues.append(
                    f"Temporal inversion: cited mechanism '{mech.id}' occurred {delta:.1f}s AFTER "
                    f"cited symptom '{sym.id}'."
                )

    # Uncited strong signal audit across the full timeline (never using ground truth).
    cited_support_set = set(diagnosis.supporting_evidence_ids)
    uncited_relevant_ids: list[str] = []
    missing_support_notes: list[str] = []
    missed_strong_signal = False

    for entry in timeline.entries:
        if entry.id in cited_support_set:
            continue
        all_scores = _score_all_categories(entry)
        claimed_score, _ = all_scores.get(claimed, (0.0, []))
        best_cat, (best_score, _) = max(all_scores.items(), key=lambda kv: kv[1][0])

        if claimed not in {RootCauseCategory.UNKNOWN, RootCauseCategory.INSUFFICIENT_EVIDENCE}:
            if claimed_score >= 2.5:
                uncited_relevant_ids.append(entry.id)
                missed_strong_signal = True
                missing_support_notes.append(
                    f"Timeline entry '{entry.id}' contains strong uncited '{claimed.value}' signal "
                    f"(score={claimed_score:.2f})."
                )
            elif best_score >= 3.0 and best_score > claimed_score:
                uncited_relevant_ids.append(entry.id)
                missed_strong_signal = True
                missing_support_notes.append(
                    f"Timeline entry '{entry.id}' contains strong uncited competing signal for "
                    f"'{best_cat.value}' (score={best_score:.2f})."
                )

    # Check internal self-contradictions (e.g., selected_root_cause given score=0.0 in candidate_causes).
    consistency_notes: list[str] = []
    zero_score_selected = any(
        cand.cause == claimed and cand.score == 0.0
        for cand in diagnosis.candidate_causes
    )
    if zero_score_selected:
        consistency_notes.append(
            f"Internal candidate score is 0.0 for selected_root_cause '{claimed.value}'."
        )

    has_invalid_references = len(invalid_cited_ids) > 0
    has_direct_support = len(direct_ids) > 0
    has_temporal_inconsistency = len(temporal_issues) > 0

    is_concrete_claim = claimed not in {
        RootCauseCategory.UNKNOWN,
        RootCauseCategory.INSUFFICIENT_EVIDENCE,
    }
    has_unsupported_causal_claim = bool(
        is_concrete_claim
        and (
            not has_direct_support
            or has_invalid_references
            or has_temporal_inconsistency
            or (len(diagnosis.supporting_evidence_ids) == 0)
        )
    )
    if is_concrete_claim and not has_direct_support:
        missing_support_notes.append(
            f"No cited evidence record provides direct mechanism support for '{claimed.value}'."
        )

    # Compute transparent, deterministic rule-based support score in [0.0, 1.0].
    breakdown: dict[str, float] = {}
    valid_supporting_count = sum(
        1 for a in assessments if a.evidence_id in cited_support_set and a.exists_in_timeline
    )
    if not is_concrete_claim or valid_supporting_count == 0:
        breakdown["no_concrete_valid_support"] = 0.0
        support_score = 0.0
    else:
        direct_pts = 0.40 if has_direct_support else 0.0
        relevant_count = len(direct_ids) + len(supporting_ids)
        relevance_ratio = relevant_count / valid_supporting_count
        relevance_pts = round(0.25 * relevance_ratio, 4)
        temporal_pts = 0.20 if not has_temporal_inconsistency else 0.0
        completeness_pts = 0.15 if not missed_strong_signal else 0.0

        invalid_penalty = -0.35 if has_invalid_references else 0.0
        temporal_penalty = -0.25 if has_temporal_inconsistency else 0.0
        unrelated_penalty = -0.15 if unrelated_ids else 0.0
        zero_score_penalty = -0.20 if zero_score_selected else 0.0

        breakdown = {
            "direct_support": direct_pts,
            "citation_relevance_ratio": relevance_pts,
            "temporal_order_valid": temporal_pts,
            "no_missed_strong_signal": completeness_pts,
            "invalid_reference_penalty": invalid_penalty,
            "temporal_inversion_penalty": temporal_penalty,
            "unrelated_citation_penalty": unrelated_penalty,
            "zero_candidate_score_penalty": zero_score_penalty,
        }
        raw_total = sum(breakdown.values())
        support_score = round(max(0.0, min(1.0, raw_total)), 4)

    logger.info(
        "evidence_verified incident_id=%s claimed=%s direct=%s invalid=%s temporal_err=%s support_score=%.3f",
        diagnosis.incident_id,
        claimed.value,
        direct_ids,
        invalid_cited_ids,
        has_temporal_inconsistency,
        support_score,
    )

    return EvidenceVerificationResult(
        incident_id=diagnosis.incident_id,
        claimed_root_cause=claimed,
        valid_cited_ids=valid_cited_ids,
        invalid_cited_ids=invalid_cited_ids,
        assessments=assessments,
        direct_evidence_ids=direct_ids,
        supporting_evidence_ids=supporting_ids,
        correlation_only_ids=correlation_ids,
        unrelated_ids=unrelated_ids,
        uncited_relevant_ids=uncited_relevant_ids,
        has_invalid_references=has_invalid_references,
        has_direct_support=has_direct_support,
        has_temporal_inconsistency=has_temporal_inconsistency,
        has_unsupported_causal_claim=has_unsupported_causal_claim,
        temporal_issues=temporal_issues,
        missing_support_notes=missing_support_notes,
        consistency_notes=consistency_notes,
        evidence_support_score=support_score,
        score_breakdown=breakdown,
    )
