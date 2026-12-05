"""Combined deterministic verification report and System C pipeline entrypoint."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.investigator.llm_client import OllamaInvestigatorConfig, investigate_with_llm
from src.investigator.schemas import DiagnosisResult, RootCauseCategory, _dedupe_clean_ids
from src.reconstruction.timeline import ReconstructedTimeline
from src.retrieval.retriever import RetrievalResult, retrieve_evidence
from src.verification.contradiction_checker import (
    ContradictionCheckResult,
    check_contradictions,
)
from src.verification.evidence_checker import (
    VERIFIER_VERSION,
    EvidenceVerificationResult,
    check_evidence,
)

logger = logging.getLogger(__name__)

SYSTEM_C_CONFIG_NAME = "system_c_llm_verified"


class VerificationReport(BaseModel):
    """Unified deterministic audit combining evidence checks and contradiction detection."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    system_config: str
    selected_root_cause: RootCauseCategory
    verifier_version: str = VERIFIER_VERSION
    evidence_check: EvidenceVerificationResult
    contradiction_check: ContradictionCheckResult
    # Deterministic support score adjusted for unacknowledged contradictions; NOT a calibrated probability.
    overall_support_score: float = Field(ge=0.0, le=1.0)
    verification_passed: bool
    summary_flags: list[str] = Field(default_factory=list)
    verification_notes: list[str] = Field(default_factory=list)


class SystemCResult(BaseModel):
    """End-to-end Phase 6 System C artifact: Retrieval -> Local LLM -> Deterministic Verification."""

    model_config = ConfigDict(extra="forbid")

    retrieval: RetrievalResult
    diagnosis: DiagnosisResult
    verification: VerificationReport


def dedupe_clean_notes(items: Sequence[str]) -> list[str]:
    """Strip whitespace and deduplicate note strings while preserving insertion order."""
    return list(
        dict.fromkeys(
            cleaned
            for item in items
            if isinstance(item, str) and (cleaned := item.strip())
        )
    )


def verify_diagnosis(
    diagnosis: DiagnosisResult,
    timeline: ReconstructedTimeline,
) -> VerificationReport:
    """Run deterministic evidence verification and contradiction checking on any DiagnosisResult."""
    evidence_check = check_evidence(diagnosis, timeline)
    contradiction_check = check_contradictions(diagnosis, timeline)
    contradiction_check.detected_contradiction_ids = _dedupe_clean_ids(
        contradiction_check.detected_contradiction_ids
    )
    contradiction_check.acknowledged_contradiction_ids = _dedupe_clean_ids(
        contradiction_check.acknowledged_contradiction_ids
    )
    contradiction_check.unacknowledged_contradiction_ids = _dedupe_clean_ids(
        contradiction_check.unacknowledged_contradiction_ids
    )
    contradiction_check.cited_as_supporting_contradiction_ids = _dedupe_clean_ids(
        contradiction_check.cited_as_supporting_contradiction_ids
    )

    # Apply deterministic penalty if investigator missed contradictory records or cited one as supporting.
    overall_score = evidence_check.evidence_support_score
    if contradiction_check.unacknowledged_contradiction_ids:
        overall_score -= 0.25
    if contradiction_check.cited_as_supporting_contradiction_ids:
        overall_score -= 0.20
    overall_score = round(max(0.0, min(1.0, overall_score)), 4)

    flags: list[str] = []
    if evidence_check.has_invalid_references:
        flags.append("invalid_evidence_references")
    if not evidence_check.has_direct_support and diagnosis.selected_root_cause not in {
        RootCauseCategory.UNKNOWN,
        RootCauseCategory.INSUFFICIENT_EVIDENCE,
    }:
        flags.append("missing_direct_support")
    if evidence_check.has_temporal_inconsistency:
        flags.append("temporal_inconsistency")
    if evidence_check.has_unsupported_causal_claim:
        flags.append("unsupported_causal_claim")
    if contradiction_check.unacknowledged_contradiction_ids:
        flags.append("unacknowledged_contradictions")
    if contradiction_check.cited_as_supporting_contradiction_ids:
        flags.append("contradictory_record_cited_as_support")
    if evidence_check.consistency_notes:
        flags.append("internal_score_contradiction")

    notes = dedupe_clean_notes(
        [
            *evidence_check.temporal_issues,
            *evidence_check.missing_support_notes,
            *evidence_check.consistency_notes,
            *[f.reason for f in contradiction_check.findings],
        ]
    )

    verification_passed = (
        len(flags) == 0
        and overall_score >= 0.6
        and evidence_check.has_direct_support
    )

    logger.info(
        "verification_report incident_id=%s passed=%s score=%.3f flags=%s",
        diagnosis.incident_id,
        verification_passed,
        overall_score,
        flags,
    )

    return VerificationReport(
        incident_id=diagnosis.incident_id,
        system_config=diagnosis.system_config,
        selected_root_cause=diagnosis.selected_root_cause,
        evidence_check=evidence_check,
        contradiction_check=contradiction_check,
        overall_support_score=overall_score,
        verification_passed=verification_passed,
        summary_flags=flags,
        verification_notes=notes,
    )


def run_system_c(
    timeline: ReconstructedTimeline,
    *,
    query: str | None = None,
    incident_description: str | None = None,
    top_k: int | None = None,
    llm_config: OllamaInvestigatorConfig | None = None,
    client: Any | None = None,
) -> SystemCResult:
    """Execute System C (Retrieval -> Local LLM -> Deterministic Verification) without abstention override."""
    retrieval = retrieve_evidence(
        timeline,
        query=query,
        incident_description=incident_description,
        top_k=top_k,
    )
    retrieved_entries = retrieval.to_timeline_entries(chronological=True)

    base_config = llm_config or OllamaInvestigatorConfig()
    system_c_config = base_config.model_copy(update={"system_config": SYSTEM_C_CONFIG_NAME})

    diagnosis = investigate_with_llm(
        timeline,
        retrieved_entries=retrieved_entries,
        incident_description=incident_description,
        config=system_c_config,
        client=client,
    )
    verification = verify_diagnosis(diagnosis, timeline)

    return SystemCResult(
        retrieval=retrieval,
        diagnosis=diagnosis,
        verification=verification,
    )
