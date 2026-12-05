"""System D formal abstention policy and verification-gated abstention engine."""

from __future__ import annotations

from enum import Enum
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.investigator.llm_client import OllamaInvestigatorConfig, investigate_with_llm
from src.investigator.schemas import DiagnosisResult, RootCauseCategory
from src.reconstruction.timeline import ReconstructedTimeline
from src.retrieval.retriever import RetrievalResult, retrieve_evidence
from src.verification.verifier import VerificationReport, dedupe_clean_notes, verify_diagnosis

logger = logging.getLogger(__name__)

SYSTEM_D_CONFIG_NAME = "system_d_llm_verified_abstain"
ABSTENTION_POLICY_VERSION = "abstention_policy_v1.0"
ABSTENTION_MESSAGE = "Insufficient evidence to determine the root cause."


class DecisionStatus(str, Enum):
    """Explicit outcome category for System D's abstention decision gate."""

    ACCEPTED_DIAGNOSIS = "accepted_diagnosis"
    ABSTAINED_BY_LLM = "abstained_by_llm"
    ABSTAINED_BY_VERIFIER = "abstained_by_verifier"


class AbstentionPolicy(BaseModel):
    """Transparent, configurable thresholds controlling when System D must abstain."""

    model_config = ConfigDict(extra="forbid")

    policy_version: str = ABSTENTION_POLICY_VERSION
    min_support_score: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Minimum deterministic overall_support_score required to accept a diagnosis.",
    )
    abstain_on_invalid_references: bool = True
    abstain_on_missing_direct_support: bool = True
    abstain_on_unsupported_causal_claim: bool = True
    abstain_on_temporal_inversion: bool = True
    abstain_on_unacknowledged_contradiction: bool = True
    abstain_on_contradictory_cited_as_support: bool = True
    abstain_on_internal_score_contradiction: bool = False


class SystemDResult(BaseModel):
    """Full System D output preserving pre-abstention candidate and exact gate reasons."""

    model_config = ConfigDict(extra="forbid")

    diagnosis: DiagnosisResult
    verification: VerificationReport
    policy: AbstentionPolicy
    decision_status: DecisionStatus
    abstention_reasons: list[str] = Field(default_factory=list)
    # Heuristic deterministic support reliability score in [0.0, 1.0]; NOT a calibrated probability.
    reliability_score: float = Field(ge=0.0, le=1.0)
    retrieval: RetrievalResult | None = None


def _build_abstained_next_steps(
    verification: VerificationReport,
    original_cause: RootCauseCategory,
) -> list[str]:
    """Generate grounded, non-destructive investigative next steps when System D abstains."""
    steps: list[str] = []
    ev = verification.evidence_check
    contra = verification.contradiction_check

    if ev.uncited_relevant_ids:
        steps.append(
            f"Inspect uncited relevant evidence entries {ev.uncited_relevant_ids} in "
            "Evidence Explorer before taking any remediation action."
        )
    if contra.detected_contradiction_ids:
        steps.append(
            f"Reconcile contradictory evidence records {contra.detected_contradiction_ids} "
            "against the incident timeline."
        )
    if ev.invalid_cited_ids:
        steps.append(
            f"Discard non-existent cited references {ev.invalid_cited_ids} and re-verify source timeline entries."
        )

    steps.append(
        f"Collect direct mechanistic logs, configs, or metrics to verify or rule out "
        f"'{original_cause.value}' (do not execute destructive rollbacks or configuration changes "
        "until causal evidence is confirmed)."
    )
    steps.append(
        "Review service telemetry and recent runtime state around incident onset, and escalate "
        "for manual SRE verification if direct mechanistic evidence remains missing."
    )
    return dedupe_clean_notes(steps)


def apply_abstention(
    diagnosis: DiagnosisResult,
    verification: VerificationReport,
    policy: AbstentionPolicy | None = None,
) -> SystemDResult:
    """Apply deterministic abstention rules on top of verified diagnosis without mutating inputs."""
    active_policy = policy or AbstentionPolicy()
    updated = diagnosis.model_copy(deep=True)
    updated.system_config = SYSTEM_D_CONFIG_NAME
    original_cause = diagnosis.selected_root_cause

    reasons: list[str] = []
    llm_already_abstained = diagnosis.abstained or original_cause in {
        RootCauseCategory.INSUFFICIENT_EVIDENCE,
        RootCauseCategory.UNKNOWN,
    }

    if llm_already_abstained:
        reasons.append(
            f"Investigator did not produce a concrete diagnosis "
            f"(selected_root_cause='{original_cause.value}', abstained={diagnosis.abstained})."
        )
        decision_status = DecisionStatus.ABSTAINED_BY_LLM
    else:
        ev = verification.evidence_check
        contra = verification.contradiction_check

        if active_policy.abstain_on_invalid_references and ev.has_invalid_references:
            reasons.append(
                f"Cited non-existent evidence ID(s): {ev.invalid_cited_ids}."
            )
        if active_policy.abstain_on_missing_direct_support and not ev.has_direct_support:
            reasons.append(
                f"No cited evidence provides direct mechanism support for '{original_cause.value}'."
            )
        if active_policy.abstain_on_unsupported_causal_claim and ev.has_unsupported_causal_claim:
            reasons.append(
                "Deterministic verifier flagged an unsupported causal claim."
            )
        if active_policy.abstain_on_temporal_inversion and ev.has_temporal_inconsistency:
            reasons.append(
                f"Temporal inversion detected: {'; '.join(ev.temporal_issues)}."
            )
        if (
            active_policy.abstain_on_unacknowledged_contradiction
            and contra.unacknowledged_contradiction_ids
        ):
            reasons.append(
                f"Unacknowledged contradictory evidence detected: "
                f"{contra.unacknowledged_contradiction_ids}."
            )
        if (
            active_policy.abstain_on_contradictory_cited_as_support
            and contra.cited_as_supporting_contradiction_ids
        ):
            reasons.append(
                f"Contradictory healthy record(s) erroneously cited as supporting: "
                f"{contra.cited_as_supporting_contradiction_ids}."
            )
        if active_policy.abstain_on_internal_score_contradiction and ev.consistency_notes:
            reasons.append("; ".join(ev.consistency_notes))
        if verification.overall_support_score < active_policy.min_support_score:
            reasons.append(
                f"Deterministic overall_support_score ({verification.overall_support_score:.3f}) "
                f"is below policy threshold ({active_policy.min_support_score:.3f})."
            )

        decision_status = (
            DecisionStatus.ABSTAINED_BY_VERIFIER
            if reasons
            else DecisionStatus.ACCEPTED_DIAGNOSIS
        )

    metadata = dict(updated.metadata)
    metadata["abstention_policy_version"] = active_policy.policy_version
    metadata["overall_support_score"] = verification.overall_support_score
    metadata["decision_status"] = decision_status.value
    metadata["verification_flags"] = list(verification.summary_flags)

    if decision_status != DecisionStatus.ACCEPTED_DIAGNOSIS:
        updated.abstained = True
        updated.selected_root_cause = RootCauseCategory.INSUFFICIENT_EVIDENCE
        metadata["pre_abstention_root_cause"] = original_cause.value
        metadata["pre_abstention_supporting_ids"] = list(diagnosis.supporting_evidence_ids)
        metadata["abstention_reasons"] = list(reasons)

        reason_summary = " ".join(reasons)
        updated.explanation = f"{ABSTENTION_MESSAGE} {reason_summary}"
        updated.uncertainty = (
            f"Abstained ({decision_status.value}): {reason_summary} "
            f"[support_score={verification.overall_support_score:.3f}]"
        )
        updated.missing_evidence = dedupe_clean_notes(
            [*updated.missing_evidence, *verification.evidence_check.missing_support_notes]
        )
        updated.suggested_next_steps = _build_abstained_next_steps(verification, original_cause)
    else:
        updated.abstained = False
        metadata["abstention_reasons"] = []

    updated.metadata = metadata

    logger.info(
        "system_d_decision incident_id=%s status=%s selected=%s pre_abstention=%s score=%.3f reasons=%d",
        updated.incident_id,
        decision_status.value,
        updated.selected_root_cause.value,
        original_cause.value,
        verification.overall_support_score,
        len(reasons),
    )

    return SystemDResult(
        diagnosis=updated,
        verification=verification,
        policy=active_policy,
        decision_status=decision_status,
        abstention_reasons=reasons,
        reliability_score=verification.overall_support_score,
    )


def run_system_d(
    timeline: ReconstructedTimeline,
    *,
    query: str | None = None,
    incident_description: str | None = None,
    top_k: int | None = None,
    llm_config: OllamaInvestigatorConfig | None = None,
    client: Any | None = None,
    policy: AbstentionPolicy | None = None,
    precomputed_diagnosis: DiagnosisResult | None = None,
    precomputed_retrieval: RetrievalResult | None = None,
) -> SystemDResult:
    """Run System D (Retrieval -> LLM -> Verification -> Abstention), optionally reusing cached LLM output."""
    retrieval = precomputed_retrieval
    if precomputed_diagnosis is None:
        if retrieval is None:
            retrieval = retrieve_evidence(
                timeline,
                query=query,
                incident_description=incident_description,
                top_k=top_k,
            )
        retrieved_entries = retrieval.to_timeline_entries(chronological=True)
        base_config = llm_config or OllamaInvestigatorConfig()
        diagnosis = investigate_with_llm(
            timeline,
            retrieved_entries=retrieved_entries,
            incident_description=incident_description,
            config=base_config,
            client=client,
        )
    else:
        diagnosis = precomputed_diagnosis

    verification = verify_diagnosis(diagnosis, timeline)
    result = apply_abstention(diagnosis, verification, policy=policy)
    result.retrieval = retrieval
    return result
