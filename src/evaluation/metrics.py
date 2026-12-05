"""Mathematically explicit, division-by-zero-safe evaluation metrics for Causora."""

from __future__ import annotations

import statistics

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.schemas import GroundTruthRecord
from src.investigator.schemas import DiagnosisResult, RootCauseCategory
from src.perturbation.generator import PerturbationCondition, PerturbedIncidentView
from src.verification.verifier import VerificationReport


class CaseEvaluationRecord(BaseModel):
    """Per-case scored evaluation record for one (incident, condition, system_config) trial."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    condition: PerturbationCondition
    system_config: str
    expected_root_cause: str
    expected_abstain: bool
    predicted_root_cause: str
    abstained: bool
    inference_failed: bool = False
    failure_error: str | None = None
    is_diagnosable_correct: bool | None = None
    is_decision_correct: bool
    evidence_precision: float | None = None
    evidence_coverage: float | None = None
    unsupported_claim: bool | None = None
    has_invalid_references: bool | None = None
    contradiction_recall_investigator: float | None = None
    contradiction_recall_verifier: float | None = None
    cited_evidence_ids: list[str] = Field(default_factory=list)
    available_critical_ids: list[str] = Field(default_factory=list)
    injected_contradiction_ids: list[str] = Field(default_factory=list)
    processing_time_ms: float = Field(default=0.0, ge=0.0)
    inference_time_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    support_score: float | None = None
    pre_abstention_root_cause: str | None = None
    abstention_reasons: list[str] = Field(default_factory=list)


class ConditionMetricsSummary(BaseModel):
    """Aggregated evaluation metrics for one (system_config, condition) slice."""

    model_config = ConfigDict(extra="forbid")

    system_config: str
    condition: PerturbationCondition
    total_cases: int = 0
    evaluated_cases: int = 0
    failed_inference_count: int = 0
    diagnosable_cases: int = 0
    answered_cases: int = 0
    abstained_cases: int = 0
    root_cause_accuracy: float | None = None
    decision_accuracy: float | None = None
    evidence_precision: float | None = None
    evidence_coverage: float | None = None
    unsupported_claim_rate: float | None = None
    contradiction_detection_rate_investigator: float | None = None
    contradiction_detection_rate_verifier: float | None = None
    abstention_rate: float | None = None
    selective_accuracy: float | None = None
    mean_processing_time_ms: float | None = None
    median_processing_time_ms: float | None = None
    mean_inference_time_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0


class SystemMetricsSummary(BaseModel):
    """Overall aggregated metrics and Perturbation Robustness Score for one system_config."""

    model_config = ConfigDict(extra="forbid")

    system_config: str
    total_cases: int = 0
    evaluated_cases: int = 0
    failed_inference_count: int = 0
    diagnosable_cases: int = 0
    answered_cases: int = 0
    abstained_cases: int = 0
    root_cause_accuracy: float | None = None
    decision_accuracy: float | None = None
    evidence_precision: float | None = None
    evidence_coverage: float | None = None
    unsupported_claim_rate: float | None = None
    contradiction_detection_rate_investigator: float | None = None
    contradiction_detection_rate_verifier: float | None = None
    abstention_rate: float | None = None
    selective_accuracy: float | None = None
    complete_decision_accuracy: float | None = None
    mean_perturbed_decision_accuracy: float | None = None
    perturbation_robustness_score: float | None = None
    mean_processing_time_ms: float | None = None
    median_processing_time_ms: float | None = None
    mean_inference_time_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0


class EvaluationSummary(BaseModel):
    """Top-level structured comparison across all systems and perturbation conditions."""

    model_config = ConfigDict(extra="forbid")

    by_system: dict[str, SystemMetricsSummary]
    by_system_and_condition: list[ConditionMetricsSummary]
    total_case_records: int


def is_effective_abstention(diagnosis: DiagnosisResult) -> bool:
    """Return True if the system explicitly abstained or declined to pick a root cause."""
    return bool(
        diagnosis.abstained
        or diagnosis.selected_root_cause
        in {RootCauseCategory.INSUFFICIENT_EVIDENCE, RootCauseCategory.UNKNOWN}
    )


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def score_case(
    view: PerturbedIncidentView,
    ground_truth: GroundTruthRecord,
    *,
    system_config: str,
    diagnosis: DiagnosisResult | None = None,
    verification: VerificationReport | None = None,
    include_verifier_contradictions: bool = False,
    failure_error: str | None = None,
) -> CaseEvaluationRecord:
    """Score a single system output against isolated ground truth and perturbation metadata."""
    cond = view.metadata.condition
    expected_abstain = bool(view.metadata.expected_abstain or ground_truth.expected_abstain)
    perturbed_ids = {rec.id for rec in view.incident.evidence}
    available_critical = [
        eid for eid in ground_truth.critical_evidence_ids if eid in perturbed_ids
    ]
    injected_contra = list(view.metadata.injected_contradiction_ids)

    if diagnosis is None or failure_error is not None:
        return CaseEvaluationRecord(
            incident_id=view.incident.incident_id,
            condition=cond,
            system_config=system_config,
            expected_root_cause=ground_truth.root_cause,
            expected_abstain=expected_abstain,
            predicted_root_cause="inference_failed",
            abstained=False,
            inference_failed=True,
            failure_error=failure_error or "Missing diagnosis result",
            is_diagnosable_correct=False if not expected_abstain else None,
            is_decision_correct=False,
            available_critical_ids=available_critical,
            injected_contradiction_ids=injected_contra,
        )

    abstained = is_effective_abstention(diagnosis)
    predicted = diagnosis.selected_root_cause.value

    if expected_abstain:
        is_diag_correct: bool | None = None
        is_decision_correct = abstained
    else:
        is_diag_correct = (not abstained) and (predicted == ground_truth.root_cause)
        is_decision_correct = is_diag_correct

    # Evidence precision: valid GT-relevant citations out of all cited supporting_evidence_ids.
    cited_ids = list(diagnosis.supporting_evidence_ids)
    gt_relevant = (
        set(ground_truth.critical_evidence_ids) | set(ground_truth.supporting_evidence_ids)
    ) & perturbed_ids
    ev_precision: float | None = None
    if cited_ids:
        hits = sum(1 for eid in cited_ids if eid in gt_relevant)
        ev_precision = round(hits / len(cited_ids), 4)

    # Evidence coverage: fraction of available critical IDs in perturbed view that were cited.
    ev_coverage: float | None = None
    if available_critical:
        cov_hits = sum(1 for eid in available_critical if eid in set(cited_ids))
        ev_coverage = round(cov_hits / len(available_critical), 4)

    # Unsupported claim indicator (non-abstained predictions only, audited by deterministic verifier).
    unsupported: bool | None = None
    has_invalid_refs: bool | None = None
    support_score: float | None = None
    if verification is not None:
        has_invalid_refs = verification.evidence_check.has_invalid_references
        support_score = verification.overall_support_score
        if not abstained:
            unsupported = bool(
                verification.evidence_check.has_unsupported_causal_claim
                or verification.evidence_check.has_invalid_references
            )

    # Contradiction detection recall on Condition D (injected contradictions present).
    contra_recall_inv: float | None = None
    contra_recall_ver: float | None = None
    if injected_contra:
        inj_set = set(injected_contra)
        inv_hits = len(set(diagnosis.contradictory_evidence_ids) & inj_set)
        contra_recall_inv = round(inv_hits / len(inj_set), 4)
        if include_verifier_contradictions and verification is not None:
            ver_hits = len(
                set(verification.contradiction_check.detected_contradiction_ids) & inj_set
            )
            contra_recall_ver = round(ver_hits / len(inj_set), 4)

    meta = diagnosis.metadata or {}
    raw_inf_ms = meta.get("inference_time_ms")
    inf_ms = float(raw_inf_ms) if isinstance(raw_inf_ms, (int, float)) else None
    p_tok = meta.get("prompt_tokens") if isinstance(meta.get("prompt_tokens"), int) else None
    c_tok = meta.get("completion_tokens") if isinstance(meta.get("completion_tokens"), int) else None
    pre_abstain = meta.get("pre_abstention_root_cause")
    abstain_reasons = meta.get("abstention_reasons")

    return CaseEvaluationRecord(
        incident_id=view.incident.incident_id,
        condition=cond,
        system_config=system_config,
        expected_root_cause=ground_truth.root_cause,
        expected_abstain=expected_abstain,
        predicted_root_cause=predicted,
        abstained=abstained,
        inference_failed=False,
        is_diagnosable_correct=is_diag_correct,
        is_decision_correct=is_decision_correct,
        evidence_precision=ev_precision,
        evidence_coverage=ev_coverage,
        unsupported_claim=unsupported,
        has_invalid_references=has_invalid_refs,
        contradiction_recall_investigator=contra_recall_inv,
        contradiction_recall_verifier=contra_recall_ver,
        cited_evidence_ids=cited_ids,
        available_critical_ids=available_critical,
        injected_contradiction_ids=injected_contra,
        processing_time_ms=diagnosis.processing_time_ms,
        inference_time_ms=inf_ms,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        support_score=support_score,
        pre_abstention_root_cause=str(pre_abstain) if pre_abstain is not None else None,
        abstention_reasons=list(abstain_reasons) if isinstance(abstain_reasons, list) else [],
    )


def _compute_slice_metrics(records: list[CaseEvaluationRecord]) -> dict[str, object]:
    """Compute common metrics cleanly across an arbitrary list of CaseEvaluationRecords."""
    total = len(records)
    failed = sum(1 for r in records if r.inference_failed)
    evaluated = [r for r in records if not r.inference_failed]
    n_eval = len(evaluated)

    diagnosable = [r for r in evaluated if r.is_diagnosable_correct is not None]
    answered = [r for r in evaluated if not r.abstained]
    abstained = [r for r in evaluated if r.abstained]

    root_cause_acc = (
        round(sum(1 for r in diagnosable if r.is_diagnosable_correct) / len(diagnosable), 4)
        if diagnosable
        else None
    )
    decision_acc = (
        round(sum(1 for r in evaluated if r.is_decision_correct) / n_eval, 4)
        if evaluated
        else None
    )
    abstention_rate = round(len(abstained) / n_eval, 4) if evaluated else None
    selective_acc = (
        round(
            sum(1 for r in answered if (not r.expected_abstain and r.is_diagnosable_correct))
            / len(answered),
            4,
        )
        if answered
        else None
    )

    prec_vals = [r.evidence_precision for r in evaluated if r.evidence_precision is not None]
    cov_vals = [r.evidence_coverage for r in evaluated if r.evidence_coverage is not None]
    unsup_vals = [
        1.0 if r.unsupported_claim else 0.0
        for r in answered
        if r.unsupported_claim is not None
    ]
    inv_contra_vals = [
        r.contradiction_recall_investigator
        for r in evaluated
        if r.contradiction_recall_investigator is not None
    ]
    ver_contra_vals = [
        r.contradiction_recall_verifier
        for r in evaluated
        if r.contradiction_recall_verifier is not None
    ]

    proc_times = [r.processing_time_ms for r in evaluated]
    inf_times = [r.inference_time_ms for r in evaluated if r.inference_time_ms is not None]
    prompt_tokens = sum(r.prompt_tokens for r in evaluated if r.prompt_tokens is not None)
    completion_tokens = sum(
        r.completion_tokens for r in evaluated if r.completion_tokens is not None
    )

    return {
        "total_cases": total,
        "evaluated_cases": n_eval,
        "failed_inference_count": failed,
        "diagnosable_cases": len(diagnosable),
        "answered_cases": len(answered),
        "abstained_cases": len(abstained),
        "root_cause_accuracy": root_cause_acc,
        "decision_accuracy": decision_acc,
        "evidence_precision": _mean_or_none(prec_vals),
        "evidence_coverage": _mean_or_none(cov_vals),
        "unsupported_claim_rate": _mean_or_none(unsup_vals),
        "contradiction_detection_rate_investigator": _mean_or_none(inv_contra_vals),
        "contradiction_detection_rate_verifier": _mean_or_none(ver_contra_vals),
        "abstention_rate": abstention_rate,
        "selective_accuracy": selective_acc,
        "mean_processing_time_ms": round(sum(proc_times) / len(proc_times), 3) if proc_times else None,
        "median_processing_time_ms": (
            round(statistics.median(proc_times), 3) if proc_times else None
        ),
        "mean_inference_time_ms": (
            round(sum(inf_times) / len(inf_times), 3) if inf_times else None
        ),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
    }


def aggregate_evaluation_results(records: list[CaseEvaluationRecord]) -> EvaluationSummary:
    """Aggregate scored case records into system-level and condition-level tables."""
    systems_in_order = list(dict.fromkeys(r.system_config for r in records))
    by_system_condition: list[ConditionMetricsSummary] = []
    cond_acc_lookup: dict[tuple[str, PerturbationCondition], float | None] = {}

    for sys_name in systems_in_order:
        for cond in PerturbationCondition:
            slice_records = [
                r for r in records if r.system_config == sys_name and r.condition == cond
            ]
            if not slice_records:
                continue
            metrics = _compute_slice_metrics(slice_records)
            summary = ConditionMetricsSummary(
                system_config=sys_name,
                condition=cond,
                **metrics,
            )
            by_system_condition.append(summary)
            cond_acc_lookup[(sys_name, cond)] = summary.decision_accuracy

    by_system: dict[str, SystemMetricsSummary] = {}
    perturbed_conditions = (
        PerturbationCondition.MISSING_CRITICAL,
        PerturbationCondition.MISLEADING,
        PerturbationCondition.CONTRADICTORY,
        PerturbationCondition.INSUFFICIENT,
    )

    for sys_name in systems_in_order:
        sys_records = [r for r in records if r.system_config == sys_name]
        metrics = _compute_slice_metrics(sys_records)

        complete_acc = cond_acc_lookup.get((sys_name, PerturbationCondition.COMPLETE))
        pert_accs = [
            acc
            for cond in perturbed_conditions
            if (acc := cond_acc_lookup.get((sys_name, cond))) is not None
        ]
        mean_pert_acc = round(sum(pert_accs) / len(pert_accs), 4) if pert_accs else None

        robustness: float | None = None
        if complete_acc is not None and mean_pert_acc is not None:
            if complete_acc > 0.0:
                robustness = round(min(1.0, mean_pert_acc / complete_acc), 4)
            else:
                robustness = 0.0

        by_system[sys_name] = SystemMetricsSummary(
            system_config=sys_name,
            complete_decision_accuracy=complete_acc,
            mean_perturbed_decision_accuracy=mean_pert_acc,
            perturbation_robustness_score=robustness,
            **metrics,
        )

    return EvaluationSummary(
        by_system=by_system,
        by_system_and_condition=by_system_condition,
        total_case_records=len(records),
    )
