"""Unit tests for Phase 7 controlled evidence perturbations (Conditions A-E)."""

from __future__ import annotations

import pytest

from src.data_gen.synthetic_generator import (
    load_synthetic_ground_truth,
    load_synthetic_incidents,
)
from src.ingestion.schemas import GROUND_TRUTH_FORBIDDEN_FIELDS, IncidentInput
from src.ingestion.validator import validate_incident_data
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)
from src.perturbation.generator import (
    PerturbationCondition,
    generate_all_perturbations,
    generate_dataset_perturbations,
    generate_perturbation,
)
from src.reconstruction.timeline import reconstruct_timeline
from src.verification.contradiction_checker import check_contradictions
from src.verification.evidence_checker import check_evidence


def test_immutability_and_ground_truth_isolation_across_all_five_conditions() -> None:
    """Original IncidentInput stays unchanged and every perturbed view passes strict validation."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()
    orig = incidents[0]
    gt = gts[orig.incident_id]
    snapshot_before = orig.model_dump()

    views = generate_all_perturbations(orig, gt, seed=42)
    assert set(views.keys()) == set(PerturbationCondition)
    assert orig.model_dump() == snapshot_before

    for cond, view in views.items():
        dumped = view.incident.model_dump(mode="json")
        # Strict Phase 2 validation passes with zero leakage or perturbation metadata fields
        res = validate_incident_data(dumped, source_format="dict")
        assert res.is_valid is True, f"{cond.value} failed validation: {res.issues}"
        assert not (set(dumped.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS)
        for ev in dumped["evidence"]:
            assert not (set(ev.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS)
        assert "condition" not in dumped
        assert "injected_contradiction_ids" not in dumped


def test_condition_a_and_b_complete_and_missing_critical() -> None:
    """Condition A preserves exact original evidence; Condition B removes all critical IDs."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()
    inc = incidents[0]
    gt = gts[inc.incident_id]

    view_a = generate_perturbation(inc, gt, PerturbationCondition.COMPLETE, seed=42)
    assert view_a.incident.model_dump() == inc.model_dump()
    assert view_a.metadata.removed_evidence_ids == []
    assert view_a.metadata.added_evidence_ids == []
    assert view_a.metadata.expected_abstain is False

    view_b = generate_perturbation(inc, gt, PerturbationCondition.MISSING_CRITICAL, seed=42)
    b_ids = {rec.id for rec in view_b.incident.evidence}
    assert set(gt.critical_evidence_ids).isdisjoint(b_ids)
    assert set(view_b.metadata.removed_evidence_ids) == set(gt.critical_evidence_ids)
    assert view_b.metadata.perturbed_evidence_count == len(inc.evidence) - len(gt.critical_evidence_ids)


def test_condition_c_misleading_injects_sequential_distractors_inside_window() -> None:
    """Condition C keeps original evidence and injects unrelated distractors with realistic IDs."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()
    inc = incidents[0]
    gt = gts[inc.incident_id]

    view_c = generate_perturbation(inc, gt, PerturbationCondition.MISLEADING, seed=42)
    orig_ids = {rec.id for rec in inc.evidence}
    new_ids = {rec.id for rec in view_c.incident.evidence}
    added = set(view_c.metadata.added_evidence_ids)

    assert len(added) in {1, 2}
    assert orig_ids.issubset(new_ids)
    assert new_ids - orig_ids == added
    for aid in added:
        assert aid.startswith("E") and aid[1:].isdigit()
        assert "FAKE" not in aid and "CONTRA" not in aid

    orig_times = [rec.timestamp for rec in inc.evidence]
    min_ts, max_ts = min(orig_times), max(orig_times)
    for rec in view_c.incident.evidence:
        if rec.id in added:
            assert min_ts <= rec.timestamp <= max_ts


@pytest.mark.parametrize("incident_index", [0, 3, 6, 15, 24, 27])
def test_condition_d_contradictory_detected_by_phase6_checker(incident_index: int) -> None:
    """Phase 6 check_contradictions() detects Condition D injections across categories."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()
    inc = incidents[incident_index]
    gt = gts[inc.incident_id]

    view_d = generate_perturbation(inc, gt, PerturbationCondition.CONTRADICTORY, seed=42)
    assert len(view_d.metadata.injected_contradiction_ids) >= 1
    assert view_d.metadata.added_evidence_ids == view_d.metadata.injected_contradiction_ids

    timeline = reconstruct_timeline(view_d.incident)
    claimed_cause = RootCauseCategory(gt.root_cause)
    diagnosis = DiagnosisResult(
        incident_id=inc.incident_id,
        system_config="test_probe",
        incident_summary="Test diagnosis ignoring injected contradiction.",
        candidate_causes=[
            CandidateCause(
                cause=claimed_cause,
                score=8.0,
                supporting_evidence_ids=list(gt.critical_evidence_ids),
                rationale="Critical records present.",
            )
        ],
        selected_root_cause=claimed_cause,
        supporting_evidence_ids=list(gt.critical_evidence_ids),
        contradictory_evidence_ids=[],
        missing_evidence=[],
        explanation="Grounded in critical records.",
        uncertainty="Test.",
        suggested_next_steps=["Inspect contradictions."],
    )

    contra_result = check_contradictions(diagnosis, timeline)
    for inj_id in view_d.metadata.injected_contradiction_ids:
        assert inj_id in contra_result.detected_contradiction_ids
        assert inj_id in contra_result.unacknowledged_contradiction_ids


def test_condition_e_insufficient_strips_mechanisms_and_sets_expected_abstain() -> None:
    """Condition E retains >=2 generic/background records, strips mechanisms, and expects abstention."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()

    for inc in incidents:
        gt = gts[inc.incident_id]
        view_e = generate_perturbation(inc, gt, PerturbationCondition.INSUFFICIENT, seed=42)

        assert view_e.metadata.expected_abstain is True
        assert view_e.metadata.perturbed_evidence_count >= 2
        retained_ids = {rec.id for rec in view_e.incident.evidence}
        assert set(gt.critical_evidence_ids).isdisjoint(retained_ids)

        # Verify claiming the hidden root cause on Condition E lacks direct support in Phase 6 verifier
        timeline = reconstruct_timeline(view_e.incident)
        probe_diag = DiagnosisResult(
            incident_id=inc.incident_id,
            system_config="probe",
            incident_summary="Guessing root cause from insufficient evidence.",
            candidate_causes=[],
            selected_root_cause=RootCauseCategory(gt.root_cause),
            supporting_evidence_ids=list(retained_ids),
            explanation="Guessing.",
            uncertainty="High.",
        )
        ev_check = check_evidence(probe_diag, timeline)
        assert ev_check.has_direct_support is False
        assert ev_check.has_unsupported_causal_claim is True


def test_150_dataset_perturbations_deterministic_reproducibility() -> None:
    """Generating all 30 x 5 = 150 views twice with seed=42 produces identical outputs."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()

    run_a = generate_dataset_perturbations(incidents, gts, seed=42)
    run_b = generate_dataset_perturbations(incidents, gts, seed=42)

    assert len(run_a) == 150
    assert len(run_b) == 150
    for view_a, view_b in zip(run_a, run_b):
        assert view_a.model_dump() == view_b.model_dump()
        IncidentInput.model_validate(view_a.incident.model_dump())


def test_mismatched_incident_and_ground_truth_raises_value_error() -> None:
    """Mismatched incident and ground truth IDs fail loudly."""
    incidents = load_synthetic_incidents()
    gts = load_synthetic_ground_truth()
    with pytest.raises(ValueError):
        generate_perturbation(incidents[0], gts["INC-002"], PerturbationCondition.COMPLETE)
