"""Unit tests for Phase 8 System D abstention policy, evaluation metrics, and 4-way runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_gen.synthetic_generator import (
    load_synthetic_ground_truth,
    load_synthetic_incidents,
)
from src.evaluation.metrics import (
    CaseEvaluationRecord,
    aggregate_evaluation_results,
    score_case,
)
from src.evaluation.runner import ExperimentConfig, run_evaluation_experiment
from src.ingestion.schemas import EventType, EvidenceRecord, GroundTruthRecord, IncidentInput
from src.investigator.rule_based import investigate_with_rules
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)
from src.perturbation.generator import PerturbationCondition, generate_perturbation
from src.reconstruction.timeline import reconstruct_timeline
from src.verification.abstention import (
    SYSTEM_D_CONFIG_NAME,
    AbstentionPolicy,
    DecisionStatus,
    apply_abstention,
    run_system_d,
)
from src.verification.verifier import verify_diagnosis


def _db_timeline():
    records = [
        EvidenceRecord.model_validate(
            {
                "id": "E001",
                "timestamp": "2026-01-16T01:40:01Z",
                "service": "catalog-sync",
                "event_type": EventType.LOG.value,
                "description": "Scheduled product delta sync completed.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E002",
                "timestamp": "2026-01-16T01:40:30Z",
                "service": "deployment",
                "event_type": EventType.CONFIG_CHANGE.value,
                "description": "Updated DB_POOL_MAX_SIZE from 80 to 4 in checkout-api.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E003",
                "timestamp": "2026-01-16T01:40:50Z",
                "service": "postgres-primary",
                "event_type": EventType.LOG.value,
                "description": "Connection acquisition timeout; database pool exhausted.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E004",
                "timestamp": "2026-01-16T01:41:10Z",
                "service": "checkout-api",
                "event_type": EventType.ALERT.value,
                "description": "HTTP 500 error rate spiked to 22%.",
            }
        ),
    ]
    return reconstruct_timeline(
        IncidentInput(
            incident_id="INC-SYS-D",
            description="Checkout errors after DB pool config deploy.",
            services_involved=["catalog-sync", "deployment", "postgres-primary", "checkout-api"],
            evidence=records,
        )
    )


def _diag(
    *,
    cause: RootCauseCategory = RootCauseCategory.DATABASE_POOL_MISCONFIGURATION,
    supporting_ids: list[str] | None = None,
    contradictory_ids: list[str] | None = None,
    abstained: bool = False,
) -> DiagnosisResult:
    supp = supporting_ids if supporting_ids is not None else ["E002", "E003"]
    return DiagnosisResult(
        incident_id="INC-SYS-D",
        system_config="baseline_b_llm",
        incident_summary="Checkout API failed.",
        candidate_causes=[
            CandidateCause(
                cause=cause,
                score=8.0,
                supporting_evidence_ids=supp,
                rationale="Test candidate.",
            )
        ],
        selected_root_cause=cause,
        supporting_evidence_ids=supp,
        contradictory_evidence_ids=contradictory_ids or [],
        explanation="Test explanation.",
        uncertainty="Test uncertainty.",
        abstained=abstained,
    )


def test_system_d_accepts_well_supported_diagnosis() -> None:
    """Well-supported diagnosis passes System D gate without abstaining."""
    tl = _db_timeline()
    diag = _diag(supporting_ids=["E002", "E003"])
    ver = verify_diagnosis(diag, tl)
    sys_d = apply_abstention(diag, ver)

    assert sys_d.decision_status == DecisionStatus.ACCEPTED_DIAGNOSIS
    assert sys_d.diagnosis.system_config == SYSTEM_D_CONFIG_NAME
    assert sys_d.diagnosis.abstained is False
    assert sys_d.diagnosis.selected_root_cause == RootCauseCategory.DATABASE_POOL_MISCONFIGURATION
    assert sys_d.abstention_reasons == []
    assert sys_d.reliability_score == 1.0


def test_system_d_abstains_on_verifier_failure_modes() -> None:
    """System D triggers abstention on invalid IDs, correlation-only, inversions, and contradictions."""
    tl = _db_timeline()

    # 1. Invalid IDs
    diag_inv = _diag(supporting_ids=["E002", "E999"])
    res_inv = apply_abstention(diag_inv, verify_diagnosis(diag_inv, tl))
    assert res_inv.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert res_inv.diagnosis.abstained is True
    assert res_inv.diagnosis.selected_root_cause == RootCauseCategory.INSUFFICIENT_EVIDENCE
    assert res_inv.diagnosis.metadata["pre_abstention_root_cause"] == "database_pool_misconfiguration"

    # 2. Correlation-only / missing direct support
    diag_corr = _diag(supporting_ids=["E004"])
    res_corr = apply_abstention(diag_corr, verify_diagnosis(diag_corr, tl))
    assert res_corr.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert res_corr.diagnosis.abstained is True

    # 3. Temporal inversion (mechanism after symptom)
    inv_records = [
        EvidenceRecord.model_validate(
            {
                "id": "E001",
                "timestamp": "2026-01-16T01:40:00Z",
                "service": "checkout-api",
                "event_type": EventType.ALERT.value,
                "description": "HTTP 500 error rate spiked.",
            }
        ),
        EvidenceRecord.model_validate(
            {
                "id": "E002",
                "timestamp": "2026-01-16T01:42:00Z",
                "service": "postgres-primary",
                "event_type": EventType.LOG.value,
                "description": "Database pool exhausted after 5000ms.",
            }
        ),
    ]
    tl_inv = reconstruct_timeline(inv_records, incident_id="INC-SYS-D")
    diag_t = _diag(supporting_ids=["E001", "E002"])
    res_t = apply_abstention(diag_t, verify_diagnosis(diag_t, tl_inv))
    assert res_t.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert any("Temporal inversion" in r for r in res_t.abstention_reasons)

    # 4. Unacknowledged contradiction
    contra_records = list(_db_timeline().entries)
    tl_contra = reconstruct_timeline(
        [
            EvidenceRecord.model_validate(
                {
                    "id": e.id,
                    "timestamp": e.raw_timestamp,
                    "service": e.service,
                    "event_type": e.event_type.value,
                    "description": e.description,
                }
            )
            for e in contra_records
        ]
        + [
            EvidenceRecord.model_validate(
                {
                    "id": "E005",
                    "timestamp": "2026-01-16T01:41:00Z",
                    "service": "postgres-primary",
                    "event_type": EventType.HEALTH_CHECK.value,
                    "description": "Database pool healthy and connections succeeding with 0 errors.",
                }
            )
        ],
        incident_id="INC-SYS-D",
    )
    diag_c = _diag(supporting_ids=["E002", "E003"], contradictory_ids=[])
    res_c = apply_abstention(diag_c, verify_diagnosis(diag_c, tl_contra))
    assert res_c.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert any("Unacknowledged contradictory" in r for r in res_c.abstention_reasons)

    # 5. Preserves LLM-initiated abstention
    diag_llm_abs = _diag(cause=RootCauseCategory.UNKNOWN, supporting_ids=[], abstained=False)
    res_llm = run_system_d(tl, precomputed_diagnosis=diag_llm_abs)
    assert res_llm.decision_status == DecisionStatus.ABSTAINED_BY_LLM
    assert res_llm.diagnosis.abstained is True
    assert res_llm.diagnosis.selected_root_cause == RootCauseCategory.INSUFFICIENT_EVIDENCE


def test_metrics_hand_calculated_values_and_edge_cases() -> None:
    """Verify exact hand-calculated metrics across normal, Condition B, Condition E, and 100% abstention."""
    incidents = load_synthetic_incidents()[:2]
    gts = load_synthetic_ground_truth()
    inc1, inc2 = incidents[0], incidents[1]
    gt1, gt2 = gts[inc1.incident_id], gts[inc2.incident_id]

    view1_a = generate_perturbation(inc1, gt1, PerturbationCondition.COMPLETE, seed=42)
    view1_b = generate_perturbation(inc1, gt1, PerturbationCondition.MISSING_CRITICAL, seed=42)
    view1_d = generate_perturbation(inc1, gt1, PerturbationCondition.CONTRADICTORY, seed=42)
    view1_e = generate_perturbation(inc1, gt1, PerturbationCondition.INSUFFICIENT, seed=42)

    # Hand-crafted cases for System X:
    # 1) Complete A: correct root cause, cites 1 critical + 1 background -> precision=0.5, coverage=0.5
    diag_a = _diag(cause=RootCauseCategory(gt1.root_cause), supporting_ids=[gt1.critical_evidence_ids[0], "E001"])
    diag_a.incident_id = inc1.incident_id
    rec_a = score_case(view1_a, gt1, system_config="sys_x", diagnosis=diag_a, verification=verify_diagnosis(diag_a, reconstruct_timeline(view1_a.incident)))
    assert rec_a.is_diagnosable_correct is True
    assert rec_a.evidence_precision == 0.5
    assert rec_a.evidence_coverage == 0.5

    # 2) Condition B (removed critical IDs -> coverage is None, empty citations -> precision is None)
    diag_b = _diag(cause=RootCauseCategory(gt1.root_cause), supporting_ids=[], abstained=True)
    diag_b.incident_id = inc1.incident_id
    rec_b = score_case(view1_b, gt1, system_config="sys_x", diagnosis=diag_b)
    assert rec_b.evidence_coverage is None
    assert rec_b.evidence_precision is None
    assert rec_b.abstained is True
    assert rec_b.is_decision_correct is False  # Condition B expected_abstain=False

    # 3) Condition D: verifier detects contradiction even when investigator missed it
    diag_d = _diag(cause=RootCauseCategory(gt1.root_cause), supporting_ids=list(gt1.critical_evidence_ids))
    diag_d.incident_id = inc1.incident_id
    ver_d = verify_diagnosis(diag_d, reconstruct_timeline(view1_d.incident))
    rec_d = score_case(
        view1_d,
        gt1,
        system_config="sys_x",
        diagnosis=diag_d,
        verification=ver_d,
        include_verifier_contradictions=True,
    )
    assert rec_d.contradiction_recall_investigator == 0.0
    assert rec_d.contradiction_recall_verifier == 1.0

    # 4) Condition E: abstains correctly -> decision_correct=True, diagnosable=None
    diag_e = _diag(cause=RootCauseCategory.INSUFFICIENT_EVIDENCE, supporting_ids=[], abstained=True)
    diag_e.incident_id = inc1.incident_id
    rec_e = score_case(view1_e, gt1, system_config="sys_x", diagnosis=diag_e)
    assert rec_e.is_diagnosable_correct is None
    assert rec_e.is_decision_correct is True

    # Aggregate 4 records
    summary = aggregate_evaluation_results([rec_a, rec_b, rec_d, rec_e])
    sys_x = summary.by_system["sys_x"]
    assert sys_x.total_cases == 4
    assert sys_x.diagnosable_cases == 3
    assert sys_x.answered_cases == 2
    assert sys_x.abstained_cases == 2
    assert sys_x.root_cause_accuracy == pytest.approx(2 / 3, abs=1e-4)
    assert sys_x.decision_accuracy == pytest.approx(3 / 4, abs=1e-4)
    assert sys_x.selective_accuracy == 1.0
    assert sys_x.abstention_rate == 0.5
    assert sys_x.contradiction_detection_rate_investigator == 0.0
    assert sys_x.contradiction_detection_rate_verifier == 1.0

    # 100% abstention edge case (zero division safe)
    view2_e = generate_perturbation(inc2, gt2, PerturbationCondition.INSUFFICIENT, seed=42)
    rec_all_abs = score_case(view2_e, gt2, system_config="sys_abs", diagnosis=diag_e.model_copy(update={"incident_id": inc2.incident_id}))
    abs_summary = aggregate_evaluation_results([rec_all_abs]).by_system["sys_abs"]
    assert abs_summary.selective_accuracy is None
    assert abs_summary.unsupported_claim_rate is None
    assert abs_summary.abstention_rate == 1.0


def test_runner_end_to_end_cache_reuse_and_artifacts(tmp_path: Path) -> None:
    """Runner evaluates all 4 systems, caches Baseline B outputs, and writes CSV/JSON artifacts."""
    incidents = load_synthetic_incidents()[:2]
    gts = load_synthetic_ground_truth()

    class _CountingFakeClient:
        def __init__(self) -> None:
            self.call_count = 0

        def chat(self, **kwargs):
            self.call_count += 1
            prompt = kwargs["messages"][1]["content"]
            # Emit generic correlation-only citation if prompt shows only generic symptoms,
            # else cite first two evidence IDs cleanly.
            if "checkout-api" in prompt and "DB_POOL_MAX_SIZE" in prompt:
                cause = "database_pool_misconfiguration"
                ids = ["E002", "E003"]
            elif "order-service" in prompt and "db_pool_idle_timeout_ms" in prompt:
                cause = "database_pool_misconfiguration"
                ids = ["E007", "E001"]
            else:
                cause = "database_pool_misconfiguration"
                ids = ["E005"]
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "incident_summary": "Mock summary.",
                            "candidate_causes": [
                                {
                                    "cause": cause,
                                    "score": 8.0,
                                    "supporting_evidence_ids": ids,
                                    "rationale": "Mock rationale.",
                                }
                            ],
                            "selected_root_cause": cause,
                            "supporting_evidence_ids": ids,
                            "contradictory_evidence_ids": [],
                            "missing_evidence": [],
                            "explanation": "Mock explanation.",
                            "uncertainty": "Mock uncertainty.",
                            "suggested_next_steps": ["Check DB pool."],
                        }
                    )
                },
                "prompt_eval_count": 200,
                "eval_count": 80,
            }

    client = _CountingFakeClient()
    cfg = ExperimentConfig(
        run_name="test_mock_eval",
        configs_dir=tmp_path / "configs",
        results_dir=tmp_path / "results",
        top_k=5,
        seed=42,
    )

    first_run = run_evaluation_experiment(cfg, incidents=incidents, ground_truths=gts, client=client)
    # 2 incidents * 5 conditions = 10 views -> 10 LLM calls shared across B, C, D -> 40 total records
    assert first_run.views_evaluated == 10
    assert first_run.new_llm_calls_executed == 10
    assert first_run.cached_llm_calls_reused == 0
    assert client.call_count == 10
    assert len(first_run.case_records) == 40
    assert set(first_run.summary.by_system.keys()) == {
        "baseline_a_rule_based",
        "baseline_b_llm",
        "system_c_llm_verified",
        "system_d_llm_verified_abstain",
    }

    for path_str in first_run.artifact_paths.values():
        assert Path(path_str).is_file()

    # Re-running with resume=True reuses all 10 cached calls (0 new LLM calls)
    second_run = run_evaluation_experiment(cfg, incidents=incidents, ground_truths=gts, client=client)
    assert second_run.new_llm_calls_executed == 0
    assert second_run.cached_llm_calls_reused == 10
    assert client.call_count == 10


def test_system_d_abstention_sanitizes_next_steps_dedupes_notes_and_strips_none_sentinels() -> None:
    """System D abstention replaces blocked remediation steps, dedupes notes, and strips 'None'."""
    from src.investigator.llm_client import LLMRawDiagnosisPayload

    raw_llm = LLMRawDiagnosisPayload.model_validate(
        {
            "incident_summary": "API errors after config/deploy change.",
            "candidate_causes": [
                {
                    "cause": "deployment_regression",
                    "score": 4.0,
                    "supporting_evidence_ids": ["E002", "none"],
                    "rationale": "Deploy preceded errors.",
                }
            ],
            "selected_root_cause": "deployment_regression",
            "supporting_evidence_ids": ["E002"],
            "contradictory_evidence_ids": ["None", "none", "N/A", "no contradictions", ""],
            "missing_evidence": [
                "No cited evidence record provides direct mechanism support for 'deployment_regression'.",
                "Collect runtime heap telemetry.",
            ],
            "explanation": "Blaming deploy.",
            "uncertainty": "Medium.",
            "suggested_next_steps": [
                "Revert the deployment immediately.",
                "Roll back production release v2.4.",
            ],
        }
    )
    assert raw_llm.contradictory_evidence_ids == []
    assert raw_llm.candidate_causes[0].supporting_evidence_ids == ["E002"]

    tl = _db_timeline()
    diag = DiagnosisResult(
        incident_id=tl.incident_id,
        system_config="system_c_llm_verified",
        incident_summary=raw_llm.incident_summary,
        candidate_causes=[
            CandidateCause(
                cause=c.cause,
                score=c.score,
                supporting_evidence_ids=c.supporting_evidence_ids,
                rationale=c.rationale,
            )
            for c in raw_llm.candidate_causes
        ],
        selected_root_cause=raw_llm.selected_root_cause,
        supporting_evidence_ids=raw_llm.supporting_evidence_ids,
        contradictory_evidence_ids=raw_llm.contradictory_evidence_ids,
        missing_evidence=raw_llm.missing_evidence,
        explanation=raw_llm.explanation,
        uncertainty=raw_llm.uncertainty,
        suggested_next_steps=raw_llm.suggested_next_steps,
    )

    res = run_system_d(tl, precomputed_diagnosis=diag)
    assert res.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert res.diagnosis.abstained is True
    assert res.diagnosis.selected_root_cause == RootCauseCategory.INSUFFICIENT_EVIDENCE
    assert res.diagnosis.contradictory_evidence_ids == []
    assert res.verification.contradiction_check.detected_contradiction_ids == []

    # Stale remediation advice must NOT leak into abstained diagnosis
    joined_steps = " ".join(res.diagnosis.suggested_next_steps)
    assert "Revert the deployment" not in joined_steps
    assert "Roll back production" not in joined_steps
    assert "E003" in joined_steps
    assert "Evidence Explorer" in joined_steps

    # Merged missing/verification notes must have zero duplicates
    assert len(res.diagnosis.missing_evidence) == len(set(res.diagnosis.missing_evidence))
    assert len(res.verification.verification_notes) == len(set(res.verification.verification_notes))


def test_system_d_accepts_docker_oom_killed_and_exit_137() -> None:
    """System D accepts memory_exhaustion on real Docker ExitCode=137 / OOMKilled=True & guards False."""
    docker_oom_timeline = reconstruct_timeline(
        IncidentInput(
            incident_id="DOCKER-causora-oom-test-d5becaa2b715",
            description="Container OOM killed by cgroup limit.",
            services_involved=["causora-oom-test"],
            evidence=[
                EvidenceRecord.model_validate(
                    {
                        "id": "E001",
                        "timestamp": "2026-12-05T11:45:11Z",
                        "service": "causora-oom-test",
                        "event_type": EventType.HEALTH_CHECK.value,
                        "severity": "critical",
                        "source": "docker:state",
                        "description": (
                            "Container 'causora-oom-test' (d5becaa2b715, image=python:3.12-slim) "
                            "reported status=exited, ExitCode=137, OOMKilled=True, RestartCount=0"
                        ),
                        "metadata": {"exit_code": 137, "oom_killed": True},
                    }
                )
            ],
        )
    )
    diag = DiagnosisResult(
        incident_id="DOCKER-causora-oom-test-d5becaa2b715",
        system_config="system_c_llm_verified",
        incident_summary="Container terminated due to cgroup memory limit.",
        candidate_causes=[
            CandidateCause(
                cause=RootCauseCategory.MEMORY_EXHAUSTION,
                score=9.0,
                supporting_evidence_ids=["E001"],
                rationale="ExitCode=137 and OOMKilled=True confirm kernel OOM killer termination.",
            )
        ],
        selected_root_cause=RootCauseCategory.MEMORY_EXHAUSTION,
        supporting_evidence_ids=["E001"],
        contradictory_evidence_ids=[],
        explanation="E001 shows ExitCode=137 and OOMKilled=True.",
        uncertainty="Low; container kernel state directly confirms OOM kill.",
        suggested_next_steps=["Inspect heap allocation spikes or raise container memory limit."],
    )
    accepted = run_system_d(docker_oom_timeline, precomputed_diagnosis=diag)
    assert accepted.decision_status == DecisionStatus.ACCEPTED_DIAGNOSIS
    assert accepted.diagnosis.abstained is False
    assert accepted.diagnosis.selected_root_cause == RootCauseCategory.MEMORY_EXHAUSTION
    assert accepted.verification.verification_passed is True
    assert accepted.verification.evidence_check.direct_evidence_ids == ["E001"]
    assert accepted.verification.overall_support_score == 1.0

    # Linux oom-killer / SIGKILL log line also verifies cleanly
    sigkill_tl = reconstruct_timeline(
        IncidentInput(
            incident_id="LINUX-OOM-01",
            description="Kernel killed worker process.",
            services_involved=["kernel"],
            evidence=[
                EvidenceRecord.model_validate(
                    {
                        "id": "E001",
                        "timestamp": "2026-12-05T11:46:00Z",
                        "service": "kernel",
                        "event_type": EventType.LOG.value,
                        "description": "Invoked oom-killer: killed process 4412 with SIGKILL (exit code 137).",
                    }
                )
            ],
        )
    )
    sigkill_res = run_system_d(
        sigkill_tl,
        precomputed_diagnosis=diag.model_copy(update={"incident_id": "LINUX-OOM-01"}),
    )
    assert sigkill_res.decision_status == DecisionStatus.ACCEPTED_DIAGNOSIS
    assert sigkill_res.verification.verification_passed is True

    # Negative guard: non-OOM exit with OOMKilled=False must NOT falsely verify as memory_exhaustion
    non_oom_tl = reconstruct_timeline(
        IncidentInput(
            incident_id="DOCKER-NON-OOM",
            description="Normal exit code 1 failure.",
            services_involved=["app"],
            evidence=[
                EvidenceRecord.model_validate(
                    {
                        "id": "E001",
                        "timestamp": "2026-12-05T11:47:00Z",
                        "service": "app",
                        "event_type": EventType.HEALTH_CHECK.value,
                        "description": "Container 'app' reported status=exited, ExitCode=1, OOMKilled=False",
                    }
                )
            ],
        )
    )
    rejected = run_system_d(
        non_oom_tl,
        precomputed_diagnosis=diag.model_copy(update={"incident_id": "DOCKER-NON-OOM"}),
    )
    assert rejected.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert rejected.diagnosis.abstained is True


def _single_event_diagnosis_check(
    incident_id: str,
    category: RootCauseCategory,
    description: str,
    *,
    service: str = "worker",
    event_type: EventType = EventType.LOG,
) -> EvaluationRun:
    """Helper to run System D against a realistic single-line production or CI event."""
    tl = reconstruct_timeline(
        IncidentInput(
            incident_id=incident_id,
            description=f"Investigate {incident_id}",
            services_involved=[service],
            evidence=[
                EvidenceRecord.model_validate(
                    {
                        "id": "E001",
                        "timestamp": "2026-12-06T00:00:00Z",
                        "service": service,
                        "event_type": event_type.value,
                        "severity": "error",
                        "source": "live-test",
                        "description": description,
                    }
                )
            ],
        )
    )
    diag = DiagnosisResult(
        incident_id=incident_id,
        system_config="system_c_llm_verified",
        incident_summary=f"Observed signal in {service}.",
        candidate_causes=[
            CandidateCause(
                cause=category,
                score=8.5,
                supporting_evidence_ids=["E001"],
                rationale=f"E001 directly shows {category.value} mechanism.",
            )
        ],
        selected_root_cause=category,
        supporting_evidence_ids=["E001"],
        contradictory_evidence_ids=[],
        explanation=f"E001 indicates {category.value}.",
        uncertainty="Low; direct error signature recorded in timeline.",
        suggested_next_steps=["Inspect failing service configuration and error trace in E001."],
    )
    return run_system_d(tl, precomputed_diagnosis=diag)


def test_system_d_accepts_real_loghub_distributed_system_signals() -> None:
    """System D verifies grounded diagnoses on realistic Loghub / Hadoop / HDFS error traces."""
    cases = [
        (
            "LOGHUB-OOM",
            RootCauseCategory.MEMORY_EXHAUSTION,
            "FATAL org.apache.hadoop.mapred.Child: java.lang.OutOfMemoryError: Java heap space",
        ),
        (
            "LOGHUB-GC-OOM",
            RootCauseCategory.MEMORY_EXHAUSTION,
            "ERROR org.apache.hadoop.mapred.TaskTracker: Error: GC overhead limit exceeded",
        ),
        (
            "LOGHUB-NET",
            RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
            "WARN dfs.DataNode$DataXceiver: java.net.ConnectException: Connection refused to /10.10.34.11:50010",
        ),
        (
            "LOGHUB-TIMEOUT",
            RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT,
            "WARN org.apache.hadoop.ipc.Client: java.net.SocketTimeoutException: 60000 millis timeout",
        ),
        (
            "LOGHUB-LEASE",
            RootCauseCategory.SERVICE_DEPENDENCY_TIMEOUT,
            "WARN namenode.FSNamesystem: LeaseExpiredException: Lease expired on /user/root/tmp",
        ),
        (
            "LOGHUB-DISK",
            RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
            "ERROR datanode.DataNode: org.apache.hadoop.util.DiskChecker$DiskErrorException: No space left on device",
        ),
    ]
    for incident_id, category, description in cases:
        res = _single_event_diagnosis_check(incident_id, category, description)
        assert res.decision_status == DecisionStatus.ACCEPTED_DIAGNOSIS, f"{incident_id} failed"
        assert res.diagnosis.abstained is False
        assert res.diagnosis.selected_root_cause == category
        assert res.verification.verification_passed is True


def test_system_d_accepts_real_ci_and_auth_signals() -> None:
    """System D accepts concrete GitHub Actions build/test failures and auth rejections."""
    cases = [
        (
            "CI-IMPORT",
            RootCauseCategory.DEPLOYMENT_REGRESSION,
            "[ERROR] ModuleNotFoundError: No module named 'pydantic_settings'",
        ),
        (
            "CI-PYTEST",
            RootCauseCategory.DEPLOYMENT_REGRESSION,
            "[ERROR] FAILED tests/test_api.py::test_health - AssertionError: === 2 failed, 14 passed in 0.42s ===",
        ),
        (
            "CI-AUTH-403",
            RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION,
            "[ERROR] GitHub API returned HTTP 403: Resource not accessible by integration (expired token)",
        ),
        (
            "CI-AUTH-401",
            RootCauseCategory.AUTH_PERMISSION_MISCONFIGURATION,
            "HTTP 401 Unauthorized: Bad credentials while polling workflow run logs",
        ),
    ]
    for incident_id, category, description in cases:
        res = _single_event_diagnosis_check(incident_id, category, description)
        assert res.decision_status == DecisionStatus.ACCEPTED_DIAGNOSIS, f"{incident_id} failed"
        assert res.diagnosis.abstained is False
        assert res.verification.verification_passed is True


def test_system_d_abstains_on_symptom_only_ci_and_healthy_loghub_lines() -> None:
    """System D must still abstain on symptom-only CI banners, 0-failed summaries, and healthy logs."""
    # Bare CI exit banner has no concrete failure mechanism -> MUST abstain
    bare_ci = _single_event_diagnosis_check(
        "CI-SYMPTOM-ONLY",
        RootCauseCategory.DEPLOYMENT_REGRESSION,
        "[ERROR] Process completed with exit code 1.",
    )
    assert bare_ci.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert bare_ci.diagnosis.abstained is True

    # Two separate bare [ERROR] / ##[error] banners must NOT accumulate in Baseline A or System D
    two_bare_errors_tl = reconstruct_timeline(
        IncidentInput(
            incident_id="CI-TWO-BARE-ERRORS",
            description="CI workflow failed with generic error banners.",
            services_involved=["github-actions"],
            evidence=[
                EvidenceRecord.model_validate(
                    {
                        "id": "E001",
                        "timestamp": "2026-12-06T00:00:00Z",
                        "service": "github-actions",
                        "event_type": EventType.LOG.value,
                        "severity": "error",
                        "source": "github-actions",
                        "description": "[ERROR] Step check-build exited with code 1.",
                    }
                ),
                EvidenceRecord.model_validate(
                    {
                        "id": "E002",
                        "timestamp": "2026-12-06T00:00:02Z",
                        "service": "github-actions",
                        "event_type": EventType.LOG.value,
                        "severity": "error",
                        "source": "github-actions",
                        "description": "##[error]Process completed with exit code 1.",
                    }
                ),
            ],
        )
    )
    baseline_bare = investigate_with_rules(two_bare_errors_tl)
    assert baseline_bare.selected_root_cause == RootCauseCategory.UNKNOWN

    bare_multi_diag = DiagnosisResult(
        incident_id="CI-TWO-BARE-ERRORS",
        system_config="system_c_llm_verified",
        incident_summary="Workflow failed across two [ERROR] lines.",
        candidate_causes=[
            CandidateCause(
                cause=RootCauseCategory.DEPLOYMENT_REGRESSION,
                score=6.0,
                supporting_evidence_ids=["E001", "E002"],
                rationale="Two generic error banners occurred.",
            )
        ],
        selected_root_cause=RootCauseCategory.DEPLOYMENT_REGRESSION,
        supporting_evidence_ids=["E001", "E002"],
        contradictory_evidence_ids=[],
        explanation="Two [ERROR] lines observed.",
        uncertainty="High.",
        suggested_next_steps=["Inspect raw logs."],
    )
    bare_multi_sys_d = run_system_d(two_bare_errors_tl, precomputed_diagnosis=bare_multi_diag)
    assert bare_multi_sys_d.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert bare_multi_sys_d.diagnosis.abstained is True
    assert bare_multi_sys_d.verification.evidence_check.direct_evidence_ids == []

    # Negative guard: "0 failed, 18 passed" must NOT trigger ci_test_or_import_failure
    healthy_pytest = _single_event_diagnosis_check(
        "CI-ZERO-FAILED",
        RootCauseCategory.DEPLOYMENT_REGRESSION,
        "=== 0 failed, 18 passed in 0.50s ===",
    )
    assert healthy_pytest.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert healthy_pytest.diagnosis.abstained is True

    # Scoping guard: network IOException (Broken pipe) must NOT verify as disk_capacity_exhaustion
    net_io = _single_event_diagnosis_check(
        "LOGHUB-BROKEN-PIPE-AS-DISK",
        RootCauseCategory.DISK_CAPACITY_EXHAUSTION,
        "WARN dfs.DataNode: Received block blk_123 exception java.io.IOException: Broken pipe",
    )
    assert net_io.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert net_io.diagnosis.abstained is True

    # Noisy healthy HDFS INFO line must abstain
    healthy_hdfs = _single_event_diagnosis_check(
        "LOGHUB-INFO-ONLY",
        RootCauseCategory.MEMORY_EXHAUSTION,
        "INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 67108864",
    )
    assert healthy_hdfs.decision_status == DecisionStatus.ABSTAINED_BY_VERIFIER
    assert healthy_hdfs.diagnosis.abstained is True


def test_system_d_accepts_hadoop_noroutetohost_with_priority_bounding() -> None:
    """Severity-prioritized bounding + Loghub rules accept real Hadoop NoRouteToHostException."""
    from src.connectors.normalizer import LogNormalizer
    from src.retrieval.retriever import retrieve_evidence

    lines = [
        f"2015-10-18 18:05:{i % 60:02d},{i:03d} WARN [LeaseRenewer] Failed to renew lease id={i}"
        for i in range(1, 90)
    ]
    lines.append(
        "2015-10-18 18:06:26,029 FATAL [IPC Server handler 13 on 62270] "
        "org.apache.hadoop.mapred.TaskAttemptListenerImpl: exited : "
        "java.net.NoRouteToHostException: No route to host: no further information"
    )
    norm = LogNormalizer().normalize_raw_text(
        "\n".join(lines),
        incident_id="LOGHUB-HADOOP-RECALL",
        title="Hadoop trace",
        description="Normalized raw server log 'Hadoop_2k.log'",
        default_service="hadoop",
        source_name="loghub:generic",
        max_events=60,
    )
    tl = reconstruct_timeline(norm.incident)
    ret = retrieve_evidence(
        tl,
        incident_description=norm.incident.description,
        top_k=5,
        prioritize_severity=True,
    )
    fatal_entry = next(
        item.entry for item in ret.items if "NoRouteToHostException" in item.entry.description
    )
    diag = DiagnosisResult(
        incident_id=norm.incident.incident_id,
        system_config="system_c_llm_verified",
        incident_summary="TaskAttemptListener failed with NoRouteToHostException.",
        candidate_causes=[
            CandidateCause(
                cause=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
                score=9.0,
                supporting_evidence_ids=[fatal_entry.id],
                rationale="FATAL NoRouteToHostException confirms route failure to msra-sa-41.",
            )
        ],
        selected_root_cause=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
        supporting_evidence_ids=[fatal_entry.id],
        contradictory_evidence_ids=[],
        explanation=f"{fatal_entry.id} directly reports java.net.NoRouteToHostException.",
        uncertainty="Low.",
        suggested_next_steps=["Verify host routing and firewall reachability to port 9000."],
    )
    res = run_system_d(tl, precomputed_diagnosis=diag)
    assert res.decision_status == DecisionStatus.ACCEPTED_DIAGNOSIS
    assert res.diagnosis.abstained is False
    assert res.diagnosis.selected_root_cause == RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE
    assert res.verification.evidence_check.direct_evidence_ids == [fatal_entry.id]
    assert res.verification.overall_support_score >= 0.85




