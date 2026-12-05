"""Reproducible one-command CAUSORA reliability demo (offline by default; optional --live-ollama)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct `python scripts/demo.py` invocation without requiring PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectors.normalizer import LogNormalizer
from src.investigator.llm_client import LLMUnavailableError, OllamaInvestigatorConfig
from src.investigator.schemas import CandidateCause, DiagnosisResult, RootCauseCategory
from src.reconstruction.timeline import reconstruct_timeline
from src.retrieval.retriever import retrieve_evidence
from src.verification.abstention import AbstentionPolicy, run_system_d


def _demo_positive_log() -> str:
    """Realistic multi-line distributed-system stream containing a direct NoRouteToHostException."""
    return "\n".join(
        [
            "2015-10-18 18:05:27,570 WARN [LeaseRenewer] org.apache.hadoop.hdfs.LeaseRenewer: Failed to renew lease id=1",
            "2015-10-18 18:06:01,840 ERROR [RMCommunicator Allocator] org.apache.hadoop.mapreduce.v2.app.rm.RMContainerAllocator: ERROR IN CONTACTING RM.",
            (
                "2015-10-18 18:06:26,029 FATAL [IPC Server handler 13 on 62270] "
                "org.apache.hadoop.mapred.TaskAttemptListenerImpl: Task attempt_0002_0 exited : "
                "java.net.NoRouteToHostException: No route to host msra-sa-41:9000"
            ),
            "2015-10-18 18:06:26,139 ERROR [eventHandlingThread] org.apache.hadoop.yarn.YarnUncaughtExceptionHandler: Job terminated after task failure.",
        ]
    )


def _demo_symptom_only_log() -> str:
    """Symptom-only stream where a model guessing deployment_regression must be blocked."""
    return "\n".join(
        [
            "2026-12-06T01:00:00Z INFO edge-gateway Starting scheduled health poll",
            "2026-12-06T01:00:05Z ERROR edge-gateway HTTP 502 Bad Gateway returned to client",
            "2026-12-06T01:00:08Z [ERROR] Process completed with exit code 1.",
        ]
    )


def _print_case_summary(
    header: str,
    *,
    raw_lines: int,
    stats_summary: str,
    sys_d_result,
) -> None:
    ver = sys_d_result.verification
    diag = sys_d_result.diagnosis
    flags = list(ver.summary_flags)
    print(f"\n{'=' * 72}")
    print(f"CASE: {header}")
    print(f"{'=' * 72}")
    print(f"Ingestion Summary       : {raw_lines} raw line(s) -> {stats_summary}")
    print(f"Decision Status         : {sys_d_result.decision_status.value}")
    print(f"Selected Root Cause     : {diag.selected_root_cause.value} (abstained={diag.abstained})")
    print(f"Deterministic Score     : {ver.overall_support_score:.3f} (threshold={sys_d_result.policy.min_support_score:.3f})")
    print(f"Cited Evidence IDs      : {diag.supporting_evidence_ids}")
    print(f"Direct Evidence IDs     : {ver.evidence_check.direct_evidence_ids}")
    print(f"Verifier Flags          : {flags or ['none']}")
    if sys_d_result.abstention_reasons:
        print("Abstention Reasons      :")
        for reason in sys_d_result.abstention_reasons:
            print(f"  - {reason}")
    print("Suggested Next Steps    :")
    for step in diag.suggested_next_steps:
        print(f"  - {step}")


def run_demo(*, live_ollama: bool = False, model_name: str = "qwen2.5:3b") -> int:
    normalizer = LogNormalizer()

    # 1. Positive Grounded Acceptance Case
    pos_text = _demo_positive_log()
    pos_norm = normalizer.normalize_raw_text(
        pos_text,
        incident_id="DEMO-POSITIVE-001",
        title="Hadoop Task Network Reachability Failure",
        description="Normalized distributed-system log stream (DEMO-POSITIVE-001).",
        default_service="hadoop-worker",
        source_name="demo:loghub",
        max_events=60,
    )
    pos_tl = reconstruct_timeline(pos_norm.incident)
    pos_ret = retrieve_evidence(
        pos_tl,
        incident_description=pos_norm.incident.description,
        top_k=5,
        prioritize_severity=True,
    )
    fatal_entry = next(e for e in pos_tl.entries if "NoRouteToHostException" in e.description)

    if live_ollama:
        pos_res = run_system_d(
            pos_tl,
            precomputed_retrieval=pos_ret,
            incident_description=pos_norm.incident.description,
            llm_config=OllamaInvestigatorConfig(model=model_name, temperature=0.0),
            policy=AbstentionPolicy(),
        )
    else:
        pos_guess = DiagnosisResult(
            incident_id=pos_norm.incident.incident_id,
            system_config="system_c_llm_verified",
            incident_summary="TaskAttemptListener aborted due to host routing failure.",
            candidate_causes=[
                CandidateCause(
                    cause=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
                    score=9.0,
                    supporting_evidence_ids=[fatal_entry.id],
                    rationale="FATAL NoRouteToHostException directly proves host unreachability.",
                )
            ],
            selected_root_cause=RootCauseCategory.NETWORK_CONNECTIVITY_FAILURE,
            supporting_evidence_ids=[fatal_entry.id],
            contradictory_evidence_ids=[],
            explanation=f"{fatal_entry.id} directly reports java.net.NoRouteToHostException.",
            uncertainty="Low; kernel/JVM routing exception logged directly.",
            suggested_next_steps=[
                "Inspect host routing table, DNS resolution, and firewall rules to port 9000.",
            ],
        )
        pos_res = run_system_d(
            pos_tl,
            precomputed_diagnosis=pos_guess,
            precomputed_retrieval=pos_ret,
        )

    _print_case_summary(
        f"1) Grounded Acceptance ({'live ' + model_name if live_ollama else 'offline deterministic'})",
        raw_lines=pos_norm.stats.raw_line_count,
        stats_summary=f"{pos_norm.stats.unique_templates} templates, {pos_norm.stats.final_event_count} events",
        sys_d_result=pos_res,
    )

    # 2. Hallucination Blocked / Safe Abstention Case
    neg_text = _demo_symptom_only_log()
    neg_norm = normalizer.normalize_raw_text(
        neg_text,
        incident_id="DEMO-ABSTAIN-002",
        title="Ambiguous Gateway Symptom Stream",
        description="Normalized symptom-only stream (DEMO-ABSTAIN-002).",
        default_service="edge-gateway",
        source_name="demo:ci",
        max_events=60,
    )
    neg_tl = reconstruct_timeline(neg_norm.incident)
    neg_ret = retrieve_evidence(
        neg_tl,
        incident_description=neg_norm.incident.description,
        top_k=5,
        prioritize_severity=True,
    )
    if live_ollama:
        neg_res = run_system_d(
            neg_tl,
            precomputed_retrieval=neg_ret,
            incident_description=neg_norm.incident.description,
            llm_config=OllamaInvestigatorConfig(model=model_name, temperature=0.0),
            policy=AbstentionPolicy(),
        )
    else:
        unverified_guess = DiagnosisResult(
            incident_id=neg_norm.incident.incident_id,
            system_config="system_c_llm_verified",
            incident_summary="HTTP 502 error suggests a bad rollout.",
            candidate_causes=[
                CandidateCause(
                    cause=RootCauseCategory.DEPLOYMENT_REGRESSION,
                    score=6.0,
                    supporting_evidence_ids=["E002"],
                    rationale="HTTP 502 Bad Gateway occurred prior to exit code 1.",
                )
            ],
            selected_root_cause=RootCauseCategory.DEPLOYMENT_REGRESSION,
            supporting_evidence_ids=["E002"],
            contradictory_evidence_ids=[],
            explanation="E002 shows HTTP 502 errors.",
            uncertainty="Limited direct evidence.",
            suggested_next_steps=["Revert the latest deployment immediately."],
        )
        neg_res = run_system_d(
            neg_tl,
            precomputed_diagnosis=unverified_guess,
            precomputed_retrieval=neg_ret,
        )

    _print_case_summary(
        f"2) Hallucination Blocked / Safe Abstention ({'live ' + model_name if live_ollama else 'offline deterministic'})",
        raw_lines=neg_norm.stats.raw_line_count,
        stats_summary=f"{neg_norm.stats.unique_templates} templates, {neg_norm.stats.final_event_count} events",
        sys_d_result=neg_res,
    )
    print(f"\n{'=' * 72}")
    print("Demo complete: Grounded cause accepted; unsupported remediation blocked.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CAUSORA System D Reliability Demo")
    parser.add_argument(
        "--live-ollama",
        action="store_true",
        help="Run live local Ollama inference instead of deterministic offline showcase.",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Ollama model tag to use with --live-ollama (default: qwen2.5:3b).",
    )
    args = parser.parse_args()
    try:
        return run_demo(live_ollama=args.live_ollama, model_name=args.model)
    except LLMUnavailableError as exc:
        print(f"Ollama unavailable: {exc}\nRun 'ollama serve' or omit --live-ollama for offline mode.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
