"""Checkpointed 4-way comparative evaluation runner (Baseline A, Baseline B, System C, System D)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.data_gen.synthetic_generator import (
    DATASET_VERSION,
    DEFAULT_SYNTHETIC_DIR,
    load_synthetic_ground_truth,
    load_synthetic_incidents,
)
from src.evaluation.metrics import (
    CaseEvaluationRecord,
    EvaluationSummary,
    aggregate_evaluation_results,
    score_case,
)
from src.ingestion import configure_logging
from src.ingestion.schemas import GroundTruthRecord, IncidentInput
from src.investigator.llm_client import (
    DEFAULT_OLLAMA_MODEL,
    LLMInvestigationError,
    OllamaInvestigatorConfig,
    investigate_with_llm,
)
from src.investigator.prompts import PROMPT_VERSION
from src.investigator.rule_based import RULE_ENGINE_VERSION, investigate_with_rules
from src.investigator.schemas import DiagnosisResult
from src.perturbation.generator import (
    DEFAULT_PERTURBATION_SEED,
    generate_dataset_perturbations,
)
from src.reconstruction.timeline import reconstruct_timeline
from src.retrieval.retriever import retrieve_evidence
from src.verification.abstention import (
    SYSTEM_D_CONFIG_NAME,
    AbstentionPolicy,
    apply_abstention,
)
from src.verification.evidence_checker import VERIFIER_VERSION
from src.verification.verifier import SYSTEM_C_CONFIG_NAME, verify_diagnosis

logger = logging.getLogger(__name__)


class ExperimentConfig(BaseModel):
    """Reproducible configuration snapshot for a 4-way Causora evaluation run."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = "causora_eval_qwen25_3b"
    model_name: str = DEFAULT_OLLAMA_MODEL
    prompt_version: str = PROMPT_VERSION
    dataset_version: str = DATASET_VERSION
    rule_engine_version: str = RULE_ENGINE_VERSION
    verifier_version: str = VERIFIER_VERSION
    seed: int = DEFAULT_PERTURBATION_SEED
    top_k: int | None = 5
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    num_gpu: int | None = Field(default=None, ge=0)
    limit: int | None = Field(default=None, ge=1)
    max_new_llm_calls: int | None = Field(default=None, ge=1)
    resume: bool = True
    abstention_policy: AbstentionPolicy = Field(default_factory=AbstentionPolicy)
    configs_dir: Path = Path("experiments") / "configs"
    results_dir: Path = Path("experiments") / "results"
    synthetic_dir: Path = DEFAULT_SYNTHETIC_DIR


class ExperimentOutput(BaseModel):
    """Complete exported experiment artifact containing config, summary, and case records."""

    model_config = ConfigDict(extra="forbid")

    config: ExperimentConfig
    total_views_available: int
    views_evaluated: int
    new_llm_calls_executed: int
    cached_llm_calls_reused: int
    summary: EvaluationSummary
    case_records: list[CaseEvaluationRecord]
    artifact_paths: dict[str, str] = Field(default_factory=dict)


def _make_cache_key(
    incident_id: str,
    condition_value: str,
    cfg: ExperimentConfig,
) -> str:
    return (
        f"{incident_id}::{condition_value}::{cfg.model_name}::"
        f"{cfg.prompt_version}::{cfg.top_k}::{cfg.seed}"
    )


def _load_llm_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Read existing JSONL cache lines into memory; prefers 'ok' entries over prior errors."""
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache

    for line_num, raw_line in enumerate(cache_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            logger.warning("cache_line_skipped path=%s line=%d err=%s", cache_path, line_num, exc)
            continue
        key = obj.get("cache_key")
        if not isinstance(key, str):
            continue
        prev = cache.get(key)
        if prev is None or prev.get("status") != "ok" or obj.get("status") == "ok":
            cache[key] = obj
    return cache


def _append_cache_entry(cache_path: Path, entry: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
        fh.flush()


def _export_experiment_artifacts(
    output: ExperimentOutput,
    cfg: ExperimentConfig,
) -> dict[str, str]:
    """Write reproducible config, JSON results, summary CSV, and per-case CSV artifacts."""
    cfg.configs_dir.mkdir(parents=True, exist_ok=True)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    config_path = cfg.configs_dir / f"{cfg.run_name}_config.json"
    results_json_path = cfg.results_dir / f"{cfg.run_name}_results.json"
    summary_csv_path = cfg.results_dir / f"{cfg.run_name}_summary.csv"
    cases_csv_path = cfg.results_dir / f"{cfg.run_name}_cases.csv"

    artifact_paths = {
        "config": str(config_path),
        "results_json": str(results_json_path),
        "summary_csv": str(summary_csv_path),
        "cases_csv": str(cases_csv_path),
    }
    output_with_paths = output.model_copy(update={"artifact_paths": artifact_paths})

    config_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    results_json_path.write_text(output_with_paths.model_dump_json(indent=2), encoding="utf-8")

    summary_rows: list[dict[str, Any]] = [
        {"slice_type": "overall", "condition": "ALL", **sys_sum.model_dump()}
        for sys_sum in output_with_paths.summary.by_system.values()
    ]
    summary_rows.extend(
        {"slice_type": "condition", **cond_sum.model_dump(mode="json")}
        for cond_sum in output_with_paths.summary.by_system_and_condition
    )
    pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)

    case_rows = [rec.model_dump(mode="json") for rec in output_with_paths.case_records]
    pd.DataFrame(case_rows).to_csv(cases_csv_path, index=False)

    logger.info("experiment_artifacts_written paths=%s", artifact_paths)
    return artifact_paths


def run_evaluation_experiment(
    config: ExperimentConfig | None = None,
    *,
    incidents: Sequence[IncidentInput] | None = None,
    ground_truths: dict[str, GroundTruthRecord] | None = None,
    client: Any | None = None,
) -> ExperimentOutput:
    """Execute checkpointed 4-way comparison (Baseline A/B, System C/D) across Conditions A-E."""
    cfg = config or ExperimentConfig()
    loaded_incidents = (
        list(incidents)
        if incidents is not None
        else load_synthetic_incidents(cfg.synthetic_dir / "incidents")
    )
    loaded_gts = (
        ground_truths
        if ground_truths is not None
        else load_synthetic_ground_truth(cfg.synthetic_dir / "ground_truth")
    )

    if cfg.limit is not None:
        loaded_incidents = loaded_incidents[: cfg.limit]

    views = generate_dataset_perturbations(loaded_incidents, loaded_gts, seed=cfg.seed)
    cache_path = cfg.results_dir / f"{cfg.run_name}_llm_cache.jsonl"
    cache = _load_llm_cache(cache_path) if cfg.resume else {}
    if not cfg.resume and cache_path.exists():
        cache_path.unlink()

    llm_config = OllamaInvestigatorConfig(
        model=cfg.model_name,
        timeout_seconds=cfg.timeout_seconds,
        temperature=cfg.temperature,
        max_retries=cfg.max_retries,
        num_gpu=cfg.num_gpu,
        system_config="baseline_b_llm",
    )

    case_records: list[CaseEvaluationRecord] = []
    new_calls = 0
    reused_calls = 0
    views_evaluated = 0

    for view in views:
        inc_id = view.incident.incident_id
        gt = loaded_gts[inc_id]
        cond = view.metadata.condition
        cache_key = _make_cache_key(inc_id, cond.value, cfg)
        cached_entry = cache.get(cache_key)

        if (
            (cached_entry is None or cached_entry.get("status") != "ok")
            and cfg.max_new_llm_calls is not None
            and new_calls >= cfg.max_new_llm_calls
        ):
            logger.info(
                "experiment_batch_cap_reached max_new_llm_calls=%d stopped_before=%s:%s",
                cfg.max_new_llm_calls,
                inc_id,
                cond.value,
            )
            break

        views_evaluated += 1
        timeline = reconstruct_timeline(view.incident)
        retrieval = retrieve_evidence(
            timeline,
            incident_description=view.incident.description,
            top_k=cfg.top_k,
        )
        retrieved_entries = retrieval.to_timeline_entries(chronological=True)

        # 1. Baseline A: Rule-based diagnosis
        diag_a = investigate_with_rules(timeline)
        ver_a = verify_diagnosis(diag_a, timeline)
        case_records.append(
            score_case(
                view,
                gt,
                system_config=diag_a.system_config,
                diagnosis=diag_a,
                verification=ver_a,
                include_verifier_contradictions=False,
            )
        )

        # 2. Baseline B: Local LLM + TF-IDF retrieval (cached incrementally for fair ablation)
        diag_b: DiagnosisResult | None = None
        failure_msg: str | None = None

        if cached_entry is not None and cached_entry.get("status") == "ok":
            diag_b = DiagnosisResult.model_validate(cached_entry["diagnosis"])
            reused_calls += 1
        else:
            new_calls += 1
            try:
                diag_b = investigate_with_llm(
                    timeline,
                    retrieved_entries=retrieved_entries,
                    incident_description=view.incident.description,
                    config=llm_config,
                    client=client,
                )
                _append_cache_entry(
                    cache_path,
                    {
                        "cache_key": cache_key,
                        "incident_id": inc_id,
                        "condition": cond.value,
                        "status": "ok",
                        "diagnosis": diag_b.model_dump(mode="json"),
                    },
                )
            except LLMInvestigationError as exc:
                failure_msg = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "runner_llm_failed incident_id=%s condition=%s err=%s",
                    inc_id,
                    cond.value,
                    failure_msg,
                )
                _append_cache_entry(
                    cache_path,
                    {
                        "cache_key": cache_key,
                        "incident_id": inc_id,
                        "condition": cond.value,
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )

        if diag_b is None:
            for sys_name in ("baseline_b_llm", SYSTEM_C_CONFIG_NAME, SYSTEM_D_CONFIG_NAME):
                case_records.append(
                    score_case(
                        view,
                        gt,
                        system_config=sys_name,
                        diagnosis=None,
                        failure_error=failure_msg,
                    )
                )
            continue

        # Audit Baseline B offline for Unsupported Claim Rate without altering Baseline B output.
        ver_b_audit = verify_diagnosis(diag_b, timeline)
        case_records.append(
            score_case(
                view,
                gt,
                system_config=diag_b.system_config,
                diagnosis=diag_b,
                verification=ver_b_audit,
                include_verifier_contradictions=False,
            )
        )

        # 3. System C: Baseline B + Deterministic Verification (identical raw LLM prediction)
        diag_c = diag_b.model_copy(deep=True, update={"system_config": SYSTEM_C_CONFIG_NAME})
        ver_c = verify_diagnosis(diag_c, timeline)
        case_records.append(
            score_case(
                view,
                gt,
                system_config=SYSTEM_C_CONFIG_NAME,
                diagnosis=diag_c,
                verification=ver_c,
                include_verifier_contradictions=True,
            )
        )

        # 4. System D: System C + Verification-Gated Abstention
        sys_d = apply_abstention(diag_c, ver_c, policy=cfg.abstention_policy)
        case_records.append(
            score_case(
                view,
                gt,
                system_config=SYSTEM_D_CONFIG_NAME,
                diagnosis=sys_d.diagnosis,
                verification=sys_d.verification,
                include_verifier_contradictions=True,
            )
        )

    summary = aggregate_evaluation_results(case_records)
    output = ExperimentOutput(
        config=cfg,
        total_views_available=len(views),
        views_evaluated=views_evaluated,
        new_llm_calls_executed=new_calls,
        cached_llm_calls_reused=reused_calls,
        summary=summary,
        case_records=case_records,
    )
    artifact_paths = _export_experiment_artifacts(output, cfg)
    output = output.model_copy(update={"artifact_paths": artifact_paths})

    logger.info(
        "experiment_completed run=%s views=%d/%d new_llm=%d reused_llm=%d",
        cfg.run_name,
        views_evaluated,
        len(views),
        new_calls,
        reused_calls,
    )
    return output


def _format_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _print_summary_table(output: ExperimentOutput) -> None:
    print(
        f"\nRun: {output.config.run_name} | Model: {output.config.model_name} | "
        f"Views: {output.views_evaluated}/{output.total_views_available} | "
        f"New LLM: {output.new_llm_calls_executed}, Reused: {output.cached_llm_calls_reused}"
    )
    header = (
        f"{'System':<28} {'DiagAcc':>8} {'DecAcc':>8} {'SelAcc':>8} "
        f"{'EvPrec':>8} {'EvCov':>8} {'Unsup':>8} {'Abst':>8} {'Robust':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for sys_sum in output.summary.by_system.values():
        print(
            f"{sys_sum.system_config:<28} "
            f"{_format_pct(sys_sum.root_cause_accuracy):>8} "
            f"{_format_pct(sys_sum.decision_accuracy):>8} "
            f"{_format_pct(sys_sum.selective_accuracy):>8} "
            f"{_format_pct(sys_sum.evidence_precision):>8} "
            f"{_format_pct(sys_sum.evidence_coverage):>8} "
            f"{_format_pct(sys_sum.unsupported_claim_rate):>8} "
            f"{_format_pct(sys_sum.abstention_rate):>8} "
            f"{_format_pct(sys_sum.perturbation_robustness_score):>8}"
        )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for executing or resuming 4-way Causora evaluations."""
    parser = argparse.ArgumentParser(description="Run Causora 4-way comparative evaluation.")
    parser.add_argument("--run-name", default="causora_eval_qwen25_3b")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_PERTURBATION_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-calls", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()
    cfg = ExperimentConfig(
        run_name=args.run_name,
        model_name=args.model,
        top_k=args.top_k,
        seed=args.seed,
        limit=args.limit,
        max_new_llm_calls=args.max_new_calls,
        timeout_seconds=args.timeout,
        resume=not args.no_resume,
    )
    output = run_evaluation_experiment(cfg)
    _print_summary_table(output)


if __name__ == "__main__":
    main()
