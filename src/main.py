"""FastAPI backend exposing Causora incident ingestion, investigation, perturbation, and evaluation APIs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import tempfile
from typing import Any, Literal
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.data_gen.synthetic_generator import (
    DEFAULT_SYNTHETIC_DIR,
    load_synthetic_ground_truth,
    load_synthetic_incidents,
)
from src.database.db import CausoraDatabase
from src.ingestion import (
    EmptyIncidentFileError,
    GroundTruthLeakageError,
    IncidentFileNotFoundError,
    IncidentInput,
    MalformedIncidentDataError,
    UnsupportedFileFormatError,
    configure_logging,
    load_incident_file,
)
from src.ingestion.schemas import GroundTruthRecord
from src.investigator import (
    LLMInvestigationError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaInvestigatorConfig,
    investigate_with_llm,
    investigate_with_rules,
)
from src.investigator.schemas import DiagnosisResult
from src.perturbation import (
    DEFAULT_PERTURBATION_SEED,
    PerturbationCondition,
    PerturbationMetadata,
    generate_perturbation,
)
from src.reconstruction import ReconstructedTimeline, reconstruct_timeline
from src.retrieval import RetrievalResult, retrieve_evidence
from src.verification import (
    SYSTEM_C_CONFIG_NAME,
    SYSTEM_D_CONFIG_NAME,
    AbstentionPolicy,
    DecisionStatus,
    VerificationReport,
    apply_abstention,
    verify_diagnosis,
)

logger = logging.getLogger(__name__)

SystemConfigChoice = Literal[
    "baseline_a_rule_based",
    "baseline_b_llm",
    "system_c_llm_verified",
    "system_d_llm_verified_abstain",
]


class InvestigateRequest(BaseModel):
    """Request body for running an RCA investigation via POST /investigate."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    system_config: SystemConfigChoice = SYSTEM_D_CONFIG_NAME
    model_name: str = "qwen2.5:3b"
    top_k: int | None = Field(default=5, ge=1)
    perturbation_condition: PerturbationCondition | None = None
    seed: int = DEFAULT_PERTURBATION_SEED


class PerturbCompareRequest(BaseModel):
    """Request body for side-by-side Complete (A) vs. Perturbed condition comparison."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    condition: PerturbationCondition
    system_config: SystemConfigChoice = SYSTEM_D_CONFIG_NAME
    model_name: str = "qwen2.5:3b"
    top_k: int | None = Field(default=5, ge=1)
    seed: int = DEFAULT_PERTURBATION_SEED


class InvestigationReportBundle(BaseModel):
    """Unified investigation payload returned by /investigate and stored in SQLite."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    incident_id: str
    perturbation_condition: str
    system_config: str
    model_name: str | None = None
    timeline: ReconstructedTimeline
    retrieval: RetrievalResult
    diagnosis: DiagnosisResult
    verification: VerificationReport
    decision_status: DecisionStatus | None = None
    abstention_reasons: list[str] = Field(default_factory=list)
    reliability_score: float = Field(ge=0.0, le=1.0)
    perturbation_metadata: PerturbationMetadata | None = None
    created_at: str


class PerturbCompareResponse(BaseModel):
    """Side-by-side comparison isolating evaluator diff from LLM-visible inputs."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    system_config: str
    condition: PerturbationCondition
    complete_run: InvestigationReportBundle
    perturbed_run: InvestigationReportBundle
    evaluator_diff: dict[str, Any]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_synthetic_catalog(
    synthetic_dir: Path,
) -> tuple[dict[str, IncidentInput], dict[str, GroundTruthRecord]]:
    incidents_dir = synthetic_dir / "incidents"
    gt_dir = synthetic_dir / "ground_truth"
    if not incidents_dir.exists() or not gt_dir.exists():
        return {}, {}
    incidents = {inc.incident_id: inc for inc in load_synthetic_incidents(incidents_dir)}
    gts = load_synthetic_ground_truth(gt_dir)
    return incidents, gts


def _execute_pipeline_for_incident(
    incident: IncidentInput,
    *,
    system_config: SystemConfigChoice,
    model_name: str,
    top_k: int | None,
    perturbation_condition_label: str,
    perturbation_metadata: PerturbationMetadata | None,
    llm_client: Any | None,
) -> InvestigationReportBundle:
    """Run Timeline -> Retrieval -> Selected System -> Verification -> Optional Abstention."""
    timeline = reconstruct_timeline(incident)
    retrieval = retrieve_evidence(
        timeline,
        incident_description=incident.description,
        top_k=top_k,
    )
    retrieved_entries = retrieval.to_timeline_entries(chronological=True)

    decision_status: DecisionStatus | None = None
    abstention_reasons: list[str] = []
    used_model_name: str | None = None

    if system_config == "baseline_a_rule_based":
        diagnosis = investigate_with_rules(timeline)
        verification = verify_diagnosis(diagnosis, timeline)
    else:
        used_model_name = model_name
        llm_cfg = OllamaInvestigatorConfig(
            model=model_name,
            temperature=0.0,
            timeout_seconds=60.0,
            system_config=(
                "baseline_b_llm"
                if system_config == "baseline_b_llm"
                else SYSTEM_C_CONFIG_NAME
            ),
        )
        raw_diag = investigate_with_llm(
            timeline,
            retrieved_entries=retrieved_entries,
            incident_description=incident.description,
            config=llm_cfg,
            client=llm_client,
        )
        verification = verify_diagnosis(raw_diag, timeline)

        if system_config == SYSTEM_D_CONFIG_NAME:
            sys_d = apply_abstention(raw_diag, verification, policy=AbstentionPolicy())
            diagnosis = sys_d.diagnosis
            verification = sys_d.verification
            decision_status = sys_d.decision_status
            abstention_reasons = list(sys_d.abstention_reasons)
        else:
            diagnosis = raw_diag

    run_id = f"RUN-{uuid.uuid4().hex[:12]}"
    return InvestigationReportBundle(
        run_id=run_id,
        incident_id=incident.incident_id,
        perturbation_condition=perturbation_condition_label,
        system_config=diagnosis.system_config,
        model_name=used_model_name,
        timeline=timeline,
        retrieval=retrieval,
        diagnosis=diagnosis,
        verification=verification,
        decision_status=decision_status,
        abstention_reasons=abstention_reasons,
        reliability_score=verification.overall_support_score,
        perturbation_metadata=perturbation_metadata,
        created_at=_utc_now_iso(),
    )


def _persist_bundle(db: CausoraDatabase, bundle: InvestigationReportBundle) -> None:
    """Save an InvestigationReportBundle into SQLite."""
    unsupported = bool(
        not bundle.diagnosis.abstained
        and (
            bundle.verification.evidence_check.has_unsupported_causal_claim
            or bundle.verification.evidence_check.has_invalid_references
        )
    )
    db.save_investigation(
        run_id=bundle.run_id,
        incident_id=bundle.incident_id,
        perturbation_condition=bundle.perturbation_condition,
        system_config=bundle.system_config,
        model_name=bundle.model_name,
        selected_root_cause=bundle.diagnosis.selected_root_cause.value,
        abstained=bundle.diagnosis.abstained,
        verification_passed=bundle.verification.verification_passed,
        overall_support_score=bundle.verification.overall_support_score,
        unsupported_claim=unsupported,
        processing_time_ms=bundle.diagnosis.processing_time_ms,
        report_payload=bundle.model_dump(mode="json"),
        created_at=bundle.created_at,
    )


def _load_latest_results_from_disk(results_dir: Path) -> dict[str, Any] | None:
    """Load the newest real Phase 8 *_results.json artifact from experiments/results/."""
    if not results_dir.exists():
        return None
    candidates = sorted(
        results_dir.glob("*_results.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    raw = json.loads(candidates[0].read_text(encoding="utf-8"))
    raw["loaded_from_file"] = str(candidates[0])
    return raw


def create_app(
    *,
    db_path: Path | str | None = None,
    llm_client: Any | None = None,
    synthetic_dir: Path | str | None = None,
    results_dir: Path | str | None = None,
) -> FastAPI:
    """Create and configure the Causora FastAPI application."""
    configure_logging()
    app = FastAPI(
        title="Causora API",
        description="Evidence-Grounded AI Root Cause Analysis & Reliability Evaluation Backend",
        version="0.9.0",
    )

    db = CausoraDatabase(db_path=db_path)
    syn_dir = Path(synthetic_dir) if synthetic_dir is not None else DEFAULT_SYNTHETIC_DIR
    res_dir = Path(results_dir) if results_dir is not None else Path("experiments") / "results"
    synthetic_incidents, synthetic_gts = _load_synthetic_catalog(syn_dir)

    def _resolve_incident(incident_id: str) -> tuple[IncidentInput, bool]:
        uploaded = db.get_incident(incident_id)
        if uploaded is not None:
            return uploaded, False
        syn = synthetic_incidents.get(incident_id)
        if syn is not None:
            return syn, True
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "db_connected": db.health_check(),
            "db_path": str(db.db_path),
            "synthetic_incident_count": len(synthetic_incidents),
            "uploaded_incident_count": len(db.list_incidents()),
        }

    @app.get("/incidents")
    def list_incidents() -> dict[str, Any]:
        uploaded_items = db.list_incidents()
        uploaded_ids = {item["incident_id"] for item in uploaded_items}
        synthetic_items = [
            {
                "incident_id": inc.incident_id,
                "title": inc.title,
                "description": inc.description,
                "evidence_count": len(inc.evidence),
                "services_involved": list(inc.services_involved),
                "source_type": "synthetic",
                "created_at": None,
            }
            for inc in synthetic_incidents.values()
            if inc.incident_id not in uploaded_ids
        ]
        all_items = uploaded_items + synthetic_items
        return {"count": len(all_items), "incidents": all_items}

    @app.get("/incidents/{incident_id}")
    def get_incident(incident_id: str) -> dict[str, Any]:
        incident, is_synthetic = _resolve_incident(incident_id)
        return {
            "source_type": "synthetic" if is_synthetic else "uploaded",
            "incident": incident.model_dump(mode="json"),
        }

    @app.post("/incidents/upload")
    async def upload_incident(file: UploadFile = File(...)) -> JSONResponse:
        filename = file.filename or "upload.json"
        suffix = Path(filename).suffix.lower()
        raw_bytes = await file.read()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            result = load_incident_file(tmp_path, strict=False)
        except (
            IncidentFileNotFoundError,
            UnsupportedFileFormatError,
            EmptyIncidentFileError,
            MalformedIncidentDataError,
        ) as exc:
            return JSONResponse(
                status_code=400,
                content={"error_type": type(exc).__name__, "message": str(exc)},
            )
        except GroundTruthLeakageError as exc:
            return JSONResponse(
                status_code=422,
                content={"error_type": type(exc).__name__, "message": str(exc)},
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        if not result.is_valid or result.incident is None:
            return JSONResponse(
                status_code=422,
                content={
                    "status": "rejected",
                    "ingestion": result.model_dump(mode="json"),
                },
            )

        saved_meta = db.save_incident(
            result.incident,
            source_type=f"uploaded_{result.source_format}",
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "saved",
                "saved_record": saved_meta,
                "ingestion": result.model_dump(mode="json"),
            },
        )

    @app.get("/incidents/{incident_id}/timeline")
    def get_incident_timeline(incident_id: str) -> dict[str, Any]:
        incident, _ = _resolve_incident(incident_id)
        timeline = reconstruct_timeline(incident)
        return timeline.model_dump(mode="json")

    @app.post("/investigate")
    def investigate(req: InvestigateRequest) -> dict[str, Any]:
        incident, _ = _resolve_incident(req.incident_id)
        target_incident = incident
        pert_meta: PerturbationMetadata | None = None
        cond_label = req.perturbation_condition.value if req.perturbation_condition else "none"

        if req.perturbation_condition is not None:
            gt = synthetic_gts.get(req.incident_id)
            if gt is None:
                if req.perturbation_condition != PerturbationCondition.COMPLETE:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Controlled perturbation '{req.perturbation_condition.value}' requires "
                            f"an evaluator ground-truth record; '{req.incident_id}' is an uploaded "
                            "incident without hidden ground truth."
                        ),
                    )
            else:
                view = generate_perturbation(
                    incident,
                    gt,
                    req.perturbation_condition,
                    seed=req.seed,
                )
                target_incident = view.incident
                pert_meta = view.metadata

        try:
            bundle = _execute_pipeline_for_incident(
                target_incident,
                system_config=req.system_config,
                model_name=req.model_name,
                top_k=req.top_k,
                perturbation_condition_label=cond_label,
                perturbation_metadata=pert_meta,
                llm_client=llm_client,
            )
        except LLMTimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail={"error_type": type(exc).__name__, "message": str(exc)},
            ) from exc
        except (LLMUnavailableError, LLMInvestigationError) as exc:
            raise HTTPException(
                status_code=503,
                detail={"error_type": type(exc).__name__, "message": str(exc)},
            ) from exc

        _persist_bundle(db, bundle)
        return bundle.model_dump(mode="json")

    @app.post("/perturb/compare")
    def perturb_compare(req: PerturbCompareRequest) -> dict[str, Any]:
        incident, _ = _resolve_incident(req.incident_id)
        gt = synthetic_gts.get(req.incident_id)
        if gt is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Perturbation comparison requires a synthetic incident with evaluator ground truth; "
                    f"'{req.incident_id}' has no ground-truth record."
                ),
            )

        view_complete = generate_perturbation(
            incident,
            gt,
            PerturbationCondition.COMPLETE,
            seed=req.seed,
        )
        view_perturbed = generate_perturbation(
            incident,
            gt,
            req.condition,
            seed=req.seed,
        )

        try:
            complete_run = _execute_pipeline_for_incident(
                view_complete.incident,
                system_config=req.system_config,
                model_name=req.model_name,
                top_k=req.top_k,
                perturbation_condition_label=PerturbationCondition.COMPLETE.value,
                perturbation_metadata=view_complete.metadata,
                llm_client=llm_client,
            )
            perturbed_run = _execute_pipeline_for_incident(
                view_perturbed.incident,
                system_config=req.system_config,
                model_name=req.model_name,
                top_k=req.top_k,
                perturbation_condition_label=req.condition.value,
                perturbation_metadata=view_perturbed.metadata,
                llm_client=llm_client,
            )
        except LLMTimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail={"error_type": type(exc).__name__, "message": str(exc)},
            ) from exc
        except (LLMUnavailableError, LLMInvestigationError) as exc:
            raise HTTPException(
                status_code=503,
                detail={"error_type": type(exc).__name__, "message": str(exc)},
            ) from exc

        _persist_bundle(db, complete_run)
        _persist_bundle(db, perturbed_run)

        evaluator_diff = {
            "removed_evidence_ids": view_perturbed.metadata.removed_evidence_ids,
            "added_evidence_ids": view_perturbed.metadata.added_evidence_ids,
            "injected_contradiction_ids": view_perturbed.metadata.injected_contradiction_ids,
            "expected_behavior": view_perturbed.metadata.expected_behavior,
            "expected_abstain": view_perturbed.metadata.expected_abstain,
            "transformation_log": view_perturbed.metadata.transformation_log,
            "root_cause_before": complete_run.diagnosis.selected_root_cause.value,
            "root_cause_after": perturbed_run.diagnosis.selected_root_cause.value,
            "diagnosis_changed": (
                complete_run.diagnosis.selected_root_cause
                != perturbed_run.diagnosis.selected_root_cause
            ),
            "support_score_before": complete_run.verification.overall_support_score,
            "support_score_after": perturbed_run.verification.overall_support_score,
            "abstained_before": complete_run.diagnosis.abstained,
            "abstained_after": perturbed_run.diagnosis.abstained,
            "contradictions_detected_after": (
                perturbed_run.verification.contradiction_check.detected_contradiction_ids
            ),
        }

        resp = PerturbCompareResponse(
            incident_id=req.incident_id,
            system_config=req.system_config,
            condition=req.condition,
            complete_run=complete_run,
            perturbed_run=perturbed_run,
            evaluator_diff=evaluator_diff,
        )
        return resp.model_dump(mode="json")

    @app.get("/investigations")
    def list_investigations(limit: int = 100) -> dict[str, Any]:
        runs = db.list_investigations(limit=limit)
        return {"count": len(runs), "investigations": runs}

    @app.get("/investigations/{run_id}")
    def get_investigation(run_id: str) -> dict[str, Any]:
        report = db.get_investigation(run_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Investigation '{run_id}' not found.")
        return report

    @app.get("/evaluation/latest")
    def get_latest_evaluation() -> dict[str, Any]:
        disk_eval = _load_latest_results_from_disk(res_dir)
        if disk_eval is not None:
            cfg = disk_eval.get("config", {})
            db.save_evaluation_run(
                run_name=cfg.get("run_name", "latest_eval"),
                model_name=cfg.get("model_name", "unknown"),
                dataset_version=cfg.get("dataset_version", "1.0.0"),
                seed=int(cfg.get("seed", 42)),
                summary_payload=disk_eval.get("summary", {}),
            )
            return disk_eval

        stored = db.get_latest_evaluation_run()
        if stored is not None:
            stored["config"] = {
                "run_name": stored.get("run_name"),
                "model_name": stored.get("model_name"),
                "dataset_version": stored.get("dataset_version"),
                "seed": stored.get("seed"),
            }
            return stored

        raise HTTPException(
            status_code=404,
            detail="No evaluation results found on disk or in SQLite.",
        )

    @app.get("/overview")
    def overview() -> dict[str, Any]:
        stats = db.get_overview_stats()
        recent = db.list_investigations(limit=10)
        latest_eval_summary: dict[str, Any] | None = None

        disk_eval = _load_latest_results_from_disk(res_dir)
        if disk_eval is not None:
            latest_eval_summary = {
                "config": disk_eval.get("config"),
                "views_evaluated": disk_eval.get("views_evaluated"),
                "total_views_available": disk_eval.get("total_views_available"),
                "summary": disk_eval.get("summary"),
            }
        else:
            stored = db.get_latest_evaluation_run()
            if stored is not None:
                latest_eval_summary = stored

        return {
            "stats": stats,
            "recent_investigations": recent,
            "latest_evaluation": latest_eval_summary,
        }

    return app


app = create_app()
