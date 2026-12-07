"""FastAPI backend exposing Causora incident ingestion, investigation, perturbation, and evaluation APIs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import tempfile
from typing import Any, Literal
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import CausoraSettings, get_settings
from src.connectors import (
    DEFAULT_WINDOW_EVENTS,
    ConnectorError,
    DockerLogsClient,
    GitHubActionsClient,
    LoghubFormatChoice,
    NormalizationStats,
    ingest_raw_log_bytes,
)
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
API_VERSION = "1.0.0"
UI_DIR = Path(__file__).resolve().parent / "ui"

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
    model_name: str | None = None
    top_k: int | None = Field(default=5, ge=1)
    perturbation_condition: PerturbationCondition | None = None
    seed: int = DEFAULT_PERTURBATION_SEED


class GitHubIngestRequest(BaseModel):
    """Request body for fetching and normalizing failed GitHub Actions logs."""

    model_config = ConfigDict(extra="forbid")

    owner: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    run_id: int = Field(ge=1)
    job_id: int | None = Field(default=None, ge=1)
    max_events: int = Field(default=DEFAULT_WINDOW_EVENTS, ge=1, le=80)
    incident_id: str | None = None


class DockerIngestRequest(BaseModel):
    """Request body for pulling local Docker container logs + exit/OOM state."""

    model_config = ConfigDict(extra="forbid")

    container_id: str = Field(min_length=1)
    tail: int = Field(default=500, ge=1, le=20000)
    since_seconds: int | None = Field(default=None, ge=1)
    max_events: int = Field(default=DEFAULT_WINDOW_EVENTS, ge=1, le=80)
    incident_id: str | None = None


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


class LiveInvestigateRequest(BaseModel):
    """JSON payload supported by POST /api/live/investigate for pasted logs."""

    model_config = ConfigDict(extra="forbid")

    log_text: str = ""
    source_label: str | None = None
    log_format: Literal["auto", "hdfs", "generic", "github_actions", "openstack", "linux"] = "auto"
    max_events: int = Field(default=DEFAULT_WINDOW_EVENTS, ge=1, le=80)
    pipeline: SystemConfigChoice = SYSTEM_D_CONFIG_NAME
    model: str | None = None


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
    ollama_host: str | None = None,
    ollama_timeout_seconds: float = 120.0,
) -> InvestigationReportBundle:
    """Run Timeline -> Retrieval -> Selected System -> Verification -> Optional Abstention."""
    timeline = reconstruct_timeline(incident)
    is_live_connector = incident.incident_id.startswith(("LOGHUB-", "GH-", "DOCKER-"))
    retrieval = retrieve_evidence(
        timeline,
        incident_description=incident.description,
        top_k=top_k,
        prioritize_severity=is_live_connector,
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
            host=ollama_host,
            timeout_seconds=ollama_timeout_seconds,
            temperature=0.0,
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


def _connector_error_to_http(exc: ConnectorError) -> HTTPException:
    """Convert connector errors into structured FastAPI HTTP errors."""
    return HTTPException(
        status_code=exc.status_code,
        detail={"error_type": type(exc).__name__, "message": str(exc)},
    )


def _probe_ollama_status(
    base_url: str,
    default_model: str,
    llm_client: Any | None = None,
) -> tuple[bool, list[str]]:
    """Probe local Ollama availability with a fast <=1.2s timeout for live UI status."""
    if llm_client is not None:
        if hasattr(llm_client, "list") and callable(llm_client.list):
            try:
                listed = llm_client.list()
                raw_models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
                names = [
                    m.get("name") or m.get("model")
                    if isinstance(m, dict)
                    else getattr(m, "model", None) or getattr(m, "name", None)
                    for m in raw_models
                ]
                cleaned = [str(n).strip() for n in names if n and str(n).strip()]
                return True, cleaned or [default_model]
            except Exception:
                return False, []
        if getattr(llm_client, "mode", None) == "unavailable":
            return False, []
        return True, [default_model]

    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.2)
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        models: list[str] = []
        for item in data.get("models", []):
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("model") or "").strip()
                if name and name not in models:
                    models.append(name)
        return True, models or [default_model]
    except Exception:
        return False, []


def _format_live_investigation_payload(
    bundle_dict: dict[str, Any],
    *,
    norm_stats: dict[str, Any] | None = None,
    detected_format: str | None = None,
    source_label: str | None = None,
) -> dict[str, Any]:
    """Build a unified UI-friendly live investigation response from a bundle dict."""
    timeline = bundle_dict.get("timeline", {})
    diag = bundle_dict.get("diagnosis", {})
    ver = bundle_dict.get("verification", {})
    ev_check = ver.get("evidence_check", {})
    contra_check = ver.get("contradiction_check", {})
    meta = diag.get("metadata") or {}
    cands = diag.get("candidate_causes") or []

    direct_ids = list(ev_check.get("direct_evidence_ids") or [])
    supporting_ids = list(diag.get("supporting_evidence_ids") or [])
    decision_status = bundle_dict.get("decision_status") or meta.get("decision_status")
    if decision_status is None:
        is_abstain_cause = diag.get("abstained") or diag.get("selected_root_cause") in {
            "insufficient_evidence",
            "unknown",
        }
        decision_status = "abstained_by_llm" if is_abstain_cause else "accepted_diagnosis"

    is_effectively_abstained = bool(
        diag.get("abstained")
        or diag.get("selected_root_cause") in {"insufficient_evidence", "unknown"}
    )

    events: list[dict[str, Any]] = []
    for entry in timeline.get("entries", []):
        e_meta = entry.get("metadata") or {}
        events.append(
            {
                "id": entry.get("id"),
                "timestamp": entry.get("normalized_timestamp_utc") or entry.get("timestamp"),
                "raw_timestamp": entry.get("raw_timestamp"),
                "seconds_from_start": entry.get("seconds_from_start", 0.0),
                "severity": (entry.get("severity") or "info").lower(),
                "event_type": entry.get("event_type", "log"),
                "service": entry.get("service", "service"),
                "source": entry.get("source"),
                "description": entry.get("description", ""),
                "repeat_count": int(e_meta.get("repeat_count", 1)),
                "template_id": e_meta.get("template_id"),
                "is_direct_evidence": entry.get("id") in direct_ids,
                "is_cited": entry.get("id") in supporting_ids,
            }
        )

    raw_stats = dict(norm_stats or {})
    ingestion_stats = {
        "raw_lines": int(raw_stats.get("raw_line_count", len(events))),
        "unique_templates": int(raw_stats.get("unique_templates", len(events))),
        "retained_events": int(raw_stats.get("final_event_count", len(events))),
        "dropped_info_repeats": int(raw_stats.get("dropped_info_repeats", 0)),
        "truncated": bool(raw_stats.get("truncated", False)),
        "detected_format": detected_format or raw_stats.get("detected_format") or "generic",
    }

    llm_raw_hypothesis: dict[str, Any] | None = None
    if bundle_dict.get("system_config") != "baseline_a_rule_based":
        llm_raw_hypothesis = {
            "selected_root_cause": meta.get("pre_abstention_root_cause")
            or diag.get("selected_root_cause"),
            "supporting_evidence_ids": list(
                meta.get("pre_abstention_supporting_ids") or supporting_ids
            ),
            "rationale": (
                cands[0].get("rationale")
                if cands and isinstance(cands[0], dict)
                else diag.get("explanation")
            ),
            "overridden_by_verifier": decision_status == "abstained_by_verifier",
        }

    verdict = {
        "run_id": bundle_dict.get("run_id"),
        "incident_id": bundle_dict.get("incident_id"),
        "created_at": bundle_dict.get("created_at"),
        "system_config": bundle_dict.get("system_config"),
        "model_name": bundle_dict.get("model_name"),
        "decision_status": decision_status,
        "selected_root_cause": diag.get("selected_root_cause"),
        "abstained": is_effectively_abstained,
        "overall_support_score": float(ver.get("overall_support_score", 0.0)),
        "support_threshold": AbstentionPolicy().min_support_score,
        "verification_passed": bool(ver.get("verification_passed", False)),
        "direct_evidence_ids": direct_ids,
        "supporting_evidence_ids": supporting_ids,
        "verifier_flags": list(ver.get("summary_flags") or []),
        "detected_contradictions": list(contra_check.get("detected_contradiction_ids") or []),
        "recommended_next_steps": list(diag.get("suggested_next_steps") or []),
        "abstention_reasons": list(bundle_dict.get("abstention_reasons") or []),
        "incident_summary": diag.get("incident_summary", ""),
        "explanation": diag.get("explanation", ""),
        "uncertainty": diag.get("uncertainty", ""),
        "verification_notes": list(ver.get("verification_notes") or []),
        "llm_raw_hypothesis": llm_raw_hypothesis,
        "processing_time_ms": float(diag.get("processing_time_ms", 0.0)),
    }

    return {
        "incident_id": bundle_dict.get("incident_id"),
        "source_label": source_label or bundle_dict.get("incident_id"),
        "ingestion_stats": ingestion_stats,
        "events": events,
        "verdict": verdict,
        "bundle": bundle_dict,
    }


def _persist_ingested_incident(
    db: CausoraDatabase,
    *,
    incident: IncidentInput,
    source_type: str,
    external_ref: str,
    connector_metadata: dict[str, Any],
    norm_stats: NormalizationStats,
) -> dict[str, Any]:
    """Save a live-ingested IncidentInput to SQLite and return standard API envelope."""
    saved_meta = db.save_incident(
        incident,
        source_type=source_type,
        external_ref=external_ref,
        connector_metadata=connector_metadata,
    )
    return {
        "status": "saved",
        "source_type": source_type,
        "external_ref": external_ref,
        "saved_record": saved_meta,
        "incident": incident.model_dump(mode="json"),
        "normalization_stats": norm_stats.model_dump(mode="json"),
    }


def create_app(
    *,
    db_path: Path | str | None = None,
    llm_client: Any | None = None,
    synthetic_dir: Path | str | None = None,
    results_dir: Path | str | None = None,
    settings: CausoraSettings | None = None,
    github_client: GitHubActionsClient | None = None,
    docker_client: DockerLogsClient | None = None,
) -> FastAPI:
    """Create and configure the Causora FastAPI application."""
    configure_logging()
    app = FastAPI(
        title="Causora API",
        description="Evidence-Grounded AI Root Cause Analysis & Reliability Evaluation Backend",
        version=API_VERSION,
    )
    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

    active_settings = settings or get_settings()
    resolved_db_path = db_path if db_path is not None else active_settings.causora_db_path
    db = CausoraDatabase(db_path=resolved_db_path)
    syn_dir = Path(synthetic_dir) if synthetic_dir is not None else DEFAULT_SYNTHETIC_DIR
    res_dir = Path(results_dir) if results_dir is not None else Path("experiments") / "results"
    synthetic_incidents, synthetic_gts = _load_synthetic_catalog(syn_dir)

    gh_connector = github_client or GitHubActionsClient(
        token=active_settings.cleaned_github_token,
        base_url=active_settings.github_api_base_url,
    )
    dk_connector = docker_client or DockerLogsClient()

    def _resolve_incident_with_record(
        incident_id: str,
    ) -> tuple[IncidentInput, str, str | None, dict[str, Any]]:
        uploaded_rec = db.get_incident_record(incident_id)
        if uploaded_rec is not None:
            return (
                uploaded_rec["incident"],
                uploaded_rec["source_type"],
                uploaded_rec.get("external_ref"),
                uploaded_rec.get("connector_metadata", {}),
            )
        syn = synthetic_incidents.get(incident_id)
        if syn is not None:
            return syn, "synthetic", None, {}
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")

    def _resolve_incident(incident_id: str) -> tuple[IncidentInput, bool]:
        inc, src_type, _, _ = _resolve_incident_with_record(incident_id)
        return inc, src_type == "synthetic"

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
        incident, src_type, ext_ref, conn_meta = _resolve_incident_with_record(incident_id)
        return {
            "source_type": src_type,
            "external_ref": ext_ref,
            "connector_metadata": conn_meta,
            "incident": incident.model_dump(mode="json"),
        }

    @app.get("/connectors/github/runs")
    def list_github_runs(
        owner: str = Query(..., min_length=1),
        repo: str = Query(..., min_length=1),
        status: str = Query("failure"),
        limit: int = Query(10, ge=1, le=50),
    ) -> dict[str, Any]:
        try:
            runs = gh_connector.list_workflow_runs(
                owner.strip(),
                repo.strip(),
                status=status.strip() or None,
                limit=limit,
            )
        except ConnectorError as exc:
            raise _connector_error_to_http(exc) from exc
        return {
            "owner": owner.strip(),
            "repo": repo.strip(),
            "count": len(runs),
            "runs": [r.model_dump(mode="json") for r in runs],
        }

    @app.post("/connectors/github/ingest")
    def ingest_github_run(req: GitHubIngestRequest) -> dict[str, Any]:
        try:
            res = gh_connector.ingest_failed_run(
                req.owner.strip(),
                req.repo.strip(),
                req.run_id,
                job_id=req.job_id,
                max_events=req.max_events,
                incident_id=req.incident_id,
            )
        except ConnectorError as exc:
            raise _connector_error_to_http(exc) from exc
        return _persist_ingested_incident(
            db,
            incident=res.normalization.incident,
            source_type="github_actions",
            external_ref=res.external_ref,
            connector_metadata=res.connector_metadata,
            norm_stats=res.normalization.stats,
        )

    @app.get("/connectors/docker/containers")
    def list_docker_containers(all_containers: bool = Query(True)) -> dict[str, Any]:
        try:
            containers = dk_connector.list_containers(all_containers=all_containers)
        except ConnectorError as exc:
            raise _connector_error_to_http(exc) from exc
        return {
            "count": len(containers),
            "containers": [c.model_dump(mode="json") for c in containers],
        }

    @app.post("/connectors/docker/ingest")
    def ingest_docker_container(req: DockerIngestRequest) -> dict[str, Any]:
        try:
            res = dk_connector.ingest_container_logs(
                req.container_id.strip(),
                tail=req.tail,
                since_seconds=req.since_seconds,
                max_events=req.max_events,
                incident_id=req.incident_id,
            )
        except ConnectorError as exc:
            raise _connector_error_to_http(exc) from exc
        return _persist_ingested_incident(
            db,
            incident=res.normalization.incident,
            source_type="docker",
            external_ref=res.external_ref,
            connector_metadata=res.connector_metadata,
            norm_stats=res.normalization.stats,
        )

    @app.post("/connectors/loghub/ingest")
    async def ingest_loghub_file(
        file: UploadFile = File(...),
        log_format: LoghubFormatChoice = Form("auto"),
        incident_id: str | None = Form(None),
        title: str | None = Form(None),
        max_events: int = Form(DEFAULT_WINDOW_EVENTS, ge=1, le=80),
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        filename = file.filename or "raw.log"
        try:
            res = ingest_raw_log_bytes(
                raw_bytes,
                filename=filename,
                incident_id=incident_id.strip() if incident_id and incident_id.strip() else None,
                title=title.strip() if title and title.strip() else None,
                log_format=log_format,
                max_events=max_events,
            )
        except ConnectorError as exc:
            raise _connector_error_to_http(exc) from exc
        return _persist_ingested_incident(
            db,
            incident=res.normalization.incident,
            source_type="loghub",
            external_ref=res.external_ref,
            connector_metadata=res.connector_metadata,
            norm_stats=res.normalization.stats,
        )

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

        resolved_model = (
            req.model_name.strip()
            if req.model_name and req.model_name.strip()
            else active_settings.ollama_model
        )
        try:
            bundle = _execute_pipeline_for_incident(
                target_incident,
                system_config=req.system_config,
                model_name=resolved_model,
                top_k=req.top_k,
                perturbation_condition_label=cond_label,
                perturbation_metadata=pert_meta,
                llm_client=llm_client,
                ollama_host=active_settings.ollama_base_url,
                ollama_timeout_seconds=active_settings.ollama_timeout_seconds,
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
                ollama_host=active_settings.ollama_base_url,
                ollama_timeout_seconds=active_settings.ollama_timeout_seconds,
            )
            perturbed_run = _execute_pipeline_for_incident(
                view_perturbed.incident,
                system_config=req.system_config,
                model_name=req.model_name,
                top_k=req.top_k,
                perturbation_condition_label=req.condition.value,
                perturbation_metadata=view_perturbed.metadata,
                llm_client=llm_client,
                ollama_host=active_settings.ollama_base_url,
                ollama_timeout_seconds=active_settings.ollama_timeout_seconds,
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

    @app.get("/", include_in_schema=False)
    def serve_workbench() -> HTMLResponse:
        index_path = UI_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Web workbench index.html not found.")
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/system/status")
    def api_system_status() -> dict[str, Any]:
        reachable, models = _probe_ollama_status(
            active_settings.ollama_base_url,
            active_settings.ollama_model,
            llm_client=llm_client,
        )
        stats = db.get_overview_stats()
        return {
            "ollama_reachable": reachable,
            "available_models": models,
            "default_model": active_settings.ollama_model,
            "api_version": API_VERSION,
            "db_run_count": stats["total_investigations"],
        }

    @app.post("/api/live/investigate")
    async def api_live_investigate(request: Request) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        raw_bytes: bytes = b""
        filename = "live_input.log"
        source_label: str | None = None
        log_format: str = "auto"
        max_events: int = DEFAULT_WINDOW_EVENTS
        pipeline: SystemConfigChoice = SYSTEM_D_CONFIG_NAME
        model: str | None = None

        allowed_formats = {"auto", "hdfs", "generic", "github_actions", "openstack", "linux"}
        allowed_pipelines = {
            "baseline_a_rule_based",
            "baseline_b_llm",
            "system_c_llm_verified",
            "system_d_llm_verified_abstain",
        }

        if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            upload = form.get("file")
            text_val = str(form.get("log_text") or "")
            source_label = str(form.get("source_label") or "").strip() or None
            log_format = str(form.get("log_format") or "auto").strip().lower()
            try:
                max_events = int(str(form.get("max_events") or DEFAULT_WINDOW_EVENTS))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="max_events must be an integer.") from exc
            pipeline = str(form.get("pipeline") or SYSTEM_D_CONFIG_NAME).strip()  # type: ignore[assignment]
            model = str(form.get("model") or "").strip() or None

            if hasattr(upload, "read"):
                uploaded_bytes = await upload.read()
                if uploaded_bytes.strip():
                    raw_bytes = uploaded_bytes
                    if getattr(upload, "filename", None):
                        filename = str(upload.filename)
            if not raw_bytes.strip() and text_val.strip():
                raw_bytes = text_val.encode("utf-8")
                filename = f"{source_label}.log" if source_label else "pasted_logs.log"
        else:
            try:
                raw_json = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
            try:
                req_obj = LiveInvestigateRequest.model_validate(raw_json)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            source_label = req_obj.source_label.strip() if req_obj.source_label else None
            log_format = req_obj.log_format
            max_events = req_obj.max_events
            pipeline = req_obj.pipeline
            model = req_obj.model.strip() if req_obj.model else None
            if req_obj.log_text.strip():
                raw_bytes = req_obj.log_text.encode("utf-8")
                filename = f"{source_label}.log" if source_label else "pasted_logs.log"

        if log_format not in allowed_formats:
            raise HTTPException(status_code=422, detail=f"Unsupported log_format '{log_format}'.")
        if pipeline not in allowed_pipelines:
            raise HTTPException(status_code=422, detail=f"Unsupported pipeline '{pipeline}'.")
        if not 1 <= max_events <= 80:
            raise HTTPException(status_code=422, detail="max_events must be between 1 and 80.")
        if not raw_bytes.strip():
            raise HTTPException(
                status_code=400,
                detail="Provide non-empty log_text or upload a .log/.txt file.",
            )

        effective_fmt: LoghubFormatChoice = (
            "generic" if log_format == "github_actions" else log_format  # type: ignore[assignment]
        )
        try:
            norm_res = ingest_raw_log_bytes(
                raw_bytes,
                filename=filename,
                title=source_label or f"Live Investigation ({filename})",
                log_format=effective_fmt,
                max_events=max_events,
            )
        except ConnectorError as exc:
            raise _connector_error_to_http(exc) from exc

        reported_fmt = "github_actions" if log_format == "github_actions" else norm_res.detected_format
        conn_meta = dict(norm_res.connector_metadata)
        conn_meta["detected_format"] = reported_fmt
        if source_label:
            conn_meta["source_label"] = source_label

        db.save_incident(
            norm_res.normalization.incident,
            source_type="loghub",
            external_ref=norm_res.external_ref,
            connector_metadata=conn_meta,
        )

        resolved_model = model or active_settings.ollama_model
        try:
            bundle = _execute_pipeline_for_incident(
                norm_res.normalization.incident,
                system_config=pipeline,
                model_name=resolved_model,
                top_k=5,
                perturbation_condition_label="live",
                perturbation_metadata=None,
                llm_client=llm_client,
                ollama_host=active_settings.ollama_base_url,
                ollama_timeout_seconds=active_settings.ollama_timeout_seconds,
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
        bundle_dict = bundle.model_dump(mode="json")
        return _format_live_investigation_payload(
            bundle_dict,
            norm_stats=norm_res.normalization.stats.model_dump(mode="json"),
            detected_format=reported_fmt,
            source_label=source_label or filename,
        )

    @app.get("/api/runs")
    def api_list_runs(limit: int = Query(40, ge=1, le=200)) -> dict[str, Any]:
        runs = db.list_investigations(limit=limit)
        inc_labels = {
            item["incident_id"]: (
                (item.get("connector_metadata") or {}).get("source_label")
                or (item.get("connector_metadata") or {}).get("filename")
                or item["incident_id"]
            )
            for item in db.list_incidents()
        }
        for run in runs:
            run["source_label"] = inc_labels.get(run["incident_id"], run["incident_id"])
        return {"count": len(runs), "runs": runs}

    @app.get("/api/runs/{run_id}")
    def api_get_run(run_id: str) -> dict[str, Any]:
        bundle_dict = db.get_investigation(run_id)
        if bundle_dict is None:
            raise HTTPException(status_code=404, detail=f"Investigation '{run_id}' not found.")
        inc_id = bundle_dict.get("incident_id", "")
        inc_rec = db.get_incident_record(inc_id) if inc_id else None
        conn_meta = (inc_rec or {}).get("connector_metadata") or {}
        norm_stats = conn_meta.get("normalization")
        return _format_live_investigation_payload(
            bundle_dict,
            norm_stats=norm_stats,
            detected_format=conn_meta.get("detected_format"),
            source_label=conn_meta.get("source_label") or conn_meta.get("filename") or inc_id,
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
