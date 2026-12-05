"""Local-first SQLite repository using parameterized queries for Causora."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid

from src.ingestion.schemas import IncidentInput

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data") / "causora.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CausoraDatabase:
    """SQLite persistence manager storing uploaded incidents, runs, and evaluation summaries."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        resolved = db_path or os.getenv("CAUSORA_DB_PATH") or DEFAULT_DB_PATH
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            if str(self.db_path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate_incidents_v1_to_v2(self, conn: sqlite3.Connection) -> None:
        """Upgrade v1 incidents tables cleanly, rebuilding if a restrictive CHECK exists."""
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'incidents'"
        ).fetchone()
        table_sql = (row["sql"] or "") if row is not None else ""
        cols_info = conn.execute("PRAGMA table_info(incidents)").fetchall()
        existing_cols = {col["name"] for col in cols_info}

        has_check_constraint = "CHECK" in table_sql.upper()
        if has_check_constraint:
            conn.execute("ALTER TABLE incidents RENAME TO incidents_v1_backup;")
            conn.execute(
                """
                CREATE TABLE incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT,
                    description TEXT NOT NULL,
                    evidence_count INTEGER NOT NULL,
                    source_type TEXT NOT NULL,
                    external_ref TEXT,
                    connector_metadata_json TEXT NOT NULL DEFAULT '{}',
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            ext_expr = "external_ref" if "external_ref" in existing_cols else "NULL"
            meta_expr = (
                "connector_metadata_json"
                if "connector_metadata_json" in existing_cols
                else "'{}'"
            )
            conn.execute(
                f"""
                INSERT INTO incidents (
                    incident_id, title, description, evidence_count,
                    source_type, external_ref, connector_metadata_json,
                    payload_json, created_at
                )
                SELECT
                    incident_id, title, description, evidence_count,
                    source_type, {ext_expr}, {meta_expr},
                    payload_json, created_at
                FROM incidents_v1_backup;
                """
            )
            conn.execute("DROP TABLE incidents_v1_backup;")
        else:
            if "external_ref" not in existing_cols:
                conn.execute("ALTER TABLE incidents ADD COLUMN external_ref TEXT;")
            if "connector_metadata_json" not in existing_cols:
                conn.execute(
                    "ALTER TABLE incidents ADD COLUMN connector_metadata_json TEXT NOT NULL DEFAULT '{}';"
                )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_incidents_source_type
                ON incidents (source_type, created_at DESC);
            """
        )
        conn.execute("PRAGMA user_version = 2;")

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT,
                    description TEXT NOT NULL,
                    evidence_count INTEGER NOT NULL,
                    source_type TEXT NOT NULL,
                    external_ref TEXT,
                    connector_metadata_json TEXT NOT NULL DEFAULT '{}',
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS investigations (
                    run_id TEXT PRIMARY KEY,
                    incident_id TEXT NOT NULL,
                    perturbation_condition TEXT NOT NULL,
                    system_config TEXT NOT NULL,
                    model_name TEXT,
                    selected_root_cause TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    verification_passed INTEGER,
                    overall_support_score REAL,
                    unsupported_claim INTEGER NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    eval_id TEXT PRIMARY KEY,
                    run_name TEXT NOT NULL UNIQUE,
                    model_name TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_investigations_created_at
                    ON investigations (created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_investigations_incident_id
                    ON investigations (incident_id);
                """
            )
            self._migrate_incidents_v1_to_v2(conn)
        logger.info("sqlite_schema_initialized path=%s schema_version=2", self.db_path)

    def health_check(self) -> bool:
        """Verify database connectivity via a lightweight SELECT 1 query."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return row is not None and row["ok"] == 1

    def save_incident(
        self,
        incident: IncidentInput,
        *,
        source_type: str = "uploaded_json",
        external_ref: str | None = None,
        connector_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert or update an LLM-visible IncidentInput in SQLite using parameterized SQL."""
        now_iso = _utc_now_iso()
        payload_json = incident.model_dump_json()
        safe_connector_meta = connector_metadata or {}
        connector_metadata_json = json.dumps(safe_connector_meta)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (
                    incident_id, title, description, evidence_count,
                    source_type, external_ref, connector_metadata_json,
                    payload_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(incident_id) DO UPDATE SET
                    title = excluded.title,
                    description = excluded.description,
                    evidence_count = excluded.evidence_count,
                    source_type = excluded.source_type,
                    external_ref = excluded.external_ref,
                    connector_metadata_json = excluded.connector_metadata_json,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (
                    incident.incident_id,
                    incident.title,
                    incident.description,
                    len(incident.evidence),
                    source_type,
                    external_ref,
                    connector_metadata_json,
                    payload_json,
                    now_iso,
                ),
            )

        logger.info(
            "sqlite_incident_saved incident_id=%s source_type=%s external_ref=%s evidence=%d",
            incident.incident_id,
            source_type,
            external_ref,
            len(incident.evidence),
        )
        return {
            "incident_id": incident.incident_id,
            "title": incident.title,
            "description": incident.description,
            "evidence_count": len(incident.evidence),
            "services_involved": list(incident.services_involved),
            "source_type": source_type,
            "external_ref": external_ref,
            "connector_metadata": safe_connector_meta,
            "created_at": now_iso,
        }

    def list_incidents(self) -> list[dict[str, Any]]:
        """List stored incidents ordered by most recently uploaded/ingested."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT incident_id, title, description, evidence_count,
                       source_type, external_ref, connector_metadata_json,
                       payload_json, created_at
                FROM incidents
                ORDER BY created_at DESC, incident_id ASC
                """
            ).fetchall()

        items: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            raw_meta = row["connector_metadata_json"]
            connector_meta = json.loads(raw_meta) if raw_meta else {}
            items.append(
                {
                    "incident_id": row["incident_id"],
                    "title": row["title"],
                    "description": row["description"],
                    "evidence_count": row["evidence_count"],
                    "services_involved": payload.get("services_involved", []),
                    "source_type": row["source_type"],
                    "external_ref": row["external_ref"],
                    "connector_metadata": connector_meta,
                    "created_at": row["created_at"],
                }
            )
        return items

    def get_incident_record(self, incident_id: str) -> dict[str, Any] | None:
        """Fetch stored incident together with source_type and connector provenance."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT source_type, external_ref, connector_metadata_json,
                       payload_json, created_at
                FROM incidents
                WHERE incident_id = ?
                """,
                (incident_id,),
            ).fetchone()
        if row is None:
            return None
        raw_meta = row["connector_metadata_json"]
        return {
            "source_type": row["source_type"],
            "external_ref": row["external_ref"],
            "connector_metadata": json.loads(raw_meta) if raw_meta else {},
            "created_at": row["created_at"],
            "incident": IncidentInput.model_validate_json(row["payload_json"]),
        }

    def get_incident(self, incident_id: str) -> IncidentInput | None:
        """Fetch and validate an uploaded IncidentInput by incident_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
        if row is None:
            return None
        return IncidentInput.model_validate_json(row["payload_json"])

    def save_investigation(
        self,
        *,
        run_id: str | None = None,
        incident_id: str,
        perturbation_condition: str,
        system_config: str,
        model_name: str | None,
        selected_root_cause: str,
        abstained: bool,
        verification_passed: bool | None,
        overall_support_score: float | None,
        unsupported_claim: bool,
        processing_time_ms: float,
        report_payload: dict[str, Any],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a completed investigation bundle to SQLite."""
        resolved_run_id = run_id or f"RUN-{uuid.uuid4().hex[:12]}"
        resolved_created_at = created_at or _utc_now_iso()
        report_json = json.dumps(report_payload)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO investigations (
                    run_id, incident_id, perturbation_condition, system_config,
                    model_name, selected_root_cause, abstained, verification_passed,
                    overall_support_score, unsupported_claim, processing_time_ms,
                    report_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_run_id,
                    incident_id,
                    perturbation_condition,
                    system_config,
                    model_name,
                    selected_root_cause,
                    int(abstained),
                    None if verification_passed is None else int(verification_passed),
                    overall_support_score,
                    int(unsupported_claim),
                    float(processing_time_ms),
                    report_json,
                    resolved_created_at,
                ),
            )

        logger.info(
            "sqlite_investigation_saved run_id=%s incident_id=%s system=%s cause=%s abstained=%s",
            resolved_run_id,
            incident_id,
            system_config,
            selected_root_cause,
            abstained,
        )
        return {
            "run_id": resolved_run_id,
            "incident_id": incident_id,
            "perturbation_condition": perturbation_condition,
            "system_config": system_config,
            "model_name": model_name,
            "selected_root_cause": selected_root_cause,
            "abstained": abstained,
            "verification_passed": verification_passed,
            "overall_support_score": overall_support_score,
            "unsupported_claim": unsupported_claim,
            "processing_time_ms": float(processing_time_ms),
            "created_at": resolved_created_at,
        }

    def list_investigations(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent investigation run summaries without loading large full JSON blobs."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, incident_id, perturbation_condition, system_config,
                       model_name, selected_root_cause, abstained, verification_passed,
                       overall_support_score, unsupported_claim, processing_time_ms, created_at
                FROM investigations
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "run_id": row["run_id"],
                "incident_id": row["incident_id"],
                "perturbation_condition": row["perturbation_condition"],
                "system_config": row["system_config"],
                "model_name": row["model_name"],
                "selected_root_cause": row["selected_root_cause"],
                "abstained": bool(row["abstained"]),
                "verification_passed": (
                    None
                    if row["verification_passed"] is None
                    else bool(row["verification_passed"])
                ),
                "overall_support_score": row["overall_support_score"],
                "unsupported_claim": bool(row["unsupported_claim"]),
                "processing_time_ms": row["processing_time_ms"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_investigation(self, run_id: str) -> dict[str, Any] | None:
        """Fetch full persisted investigation report JSON by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM investigations WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["report_json"])

    def get_overview_stats(self) -> dict[str, Any]:
        """Compute aggregate KPI metrics across persisted investigation runs."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_investigations,
                    COUNT(DISTINCT incident_id) AS unique_incidents_investigated,
                    COALESCE(SUM(CASE WHEN abstained = 0 AND verification_passed = 1 THEN 1 ELSE 0 END), 0)
                        AS verified_supported_count,
                    COALESCE(SUM(CASE WHEN abstained = 0 AND unsupported_claim = 1 THEN 1 ELSE 0 END), 0)
                        AS unsupported_diagnosis_count,
                    COALESCE(SUM(CASE WHEN abstained = 1 THEN 1 ELSE 0 END), 0)
                        AS abstention_count,
                    COALESCE(AVG(processing_time_ms), 0.0) AS average_processing_time_ms
                FROM investigations
                """
            ).fetchone()

        return {
            "total_investigations": int(row["total_investigations"]),
            "unique_incidents_investigated": int(row["unique_incidents_investigated"]),
            "verified_supported_count": int(row["verified_supported_count"]),
            "unsupported_diagnosis_count": int(row["unsupported_diagnosis_count"]),
            "abstention_count": int(row["abstention_count"]),
            "average_processing_time_ms": round(float(row["average_processing_time_ms"]), 3),
        }

    def save_evaluation_run(
        self,
        *,
        run_name: str,
        model_name: str,
        dataset_version: str,
        seed: int,
        summary_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist or update a Phase 8 evaluation summary snapshot in SQLite."""
        eval_id = f"EVAL-{uuid.uuid4().hex[:10]}"
        now_iso = _utc_now_iso()
        summary_json = json.dumps(summary_payload)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    eval_id, run_name, model_name, dataset_version,
                    seed, summary_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_name) DO UPDATE SET
                    model_name = excluded.model_name,
                    dataset_version = excluded.dataset_version,
                    seed = excluded.seed,
                    summary_json = excluded.summary_json,
                    created_at = excluded.created_at
                """,
                (eval_id, run_name, model_name, dataset_version, int(seed), summary_json, now_iso),
            )

        return {
            "eval_id": eval_id,
            "run_name": run_name,
            "model_name": model_name,
            "dataset_version": dataset_version,
            "seed": seed,
            "created_at": now_iso,
        }

    def list_evaluation_runs(self) -> list[dict[str, Any]]:
        """List stored evaluation runs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT eval_id, run_name, model_name, dataset_version, seed, summary_json, created_at
                FROM evaluation_runs
                ORDER BY created_at DESC, rowid DESC
                """
            ).fetchall()

        return [
            {
                "eval_id": row["eval_id"],
                "run_name": row["run_name"],
                "model_name": row["model_name"],
                "dataset_version": row["dataset_version"],
                "seed": row["seed"],
                "summary": json.loads(row["summary_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_latest_evaluation_run(self) -> dict[str, Any] | None:
        """Fetch the most recent evaluation run stored in SQLite, if any."""
        runs = self.list_evaluation_runs()
        return runs[0] if runs else None
