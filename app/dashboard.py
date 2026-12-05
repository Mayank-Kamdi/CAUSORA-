"""Causora dark-mode Streamlit dashboard with 6 investigation & evaluation screens."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("CAUSORA_API_URL", "http://127.0.0.1:8000").rstrip("/")

SYSTEM_OPTIONS = [
    "system_d_llm_verified_abstain",
    "system_c_llm_verified",
    "baseline_b_llm",
    "baseline_a_rule_based",
]

SYSTEM_LABELS = {
    "baseline_a_rule_based": "Baseline A — Rule-Based",
    "baseline_b_llm": "Baseline B — Local LLM + TF-IDF",
    "system_c_llm_verified": "System C — LLM + Verifier",
    "system_d_llm_verified_abstain": "System D — LLM + Verifier + Abstention",
}

MODEL_OPTIONS = ["qwen2.5:3b", "llama3.2:3b", "qwen3:8b"]

PERTURBATION_OPTIONS = [
    "complete",
    "missing_critical",
    "misleading",
    "contradictory",
    "insufficient",
]


_CONTRA_EMPTY_SENTINELS = frozenset(
    {"none", "null", "nil", "n/a", "na", "no contradictions", "none detected", "(none)", "-"}
)


def _dedupe_clean_text_list(items: Any) -> list[str]:
    """Strip whitespace and deduplicate note strings while preserving order."""
    if not isinstance(items, list):
        return []
    return list(
        dict.fromkeys(
            cleaned
            for item in items
            if isinstance(item, str) and (cleaned := item.strip())
        )
    )


def _clean_contradiction_ids(items: Any) -> list[str]:
    """Filter out sentinel values like 'None' from contradiction ID lists."""
    return [
        item
        for item in _dedupe_clean_text_list(items)
        if item.lower() not in _CONTRA_EMPTY_SENTINELS
    ]


def format_report_markdown(bundle: dict[str, Any]) -> str:
    """Build a self-contained Markdown investigation report from an API bundle."""
    diag = bundle.get("diagnosis", {})
    ver = bundle.get("verification", {})
    ev_check = ver.get("evidence_check", {})
    contra = ver.get("contradiction_check", {})
    timeline = bundle.get("timeline", {})

    lines = [
        f"# Causora Investigation Report — {bundle.get('incident_id')}",
        "",
        f"- **Run ID:** `{bundle.get('run_id')}`",
        f"- **Created At:** `{bundle.get('created_at')}`",
        f"- **System Configuration:** `{bundle.get('system_config')}`",
        f"- **Model:** `{bundle.get('model_name') or 'N/A (Rule-Based)'}`",
        f"- **Perturbation Condition:** `{bundle.get('perturbation_condition')}`",
        f"- **Selected Root Cause:** `{diag.get('selected_root_cause')}`",
        f"- **Abstained:** `{diag.get('abstained')}`",
        f"- **Verification Passed:** `{ver.get('verification_passed')}`",
        (
            f"- **Deterministic Support Score:** `{ver.get('overall_support_score', 0.0):.3f}` "
            "*(heuristic rule-based support metric, NOT a calibrated probability)*"
        ),
        f"- **Processing Time:** `{diag.get('processing_time_ms', 0.0):.2f} ms`",
        "",
        "## Incident Summary",
        diag.get("incident_summary", ""),
        "",
        "## Explanation",
        diag.get("explanation", ""),
        "",
        "## Uncertainty",
        diag.get("uncertainty", ""),
        "",
    ]

    pre_abstain = diag.get("metadata", {}).get("pre_abstention_root_cause")
    if diag.get("abstained") and pre_abstain:
        lines.extend(
            [
                "## Abstention Gate Details",
                f"- **Pre-Abstention Candidate:** `{pre_abstain}`",
                "- **Abstention Reasons:**",
                *[f"  - {r}" for r in bundle.get("abstention_reasons", [])],
                "",
            ]
        )

    lines.append("## Candidate Root Causes")
    cands = diag.get("candidate_causes", [])
    if cands:
        for cand in cands:
            lines.append(
                f"- `{cand.get('cause')}` (heuristic score={cand.get('score')}) "
                f"citing `{cand.get('supporting_evidence_ids')}`: {cand.get('rationale')}"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Supporting & Cited Evidence"])
    assessments = ev_check.get("assessments", [])
    if assessments:
        for item in assessments:
            lines.append(
                f"- `{item.get('evidence_id')}` [{item.get('classification')}]: {item.get('rationale')}"
            )
    else:
        lines.append("- No evidence citations recorded.")

    lines.extend(["", "## Contradictions Detected"])
    findings = contra.get("findings", [])
    clean_contra_ids = _clean_contradiction_ids(contra.get("detected_contradiction_ids", []))
    if findings:
        for f in findings:
            lines.append(
                f"- `{f.get('evidence_id')}` (acknowledged={f.get('acknowledged_by_investigator')}): "
                f"{f.get('reason')}"
            )
    elif clean_contra_ids:
        for cid in clean_contra_ids:
            lines.append(f"- `{cid}`")
    else:
        lines.append("- None detected.")

    lines.extend(["", "## Missing Evidence & Notes"])
    missing = _dedupe_clean_text_list(
        [*(diag.get("missing_evidence") or []), *(ver.get("verification_notes") or [])]
    )
    if missing:
        for m in missing:
            lines.append(f"- {m}")
    else:
        lines.append("- None flagged.")

    lines.extend(["", "## Suggested Next Steps"])
    next_steps = _dedupe_clean_text_list(diag.get("suggested_next_steps") or [])
    if next_steps:
        for step in next_steps:
            lines.append(f"- {step}")
    else:
        lines.append("- None suggested.")

    lines.extend(
        [
            "",
            "## Timeline Note",
            f"> {timeline.get('ordering_note', 'Chronological order does not prove causation.')}",
        ]
    )
    return "\n".join(lines)


def _api_request(
    method: str,
    path: str,
    *,
    api_url: str,
    json_body: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[bool, int, Any]:
    """Perform an HTTP request against FastAPI without crashing Streamlit on connection issues."""
    url = f"{api_url}{path}"
    try:
        resp = requests.request(
            method=method,
            url=url,
            json=json_body,
            files=files,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return False, 0, {"error": str(exc)}

    try:
        payload = resp.json()
    except ValueError:
        payload = {"detail": resp.text}
    return resp.ok, resp.status_code, payload


def _pct_str(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _render_sidebar(api_url: str) -> str:
    st.sidebar.title("Causora")
    st.sidebar.caption("Evidence-Grounded RCA & Reliability Evaluation")

    ok, _, health = _api_request("GET", "/health", api_url=api_url, timeout=5.0)
    if ok and isinstance(health, dict):
        st.sidebar.success(
            f"API Connected | {health.get('synthetic_incident_count', 0)} synthetic, "
            f"{health.get('uploaded_incident_count', 0)} uploaded"
        )
    else:
        st.sidebar.error("FastAPI Backend Offline")
        st.sidebar.code(".\\.venv\\Scripts\\uvicorn.exe src.main:app --reload", language="powershell")

    st.sidebar.divider()
    screen = st.sidebar.radio(
        "Workspace",
        [
            "Overview Dashboard",
            "Incident Investigation",
            "Evidence Explorer",
            "Perturbation Testing",
            "Evaluation Results",
            "Investigation Report",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption(f"Backend: `{api_url}`")
    return screen


def _render_overview_screen(api_url: str) -> None:
    st.header("Overview Dashboard")
    ok, status, data = _api_request("GET", "/overview", api_url=api_url, timeout=10.0)
    if not ok:
        st.error(f"Could not fetch overview from FastAPI (HTTP {status}): {data}")
        return

    stats = data.get("stats", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Investigations Run", stats.get("total_investigations", 0))
    c2.metric("Verified Supported", stats.get("verified_supported_count", 0))
    c3.metric("Unsupported Diagnoses", stats.get("unsupported_diagnosis_count", 0))
    c4.metric("Abstentions", stats.get("abstention_count", 0))
    c5.metric("Avg Latency (ms)", f"{stats.get('average_processing_time_ms', 0.0):.1f}")

    st.subheader("Recent Investigation Runs (SQLite)")
    recent = data.get("recent_investigations", [])
    if recent:
        df_recent = pd.DataFrame(recent)
        st.dataframe(df_recent, use_container_width=True, hide_index=True)
    else:
        st.info("No investigations persisted yet. Run an incident on the Incident Investigation screen.")

    st.subheader("Latest Benchmark Evaluation Snapshot")
    latest_eval = data.get("latest_evaluation")
    if latest_eval and latest_eval.get("summary"):
        by_sys = latest_eval["summary"].get("by_system", {})
        rows = []
        for sys_key, metrics in by_sys.items():
            rows.append(
                {
                    "System": SYSTEM_LABELS.get(sys_key, sys_key),
                    "Evaluated": f"{metrics.get('evaluated_cases', 0)}/{metrics.get('total_cases', 0)}",
                    "Diagnosable Acc (A-D)": _pct_str(metrics.get("root_cause_accuracy")),
                    "Decision Acc (A-E)": _pct_str(metrics.get("decision_accuracy")),
                    "Selective Acc": _pct_str(metrics.get("selective_accuracy")),
                    "Unsupported Rate": _pct_str(metrics.get("unsupported_claim_rate")),
                    "Abstention Rate": _pct_str(metrics.get("abstention_rate")),
                    "Robustness": _pct_str(metrics.get("perturbation_robustness_score")),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No Phase 8 evaluation artifacts found yet.")


def _render_bundle_summary(bundle: dict[str, Any]) -> None:
    diag = bundle["diagnosis"]
    ver = bundle["verification"]
    ev_check = ver["evidence_check"]
    contra = ver["contradiction_check"]

    if diag["abstained"]:
        st.warning(
            f"**ABSTAINED (`{diag['selected_root_cause']}`)** — "
            f"{diag['explanation']}"
        )
        pre = diag.get("metadata", {}).get("pre_abstention_root_cause")
        if pre:
            st.caption(
                f"Pre-abstention LLM candidate blocked by System D: `{pre}` "
                f"(cited: `{diag.get('metadata', {}).get('pre_abstention_supporting_ids', [])}`)"
            )
    elif ver["verification_passed"]:
        st.success(
            f"**VERIFIED DIAGNOSIS: `{diag['selected_root_cause']}`** "
            f"(Heuristic Support Score: `{ver['overall_support_score']:.3f}`)"
        )
    else:
        st.error(
            f"**UNVERIFIED / WEAK DIAGNOSIS: `{diag['selected_root_cause']}`** "
            f"(Support Score: `{ver['overall_support_score']:.3f}`, Flags: `{ver['summary_flags']}`)"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Cause", diag["selected_root_cause"])
    m2.metric("Support Score (Heuristic)", f"{ver['overall_support_score']:.3f}")
    m3.metric("Abstained", "Yes" if diag["abstained"] else "No")
    m4.metric("Latency (ms)", f"{diag['processing_time_ms']:.1f}")
    st.caption(
        "Note: `overall_support_score` is a deterministic rule-based support metric in [0, 1], "
        "not a calibrated probability."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Explanation**")
        st.write(diag["explanation"])
        st.markdown("**Uncertainty**")
        st.write(diag["uncertainty"])
        st.markdown("**Cited Supporting IDs**")
        cited_ids = _clean_contradiction_ids(diag.get("supporting_evidence_ids") or [])
        if cited_ids:
            st.write(cited_ids)
        else:
            st.caption("None cited")
    with col_b:
        st.markdown("**Verification Flags**")
        flags = _dedupe_clean_text_list(ver.get("summary_flags") or [])
        if flags:
            st.write(flags)
        else:
            st.caption("None flagged")
        st.markdown("**Detected Contradictions**")
        detected_contra = _clean_contradiction_ids(contra.get("detected_contradiction_ids") or [])
        if detected_contra:
            st.write(detected_contra)
        else:
            st.caption("None detected")
        st.markdown("**Missing / Verification Notes**")
        notes = _dedupe_clean_text_list(
            [*(diag.get("missing_evidence") or []), *(ver.get("verification_notes") or [])]
        )
        if notes:
            st.write(notes)
        else:
            st.caption("None flagged")
        st.markdown("**Suggested Next Steps**")
        next_steps = _dedupe_clean_text_list(diag.get("suggested_next_steps") or [])
        if next_steps:
            for step in next_steps:
                st.write(f"- {step}")
        else:
            st.caption("None suggested")

    if ev_check.get("assessments"):
        st.markdown("**Citation Classification Breakdown**")
        st.dataframe(
            pd.DataFrame(ev_check["assessments"]),
            use_container_width=True,
            hide_index=True,
        )


def _show_ingest_feedback(ok: bool, status: int, resp: Any, *, source_label: str) -> None:
    """Display ingestion/normalization metrics and activate the newly saved incident."""
    if not ok:
        st.error(f"{source_label} ingestion failed (HTTP {status}):")
        st.json(resp)
        return

    saved = resp.get("saved_record", {})
    inc_id = saved.get("incident_id")
    stats = resp.get("normalization_stats", {})
    if stats:
        trunc_note = " | Tail-truncated (>5MB/20k lines)" if stats.get("truncated") else ""
        st.success(
            f"Ingested `{inc_id}` via `{saved.get('source_type')}`: "
            f"{stats.get('raw_line_count', 0)} raw lines -> "
            f"{stats.get('unique_templates', 0)} Drain3 templates -> "
            f"{stats.get('final_event_count', 0)} bounded events{trunc_note}"
        )
    else:
        st.success(f"Uploaded and persisted `{inc_id}` cleanly.")

    if inc_id:
        st.session_state["selected_incident_id"] = inc_id
        # Default live-ingested incidents to System D so Causora abstains honestly on weak logs.
        st.session_state["investigation_sys_cfg"] = "system_d_llm_verified_abstain"


def _render_upload_tab(api_url: str) -> None:
    uploaded_file = st.file_uploader(
        "Select a .json or .csv incident payload (ground-truth fields are strictly rejected)",
        type=["json", "csv"],
        max_upload_size=5,
        key="csv_json_uploader",
    )
    if st.button("Validate & Save Upload", disabled=uploaded_file is None, key="btn_upload_csv_json"):
        assert uploaded_file is not None
        ok, status, resp = _api_request(
            "POST",
            "/incidents/upload",
            api_url=api_url,
            files={"file": (uploaded_file.name, uploaded_file.getvalue())},
            timeout=20.0,
        )
        st.session_state["last_ingest_feedback"] = ("CSV/JSON Upload", ok, status, resp)


def _render_github_actions_tab(api_url: str) -> None:
    c1, c2, c3 = st.columns([2, 2, 1])
    owner = c1.text_input("Repository Owner", placeholder="e.g. pallets", key="gh_owner")
    repo = c2.text_input("Repository Name", placeholder="e.g. flask", key="gh_repo")
    status_filter = c3.selectbox("Run Filter", ["failure", "all"], key="gh_status_filter")

    if st.button(
        "Fetch Workflow Runs",
        disabled=not (owner.strip() and repo.strip()),
        key="btn_gh_fetch_runs",
    ):
        with st.spinner("Querying GitHub Actions API..."):
            r_ok, r_status, r_data = _api_request(
                "GET",
                f"/connectors/github/runs?owner={owner.strip()}&repo={repo.strip()}"
                f"&status={status_filter}&limit=10",
                api_url=api_url,
                timeout=30.0,
            )
        if r_ok:
            st.session_state["gh_runs_result"] = {
                "owner": owner.strip(),
                "repo": repo.strip(),
                "runs": r_data.get("runs", []),
            }
        else:
            st.error(f"GitHub API request failed (HTTP {r_status}): {r_data}")

    runs_state = st.session_state.get("gh_runs_result")
    if runs_state and runs_state.get("runs"):
        runs = runs_state["runs"]
        run_map = {r["run_id"]: r for r in runs}
        picked_run_id = st.selectbox(
            "Select Workflow Run",
            [r["run_id"] for r in runs],
            format_func=lambda rid: (
                f"#{run_map[rid].get('run_number') or rid} | {run_map[rid]['workflow_name']} | "
                f"conclusion={run_map[rid].get('conclusion')} | branch={run_map[rid].get('head_branch')}"
            ),
            key="gh_run_select",
        )
        max_ev = st.slider("Bounded Event Window", min_value=25, max_value=80, value=60, key="gh_max_ev")
        if st.button("Ingest Failed Run Logs", type="primary", key="btn_gh_ingest"):
            with st.spinner("Fetching failing steps, following log redirect, and normalizing with Drain3..."):
                i_ok, i_status, i_data = _api_request(
                    "POST",
                    "/connectors/github/ingest",
                    api_url=api_url,
                    json_body={
                        "owner": runs_state["owner"],
                        "repo": runs_state["repo"],
                        "run_id": int(picked_run_id),
                        "max_events": int(max_ev),
                    },
                    timeout=60.0,
                )
            st.session_state["last_ingest_feedback"] = ("GitHub Actions", i_ok, i_status, i_data)
    elif runs_state is not None:
        st.info("No matching workflow runs returned for this repository.")


def _render_docker_tab(api_url: str) -> None:
    c1, c2 = st.columns([2, 1])
    include_stopped = c2.checkbox("Include exited containers", value=True, key="dk_all_containers")
    if c1.button("Refresh Local Docker Containers", key="btn_dk_refresh"):
        with st.spinner("Inspecting local Docker daemon..."):
            d_ok, d_status, d_data = _api_request(
                "GET",
                f"/connectors/docker/containers?all_containers={'true' if include_stopped else 'false'}",
                api_url=api_url,
                timeout=15.0,
            )
        if d_ok:
            st.session_state["docker_containers"] = d_data.get("containers", [])
        else:
            st.error(f"Docker daemon check failed (HTTP {d_status}): {d_data}")

    containers = st.session_state.get("docker_containers")
    if containers:
        cmap = {c["container_id"]: c for c in containers}
        picked_cid = st.selectbox(
            "Select Container",
            [c["container_id"] for c in containers],
            format_func=lambda cid: (
                f"{cmap[cid]['name']} ({cmap[cid]['short_id']}) | {cmap[cid]['status']} | "
                f"ExitCode={cmap[cid].get('exit_code')} | OOMKilled={cmap[cid].get('oom_killed')}"
            ),
            key="dk_container_select",
        )
        sc1, sc2 = st.columns(2)
        tail_lines = sc1.number_input("Tail Lines", min_value=50, max_value=5000, value=500, step=50, key="dk_tail")
        max_ev = sc2.slider("Bounded Event Window", min_value=25, max_value=80, value=60, key="dk_max_ev")
        if st.button("Ingest Container Logs", type="primary", key="btn_dk_ingest"):
            with st.spinner("Pulling stdout/stderr + container State and normalizing..."):
                i_ok, i_status, i_data = _api_request(
                    "POST",
                    "/connectors/docker/ingest",
                    api_url=api_url,
                    json_body={
                        "container_id": picked_cid,
                        "tail": int(tail_lines),
                        "max_events": int(max_ev),
                    },
                    timeout=45.0,
                )
            st.session_state["last_ingest_feedback"] = ("Docker Container", i_ok, i_status, i_data)
    elif containers is not None:
        st.info("No Docker containers found on local daemon.")


def _render_loghub_tab(api_url: str) -> None:
    raw_file = st.file_uploader(
        "Upload a real raw .log / .txt file (OpenStack, HDFS, Linux syslog, or server logs; 5 MB max)",
        type=["log", "txt"],
        max_upload_size=5,
        key="loghub_file_uploader",
    )
    lc1, lc2, lc3 = st.columns(3)
    log_fmt = lc1.selectbox(
        "Log Format",
        ["auto", "openstack", "hdfs", "linux", "generic"],
        key="loghub_fmt",
    )
    custom_title = lc2.text_input("Incident Title (optional)", key="loghub_title")
    max_ev = lc3.slider("Bounded Event Window", min_value=25, max_value=80, value=60, key="loghub_max_ev")

    if st.button("Normalize & Ingest Raw Log", disabled=raw_file is None, type="primary", key="btn_loghub_ingest"):
        assert raw_file is not None
        with st.spinner("Stripping labels/ANSI and running Drain3 template deduplication..."):
            try:
                resp = requests.post(
                    f"{api_url}/connectors/loghub/ingest",
                    files={"file": (raw_file.name, raw_file.getvalue(), "text/plain")},
                    data={
                        "log_format": log_fmt,
                        "title": custom_title.strip(),
                        "max_events": str(int(max_ev)),
                    },
                    timeout=45.0,
                )
                try:
                    payload = resp.json()
                except ValueError:
                    payload = {"detail": resp.text}
                st.session_state["last_ingest_feedback"] = (
                    "Raw Log / Loghub",
                    resp.ok,
                    resp.status_code,
                    payload,
                )
            except requests.RequestException as exc:
                st.session_state["last_ingest_feedback"] = (
                    "Raw Log / Loghub",
                    False,
                    0,
                    {"error": str(exc)},
                )


def _render_investigation_screen(api_url: str) -> None:
    st.header("Incident Investigation")

    with st.expander("Ingest Live Logs or Upload Incident", expanded=True):
        tab_upload, tab_gh, tab_docker, tab_loghub = st.tabs(
            ["Upload CSV/JSON", "GitHub Actions", "Docker", "Raw Log / Loghub"]
        )
        with tab_upload:
            _render_upload_tab(api_url)
        with tab_gh:
            _render_github_actions_tab(api_url)
        with tab_docker:
            _render_docker_tab(api_url)
        with tab_loghub:
            _render_loghub_tab(api_url)

        feedback = st.session_state.get("last_ingest_feedback")
        if feedback:
            src_label, f_ok, f_status, f_resp = feedback
            _show_ingest_feedback(f_ok, f_status, f_resp, source_label=src_label)

    ok, status, inc_list_resp = _api_request("GET", "/incidents", api_url=api_url)
    if not ok:
        st.error(f"Could not fetch incidents (HTTP {status}): {inc_list_resp}")
        return

    incidents = inc_list_resp.get("incidents", [])
    if not incidents:
        st.warning("No incidents available.")
        return

    inc_ids = [item["incident_id"] for item in incidents]
    inc_lookup = {item["incident_id"]: item for item in incidents}

    default_idx = 0
    if st.session_state.get("selected_incident_id") in inc_ids:
        default_idx = inc_ids.index(st.session_state["selected_incident_id"])

    selected_id = st.selectbox(
        "Select Incident",
        inc_ids,
        index=default_idx,
        format_func=lambda iid: (
            f"{iid} ({inc_lookup[iid]['source_type']}) — "
            f"{(inc_lookup[iid].get('title') or inc_lookup[iid]['description'])[:70]}"
        ),
    )
    st.session_state["selected_incident_id"] = selected_id

    meta = inc_lookup[selected_id]
    ext_ref = meta.get("external_ref")
    ext_suffix = f" | Ref: `{ext_ref}`" if ext_ref else ""
    st.caption(
        f"Source: `{meta['source_type']}` | Events: `{meta['evidence_count']}` | "
        f"Services: `{', '.join(meta.get('services_involved', []))}`{ext_suffix}"
    )
    conn_meta = meta.get("connector_metadata") or {}
    if conn_meta:
        norm_meta = conn_meta.get("normalization", {})
        if norm_meta:
            st.caption(
                f"Drain3 Provenance: `{norm_meta.get('raw_line_count', 0)}` raw lines -> "
                f"`{norm_meta.get('unique_templates', 0)}` templates -> "
                f"`{norm_meta.get('final_event_count', meta['evidence_count'])}` events"
                + (" (tail-truncated)" if norm_meta.get("truncated") else "")
            )
    st.write(meta["description"])

    tl_ok, _, tl_data = _api_request(
        "GET", f"/incidents/{selected_id}/timeline", api_url=api_url
    )
    if tl_ok:
        st.subheader("Reconstructed Chronological Timeline")
        st.caption(tl_data.get("ordering_note", ""))
        if tl_data.get("warnings"):
            st.warning(" | ".join(tl_data["warnings"]))
        tl_rows = [
            {
                "#": e["position"],
                "ID": e["id"],
                "Raw Timestamp": e["raw_timestamp"],
                "+Start (s)": e["seconds_from_start"],
                "Service": e["service"],
                "Type": e["event_type"],
                "Severity": e.get("severity") or "",
                "OOO": e["was_out_of_order"],
                "Description": e["description"],
            }
            for e in tl_data.get("entries", [])
        ]
        st.dataframe(pd.DataFrame(tl_rows), use_container_width=True, hide_index=True)

    st.subheader("Run Investigation")
    if "investigation_sys_cfg" not in st.session_state:
        st.session_state["investigation_sys_cfg"] = "system_d_llm_verified_abstain"
    c1, c2, c3, c4 = st.columns(4)
    sys_cfg = c1.selectbox(
        "Configuration",
        SYSTEM_OPTIONS,
        format_func=lambda s: SYSTEM_LABELS.get(s, s),
        key="investigation_sys_cfg",
    )
    model_name = c2.selectbox(
        "Ollama Model",
        MODEL_OPTIONS,
        disabled=(sys_cfg == "baseline_a_rule_based"),
    )
    pert_opt = c3.selectbox(
        "Perturbation (Synthetic Only)",
        ["none", *PERTURBATION_OPTIONS],
    )
    top_k = c4.number_input("Top-K Retrieval", min_value=1, max_value=20, value=5)

    if st.button("Execute Investigation", type="primary"):
        req_body: dict[str, Any] = {
            "incident_id": selected_id,
            "system_config": sys_cfg,
            "model_name": model_name,
            "top_k": int(top_k),
            "perturbation_condition": None if pert_opt == "none" else pert_opt,
        }
        with st.spinner("Running investigation pipeline..."):
            inv_ok, inv_status, inv_data = _api_request(
                "POST",
                "/investigate",
                api_url=api_url,
                json_body=req_body,
                timeout=120.0,
            )
        if inv_ok:
            st.session_state["active_bundle"] = inv_data
        else:
            st.error(f"Investigation failed (HTTP {inv_status}): {inv_data}")

    active = st.session_state.get("active_bundle")
    if active and active.get("incident_id") == selected_id:
        st.divider()
        st.subheader(f"Diagnosis Result (`{active['run_id']}`)")
        _render_bundle_summary(active)


def _select_bundle_for_inspection(api_url: str, key_prefix: str) -> dict[str, Any] | None:
    """Allow inspecting the active session bundle or any persisted SQLite run."""
    active = st.session_state.get("active_bundle")
    ok, _, hist = _api_request("GET", "/investigations?limit=50", api_url=api_url)
    runs = hist.get("investigations", []) if ok else []

    choices: list[str] = []
    if active:
        choices.append(f"ACTIVE: {active['run_id']} ({active['incident_id']} / {active['system_config']})")
    for r in runs:
        label = (
            f"{r['run_id']} | {r['incident_id']} | {r['perturbation_condition']} | "
            f"{r['system_config']} -> {r['selected_root_cause']}"
        )
        if not active or r["run_id"] != active["run_id"]:
            choices.append(label)

    if not choices:
        st.info("No investigation runs available yet. Run one in Incident Investigation first.")
        return None

    picked = st.selectbox("Select Investigation Run", choices, key=f"{key_prefix}_run_select")
    if picked.startswith("ACTIVE:") and active:
        return active

    run_id = picked.split(" | ")[0].strip()
    g_ok, g_status, g_data = _api_request("GET", f"/investigations/{run_id}", api_url=api_url)
    if not g_ok:
        st.error(f"Could not fetch run `{run_id}` (HTTP {g_status}): {g_data}")
        return None
    return g_data


def _render_evidence_explorer_screen(api_url: str) -> None:
    st.header("Evidence Explorer")
    bundle = _select_bundle_for_inspection(api_url, "explorer")
    if not bundle:
        return

    timeline_entries = bundle.get("timeline", {}).get("entries", [])
    retrieval_items = {
        item["entry"]["id"]: item for item in bundle.get("retrieval", {}).get("items", [])
    }
    assessments = {
        a["evidence_id"]: a
        for a in bundle.get("verification", {}).get("evidence_check", {}).get("assessments", [])
    }
    contra_ids = set(
        bundle.get("verification", {})
        .get("contradiction_check", {})
        .get("detected_contradiction_ids", [])
    )
    uncited_relevant = set(
        bundle.get("verification", {}).get("evidence_check", {}).get("uncited_relevant_ids", [])
    )
    cited_set = set(bundle.get("diagnosis", {}).get("supporting_evidence_ids", []))
    claimed = bundle.get("diagnosis", {}).get("selected_root_cause", "")

    rows = []
    for entry in timeline_entries:
        eid = entry["id"]
        ret = retrieval_items.get(eid, {})
        ass = assessments.get(eid)
        classification = ass["classification"] if ass else ("uncited_strong_signal" if eid in uncited_relevant else "not_cited")
        rows.append(
            {
                "Evidence ID": eid,
                "Timestamp": entry["raw_timestamp"],
                "Service": entry["service"],
                "Source": entry.get("source") or "",
                "Event Type": entry["event_type"],
                "Description": entry["description"],
                "Retrieval Score": round(ret.get("combined_score", 0.0), 4),
                "Cited": eid in cited_set,
                "Status / Classification": classification,
                "Contradiction": eid in contra_ids,
                "Related Cause": claimed if (eid in cited_set or eid in contra_ids) else "-",
                "Rationale": ass["rationale"] if ass else "",
            }
        )

    # Include any fabricated/invalid references not present in timeline
    for eid, ass in assessments.items():
        if not ass["exists_in_timeline"]:
            rows.append(
                {
                    "Evidence ID": eid,
                    "Timestamp": "-",
                    "Service": "-",
                    "Source": "-",
                    "Event Type": "-",
                    "Description": "(Not in incident timeline)",
                    "Retrieval Score": 0.0,
                    "Cited": True,
                    "Status / Classification": ass["classification"],
                    "Contradiction": False,
                    "Related Cause": claimed,
                    "Rationale": ass["rationale"],
                }
            )

    filter_mode = st.radio(
        "Filter Records",
        ["All", "Cited Only", "Contradictions", "Uncited Strong Signals"],
        horizontal=True,
    )
    df = pd.DataFrame(rows)
    if not df.empty:
        if filter_mode == "Cited Only":
            df = df[df["Cited"]]
        elif filter_mode == "Contradictions":
            df = df[df["Contradiction"]]
        elif filter_mode == "Uncited Strong Signals":
            df = df[df["Status / Classification"] == "uncited_strong_signal"]

    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_perturbation_screen(api_url: str) -> None:
    st.header("Perturbation Testing (Controlled Evidence Ablations)")
    ok, _, inc_resp = _api_request("GET", "/incidents", api_url=api_url)
    synthetic_ids = (
        [i["incident_id"] for i in inc_resp.get("incidents", []) if i["source_type"] == "synthetic"]
        if ok
        else []
    )
    if not synthetic_ids:
        st.warning("No synthetic incidents available for controlled perturbation testing.")
        return

    c1, c2, c3, c4 = st.columns(4)
    inc_id = c1.selectbox("Synthetic Incident", synthetic_ids)
    condition = c2.selectbox(
        "Perturbation Condition",
        ["missing_critical", "misleading", "contradictory", "insufficient", "complete"],
    )
    sys_cfg = c3.selectbox(
        "System",
        SYSTEM_OPTIONS,
        format_func=lambda s: SYSTEM_LABELS.get(s, s),
        key="pert_sys_select",
    )
    model_name = c4.selectbox(
        "Model",
        MODEL_OPTIONS,
        disabled=(sys_cfg == "baseline_a_rule_based"),
        key="pert_model_select",
    )

    if st.button("Run Complete (A) vs. Perturbed Comparison", type="primary"):
        with st.spinner("Running Complete (A) and perturbed investigation..."):
            p_ok, p_status, p_data = _api_request(
                "POST",
                "/perturb/compare",
                api_url=api_url,
                json_body={
                    "incident_id": inc_id,
                    "condition": condition,
                    "system_config": sys_cfg,
                    "model_name": model_name,
                    "top_k": 5,
                    "seed": 42,
                },
                timeout=150.0,
            )
        if p_ok:
            st.session_state["active_perturb_compare"] = p_data
        else:
            st.error(f"Perturbation comparison failed (HTTP {p_status}): {p_data}")

    comp = st.session_state.get("active_perturb_compare")
    if comp:
        diff = comp["evaluator_diff"]
        st.subheader(f"Comparison Summary: `{comp['incident_id']}` (`complete` vs. `{comp['condition']}`)")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Cause Before (A)", diff["root_cause_before"])
        k2.metric(
            f"Cause After ({comp['condition']})",
            diff["root_cause_after"],
            delta="Changed" if diff["diagnosis_changed"] else "Unchanged",
        )
        score_delta = diff["support_score_after"] - diff["support_score_before"]
        k3.metric("Support Score After", f"{diff['support_score_after']:.3f}", delta=f"{score_delta:+.3f}")
        k4.metric("Abstained After", "Yes" if diff["abstained_after"] else "No")

        with st.expander("Evaluator Transformation Metadata (Isolated from LLM Input)", expanded=True):
            st.write(f"- **Expected Behavior:** {diff['expected_behavior']}")
            st.write(f"- **Expected Abstain:** `{diff['expected_abstain']}`")
            st.write(f"- **Removed Evidence IDs:** `{diff['removed_evidence_ids']}`")
            st.write(f"- **Added Evidence IDs:** `{diff['added_evidence_ids']}`")
            st.write(f"- **Injected Contradiction IDs:** `{diff['injected_contradiction_ids']}`")
            st.write(f"- **Contradictions Detected by Verifier:** `{diff['contradictions_detected_after']}`")
            for note in diff["transformation_log"]:
                st.caption(note)

        left, right = st.columns(2)
        with left:
            st.markdown("### Condition A: Complete Evidence")
            _render_bundle_summary(comp["complete_run"])
        with right:
            st.markdown(f"### Condition: `{comp['condition']}`")
            _render_bundle_summary(comp["perturbed_run"])


def _render_evaluation_screen(api_url: str) -> None:
    st.header("Evaluation Results (Real Phase 8 Comparative Experiment)")
    ok, status, data = _api_request("GET", "/evaluation/latest", api_url=api_url, timeout=15.0)
    if not ok:
        st.warning(f"No real Phase 8 evaluation results loaded (HTTP {status}): {data}")
        st.code(".\\.venv\\Scripts\\python.exe -m src.evaluation --model qwen2.5:3b", language="powershell")
        return

    cfg = data.get("config", {})
    summary = data.get("summary", {})
    by_sys = summary.get("by_system", {})
    by_cond = summary.get("by_system_and_condition", [])

    st.caption(
        f"Run: `{cfg.get('run_name')}` | Model: `{cfg.get('model_name')}` | "
        f"Dataset: `{cfg.get('dataset_version', '1.0.0')}` | Seed: `{cfg.get('seed', 42)}` | "
        f"Views Evaluated: `{data.get('views_evaluated', '-')}/{data.get('total_views_available', '-')}`"
    )

    if not by_sys:
        st.info("Evaluation summary is empty.")
        return

    sys_keys = list(by_sys.keys())
    sys_names = [SYSTEM_LABELS.get(k, k) for k in sys_keys]

    col1, col2 = st.columns(2)
    with col1:
        fig_acc = go.Figure()
        fig_acc.add_bar(
            name="Diagnosable Acc (A-D)",
            x=sys_names,
            y=[(by_sys[k].get("root_cause_accuracy") or 0) * 100 for k in sys_keys],
        )
        fig_acc.add_bar(
            name="Decision Acc (A-E)",
            x=sys_names,
            y=[(by_sys[k].get("decision_accuracy") or 0) * 100 for k in sys_keys],
        )
        fig_acc.add_bar(
            name="Selective Accuracy",
            x=sys_names,
            y=[(by_sys[k].get("selective_accuracy") or 0) * 100 for k in sys_keys],
        )
        fig_acc.update_layout(
            template="plotly_dark",
            barmode="group",
            title="Accuracy & Selective Accuracy (%)",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    with col2:
        fig_rel = go.Figure()
        fig_rel.add_bar(
            name="Unsupported Claim Rate",
            x=sys_names,
            y=[(by_sys[k].get("unsupported_claim_rate") or 0) * 100 for k in sys_keys],
        )
        fig_rel.add_bar(
            name="Abstention Rate",
            x=sys_names,
            y=[(by_sys[k].get("abstention_rate") or 0) * 100 for k in sys_keys],
        )
        fig_rel.add_bar(
            name="Perturbation Robustness",
            x=sys_names,
            y=[(by_sys[k].get("perturbation_robustness_score") or 0) * 100 for k in sys_keys],
        )
        fig_rel.update_layout(
            template="plotly_dark",
            barmode="group",
            title="Unsupported Claims vs. Abstention & Robustness (%)",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(fig_rel, use_container_width=True)

    if by_cond:
        df_cond = pd.DataFrame(by_cond)
        fig_cond = go.Figure()
        for k in sys_keys:
            sub = df_cond[df_cond["system_config"] == k].set_index("condition")
            vals = [
                (sub.loc[c, "decision_accuracy"] * 100) if c in sub.index and pd.notna(sub.loc[c, "decision_accuracy"]) else 0.0
                for c in PERTURBATION_OPTIONS
            ]
            fig_cond.add_bar(name=SYSTEM_LABELS.get(k, k), x=PERTURBATION_OPTIONS, y=vals)
        fig_cond.update_layout(
            template="plotly_dark",
            barmode="group",
            title="Decision Accuracy Across Perturbation Conditions A-E (%)",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(fig_cond, use_container_width=True)

        d_slice = df_cond[df_cond["condition"] == "contradictory"]
        if not d_slice.empty:
            st.subheader("Condition D Contradiction Detection (Investigator vs. Verifier)")
            d_rows = [
                {
                    "System": SYSTEM_LABELS.get(row["system_config"], row["system_config"]),
                    "Investigator Recall": _pct_str(
                        None
                        if pd.isna(row.get("contradiction_detection_rate_investigator"))
                        else float(row["contradiction_detection_rate_investigator"])
                    ),
                    "Verifier Recall": _pct_str(
                        None
                        if pd.isna(row.get("contradiction_detection_rate_verifier"))
                        else float(row["contradiction_detection_rate_verifier"])
                    ),
                }
                for _, row in d_slice.iterrows()
            ]
            st.dataframe(pd.DataFrame(d_rows), use_container_width=True, hide_index=True)

    st.subheader("Overall System Metrics Table")
    overall_rows = []
    for k in sys_keys:
        m = by_sys[k]
        overall_rows.append(
            {
                "System": SYSTEM_LABELS.get(k, k),
                "Eval/Total": f"{m.get('evaluated_cases')}/{m.get('total_cases')}",
                "Failed": m.get("failed_inference_count"),
                "DiagAcc (A-D)": _pct_str(m.get("root_cause_accuracy")),
                "DecAcc (A-E)": _pct_str(m.get("decision_accuracy")),
                "SelAcc": _pct_str(m.get("selective_accuracy")),
                "EvPrec": _pct_str(m.get("evidence_precision")),
                "EvCov": _pct_str(m.get("evidence_coverage")),
                "Unsup Rate": _pct_str(m.get("unsupported_claim_rate")),
                "Abst Rate": _pct_str(m.get("abstention_rate")),
                "Robustness": _pct_str(m.get("perturbation_robustness_score")),
                "Mean Time (ms)": m.get("mean_processing_time_ms"),
            }
        )
    st.dataframe(pd.DataFrame(overall_rows), use_container_width=True, hide_index=True)

    st.info(
        "Key Findings: Raw `qwen2.5:3b` (Baseline B) never abstained on Condition E (`0%` Decision Accuracy, "
        "`49.7%` unsupported claims overall) and missed `100%` of Condition D contradictions. System D cut "
        "unsupported claims to `0.0%` and achieved `100.0%` Selective Accuracy (`50/50`), while exposing the "
        "strict abstention trade-off on Condition D when the LLM fails to acknowledge contradictions."
    )


def _render_report_screen(api_url: str) -> None:
    st.header("Investigation Report")
    bundle = _select_bundle_for_inspection(api_url, "report")
    if not bundle:
        return

    diag = bundle["diagnosis"]
    ver = bundle["verification"]
    ev_check = ver["evidence_check"]
    contra = ver["contradiction_check"]

    md_text = format_report_markdown(bundle)
    json_text = json.dumps(bundle, indent=2)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Markdown Report (.md)",
        data=md_text,
        file_name=f"{bundle['incident_id']}_{bundle['run_id']}.md",
        mime="text/markdown",
    )
    dl2.download_button(
        "Download JSON Report (.json)",
        data=json_text,
        file_name=f"{bundle['incident_id']}_{bundle['run_id']}.json",
        mime="application/json",
    )

    st.divider()
    _render_bundle_summary(bundle)

    if diag.get("candidate_causes"):
        st.subheader("Candidate Root Causes")
        st.dataframe(pd.DataFrame(diag["candidate_causes"]), use_container_width=True, hide_index=True)

    breakdown = ev_check.get("score_breakdown", {})
    if breakdown:
        st.subheader("Deterministic Support Score Breakdown (Uncalibrated Heuristic)")
        bdf = pd.DataFrame(
            [{"Component": k, "Weight": v} for k, v in breakdown.items()]
        )
        fig_bd = go.Figure(
            go.Bar(x=bdf["Weight"], y=bdf["Component"], orientation="h")
        )
        fig_bd.update_layout(template="plotly_dark", title="Support Score Contributions", height=320)
        st.plotly_chart(fig_bd, use_container_width=True)

    if contra.get("findings"):
        st.subheader("Contradiction Findings")
        st.dataframe(pd.DataFrame(contra["findings"]), use_container_width=True, hide_index=True)


def main() -> None:
    """Render the 6-screen Causora dark-mode Streamlit application."""
    st.set_page_config(
        page_title="Causora — AI RCA Reliability",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    api_url = DEFAULT_API_URL
    screen = _render_sidebar(api_url)

    if screen == "Overview Dashboard":
        _render_overview_screen(api_url)
    elif screen == "Incident Investigation":
        _render_investigation_screen(api_url)
    elif screen == "Evidence Explorer":
        _render_evidence_explorer_screen(api_url)
    elif screen == "Perturbation Testing":
        _render_perturbation_screen(api_url)
    elif screen == "Evaluation Results":
        _render_evaluation_screen(api_url)
    elif screen == "Investigation Report":
        _render_report_screen(api_url)


if __name__ == "__main__":
    main()
