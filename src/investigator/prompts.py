"""Versioned prompt templates for evidence-grounded local LLM RCA investigation."""

from __future__ import annotations

from typing import Sequence

from src.ingestion.schemas import GROUND_TRUTH_FORBIDDEN_FIELDS
from src.investigator.schemas import RootCauseCategory
from src.reconstruction.timeline import ReconstructedTimeline, TimelineEntry

PROMPT_VERSION = "v1.0"

ALLOWED_ROOT_CAUSE_VALUES: tuple[str, ...] = tuple(cat.value for cat in RootCauseCategory)


def build_system_prompt() -> str:
    """Build the system instruction enforcing evidence grounding and JSON-only output."""
    allowed_list = ", ".join(ALLOWED_ROOT_CAUSE_VALUES)
    return (
        "You are Causora, a careful Site Reliability Engineering root cause investigator.\n"
        "Follow these strict rules:\n"
        "1. Base every claim strictly on the evidence entries provided in the prompt.\n"
        "2. Cite exact evidence IDs (such as E001, E002) for every claim. Never invent or guess IDs.\n"
        "3. Chronological precedence (t_A < t_B) provides temporal order only and does NOT prove causation.\n"
        "4. Explicitly identify any contradictory evidence IDs, missing evidence, uncertainty, and next steps.\n"
        "5. If the evidence shows only generic symptoms (such as HTTP 500 or latency spikes) without a "
        "clear root-cause mechanism, select 'insufficient_evidence' or 'unknown'.\n"
        f"6. You MUST choose 'selected_root_cause' and each candidate 'cause' strictly from: [{allowed_list}].\n"
        "7. Respond ONLY with a single valid JSON object matching the requested schema. Do not include markdown or extra prose."
    )


def _format_entry_line(entry: TimelineEntry) -> str:
    """Format one timeline entry cleanly without leaking non-input fields."""
    ts_str = entry.normalized_timestamp_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    sev = entry.severity.value if entry.severity is not None else "unspecified"
    src = entry.source or "unspecified"
    safe_metadata = {
        k: v for k, v in entry.metadata.items() if k not in GROUND_TRUTH_FORBIDDEN_FIELDS
    }
    meta_suffix = f" | metadata={safe_metadata}" if safe_metadata else ""
    return (
        f"- [{entry.id}] {ts_str} (+{entry.seconds_from_start:.1f}s) | "
        f"service={entry.service} | event_type={entry.event_type.value} | "
        f"severity={sev} | source={src} | description={entry.description}{meta_suffix}"
    )


def build_investigation_prompt(
    timeline: ReconstructedTimeline,
    retrieved_entries: Sequence[TimelineEntry] | None = None,
    *,
    incident_description: str | None = None,
) -> str:
    """Build the user prompt from a timeline (or retrieved subset) with strict GT isolation."""
    entries = list(retrieved_entries) if retrieved_entries is not None else list(timeline.entries)
    entries.sort(key=lambda item: (item.normalized_timestamp_utc, item.position))

    evidence_block = (
        "\n".join(_format_entry_line(entry) for entry in entries)
        if entries
        else "(No evidence entries provided)"
    )

    warnings_line = (
        f"Timeline warnings: {'; '.join(timeline.warnings)}\n"
        if timeline.warnings
        else ""
    )
    desc_line = (
        f"Reported incident description: {incident_description.strip()}\n"
        if incident_description and incident_description.strip()
        else ""
    )

    allowed_list = ", ".join(ALLOWED_ROOT_CAUSE_VALUES)

    return (
        f"Incident ID: {timeline.incident_id}\n"
        f"{desc_line}"
        f"Duration: {timeline.duration_seconds:.1f}s | Evidence items shown: {len(entries)} "
        f"(of {timeline.unique_event_count} unique timeline events)\n"
        f"Temporal note: {timeline.ordering_note}\n"
        f"{warnings_line}\n"
        f"Chronological Evidence:\n{evidence_block}\n\n"
        "Return ONLY one JSON object with these exact keys:\n"
        "{\n"
        '  "incident_summary": "concise 1-2 sentence summary grounded in the evidence",\n'
        '  "candidate_causes": [\n'
        "    {\n"
        f'      "cause": "one of [{allowed_list}]",\n'
        '      "score": 0.0,\n'
        '      "supporting_evidence_ids": ["E001"],\n'
        '      "rationale": "why this cause is plausible or ruled out"\n'
        "    }\n"
        "  ],\n"
        f'  "selected_root_cause": "one of [{allowed_list}]",\n'
        '  "supporting_evidence_ids": ["E001"],\n'
        '  "contradictory_evidence_ids": [],\n'
        '  "missing_evidence": ["any critical missing logs/configs if applicable"],\n'
        '  "explanation": "causal reasoning referencing exact evidence IDs",\n'
        '  "uncertainty": "explicit statement of limitations, assumptions, or ambiguity",\n'
        '  "suggested_next_steps": ["concrete engineering verification step"]\n'
        "}"
    )
