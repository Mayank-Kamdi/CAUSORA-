"""Deterministic hybrid evidence retriever combining keyword overlap and Scikit-learn TF-IDF."""

from __future__ import annotations

import logging
import re
import time

from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ingestion.schemas import EventType, SeverityLevel
from src.reconstruction.timeline import ReconstructedTimeline, TimelineEntry

logger = logging.getLogger(__name__)

DEFAULT_KEYWORD_WEIGHT = 0.4
DEFAULT_TFIDF_WEIGHT = 0.6

_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


class RetrievedEvidenceItem(BaseModel):
    """Single ranked timeline entry with transparent retrieval score components."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    entry: TimelineEntry
    keyword_score: float = Field(ge=0.0, le=1.0)
    tfidf_score: float = Field(ge=0.0, le=1.0)
    combined_score: float = Field(ge=0.0, le=1.0)
    matched_terms: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Structured output from hybrid evidence retrieval (isolated from ground truth)."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    query_used: str
    total_timeline_events: int = Field(ge=0)
    top_k_requested: int | None = None
    items: list[RetrievedEvidenceItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    processing_time_ms: float = Field(default=0.0, ge=0.0)

    def to_timeline_entries(self, *, chronological: bool = True) -> list[TimelineEntry]:
        """Return retrieved TimelineEntry objects ordered chronologically or by retrieval rank."""
        entries = [item.entry for item in self.items]
        if chronological:
            entries.sort(key=lambda item: (item.normalized_timestamp_utc, item.position))
        return entries


def _tokenize_for_matching(text: str) -> list[str]:
    """Extract normalized tokens, splitting snake_case parts without dropping whole identifiers."""
    tokens: list[str] = []
    for raw_tok in _TOKEN_RE.findall(text.lower()):
        if len(raw_tok) >= 2 and raw_tok not in ENGLISH_STOP_WORDS:
            tokens.append(raw_tok)
        if "_" in raw_tok:
            for part in raw_tok.split("_"):
                if len(part) >= 2 and part not in ENGLISH_STOP_WORDS:
                    tokens.append(part)
    return list(dict.fromkeys(tokens))


def _entry_searchable_text(entry: TimelineEntry) -> str:
    """Build LLM-safe searchable representation of a TimelineEntry."""
    parts = [
        entry.service,
        entry.event_type.value,
        entry.severity.value if entry.severity is not None else "",
        entry.source or "",
        entry.description,
        entry.description.replace("_", " "),
    ]
    return " ".join(part for part in parts if part)


def _resolve_query(query: str | None, incident_description: str | None) -> str:
    """Combine optional incident description and extra query text cleanly."""
    parts: list[str] = []
    if incident_description and incident_description.strip():
        parts.append(incident_description.strip())
    if query and query.strip():
        q_clean = query.strip()
        if not parts or q_clean.lower() != parts[0].lower():
            parts.append(q_clean)
    return " ".join(parts)


def _compute_tfidf_scores(
    doc_texts: list[str],
    query_text: str,
) -> tuple[list[float], str | None]:
    """Compute Scikit-learn TF-IDF cosine similarity scores, catching empty-vocabulary errors."""
    if not doc_texts or not query_text.strip():
        return [0.0] * len(doc_texts), None

    # Expand snake_case tokens so TF-IDF aligns terms like DB_POOL_MAX_SIZE with "pool" / "max".
    processed_docs = [f"{doc} {doc.replace('_', ' ')}" for doc in doc_texts]
    processed_query = f"{query_text} {query_text.replace('_', ' ')}"

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
    )
    try:
        doc_matrix = vectorizer.fit_transform(processed_docs)
        query_vector = vectorizer.transform([processed_query])
    except ValueError as exc:
        warning = f"TF-IDF vocabulary could not be built ({exc}); falling back to 0.0 TF-IDF scores."
        logger.warning("retrieval_empty_vocabulary msg=%s", exc)
        return [0.0] * len(doc_texts), warning

    sims = cosine_similarity(doc_matrix, query_vector).ravel()
    clamped = [round(max(0.0, min(1.0, float(score))), 6) for score in sims]
    return clamped, None


def _severity_priority(entry: TimelineEntry) -> int:
    """Rank higher-severity failures ahead of noise for live-log retrieval."""
    if entry.severity in {SeverityLevel.CRITICAL, SeverityLevel.HIGH}:
        return 3
    if entry.severity == SeverityLevel.ERROR or entry.event_type == EventType.TRACE:
        return 2
    if entry.severity == SeverityLevel.WARNING:
        return 1
    return 0


def retrieve_evidence(
    timeline: ReconstructedTimeline,
    query: str | None = None,
    *,
    top_k: int | None = None,
    incident_description: str | None = None,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    tfidf_weight: float = DEFAULT_TFIDF_WEIGHT,
    prioritize_severity: bool = False,
) -> RetrievalResult:
    """Rank timeline entries using hybrid keyword overlap and TF-IDF cosine similarity."""
    t0 = time.perf_counter()

    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be >= 0 or None")
    if keyword_weight < 0.0 or tfidf_weight < 0.0:
        raise ValueError("keyword_weight and tfidf_weight must be non-negative")
    weight_sum = keyword_weight + tfidf_weight
    if weight_sum <= 0.0:
        raise ValueError("At least one of keyword_weight or tfidf_weight must be > 0")

    norm_kw_weight = keyword_weight / weight_sum
    norm_tf_weight = tfidf_weight / weight_sum
    resolved_query = _resolve_query(query, incident_description)
    warnings: list[str] = []

    if not timeline.entries or top_k == 0:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not timeline.entries:
            warnings.append("Timeline has zero entries to retrieve.")
        return RetrievalResult(
            incident_id=timeline.incident_id,
            query_used=resolved_query,
            total_timeline_events=len(timeline.entries),
            top_k_requested=top_k,
            items=[],
            warnings=warnings,
            processing_time_ms=elapsed_ms,
        )

    query_tokens = _tokenize_for_matching(resolved_query)
    if not resolved_query:
        warnings.append("Empty retrieval query; preserving deterministic timeline order with 0.0 scores.")
    elif not query_tokens:
        warnings.append(
            "Retrieval query contains only stopwords or short symbols; keyword overlap is 0.0."
        )

    doc_texts = [_entry_searchable_text(entry) for entry in timeline.entries]
    tfidf_scores, tfidf_warning = _compute_tfidf_scores(doc_texts, resolved_query)
    if tfidf_warning:
        warnings.append(tfidf_warning)

    scored_rows: list[tuple[TimelineEntry, float, float, float, list[str]]] = []
    query_token_set = set(query_tokens)

    for entry, doc_text, tf_score in zip(timeline.entries, doc_texts, tfidf_scores):
        doc_tokens = set(_tokenize_for_matching(doc_text))
        matched = sorted(query_token_set & doc_tokens)
        kw_score = round(len(matched) / len(query_token_set), 6) if query_token_set else 0.0
        combined = round(
            max(0.0, min(1.0, (norm_kw_weight * kw_score) + (norm_tf_weight * tf_score))),
            6,
        )
        scored_rows.append((entry, kw_score, tf_score, combined, matched))

    if query_tokens and all(row[3] == 0.0 for row in scored_rows):
        warnings.append("No lexical or TF-IDF overlap between query and timeline evidence.")

    # Deterministic tie-breaking: optional severity tier desc, score desc, tfidf desc, keyword desc, position asc, id asc.
    scored_rows.sort(
        key=lambda row: (
            -_severity_priority(row[0]) if prioritize_severity else 0,
            -row[3],
            -row[2],
            -row[1],
            row[0].position,
            row[0].id,
        )
    )

    if top_k is not None:
        scored_rows = scored_rows[:top_k]

    items = [
        RetrievedEvidenceItem(
            rank=rank,
            entry=entry,
            keyword_score=kw_score,
            tfidf_score=tf_score,
            combined_score=combined,
            matched_terms=matched,
        )
        for rank, (entry, kw_score, tf_score, combined, matched) in enumerate(scored_rows, start=1)
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    logger.info(
        "retrieval_completed incident_id=%s total=%d returned=%d query_tokens=%d time_ms=%.3f",
        timeline.incident_id,
        len(timeline.entries),
        len(items),
        len(query_tokens),
        elapsed_ms,
    )

    return RetrievalResult(
        incident_id=timeline.incident_id,
        query_used=resolved_query,
        total_timeline_events=len(timeline.entries),
        top_k_requested=top_k,
        items=items,
        warnings=warnings,
        processing_time_ms=elapsed_ms,
    )
