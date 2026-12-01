"""Local Ollama LLM investigator with strict Pydantic validation and explicit failure handling."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Sequence

import httpx
import ollama
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.investigator.prompts import (
    PROMPT_VERSION,
    build_investigation_prompt,
    build_system_prompt,
)
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
    _dedupe_clean_ids,
    _dedupe_clean_strings,
)
from src.reconstruction.timeline import ReconstructedTimeline, TimelineEntry

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_SYSTEM_CONFIG = "baseline_b_llm"


class LLMInvestigationError(Exception):
    """Base exception for local LLM investigation failures (never converted into fake success)."""


class LLMUnavailableError(LLMInvestigationError):
    """Raised when the Ollama server cannot be reached or the target model is not available."""


class LLMTimeoutError(LLMInvestigationError):
    """Raised when an Ollama inference call exceeds the configured timeout."""


class LLMEmptyResponseError(LLMInvestigationError):
    """Raised when Ollama returns an empty or whitespace-only message."""


class LLMMalformedJSONError(LLMInvestigationError):
    """Raised when the LLM response cannot be parsed as a JSON object."""


class LLMSchemaValidationError(LLMInvestigationError):
    """Raised when parsed JSON violates the strict LLMRawDiagnosisPayload Pydantic schema."""


class LLMRawCandidateCause(BaseModel):
    """Structured candidate cause expected from the local LLM JSON output."""

    model_config = ConfigDict(extra="forbid")

    cause: RootCauseCategory
    score: float = Field(ge=0.0)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    rationale: str

    @field_validator("cause", mode="before")
    @classmethod
    def _normalize_cause(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("supporting_evidence_ids", mode="before")
    @classmethod
    def _clean_ids(cls, value: Any) -> list[str]:
        return _dedupe_clean_ids(value)

    @field_validator("rationale", mode="before")
    @classmethod
    def _require_rationale(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("rationale must be a non-empty string")
        return value.strip()


class LLMRawDiagnosisPayload(BaseModel):
    """Strict Pydantic schema validating raw JSON output returned by Ollama."""

    model_config = ConfigDict(extra="forbid")

    incident_summary: str
    candidate_causes: list[LLMRawCandidateCause] = Field(default_factory=list)
    selected_root_cause: RootCauseCategory
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    explanation: str
    uncertainty: str
    suggested_next_steps: list[str] = Field(default_factory=list)

    @field_validator("incident_summary", "explanation", "uncertainty", mode="before")
    @classmethod
    def _require_non_empty(cls, value: Any, info: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return value.strip()

    @field_validator("selected_root_cause", mode="before")
    @classmethod
    def _normalize_selected(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("supporting_evidence_ids", "contradictory_evidence_ids", mode="before")
    @classmethod
    def _clean_id_lists(cls, value: Any) -> list[str]:
        return _dedupe_clean_ids(value)

    @field_validator("missing_evidence", "suggested_next_steps", mode="before")
    @classmethod
    def _clean_text_lists(cls, value: Any) -> list[str]:
        return _dedupe_clean_strings(value)


class OllamaInvestigatorConfig(BaseModel):
    """Runtime configuration for local Ollama inference."""

    model_config = ConfigDict(extra="forbid")

    model: str = DEFAULT_OLLAMA_MODEL
    host: str | None = None
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    num_gpu: int | None = Field(default=None, ge=0)
    # Default to format="json" + strict Pydantic validation; GBNF json_schema causes 3B models
    # to emit empty arrays for optional-minItems fields like candidate_causes/supporting_evidence_ids.
    use_structured_schema: bool = False
    system_config: str = DEFAULT_SYSTEM_CONFIG


def _strip_markdown_fences(raw_text: str) -> str:
    """Strip optional ```json ... ``` markdown wrappers while leaving plain text untouched."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _extract_response_fields(response: Any) -> tuple[str, int | None, int | None]:
    """Extract assistant content and optional token counts from ChatResponse or dict."""
    if isinstance(response, dict):
        message = response.get("message") or {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        prompt_tokens = response.get("prompt_eval_count")
        completion_tokens = response.get("eval_count")
        return str(content or ""), prompt_tokens, completion_tokens

    message = getattr(response, "message", None)
    content = getattr(message, "content", "") if message is not None else ""
    prompt_tokens = getattr(response, "prompt_eval_count", None)
    completion_tokens = getattr(response, "eval_count", None)
    return str(content or ""), prompt_tokens, completion_tokens


def _parse_and_validate_llm_output(raw_text: str) -> LLMRawDiagnosisPayload:
    """Parse raw Ollama text into LLMRawDiagnosisPayload or raise explicit failure errors."""
    if not raw_text or not raw_text.strip():
        raise LLMEmptyResponseError("Ollama returned an empty response.")

    cleaned = _strip_markdown_fences(raw_text)
    if not cleaned:
        raise LLMEmptyResponseError("Ollama returned only empty markdown fences.")

    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMMalformedJSONError(
            f"Ollama returned malformed JSON at line {exc.lineno}, col {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(decoded, dict):
        raise LLMMalformedJSONError(
            f"Expected JSON object from Ollama, got {type(decoded).__name__}."
        )

    try:
        return LLMRawDiagnosisPayload.model_validate(decoded)
    except ValidationError as exc:
        raise LLMSchemaValidationError(
            f"Ollama JSON failed LLMRawDiagnosisPayload validation: {exc}"
        ) from exc


class OllamaInvestigator:
    """Stateless wrapper around ollama.Client enforcing structured outputs and explicit errors."""

    def __init__(
        self,
        config: OllamaInvestigatorConfig | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self.config = config or OllamaInvestigatorConfig()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        client_kwargs: dict[str, Any] = {"timeout": self.config.timeout_seconds}
        if self.config.host:
            client_kwargs["host"] = self.config.host
        return ollama.Client(**client_kwargs)

    def _build_chat_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": self.config.temperature}
        if self.config.num_gpu is not None:
            options["num_gpu"] = self.config.num_gpu
        return options

    def _call_chat_once(self, system_prompt: str, user_prompt: str) -> tuple[Any, float]:
        client = self._get_client()
        response_format: Any = (
            LLMRawDiagnosisPayload.model_json_schema()
            if self.config.use_structured_schema
            else "json"
        )
        t0 = time.perf_counter()
        try:
            response = client.chat(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=response_format,
                options=self._build_chat_options(),
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LLMTimeoutError(
                f"Ollama request timed out after {self.config.timeout_seconds:.1f}s "
                f"for model '{self.config.model}'."
            ) from exc
        except (ConnectionError, httpx.ConnectError, ollama.RequestError) as exc:
            raise LLMUnavailableError(
                f"Cannot reach Ollama server for model '{self.config.model}': {exc}"
            ) from exc
        except ollama.ResponseError as exc:
            msg_lower = str(exc).lower()
            if getattr(exc, "status_code", None) == 404 or "not found" in msg_lower:
                raise LLMUnavailableError(
                    f"Ollama model '{self.config.model}' is not available locally: {exc}"
                ) from exc
            if "timed out" in msg_lower or "timeout" in msg_lower:
                raise LLMTimeoutError(
                    f"Ollama response error timeout for model '{self.config.model}': {exc}"
                ) from exc
            raise LLMInvestigationError(
                f"Ollama returned error status {getattr(exc, 'status_code', 'unknown')}: {exc}"
            ) from exc

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return response, inference_ms

    def investigate(
        self,
        timeline: ReconstructedTimeline,
        *,
        retrieved_entries: Sequence[TimelineEntry] | None = None,
        incident_description: str | None = None,
    ) -> DiagnosisResult:
        """Investigate a reconstructed timeline (or retrieved subset) via local Ollama."""
        total_t0 = time.perf_counter()
        entries_used = (
            list(retrieved_entries) if retrieved_entries is not None else list(timeline.entries)
        )

        if not entries_used:
            elapsed_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
            logger.warning(
                "llm_investigation_empty_input incident_id=%s model=%s",
                timeline.incident_id,
                self.config.model,
            )
            return DiagnosisResult(
                incident_id=timeline.incident_id,
                system_config=self.config.system_config,
                incident_summary=(
                    f"Incident {timeline.incident_id} has zero evidence entries supplied to the LLM."
                ),
                candidate_causes=[],
                selected_root_cause=RootCauseCategory.INSUFFICIENT_EVIDENCE,
                supporting_evidence_ids=[],
                contradictory_evidence_ids=[],
                missing_evidence=["No timeline or retrieved evidence records provided."],
                explanation="Investigation skipped because zero evidence entries were provided.",
                uncertainty="Insufficient evidence: no records available for analysis.",
                suggested_next_steps=["Provide validated incident telemetry records before running RCA."],
                abstained=True,
                processing_time_ms=elapsed_ms,
                metadata={
                    "model_name": self.config.model,
                    "prompt_version": PROMPT_VERSION,
                    "inference_time_ms": 0.0,
                    "temperature": self.config.temperature,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "input_evidence_count": 0,
                    "attempts": 0,
                },
            )

        system_prompt = build_system_prompt()
        user_prompt = build_investigation_prompt(
            timeline,
            retrieved_entries=entries_used,
            incident_description=incident_description,
        )

        max_attempts = 1 + self.config.max_retries
        last_error: LLMInvestigationError | None = None
        parsed_payload: LLMRawDiagnosisPayload | None = None
        inference_time_ms = 0.0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        attempts_taken = 0

        for attempt in range(1, max_attempts + 1):
            attempts_taken = attempt
            try:
                response, inference_time_ms = self._call_chat_once(system_prompt, user_prompt)
                raw_text, prompt_tokens, completion_tokens = _extract_response_fields(response)
                parsed_payload = _parse_and_validate_llm_output(raw_text)
                break
            except LLMUnavailableError:
                logger.error(
                    "llm_unavailable incident_id=%s model=%s attempt=%d",
                    timeline.incident_id,
                    self.config.model,
                    attempt,
                )
                raise
            except (
                LLMTimeoutError,
                LLMEmptyResponseError,
                LLMMalformedJSONError,
                LLMSchemaValidationError,
            ) as exc:
                last_error = exc
                logger.warning(
                    "llm_attempt_failed incident_id=%s model=%s attempt=%d/%d error_type=%s msg=%s",
                    timeline.incident_id,
                    self.config.model,
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    exc,
                )

        if parsed_payload is None:
            assert last_error is not None
            logger.error(
                "llm_investigation_failed incident_id=%s model=%s attempts=%d error_type=%s",
                timeline.incident_id,
                self.config.model,
                attempts_taken,
                type(last_error).__name__,
            )
            raise last_error

        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)

        candidates = [
            CandidateCause(
                cause=cand.cause,
                score=cand.score,
                supporting_evidence_ids=cand.supporting_evidence_ids,
                rationale=cand.rationale,
            )
            for cand in parsed_payload.candidate_causes
        ]

        abstained = parsed_payload.selected_root_cause == RootCauseCategory.INSUFFICIENT_EVIDENCE

        logger.info(
            "llm_investigation_succeeded incident_id=%s model=%s selected=%s cited=%s "
            "inference_ms=%.2f total_ms=%.2f prompt_tokens=%s completion_tokens=%s",
            timeline.incident_id,
            self.config.model,
            parsed_payload.selected_root_cause.value,
            parsed_payload.supporting_evidence_ids,
            inference_time_ms,
            total_ms,
            prompt_tokens,
            completion_tokens,
        )

        return DiagnosisResult(
            incident_id=timeline.incident_id,
            system_config=self.config.system_config,
            incident_summary=parsed_payload.incident_summary,
            candidate_causes=candidates,
            selected_root_cause=parsed_payload.selected_root_cause,
            supporting_evidence_ids=parsed_payload.supporting_evidence_ids,
            contradictory_evidence_ids=parsed_payload.contradictory_evidence_ids,
            missing_evidence=parsed_payload.missing_evidence,
            explanation=parsed_payload.explanation,
            uncertainty=parsed_payload.uncertainty,
            suggested_next_steps=parsed_payload.suggested_next_steps,
            abstained=abstained,
            processing_time_ms=total_ms,
            metadata={
                "model_name": self.config.model,
                "prompt_version": PROMPT_VERSION,
                "inference_time_ms": inference_time_ms,
                "temperature": self.config.temperature,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "input_evidence_count": len(entries_used),
                "attempts": attempts_taken,
                "structured_format": "json_schema" if self.config.use_structured_schema else "json",
                "num_gpu": self.config.num_gpu,
            },
        )


def investigate_with_llm(
    timeline: ReconstructedTimeline,
    *,
    retrieved_entries: Sequence[TimelineEntry] | None = None,
    incident_description: str | None = None,
    config: OllamaInvestigatorConfig | None = None,
    client: Any | None = None,
) -> DiagnosisResult:
    """Convenience entrypoint running OllamaInvestigator on a reconstructed timeline."""
    investigator = OllamaInvestigator(config=config, client=client)
    return investigator.investigate(
        timeline,
        retrieved_entries=retrieved_entries,
        incident_description=incident_description,
    )
