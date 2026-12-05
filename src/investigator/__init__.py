"""Shared diagnosis schemas, Baseline A rule engine, and Phase 5 local LLM investigator."""

from src.investigator.llm_client import (
    DEFAULT_OLLAMA_MODEL,
    LLMEmptyResponseError,
    LLMInvestigationError,
    LLMMalformedJSONError,
    LLMRawCandidateCause,
    LLMRawDiagnosisPayload,
    LLMSchemaValidationError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaInvestigator,
    OllamaInvestigatorConfig,
    investigate_with_llm,
)
from src.investigator.prompts import (
    PROMPT_VERSION,
    build_investigation_prompt,
    build_system_prompt,
)
from src.investigator.rule_based import RULE_ENGINE_VERSION, investigate_with_rules
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)

__all__ = [
    "CandidateCause",
    "DEFAULT_OLLAMA_MODEL",
    "DiagnosisResult",
    "LLMEmptyResponseError",
    "LLMInvestigationError",
    "LLMMalformedJSONError",
    "LLMRawCandidateCause",
    "LLMRawDiagnosisPayload",
    "LLMSchemaValidationError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "OllamaInvestigator",
    "OllamaInvestigatorConfig",
    "PROMPT_VERSION",
    "RULE_ENGINE_VERSION",
    "RootCauseCategory",
    "build_investigation_prompt",
    "build_system_prompt",
    "investigate_with_llm",
    "investigate_with_rules",
]
