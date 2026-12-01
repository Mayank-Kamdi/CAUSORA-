"""Shared diagnosis schemas and Baseline A rule-based RCA investigator."""

from src.investigator.rule_based import RULE_ENGINE_VERSION, investigate_with_rules
from src.investigator.schemas import (
    CandidateCause,
    DiagnosisResult,
    RootCauseCategory,
)

__all__ = [
    "CandidateCause",
    "DiagnosisResult",
    "RULE_ENGINE_VERSION",
    "RootCauseCategory",
    "investigate_with_rules",
]
