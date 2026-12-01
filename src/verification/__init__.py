"""Deterministic evidence verification, contradiction checking, and System C/D entrypoints."""

from src.verification.abstention import (
    ABSTENTION_MESSAGE,
    ABSTENTION_POLICY_VERSION,
    SYSTEM_D_CONFIG_NAME,
    AbstentionPolicy,
    DecisionStatus,
    SystemDResult,
    apply_abstention,
    run_system_d,
)
from src.verification.contradiction_checker import (
    ContradictionCheckResult,
    ContradictionFinding,
    check_contradictions,
)
from src.verification.evidence_checker import (
    VERIFIER_VERSION,
    CitedEvidenceAssessment,
    EvidenceClassification,
    EvidenceVerificationResult,
    check_evidence,
)
from src.verification.verifier import (
    SYSTEM_C_CONFIG_NAME,
    SystemCResult,
    VerificationReport,
    run_system_c,
    verify_diagnosis,
)

__all__ = [
    "ABSTENTION_MESSAGE",
    "ABSTENTION_POLICY_VERSION",
    "AbstentionPolicy",
    "CitedEvidenceAssessment",
    "ContradictionCheckResult",
    "ContradictionFinding",
    "DecisionStatus",
    "EvidenceClassification",
    "EvidenceVerificationResult",
    "SYSTEM_C_CONFIG_NAME",
    "SYSTEM_D_CONFIG_NAME",
    "SystemCResult",
    "SystemDResult",
    "VERIFIER_VERSION",
    "VerificationReport",
    "apply_abstention",
    "check_contradictions",
    "check_evidence",
    "run_system_c",
    "run_system_d",
    "verify_diagnosis",
]
