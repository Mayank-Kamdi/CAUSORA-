"""Deterministic evidence verification and contradiction checking for Causora."""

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
    "CitedEvidenceAssessment",
    "ContradictionCheckResult",
    "ContradictionFinding",
    "EvidenceClassification",
    "EvidenceVerificationResult",
    "SYSTEM_C_CONFIG_NAME",
    "SystemCResult",
    "VERIFIER_VERSION",
    "VerificationReport",
    "check_contradictions",
    "check_evidence",
    "run_system_c",
    "verify_diagnosis",
]
