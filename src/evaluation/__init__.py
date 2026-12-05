"""Evaluation metrics and reproducible 4-way experiment runner for Causora."""

from src.evaluation.metrics import (
    CaseEvaluationRecord,
    ConditionMetricsSummary,
    EvaluationSummary,
    SystemMetricsSummary,
    aggregate_evaluation_results,
    is_effective_abstention,
    score_case,
)
from src.evaluation.runner import (
    ExperimentConfig,
    ExperimentOutput,
    run_evaluation_experiment,
)

__all__ = [
    "CaseEvaluationRecord",
    "ConditionMetricsSummary",
    "EvaluationSummary",
    "ExperimentConfig",
    "ExperimentOutput",
    "SystemMetricsSummary",
    "aggregate_evaluation_results",
    "is_effective_abstention",
    "run_evaluation_experiment",
    "score_case",
]
