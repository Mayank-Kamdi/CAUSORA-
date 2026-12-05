"""Controlled evidence perturbation engine (Conditions A-E) for Causora."""

from src.perturbation.generator import (
    DEFAULT_PERTURBATION_SEED,
    PerturbationCondition,
    PerturbationMetadata,
    PerturbedIncidentView,
    generate_all_perturbations,
    generate_dataset_perturbations,
    generate_perturbation,
)

__all__ = [
    "DEFAULT_PERTURBATION_SEED",
    "PerturbationCondition",
    "PerturbationMetadata",
    "PerturbedIncidentView",
    "generate_all_perturbations",
    "generate_dataset_perturbations",
    "generate_perturbation",
]
