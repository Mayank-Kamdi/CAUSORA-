"""Phase 1 smoke tests verifying repository scaffolding and Python environment."""

from importlib import import_module
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES = [
    "pandas",
    "numpy",
    "sklearn",
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic_settings",
    "drain3",
    "docker",
    "streamlit",
    "pytest",
    "httpx2",
    "dotenv",
    "ollama",
    "matplotlib",
    "plotly",
]

REQUIRED_PHASE1_FILES = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "LICENSE",
    "docs/research_review.md",
    "docs/architecture.md",
]


def test_python_version_supported() -> None:
    """Ensure the active interpreter meets the Python >= 3.11 requirement."""
    assert sys.version_info >= (3, 11), f"Expected Python >= 3.11, got {sys.version}"


@pytest.mark.parametrize("package_name", REQUIRED_PACKAGES)
def test_required_package_importable(package_name: str) -> None:
    """Verify every required Phase 1 dependency imports without error."""
    module = import_module(package_name)
    assert module is not None


@pytest.mark.parametrize("relative_path", REQUIRED_PHASE1_FILES)
def test_phase1_files_present_and_non_empty(relative_path: str) -> None:
    """Verify foundational Phase 1 documentation and repository files exist."""
    file_path = ROOT_DIR / relative_path
    assert file_path.is_file(), f"Missing required file: {file_path}"
    assert file_path.stat().st_size > 0, f"File is empty: {file_path}"

