"""Typed application settings loaded from environment variables and optional .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CausoraSettings(BaseSettings):
    """Runtime settings for live connectors, Ollama inference, SQLite, and FastAPI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    github_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GITHUB_TOKEN", "CAUSORA_GITHUB_TOKEN"),
    )
    github_api_base_url: str = Field(
        default="https://api.github.com",
        validation_alias="GITHUB_API_BASE_URL",
    )
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        validation_alias=AliasChoices("OLLAMA_BASE_URL", "OLLAMA_HOST"),
    )
    ollama_model: str = Field(
        default="qwen2.5:3b",
        validation_alias="OLLAMA_MODEL",
    )
    ollama_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        validation_alias="OLLAMA_TIMEOUT_SECONDS",
    )
    causora_db_path: Path = Field(
        default=Path("data") / "causora.db",
        validation_alias="CAUSORA_DB_PATH",
    )
    causora_api_url: str = Field(
        default="http://127.0.0.1:8000",
        validation_alias="CAUSORA_API_URL",
    )

    @property
    def cleaned_github_token(self) -> str | None:
        """Return non-empty trimmed GitHub token or None."""
        if self.github_token is None:
            return None
        stripped = self.github_token.strip()
        return stripped or None


def get_settings() -> CausoraSettings:
    """Load CausoraSettings fresh from environment variables and .env."""
    return CausoraSettings()
