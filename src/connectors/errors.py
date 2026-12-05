"""Explicit exception hierarchy for Phase 10 live log connectors."""

from __future__ import annotations


class ConnectorError(Exception):
    """Base error raised by live log connectors and normalizers."""

    status_code: int = 500


class ConnectorUnavailableError(ConnectorError):
    """Raised when an external service or local daemon (GitHub / Docker) is unreachable."""

    status_code: int = 503


class ConnectorTimeoutError(ConnectorError):
    """Raised when an external API or daemon call exceeds its timeout."""

    status_code: int = 504


class ConnectorAuthError(ConnectorError):
    """Raised on missing/invalid credentials (e.g., private GitHub repo 401/403)."""

    status_code: int = 401


class ConnectorRateLimitError(ConnectorError):
    """Raised when an upstream API rejects a request due to rate limiting."""

    status_code: int = 429


class ConnectorNotFoundError(ConnectorError):
    """Raised when a target repo, workflow run, job, or container does not exist."""

    status_code: int = 404


class ConnectorPayloadTooLargeError(ConnectorError):
    """Raised when an uploaded raw log file exceeds the configured byte limit."""

    status_code: int = 413


class ConnectorParseError(ConnectorError):
    """Raised when raw log input contains no valid/normalizable log events."""

    status_code: int = 400
