"""Live log connectors and Drain3 normalization pipeline for Phase 10."""

from src.connectors.docker_logs import (
    DockerContainerSummary,
    DockerIngestResult,
    DockerLogsClient,
)
from src.connectors.errors import (
    ConnectorAuthError,
    ConnectorError,
    ConnectorNotFoundError,
    ConnectorParseError,
    ConnectorPayloadTooLargeError,
    ConnectorRateLimitError,
    ConnectorTimeoutError,
    ConnectorUnavailableError,
)
from src.connectors.github_actions import (
    GitHubActionsClient,
    GitHubIngestResult,
    GitHubRunSummary,
)
from src.connectors.loghub import (
    LoghubFormatChoice,
    LoghubIngestResult,
    ingest_raw_log_bytes,
)
from src.connectors.normalizer import (
    DEFAULT_WINDOW_EVENTS,
    MAX_LOG_BYTES,
    MAX_RAW_LINES,
    LogNormalizer,
    NormalizationResult,
    NormalizationStats,
    RawLogLine,
    enforce_upload_size_limit,
    parse_timestamp_utc,
    strip_ansi,
    truncate_log_tail,
)

__all__ = [
    "ConnectorAuthError",
    "ConnectorError",
    "ConnectorNotFoundError",
    "ConnectorParseError",
    "ConnectorPayloadTooLargeError",
    "ConnectorRateLimitError",
    "ConnectorTimeoutError",
    "ConnectorUnavailableError",
    "DEFAULT_WINDOW_EVENTS",
    "DockerContainerSummary",
    "DockerIngestResult",
    "DockerLogsClient",
    "GitHubActionsClient",
    "GitHubIngestResult",
    "GitHubRunSummary",
    "LogNormalizer",
    "LoghubFormatChoice",
    "LoghubIngestResult",
    "MAX_LOG_BYTES",
    "MAX_RAW_LINES",
    "NormalizationResult",
    "NormalizationStats",
    "RawLogLine",
    "enforce_upload_size_limit",
    "ingest_raw_log_bytes",
    "parse_timestamp_utc",
    "strip_ansi",
    "truncate_log_tail",
]
