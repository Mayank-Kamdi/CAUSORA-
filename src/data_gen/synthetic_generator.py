"""Deterministic generator for 30 synthetic RCA scenarios across 10 incident categories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import random
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.parser import load_ground_truth, load_incident_file
from src.ingestion.schemas import (
    GROUND_TRUTH_FORBIDDEN_FIELDS,
    EventType,
    GroundTruthRecord,
    IncidentInput,
    SeverityLevel,
)
from src.ingestion.validator import validate_incident_data

logger = logging.getLogger(__name__)

DATASET_VERSION = "1.0.0"
DEFAULT_SEED = 42
DEFAULT_SYNTHETIC_DIR = Path("data") / "synthetic"
DEFAULT_INCIDENTS_DIR = DEFAULT_SYNTHETIC_DIR / "incidents"
DEFAULT_GROUND_TRUTH_DIR = DEFAULT_SYNTHETIC_DIR / "ground_truth"

INCIDENT_CATEGORIES: tuple[str, ...] = (
    "database_pool_misconfiguration",
    "memory_exhaustion",
    "cpu_saturation",
    "network_connectivity_failure",
    "deployment_regression",
    "cache_failure",
    "disk_capacity_exhaustion",
    "service_dependency_timeout",
    "auth_permission_misconfiguration",
    "queue_backlog",
)


@dataclass(frozen=True)
class EventSpec:
    """Blueprint for a single synthetic event prior to ID assignment and optional shuffling."""

    role: str  # "background" | "critical" | "symptom_specific" | "symptom_generic"
    offset_seconds: int
    service: str
    event_type: EventType
    description: str
    severity: SeverityLevel
    source: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ScenarioBlueprint:
    """Deterministic blueprint for one incident scenario and its hidden ground truth."""

    category: str
    root_cause: str
    title: str
    description: str
    severity: SeverityLevel
    services_involved: tuple[str, ...]
    events: tuple[EventSpec, ...]
    notes: str


class ManifestEntry(BaseModel):
    """Metadata row inside the evaluator-only dataset manifest."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    category: str
    root_cause: str
    incident_file: str
    ground_truth_file: str
    evidence_count: int
    shuffled_raw_order: bool


class DatasetManifest(BaseModel):
    """Evaluator-only index summarizing a generated synthetic dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    seed: int
    total_incidents: int
    category_counts: dict[str, int]
    shuffled_incident_ids: list[str]
    entries: list[ManifestEntry]


class DatasetVerificationSummary(BaseModel):
    """Result of cross-checking generated incidents against isolated ground-truth records."""

    model_config = ConfigDict(extra="forbid")

    incident_count: int
    ground_truth_count: int
    all_valid: bool
    errors: list[str] = Field(default_factory=list)


def _ev(
    event_role: str,
    offset_seconds: int,
    service: str,
    event_type: EventType,
    description: str,
    severity: SeverityLevel,
    source: str,
    **metadata: Any,
) -> EventSpec:
    """Compact helper to construct EventSpec blueprints cleanly."""
    return EventSpec(
        role=event_role,
        offset_seconds=offset_seconds,
        service=service,
        event_type=event_type,
        description=description,
        severity=severity,
        source=source,
        metadata=dict(metadata),
    )


def _build_blueprints() -> list[ScenarioBlueprint]:
    """Return 30 rich, varied scenario blueprints (3 variations per category across 10 categories)."""
    return [
        # 1. database_pool_misconfiguration (3 variations)
        ScenarioBlueprint(
            category="database_pool_misconfiguration",
            root_cause="database_pool_misconfiguration",
            title="Checkout API HTTP 500s after DB pool max_size reduction",
            description="Checkout endpoint began failing with timeouts immediately after a configuration release.",
            severity=SeverityLevel.HIGH,
            services_involved=("deployment", "postgres-primary", "checkout-api"),
            events=(
                _ev("background", 0, "catalog-sync", EventType.LOG, "Scheduled hourly product index delta sync completed in 1.4s.", SeverityLevel.INFO, "cron-runner", rows=312),
                _ev("critical", 30, "deployment", EventType.CONFIG_CHANGE, "Updated DB_POOL_MAX_SIZE from 80 to 4 in checkout-api release v4.11.2.", SeverityLevel.INFO, "deploy-audit", release="v4.11.2"),
                _ev("critical", 48, "postgres-primary", EventType.LOG, "Connection acquisition wait timed out after 5000ms; active pool connections 4/4.", SeverityLevel.ERROR, "pg-pool", pool_limit=4),
                _ev("symptom_generic", 65, "checkout-api", EventType.METRIC, "P99 HTTP request latency rose from 110ms to 4920ms on /v1/checkout.", SeverityLevel.WARNING, "prometheus", p99_ms=4920),
                _ev("symptom_generic", 82, "checkout-api", EventType.ALERT, "HTTP 500 error rate reached 21.4% across checkout-api pods.", SeverityLevel.CRITICAL, "alertmanager", error_rate_pct=21.4),
                _ev("symptom_generic", 98, "checkout-api", EventType.HEALTH_CHECK, "Readiness probe /healthz failed with HTTP 503 due to handler saturation.", SeverityLevel.ERROR, "kubelet", status=503),
            ),
            notes="Requires config_change reducing pool max_size plus pool exhaustion logs.",
        ),
        ScenarioBlueprint(
            category="database_pool_misconfiguration",
            root_cause="database_pool_misconfiguration",
            title="Order service connection starvation from disabled idle timeout",
            description="Order creation requests stalled after a pool leak configuration shipped without idle eviction.",
            severity=SeverityLevel.HIGH,
            services_involved=("config-service", "orders-db", "order-service", "api-gateway"),
            events=(
                _ev("critical", 15, "config-service", EventType.CONFIG_CHANGE, "Set db_pool_idle_timeout_ms=0 and max_lifetime=0 on order-service-prod.", SeverityLevel.WARNING, "helm-audit", setting="db_pool_idle_timeout_ms"),
                _ev("background", 25, "notification-worker", EventType.METRIC, "Outbound email queue depth steady at 14 messages.", SeverityLevel.INFO, "metrics-agent", depth=14),
                _ev("critical", 55, "orders-db", EventType.METRIC, "Idle-in-transaction pooled sessions saturated 50/50 available pool slots.", SeverityLevel.ERROR, "rds-exporter", active_slots=50),
                _ev("symptom_specific", 72, "order-service", EventType.LOG, "SQLTransientConnectionException: HikariPool-1 - Connection is not available after 3000ms.", SeverityLevel.ERROR, "app-logs", wait_ms=3000),
                _ev("symptom_generic", 90, "api-gateway", EventType.METRIC, "Gateway upstream response latency climbed to 3600ms for /orders.", SeverityLevel.WARNING, "envoy", latency_ms=3600),
                _ev("symptom_generic", 105, "order-service", EventType.ALERT, "HTTP 500 internal server errors exceeded 15% SLA budget.", SeverityLevel.CRITICAL, "alertmanager", error_pct=16.8),
                _ev("background", 120, "static-cdn", EventType.HEALTH_CHECK, "Edge asset cache check passed at 99.98% availability.", SeverityLevel.INFO, "synthetic-probe", region="eu-west"),
            ),
            notes="Pool idle timeout disabled caused pool slot exhaustion and order-service 500s.",
        ),
        ScenarioBlueprint(
            category="database_pool_misconfiguration",
            root_cause="database_pool_misconfiguration",
            title="Billing API connection pool exhaustion after replica count scale-up",
            description="Scaling billing-api replicas overwhelmed max_connections due to oversized per-pod pool limit.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("deployment", "billing-db", "billing-api"),
            events=(
                _ev("background", 0, "audit-archiver", EventType.LOG, "Daily S3 invoice archive rotation succeeded (412 objects).", SeverityLevel.INFO, "batch-logs", objects=412),
                _ev("critical", 20, "deployment", EventType.DEPLOYMENT, "Scaled billing-api from 4 to 16 replicas with hardcoded DB_POOL_SIZE=25 (400 requested vs 150 max).", SeverityLevel.INFO, "argocd", replicas=16, pool_per_pod=25),
                _ev("critical", 45, "billing-db", EventType.LOG, "FATAL: remaining connection slots are reserved for non-replication superuser connections.", SeverityLevel.CRITICAL, "postgres", max_connections=150),
                _ev("symptom_specific", 60, "billing-api", EventType.LOG, "Pool acquire failure: backend refused new connection on tcp/5432.", SeverityLevel.ERROR, "uvicorn-logs", port=5432),
                _ev("symptom_generic", 75, "billing-api", EventType.METRIC, "P95 request duration surged from 95ms to 5100ms.", SeverityLevel.WARNING, "prometheus", p95_ms=5100),
                _ev("symptom_generic", 95, "billing-api", EventType.ALERT, "Sustained HTTP 500 failure alert firing on /api/invoices.", SeverityLevel.CRITICAL, "pager-alerts", status=500),
                _ev("symptom_generic", 112, "billing-api", EventType.HEALTH_CHECK, "Liveness/readiness probe timed out waiting for DB-backed health check.", SeverityLevel.ERROR, "kubelet", timeout_s=5),
            ),
            notes="Per-pod pool size times 16 replicas exceeded database max_connections.",
        ),

        # 2. memory_exhaustion (3 variations)
        ScenarioBlueprint(
            category="memory_exhaustion",
            root_cause="memory_exhaustion",
            title="Report exporter OOMKill during unbounded PDF buffering",
            description="Report exporter pods repeatedly crashed under load with exit code 137.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("report-exporter", "api-gateway"),
            events=(
                _ev("background", 0, "auth-proxy", EventType.HEALTH_CHECK, "JWKS key verification endpoint healthy (latency 8ms).", SeverityLevel.INFO, "probe", latency_ms=8),
                _ev("critical", 22, "report-exporter", EventType.METRIC, "Container RSS memory climbed monotonically from 520MiB to 2046MiB (limit 2048MiB).", SeverityLevel.WARNING, "cadvisor", rss_mib=2046),
                _ev("critical", 40, "report-exporter", EventType.LOG, "Kernel OOM killer terminated process python3 (pid 412, exit code 137) during export buffer allocation.", SeverityLevel.CRITICAL, "kernel-dmesg", exit_code=137),
                _ev("symptom_generic", 52, "api-gateway", EventType.LOG, "Upstream connection reset by peer while proxying /v2/reports/export.", SeverityLevel.ERROR, "nginx-ingress", status=502),
                _ev("symptom_generic", 70, "report-exporter", EventType.ALERT, "HTTP 5xx error rate reached 34% following worker container restarts.", SeverityLevel.CRITICAL, "alertmanager", error_pct=34.0),
                _ev("symptom_generic", 88, "report-exporter", EventType.METRIC, "Average response latency spiked to 6200ms during pod restart backoff.", SeverityLevel.WARNING, "prometheus", avg_ms=6200),
            ),
            notes="Monotonic RSS growth to container limit followed by OOM exit code 137.",
        ),
        ScenarioBlueprint(
            category="memory_exhaustion",
            root_cause="memory_exhaustion",
            title="Search indexer JVM heap exhaustion and GC thrashing",
            description="Search service became unresponsive as old-gen heap hit 99.6% capacity.",
            severity=SeverityLevel.HIGH,
            services_involved=("search-indexer", "search-api"),
            events=(
                _ev("background", 0, "metrics-collector", EventType.METRIC, "Disk IOPS on /var/log nominal at 140 req/s.", SeverityLevel.INFO, "node-exporter", iops=140),
                _ev("critical", 18, "search-indexer", EventType.METRIC, "JVM Old Gen heap occupancy reached 99.6% with Full GC pause consuming 92% of CPU time.", SeverityLevel.CRITICAL, "jmx-exporter", heap_pct=99.6),
                _ev("critical", 38, "search-indexer", EventType.LOG, "java.lang.OutOfMemoryError: Java heap space while materializing facet map.", SeverityLevel.CRITICAL, "jvm-logs", gc_overhead_pct=92),
                _ev("symptom_generic", 55, "search-api", EventType.METRIC, "P99 search query latency jumped from 45ms to 7400ms.", SeverityLevel.WARNING, "prometheus", p99_ms=7400),
                _ev("symptom_generic", 75, "search-api", EventType.ALERT, "HTTP 500 error spike on /api/search exceeding 12% threshold.", SeverityLevel.CRITICAL, "alertmanager", error_pct=14.2),
                _ev("symptom_generic", 92, "search-indexer", EventType.HEALTH_CHECK, "Health endpoint /actuator/health timed out after 3000ms.", SeverityLevel.ERROR, "kubelet", timeout_ms=3000),
                _ev("background", 110, "billing-cron", EventType.LOG, "Hourly tax table checksum verified cleanly.", SeverityLevel.INFO, "cron-logs", status="ok"),
            ),
            notes="Heap saturation and OutOfMemoryError caused severe latency and 500 errors.",
        ),
        ScenarioBlueprint(
            category="memory_exhaustion",
            root_cause="memory_exhaustion",
            title="Stream aggregator memory leak in session map",
            description="Telemetry aggregator exhausted host RAM and triggered swap thrashing.",
            severity=SeverityLevel.HIGH,
            services_involved=("stream-aggregator", "ingest-gateway"),
            events=(
                _ev("critical", 12, "stream-aggregator", EventType.METRIC, "Process virtual memory grew by 180MiB/min without release; free host memory dropped to 42MiB.", SeverityLevel.WARNING, "node-exporter", free_mib=42),
                _ev("background", 24, "dns-resolver", EventType.METRIC, "Internal DNS lookup latency steady at 1.9ms.", SeverityLevel.INFO, "coredns", p95_ms=1.9),
                _ev("critical", 44, "stream-aggregator", EventType.LOG, "MemoryError: unable to allocate 64.0 MiB array in session_window_cache.", SeverityLevel.CRITICAL, "worker-stderr", alloc_mib=64),
                _ev("symptom_specific", 62, "stream-aggregator", EventType.METRIC, "Major page faults jumped to 4800/s due to memory pressure.", SeverityLevel.ERROR, "cadvisor", page_faults_s=4800),
                _ev("symptom_generic", 78, "ingest-gateway", EventType.METRIC, "Request latency P95 rose from 65ms to 3900ms.", SeverityLevel.WARNING, "prometheus", p95_ms=3900),
                _ev("symptom_generic", 95, "ingest-gateway", EventType.ALERT, "High HTTP 503 error rate alert triggered for stream ingestion.", SeverityLevel.CRITICAL, "alertmanager", status=503),
            ),
            notes="Unbounded session map growth led to MemoryError and downstream 503s.",
        ),

        # 3. cpu_saturation (3 variations)
        ScenarioBlueprint(
            category="cpu_saturation",
            root_cause="cpu_saturation",
            title="Image thumbnailer CPU throttling under regex backtracking storm",
            description="Media worker saturated all allocated CPU cores during malformed filename parsing.",
            severity=SeverityLevel.HIGH,
            services_involved=("media-worker", "upload-api"),
            events=(
                _ev("background", 0, "postgres-replica", EventType.METRIC, "Replication lag nominal at 12ms.", SeverityLevel.INFO, "pg-exporter", lag_ms=12),
                _ev("critical", 20, "media-worker", EventType.METRIC, "CPU utilization pinned at 100.0% across 4 cores; CFS CPU throttling reached 84% of periods.", SeverityLevel.CRITICAL, "cadvisor", cpu_pct=100.0, throttled_pct=84.0),
                _ev("critical", 36, "media-worker", EventType.LOG, "Event loop blocked for 4280ms inside sanitize_filename catastrophic regex backtracking.", SeverityLevel.ERROR, "worker-logs", blocked_ms=4280),
                _ev("symptom_generic", 54, "upload-api", EventType.METRIC, "API P99 latency escalated from 150ms to 5400ms.", SeverityLevel.WARNING, "prometheus", p99_ms=5400),
                _ev("symptom_generic", 72, "upload-api", EventType.ALERT, "HTTP 500/504 error rate crossed 19% on /v1/media/upload.", SeverityLevel.CRITICAL, "alertmanager", error_pct=19.3),
                _ev("symptom_generic", 90, "media-worker", EventType.HEALTH_CHECK, "Kubelet health probe failed: context deadline exceeded.", SeverityLevel.ERROR, "kubelet", probe="liveness"),
            ),
            notes="Regex backtracking saturated CPU cores and throttled container scheduling.",
        ),
        ScenarioBlueprint(
            category="cpu_saturation",
            root_cause="cpu_saturation",
            title="Pricing engine thread spinlock exhausting host CPU",
            description="Pricing service hit 16.4 load average on 4-vCPU nodes due to busy-wait retry loop.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("pricing-engine", "cart-api"),
            events=(
                _ev("critical", 15, "pricing-engine", EventType.METRIC, "Host 1m load average reached 16.4 on 4-vCPU VM; user-space CPU at 98.7%.", SeverityLevel.CRITICAL, "node-exporter", load_1m=16.4, vcpus=4),
                _ev("critical", 30, "pricing-engine", EventType.TRACE, "Thread profiler shows 94% samples spinning in tight retry loop inside discount_eval().", SeverityLevel.ERROR, "py-spy", spin_pct=94),
                _ev("background", 42, "object-storage", EventType.HEALTH_CHECK, "S3 bucket health check succeeded with 200 OK.", SeverityLevel.INFO, "probe", status=200),
                _ev("symptom_generic", 60, "cart-api", EventType.METRIC, "Cart recalculation latency jumped from 80ms to 4100ms.", SeverityLevel.WARNING, "prometheus", latency_ms=4100),
                _ev("symptom_generic", 78, "cart-api", EventType.ALERT, "Elevated HTTP 500 responses exceeding 10% error threshold.", SeverityLevel.CRITICAL, "alertmanager", error_pct=13.5),
                _ev("symptom_generic", 94, "pricing-engine", EventType.LOG, "Worker failed to respond to heartbeat within 5000ms.", SeverityLevel.ERROR, "supervisor", timeout_ms=5000),
                _ev("background", 108, "log-shipper", EventType.METRIC, "FluentBit buffer occupancy steady at 6%.", SeverityLevel.INFO, "fluentbit", buffer_pct=6),
            ),
            notes="Tight busy-wait CPU loop caused severe run-queue contention and cart timeouts.",
        ),
        ScenarioBlueprint(
            category="cpu_saturation",
            root_cause="cpu_saturation",
            title="Crypto signing service starved by uncached bcrypt cost burst",
            description="Token signer saturated CPU during login spike with cost factor 15 hashing.",
            severity=SeverityLevel.HIGH,
            services_involved=("token-signer", "login-api"),
            events=(
                _ev("background", 0, "redis-session", EventType.METRIC, "Redis memory utilization steady at 38%.", SeverityLevel.INFO, "redis-exporter", mem_pct=38),
                _ev("critical", 18, "token-signer", EventType.METRIC, "CPU utilization sustained at 99.8% with run-queue length 38 threads.", SeverityLevel.CRITICAL, "node-exporter", cpu_pct=99.8, runq=38),
                _ev("critical", 35, "token-signer", EventType.LOG, "Thread pool saturated computing bcrypt cost=15 hashes without rate shedding.", SeverityLevel.WARNING, "auth-logs", cost=15),
                _ev("symptom_generic", 52, "login-api", EventType.METRIC, "Login endpoint P95 latency rose from 180ms to 6800ms.", SeverityLevel.WARNING, "prometheus", p95_ms=6800),
                _ev("symptom_generic", 70, "login-api", EventType.ALERT, "HTTP 503 service unavailable rate surpassed 22% on /oauth/token.", SeverityLevel.CRITICAL, "alertmanager", error_pct=22.1),
                _ev("symptom_generic", 86, "token-signer", EventType.HEALTH_CHECK, "Readiness check /readyz timed out after 2000ms.", SeverityLevel.ERROR, "kubelet", timeout_ms=2000),
            ),
            notes="CPU-bound hashing exhausted worker threads and starved readiness checks.",
        ),

        # 4. network_connectivity_failure (3 variations)
        ScenarioBlueprint(
            category="network_connectivity_failure",
            root_cause="network_connectivity_failure",
            title="Cross-AZ packet loss isolating backend payment nodes",
            description="Security group and switch interface degradation dropped packets between app and payment subnets.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("vpc-network", "payment-api", "checkout-api"),
            events=(
                _ev("background", 0, "metrics-router", EventType.METRIC, "Ingress TLS handshakes normal at 420/s.", SeverityLevel.INFO, "envoy", rps=420),
                _ev("critical", 20, "vpc-network", EventType.NETWORK, "Packet loss between zone-a and zone-b spiked from 0.0% to 46.5%; TCP retransmits surged 30x.", SeverityLevel.CRITICAL, "flow-monitor", packet_loss_pct=46.5),
                _ev("critical", 38, "checkout-api", EventType.NETWORK, "TCP SYN timeout connecting to payment-api (10.24.8.19:8443): EHOSTUNREACH / connect timed out.", SeverityLevel.ERROR, "net-probe", target="10.24.8.19:8443"),
                _ev("symptom_generic", 55, "checkout-api", EventType.METRIC, "P99 API latency increased from 130ms to 8100ms.", SeverityLevel.WARNING, "prometheus", p99_ms=8100),
                _ev("symptom_generic", 72, "checkout-api", EventType.ALERT, "HTTP 502/504 error rate exceeded 28% on /api/pay.", SeverityLevel.CRITICAL, "alertmanager", error_pct=28.4),
                _ev("symptom_generic", 90, "payment-api", EventType.HEALTH_CHECK, "Cross-zone health check failed with network unreachable.", SeverityLevel.ERROR, "consul", zone="zone-b"),
            ),
            notes="Network packet loss and TCP SYN timeouts caused downstream gateway failures.",
        ),
        ScenarioBlueprint(
            category="network_connectivity_failure",
            root_cause="network_connectivity_failure",
            title="CoreDNS lookup failure breaking internal service discovery",
            description="Misbehaving DNS forwarder caused NXDOMAIN/SERVFAIL responses across cluster services.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("coredns", "inventory-api", "storefront-web"),
            events=(
                _ev("critical", 15, "coredns", EventType.NETWORK, "DNS SERVFAIL error rate jumped to 64% on UDP port 53 for *.svc.cluster.local.", SeverityLevel.CRITICAL, "dns-metrics", servfail_pct=64.0),
                _ev("critical", 32, "storefront-web", EventType.LOG, "socket.gaierror: [Errno -3] Temporary failure in name resolution for inventory-api.internal.", SeverityLevel.ERROR, "app-logs", host="inventory-api.internal"),
                _ev("background", 45, "inventory-db", EventType.METRIC, "Database CPU steady at 21% and buffer cache hit ratio 99.2%.", SeverityLevel.INFO, "pg-exporter", cpu_pct=21),
                _ev("symptom_generic", 62, "storefront-web", EventType.METRIC, "Average page render latency surged to 3400ms.", SeverityLevel.WARNING, "prometheus", avg_ms=3400),
                _ev("symptom_generic", 80, "storefront-web", EventType.ALERT, "HTTP 500 internal error alert triggered on storefront product pages.", SeverityLevel.CRITICAL, "alertmanager", error_pct=41.0),
                _ev("symptom_generic", 95, "inventory-api", EventType.HEALTH_CHECK, "External synthetic check reported 503 Service Unavailable.", SeverityLevel.ERROR, "uptime-probe", status=503),
            ),
            notes="Internal DNS SERVFAIL prevented hostname resolution across healthy backend pods.",
        ),
        ScenarioBlueprint(
            category="network_connectivity_failure",
            root_cause="network_connectivity_failure",
            title="Firewall ACL block cutting off Kafka broker port 9092",
            description="Network ACL change blocked TCP traffic on port 9092 between producers and brokers.",
            severity=SeverityLevel.HIGH,
            services_involved=("network-acl", "event-producer", "analytics-api"),
            events=(
                _ev("background", 0, "analytics-api", EventType.LOG, "Nightly report cache warmup completed in 2.1s.", SeverityLevel.INFO, "app-logs", duration_s=2.1),
                _ev("critical", 25, "network-acl", EventType.CONFIG_CHANGE, "Applied subnet NACL rule DENY TCP port 9092 on subnet-private-c.", SeverityLevel.WARNING, "net-audit", port=9092),
                _ev("critical", 40, "event-producer", EventType.NETWORK, "ConnectionResetError / ECONNREFUSED on broker 10.10.4.12:9092; 100% socket writes dropped.", SeverityLevel.ERROR, "kafka-client", broker="10.10.4.12:9092"),
                _ev("symptom_generic", 58, "analytics-api", EventType.METRIC, "Request latency P95 grew from 90ms to 3200ms awaiting producer flush.", SeverityLevel.WARNING, "prometheus", p95_ms=3200),
                _ev("symptom_generic", 74, "analytics-api", EventType.ALERT, "HTTP 500 error spike reached 17% on /events/track.", SeverityLevel.CRITICAL, "alertmanager", error_pct=17.0),
                _ev("symptom_generic", 92, "event-producer", EventType.HEALTH_CHECK, "Producer health check degraded: 0 of 3 brokers reachable.", SeverityLevel.ERROR, "kubelet", brokers_up=0),
                _ev("background", 106, "redis-cache", EventType.METRIC, "Cache memory steady at 44%.", SeverityLevel.INFO, "redis-exporter", mem_pct=44),
            ),
            notes="Subnet NACL deny rule severed TCP connectivity on port 9092.",
        ),

        # 5. deployment_regression (3 variations)
        ScenarioBlueprint(
            category="deployment_regression",
            root_cause="deployment_regression",
            title="NullPointerException regression in checkout-service v3.8.0",
            description="Fresh canary deployment introduced an unhandled null coupon attribute crash.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("deployment", "checkout-service", "api-gateway"),
            events=(
                _ev("background", 0, "checkout-service", EventType.METRIC, "Pre-deploy baseline HTTP 500 rate 0.02% and P99 latency 105ms.", SeverityLevel.INFO, "prometheus", baseline_err_pct=0.02),
                _ev("critical", 22, "deployment", EventType.DEPLOYMENT, "Rolled out checkout-service image tag v3.8.0 (commit 9f41c2a) to 100% production pods.", SeverityLevel.INFO, "ci-cd", version="v3.8.0"),
                _ev("critical", 40, "checkout-service", EventType.LOG, "Unhandled TypeError: Cannot read properties of null (reading 'discountCents') in applyCoupon v3.8.0.", SeverityLevel.CRITICAL, "app-logs", version="v3.8.0"),
                _ev("symptom_generic", 58, "api-gateway", EventType.ALERT, "HTTP 500 error rate spiked from 0.02% to 38.5% immediately post-rollout.", SeverityLevel.CRITICAL, "alertmanager", error_pct=38.5),
                _ev("symptom_generic", 74, "checkout-service", EventType.METRIC, "P95 latency increased from 105ms to 1950ms due to crash retries.", SeverityLevel.WARNING, "prometheus", p95_ms=1950),
                _ev("symptom_generic", 90, "checkout-service", EventType.HEALTH_CHECK, "Pod restart count climbed to 9 within 2 minutes.", SeverityLevel.ERROR, "kubelet", restarts=9),
            ),
            notes="Deployment v3.8.0 directly introduced the crashing TypeError.",
        ),
        ScenarioBlueprint(
            category="deployment_regression",
            root_cause="deployment_regression",
            title="Broken schema migration compatibility in profile-api v2.3.1",
            description="Application deploy referenced renamed column user_handle before schema update.",
            severity=SeverityLevel.HIGH,
            services_involved=("deployment", "profile-api", "user-db"),
            events=(
                _ev("critical", 16, "deployment", EventType.DEPLOYMENT, "Deployed profile-api v2.3.1 querying column users.user_handle.", SeverityLevel.INFO, "github-actions", release="v2.3.1"),
                _ev("background", 26, "media-cdn", EventType.METRIC, "Static CDN origin hit ratio normal at 96.4%.", SeverityLevel.INFO, "cdn-metrics", hit_ratio=96.4),
                _ev("critical", 42, "profile-api", EventType.LOG, "psycopg.errors.UndefinedColumn: column users.user_handle does not exist (introduced in v2.3.1).", SeverityLevel.ERROR, "app-logs", sqlstate="42703"),
                _ev("symptom_generic", 60, "profile-api", EventType.ALERT, "HTTP 500 responses jumped to 45% on /api/profile.", SeverityLevel.CRITICAL, "alertmanager", error_pct=45.0),
                _ev("symptom_generic", 78, "profile-api", EventType.METRIC, "API P99 response latency climbed to 2400ms on retry storm.", SeverityLevel.WARNING, "prometheus", p99_ms=2400),
                _ev("symptom_generic", 96, "profile-api", EventType.HEALTH_CHECK, "Canary verification gate failed: error budget burn rate > 14x.", SeverityLevel.ERROR, "rollout-controller", burn_rate=14.2),
            ),
            notes="Code rollout v2.3.1 queried a nonexistent DB column.",
        ),
        ScenarioBlueprint(
            category="deployment_regression",
            root_cause="deployment_regression",
            title="Bad N+1 query regression in catalog-api v5.0.0",
            description="Release v5.0.0 replaced batched product lookups with per-item ORM queries.",
            severity=SeverityLevel.HIGH,
            services_involved=("deployment", "catalog-api", "catalog-db"),
            events=(
                _ev("background", 0, "email-service", EventType.LOG, "Transactional SMTP relay test passed.", SeverityLevel.INFO, "probe", status="ok"),
                _ev("critical", 20, "deployment", EventType.DEPLOYMENT, "Promoted catalog-api v5.0.0 modifying ProductListSerializer.", SeverityLevel.INFO, "argocd", version="v5.0.0"),
                _ev("critical", 44, "catalog-api", EventType.TRACE, "Single /v1/catalog request executed 420 sequential SELECT queries after v5.0.0 release.", SeverityLevel.ERROR, "otel-tracer", queries_per_req=420),
                _ev("symptom_specific", 62, "catalog-db", EventType.METRIC, "Read query throughput spiked 18x to 24,000 QPS.", SeverityLevel.WARNING, "pg-exporter", qps=24000),
                _ev("symptom_generic", 78, "catalog-api", EventType.METRIC, "P99 endpoint latency climbed from 85ms to 5300ms.", SeverityLevel.WARNING, "prometheus", p99_ms=5300),
                _ev("symptom_generic", 94, "catalog-api", EventType.ALERT, "HTTP 504 gateway timeouts exceeded 16% on /v1/catalog.", SeverityLevel.CRITICAL, "alertmanager", error_pct=16.2),
                _ev("background", 110, "auth-service", EventType.METRIC, "Token validation throughput normal at 600 req/s.", SeverityLevel.INFO, "prometheus", rps=600),
            ),
            notes="Release v5.0.0 introduced an N+1 query regression inflating latency and QPS.",
        ),

        # 6. cache_failure (3 variations)
        ScenarioBlueprint(
            category="cache_failure",
            root_cause="cache_failure",
            title="Redis cluster primary crash causing cache stampede",
            description="Redis primary node crashed and evicted hot session keys, flooding the origin database.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("redis-cluster", "product-api", "catalog-db"),
            events=(
                _ev("background", 0, "checkout-api", EventType.METRIC, "Checkout throughput normal at 180 req/s.", SeverityLevel.INFO, "prometheus", rps=180),
                _ev("critical", 18, "redis-cluster", EventType.LOG, "Redis primary node redis-01 unreachable (ConnectionRefusedError); cluster state FAIL.", SeverityLevel.CRITICAL, "redis-sentinel", node="redis-01"),
                _ev("critical", 35, "product-api", EventType.METRIC, "Cache hit ratio plunged from 94.5% to 0.0%; origin fallback queries spiked 12x.", SeverityLevel.ERROR, "cache-metrics", hit_ratio_pct=0.0),
                _ev("symptom_specific", 52, "catalog-db", EventType.METRIC, "Database CPU climbed from 28% to 91% from uncached read stampede.", SeverityLevel.WARNING, "rds-exporter", cpu_pct=91),
                _ev("symptom_generic", 70, "product-api", EventType.METRIC, "API P99 latency jumped from 35ms to 4600ms.", SeverityLevel.WARNING, "prometheus", p99_ms=4600),
                _ev("symptom_generic", 88, "product-api", EventType.ALERT, "HTTP 500/503 errors crossed 24% threshold.", SeverityLevel.CRITICAL, "alertmanager", error_pct=24.3),
            ),
            notes="Redis node failure collapsed cache hit ratio and triggered DB read stampede.",
        ),
        ScenarioBlueprint(
            category="cache_failure",
            root_cause="cache_failure",
            title="Memcached aggressive LRU eviction storm from maxmemory mis-sizing",
            description="Cache hit rate collapsed under rapid key evictions, overloading downstream APIs.",
            severity=SeverityLevel.HIGH,
            services_involved=("memcached", "session-api", "user-db"),
            events=(
                _ev("critical", 16, "memcached", EventType.METRIC, "Evictions surged to 14,500 keys/sec with cache hit ratio dropping from 91% to 11%.", SeverityLevel.ERROR, "memcached-exporter", evictions_s=14500, hit_pct=11.0),
                _ev("critical", 34, "memcached", EventType.LOG, "SERVER_ERROR out of memory storing item; slab class 12 exhausted.", SeverityLevel.ERROR, "memcached-logs", slab=12),
                _ev("background", 48, "payment-gateway", EventType.HEALTH_CHECK, "External processor ping OK (42ms).", SeverityLevel.INFO, "probe", rtt_ms=42),
                _ev("symptom_generic", 65, "session-api", EventType.METRIC, "Session lookup latency P95 increased from 18ms to 2900ms.", SeverityLevel.WARNING, "prometheus", p95_ms=2900),
                _ev("symptom_generic", 82, "session-api", EventType.ALERT, "HTTP 500 error spike reached 14% on /api/session.", SeverityLevel.CRITICAL, "alertmanager", error_pct=14.0),
                _ev("symptom_generic", 98, "session-api", EventType.HEALTH_CHECK, "Readiness check marked session-api degraded due to high response latency.", SeverityLevel.ERROR, "kubelet", status="degraded"),
            ),
            notes="Memcached slab exhaustion and eviction storm caused hit-rate collapse.",
        ),
        ScenarioBlueprint(
            category="cache_failure",
            root_cause="cache_failure",
            title="Accidental global Redis FLUSHALL triggering origin overload",
            description="Automated maintenance script flushed entire Redis keyspace during peak hours.",
            severity=SeverityLevel.HIGH,
            services_involved=("redis-cache", "feed-api", "feed-db"),
            events=(
                _ev("background", 0, "search-api", EventType.METRIC, "Search latency stable at 52ms.", SeverityLevel.INFO, "prometheus", p95_ms=52),
                _ev("critical", 22, "redis-cache", EventType.LOG, "Command FLUSHALL executed by admin-maintenance-job; 2,400,000 keys purged.", SeverityLevel.CRITICAL, "redis-audit", keys_purged=2400000),
                _ev("critical", 38, "feed-api", EventType.METRIC, "Cache miss rate jumped from 4% to 98.7% within 15 seconds.", SeverityLevel.ERROR, "prometheus", miss_pct=98.7),
                _ev("symptom_specific", 55, "feed-db", EventType.METRIC, "Origin read IOPS saturated storage ceiling at 9500 IOPS.", SeverityLevel.WARNING, "rds-exporter", iops=9500),
                _ev("symptom_generic", 74, "feed-api", EventType.METRIC, "P99 API latency climbed from 60ms to 5700ms.", SeverityLevel.WARNING, "prometheus", p99_ms=5700),
                _ev("symptom_generic", 92, "feed-api", EventType.ALERT, "HTTP 503 error rate reached 19% across feed-api.", SeverityLevel.CRITICAL, "alertmanager", error_pct=19.0),
                _ev("background", 108, "metrics-agent", EventType.LOG, "Scrape interval completed cleanly in 180ms.", SeverityLevel.INFO, "prometheus", scrape_ms=180),
            ),
            notes="FLUSHALL emptied the cache keyspace, causing a 98.7% miss spike.",
        ),

        # 7. disk_capacity_exhaustion (3 variations)
        ScenarioBlueprint(
            category="disk_capacity_exhaustion",
            root_cause="disk_capacity_exhaustion",
            title="Database WAL volume 100% full halting transactions",
            description="Unrotated debug logs and WAL segments filled /var/lib/postgresql to 100% capacity.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("postgres-db", "ledger-api"),
            events=(
                _ev("background", 0, "redis-cache", EventType.HEALTH_CHECK, "Redis ping PONG OK.", SeverityLevel.INFO, "probe", status="ok"),
                _ev("critical", 20, "postgres-db", EventType.METRIC, "Filesystem /var/lib/postgresql reached 100.0% used (0 bytes available).", SeverityLevel.CRITICAL, "node-exporter", mount="/var/lib/postgresql", used_pct=100.0),
                _ev("critical", 38, "postgres-db", EventType.LOG, "PANIC: could not write to file pg_wal/000000010000004A: No space left on device (ENOSPC).", SeverityLevel.CRITICAL, "postgres-logs", errno="ENOSPC"),
                _ev("symptom_generic", 56, "ledger-api", EventType.LOG, "Write transaction failed with database I/O error.", SeverityLevel.ERROR, "app-logs", op="commit"),
                _ev("symptom_generic", 72, "ledger-api", EventType.ALERT, "HTTP 500 error rate spiked to 52% on write endpoints.", SeverityLevel.CRITICAL, "alertmanager", error_pct=52.0),
                _ev("symptom_generic", 88, "ledger-api", EventType.METRIC, "P95 request duration increased to 3100ms.", SeverityLevel.WARNING, "prometheus", p95_ms=3100),
            ),
            notes="100% disk full on postgres WAL volume caused ENOSPC panics.",
        ),
        ScenarioBlueprint(
            category="disk_capacity_exhaustion",
            root_cause="disk_capacity_exhaustion",
            title="Root filesystem inode exhaustion blocking temp file creation",
            description="Millions of uncleaned session temp files exhausted 100% of ext4 inodes on /tmp.",
            severity=SeverityLevel.HIGH,
            services_involved=("upload-service", "ingress-proxy"),
            events=(
                _ev("critical", 15, "upload-service", EventType.METRIC, "Inode utilization on /tmp hit 100.0% (4,194,304 / 4,194,304 inodes allocated).", SeverityLevel.CRITICAL, "node-exporter", inode_pct=100.0),
                _ev("critical", 32, "upload-service", EventType.LOG, "OSError: [Errno 28] No space left on device while creating /tmp/upload_chunk_9921.", SeverityLevel.ERROR, "app-logs", errno=28),
                _ev("background", 46, "auth-api", EventType.METRIC, "Auth error rate steady at 0.01%.", SeverityLevel.INFO, "prometheus", error_pct=0.01),
                _ev("symptom_generic", 64, "ingress-proxy", EventType.METRIC, "P99 upload latency surged to 4300ms.", SeverityLevel.WARNING, "envoy", p99_ms=4300),
                _ev("symptom_generic", 80, "upload-service", EventType.ALERT, "HTTP 500 error alert triggered on /v1/files.", SeverityLevel.CRITICAL, "alertmanager", error_pct=31.0),
                _ev("symptom_generic", 96, "upload-service", EventType.HEALTH_CHECK, "Health probe failed unable to touch readiness lockfile.", SeverityLevel.ERROR, "kubelet", probe="readiness"),
            ),
            notes="100% inode exhaustion triggered Errno 28 even with raw block space remaining.",
        ),
        ScenarioBlueprint(
            category="disk_capacity_exhaustion",
            root_cause="disk_capacity_exhaustion",
            title="Kafka broker log volume full stopping message appends",
            description="Retention misconfiguration left Kafka /data/kafka partition at 100% capacity.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("kafka-broker", "telemetry-api"),
            events=(
                _ev("background", 0, "cron-scheduler", EventType.LOG, "Hourly cleanup job started cleanly on worker-02.", SeverityLevel.INFO, "cron", host="worker-02"),
                _ev("critical", 20, "kafka-broker", EventType.METRIC, "Disk usage on /data/kafka reached 100.0% (500GiB / 500GiB).", SeverityLevel.CRITICAL, "node-exporter", used_pct=100.0),
                _ev("critical", 38, "kafka-broker", EventType.LOG, "Uncaught exception in log segment append: java.io.IOException: No space left on device; broker shutting down.", SeverityLevel.CRITICAL, "kafka-logs", topic="events-raw"),
                _ev("symptom_generic", 58, "telemetry-api", EventType.METRIC, "API P95 latency rose from 40ms to 4800ms waiting on acks.", SeverityLevel.WARNING, "prometheus", p95_ms=4800),
                _ev("symptom_generic", 75, "telemetry-api", EventType.ALERT, "HTTP 500/503 errors spiked to 29% on /ingest.", SeverityLevel.CRITICAL, "alertmanager", error_pct=29.0),
                _ev("symptom_generic", 92, "kafka-broker", EventType.HEALTH_CHECK, "Broker readiness probe failed on port 9092.", SeverityLevel.ERROR, "kubelet", port=9092),
                _ev("background", 108, "dns-service", EventType.METRIC, "DNS QPS nominal at 230/s.", SeverityLevel.INFO, "coredns", qps=230),
            ),
            notes="Full disk on Kafka log volume crashed broker append path.",
        ),

        # 8. service_dependency_timeout (3 variations)
        ScenarioBlueprint(
            category="service_dependency_timeout",
            root_cause="service_dependency_timeout",
            title="External payment provider API stalls exhausting checkout threads",
            description="Third-party Stripe-like payment gateway hung for 30s+, stalling checkout workers.",
            severity=SeverityLevel.HIGH,
            services_involved=("fraud-gateway-ext", "payment-service", "checkout-api"),
            events=(
                _ev("background", 0, "catalog-api", EventType.METRIC, "Catalog cache hit ratio healthy at 95.1%.", SeverityLevel.INFO, "prometheus", hit_pct=95.1),
                _ev("critical", 22, "payment-service", EventType.TRACE, "Outbound HTTPS POST https://psp.partner.example/charge timed out after 30000ms (upstream stall).", SeverityLevel.ERROR, "otel-tracer", upstream="psp.partner.example", timeout_ms=30000),
                _ev("critical", 40, "fraud-gateway-ext", EventType.METRIC, "Partner dependency response P99 spiked from 240ms to 31500ms.", SeverityLevel.CRITICAL, "egress-proxy", p99_ms=31500),
                _ev("symptom_generic", 60, "checkout-api", EventType.METRIC, "Checkout API P99 latency jumped from 320ms to 12400ms waiting on payment-service.", SeverityLevel.WARNING, "prometheus", p99_ms=12400),
                _ev("symptom_generic", 78, "checkout-api", EventType.ALERT, "HTTP 504 Gateway Timeout rate reached 27% on /checkout/confirm.", SeverityLevel.CRITICAL, "alertmanager", error_pct=27.2),
                _ev("symptom_generic", 95, "payment-service", EventType.HEALTH_CHECK, "Worker thread pool saturated; health probe returned HTTP 503.", SeverityLevel.ERROR, "kubelet", status=503),
            ),
            notes="Slow upstream payment dependency timed out at 30s and cascaded to checkout.",
        ),
        ScenarioBlueprint(
            category="service_dependency_timeout",
            root_cause="service_dependency_timeout",
            title="Downstream tax calculation microservice RPC deadline exceeded",
            description="Tax-service hung on unindexed lookup, tripping gRPC DEADLINE_EXCEEDED in cart-service.",
            severity=SeverityLevel.HIGH,
            services_involved=("tax-service", "cart-service", "api-gateway"),
            events=(
                _ev("critical", 16, "tax-service", EventType.METRIC, "Internal tax-service processing P99 degraded from 25ms to 9400ms.", SeverityLevel.ERROR, "prometheus", p99_ms=9400),
                _ev("critical", 34, "cart-service", EventType.LOG, "grpc.RpcError: StatusCode.DEADLINE_EXCEEDED calling tax-service:50051 after 2000ms.", SeverityLevel.ERROR, "cart-logs", deadline_ms=2000),
                _ev("background", 48, "cdn-edge", EventType.METRIC, "Edge bandwidth utilization steady at 310 Mbps.", SeverityLevel.INFO, "cdn-metrics", mbps=310),
                _ev("symptom_generic", 66, "api-gateway", EventType.METRIC, "Gateway /cart/total latency jumped to 2600ms.", SeverityLevel.WARNING, "envoy", latency_ms=2600),
                _ev("symptom_generic", 82, "cart-service", EventType.ALERT, "HTTP 500/504 error rate exceeded 18% on cart calculations.", SeverityLevel.CRITICAL, "alertmanager", error_pct=18.5),
                _ev("symptom_generic", 98, "cart-service", EventType.HEALTH_CHECK, "Dependency readiness probe reported tax-service circuit breaker OPEN.", SeverityLevel.WARNING, "circuit-breaker", state="OPEN"),
            ),
            notes="gRPC DEADLINE_EXCEEDED calling degraded downstream tax-service.",
        ),
        ScenarioBlueprint(
            category="service_dependency_timeout",
            root_cause="service_dependency_timeout",
            title="Upstream shipping rate API hang without circuit breaker",
            description="Carrier rate API stalled indefinitely, pinning fulfillment-api HTTP client connections.",
            severity=SeverityLevel.HIGH,
            services_involved=("carrier-rate-api", "fulfillment-api", "order-web"),
            events=(
                _ev("background", 0, "session-store", EventType.METRIC, "Active user sessions normal at 4,120.", SeverityLevel.INFO, "redis-exporter", sessions=4120),
                _ev("critical", 20, "fulfillment-api", EventType.LOG, "ReadTimeoutError calling upstream carrier-rate-api/quote after 15000ms wait.", SeverityLevel.ERROR, "app-logs", timeout_ms=15000),
                _ev("critical", 38, "carrier-rate-api", EventType.TRACE, "Upstream span carrier-rate-api/quote stalled 15.2s before socket close.", SeverityLevel.CRITICAL, "otel-tracer", span_ms=15200),
                _ev("symptom_generic", 56, "order-web", EventType.METRIC, "Order web P95 latency rose from 140ms to 15400ms.", SeverityLevel.WARNING, "prometheus", p95_ms=15400),
                _ev("symptom_generic", 74, "order-web", EventType.ALERT, "HTTP 504 gateway timeout rate reached 33% on /shipping/rates.", SeverityLevel.CRITICAL, "alertmanager", error_pct=33.0),
                _ev("symptom_generic", 92, "fulfillment-api", EventType.HEALTH_CHECK, "Health check degraded due to exhausted outbound connection slots.", SeverityLevel.ERROR, "kubelet", slots_free=0),
                _ev("background", 108, "metrics-exporter", EventType.LOG, "Prometheus target scrape succeeded.", SeverityLevel.INFO, "prometheus", status="up"),
            ),
            notes="Upstream carrier-rate-api ReadTimeoutError stalled fulfillment workers.",
        ),

        # 9. auth_permission_misconfiguration (3 variations)
        ScenarioBlueprint(
            category="auth_permission_misconfiguration",
            root_cause="auth_permission_misconfiguration",
            title="Expired JWT signing key rotation breaking service auth",
            description="Auth issuer rotated signing key without publishing new kid to JWKS endpoint.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("auth-issuer", "api-gateway", "orders-api"),
            events=(
                _ev("background", 0, "orders-db", EventType.METRIC, "Database query latency normal at 6.5ms.", SeverityLevel.INFO, "pg-exporter", p95_ms=6.5),
                _ev("critical", 18, "auth-issuer", EventType.CONFIG_CHANGE, "Rotated JWT signing key to kid=key-2026-02 without updating public JWKS cache.", SeverityLevel.WARNING, "iam-audit", kid="key-2026-02"),
                _ev("critical", 34, "api-gateway", EventType.LOG, "JWT signature verification failed: unknown key ID 'key-2026-02'; returning 401 Unauthorized.", SeverityLevel.ERROR, "envoy-auth", status=401),
                _ev("symptom_generic", 52, "orders-api", EventType.ALERT, "HTTP 401/500 failure rate spiked to 89% across authenticated endpoints.", SeverityLevel.CRITICAL, "alertmanager", error_pct=89.0),
                _ev("symptom_generic", 68, "api-gateway", EventType.METRIC, "Gateway error response rate jumped while normal business throughput dropped 90%.", SeverityLevel.WARNING, "prometheus", drop_pct=90),
                _ev("symptom_generic", 86, "orders-api", EventType.HEALTH_CHECK, "Authenticated synthetic login probe failed with 401 Unauthorized.", SeverityLevel.CRITICAL, "synthetic-probe", status=401),
            ),
            notes="JWT key rotation mismatch broke signature validation across services.",
        ),
        ScenarioBlueprint(
            category="auth_permission_misconfiguration",
            root_cause="auth_permission_misconfiguration",
            title="IAM role policy change revoking S3 read/write permissions",
            description="Tightened IAM policy removed s3:PutObject and s3:GetObject for media-service.",
            severity=SeverityLevel.HIGH,
            services_involved=("iam-policy", "media-service", "web-api"),
            events=(
                _ev("critical", 15, "iam-policy", EventType.CONFIG_CHANGE, "Updated IAM role media-service-prod-role removing s3:PutObject on bucket prod-media-assets.", SeverityLevel.WARNING, "cloud-audit", iam_role="media-service-prod-role"),
                _ev("critical", 32, "media-service", EventType.LOG, "AccessDenied (403 Forbidden): User arn:iam::role/media-service-prod-role is not authorized to perform s3:PutObject.", SeverityLevel.ERROR, "app-logs", code="AccessDenied"),
                _ev("background", 46, "billing-worker", EventType.LOG, "Batch ledger reconciliation finished with 0 discrepancies.", SeverityLevel.INFO, "worker-logs", status="clean"),
                _ev("symptom_generic", 64, "web-api", EventType.ALERT, "HTTP 500 error rate spiked to 26% on media upload routes.", SeverityLevel.CRITICAL, "alertmanager", error_pct=26.0),
                _ev("symptom_generic", 82, "web-api", EventType.METRIC, "Upload API P95 latency rose due to client retries.", SeverityLevel.WARNING, "prometheus", p95_ms=2100),
                _ev("symptom_generic", 98, "media-service", EventType.HEALTH_CHECK, "Storage dependency check failed with HTTP 403 Forbidden.", SeverityLevel.ERROR, "kubelet", status=403),
            ),
            notes="IAM role modification revoked required S3 bucket permissions.",
        ),
        ScenarioBlueprint(
            category="auth_permission_misconfiguration",
            root_cause="auth_permission_misconfiguration",
            title="Rotated DB password mismatch after secret sync failure",
            description="Secret manager rotated service DB password while deployment retained stale credentials.",
            severity=SeverityLevel.CRITICAL,
            services_involved=("secrets-manager", "inventory-service", "inventory-db"),
            events=(
                _ev("background", 0, "cache-proxy", EventType.METRIC, "Cache memory utilization steady at 51%.", SeverityLevel.INFO, "redis-exporter", mem_pct=51),
                _ev("critical", 20, "secrets-manager", EventType.CONFIG_CHANGE, "Rotated secret prod/inventory-db/password to version v19 without pod restart.", SeverityLevel.INFO, "vault-audit", secret_version="v19"),
                _ev("critical", 36, "inventory-db", EventType.LOG, "FATAL: password authentication failed for user 'inventory_svc' (28P01).", SeverityLevel.CRITICAL, "postgres-logs", sqlstate="28P01"),
                _ev("symptom_generic", 55, "inventory-service", EventType.ALERT, "HTTP 500 error spike reached 48% on /api/inventory.", SeverityLevel.CRITICAL, "alertmanager", error_pct=48.0),
                _ev("symptom_generic", 72, "inventory-service", EventType.METRIC, "P95 request latency increased from 55ms to 2750ms on connection retries.", SeverityLevel.WARNING, "prometheus", p95_ms=2750),
                _ev("symptom_generic", 90, "inventory-service", EventType.HEALTH_CHECK, "Readiness probe failed: DB auth check rejected.", SeverityLevel.ERROR, "kubelet", probe="readiness"),
                _ev("background", 105, "cdn-edge", EventType.HEALTH_CHECK, "Static edge probe passed.", SeverityLevel.INFO, "probe", status=200),
            ),
            notes="Password rotation desync caused 28P01 authentication rejections.",
        ),

        # 10. queue_backlog (3 variations)
        ScenarioBlueprint(
            category="queue_backlog",
            root_cause="queue_backlog",
            title="RabbitMQ consumer group stalled causing unbounded message lag",
            description="Order-fulfillment queue backed up to 85,000 messages after worker pods scaled to zero.",
            severity=SeverityLevel.HIGH,
            services_involved=("rabbitmq", "fulfillment-worker", "order-api"),
            events=(
                _ev("background", 0, "auth-api", EventType.METRIC, "Token issuance steady at 310/s.", SeverityLevel.INFO, "prometheus", rps=310),
                _ev("critical", 18, "rabbitmq", EventType.METRIC, "Queue 'orders.fulfill' depth grew from 12 to 85,400 messages; active consumers = 0.", SeverityLevel.CRITICAL, "rabbitmq-exporter", queue_depth=85400, consumers=0),
                _ev("critical", 36, "fulfillment-worker", EventType.LOG, "Consumer deployment scaled to 0 replicas after misconfigured HPA metric rule.", SeverityLevel.ERROR, "k8s-events", replicas=0),
                _ev("symptom_generic", 54, "order-api", EventType.METRIC, "End-to-end order confirmation latency climbed from 400ms to 45000ms.", SeverityLevel.WARNING, "prometheus", latency_ms=45000),
                _ev("symptom_generic", 72, "order-api", EventType.ALERT, "HTTP 503/504 timeout alert firing on synchronous order status polls.", SeverityLevel.CRITICAL, "alertmanager", error_pct=23.0),
                _ev("symptom_generic", 90, "rabbitmq", EventType.HEALTH_CHECK, "Queue SLA monitor breached: oldest unacked message age 340s.", SeverityLevel.ERROR, "sla-probe", age_s=340),
            ),
            notes="Zero active queue consumers caused 85k message backlog and processing timeouts.",
        ),
        ScenarioBlueprint(
            category="queue_backlog",
            root_cause="queue_backlog",
            title="Poison-pill message blocking SQS worker prefetch pipeline",
            description="Malformed JSON event without dead-letter redrive looped endlessly in webhook consumers.",
            severity=SeverityLevel.HIGH,
            services_involved=("sqs-queue", "webhook-consumer", "webhook-api"),
            events=(
                _ev("critical", 16, "webhook-consumer", EventType.LOG, "Poison message msg-881a failed JSON decode 42 times in a row without DLQ redrive, blocking worker slots.", SeverityLevel.ERROR, "worker-logs", retries=42),
                _ev("critical", 34, "sqs-queue", EventType.METRIC, "ApproximateNumberOfMessagesVisible spiked from 20 to 41,200; oldest message age 620s.", SeverityLevel.CRITICAL, "queue-exporter", backlog=41200),
                _ev("background", 48, "metrics-db", EventType.METRIC, "Time-series write latency nominal at 11ms.", SeverityLevel.INFO, "prometheus", p95_ms=11),
                _ev("symptom_generic", 65, "webhook-api", EventType.METRIC, "Webhook delivery latency P99 increased to 9800ms.", SeverityLevel.WARNING, "prometheus", p99_ms=9800),
                _ev("symptom_generic", 82, "webhook-api", EventType.ALERT, "HTTP 500/503 error rate exceeded 15% due to backpressure.", SeverityLevel.CRITICAL, "alertmanager", error_pct=15.8),
                _ev("symptom_generic", 98, "webhook-consumer", EventType.HEALTH_CHECK, "Worker queue lag health check failed (lag > 10,000).", SeverityLevel.ERROR, "kubelet", lag=41200),
            ),
            notes="Unchecked poison-pill message retry loop starved consumer capacity and grew backlog.",
        ),
        ScenarioBlueprint(
            category="queue_backlog",
            root_cause="queue_backlog",
            title="Kafka consumer rebalance storm stalling billing stream",
            description="Slow batch processing exceeded max.poll.interval.ms, causing continuous consumer group rebalances.",
            severity=SeverityLevel.HIGH,
            services_involved=("kafka-group", "billing-consumer", "billing-api"),
            events=(
                _ev("background", 0, "storage-gateway", EventType.HEALTH_CHECK, "Object store health probe passed (200 OK).", SeverityLevel.INFO, "probe", status=200),
                _ev("critical", 20, "billing-consumer", EventType.LOG, "Kafka consumer kicked out of group 'billing-v1' after max.poll.interval.ms=300000 exceeded; rebalance storm active.", SeverityLevel.ERROR, "kafka-consumer", max_poll_ms=300000),
                _ev("critical", 38, "kafka-group", EventType.METRIC, "Consumer group 'billing-v1' lag surged from 45 to 124,000 offsets across 12 partitions.", SeverityLevel.CRITICAL, "burrow", lag=124000),
                _ev("symptom_generic", 56, "billing-api", EventType.METRIC, "Invoice status P95 API latency rose from 110ms to 6400ms.", SeverityLevel.WARNING, "prometheus", p95_ms=6400),
                _ev("symptom_generic", 74, "billing-api", EventType.ALERT, "HTTP 503 backpressure errors exceeded 20% threshold.", SeverityLevel.CRITICAL, "alertmanager", error_pct=20.4),
                _ev("symptom_generic", 92, "billing-consumer", EventType.HEALTH_CHECK, "Readiness check failed: consumer stuck in PreparingRebalance state.", SeverityLevel.ERROR, "kubelet", state="PreparingRebalance"),
                _ev("background", 108, "ingress-gw", EventType.METRIC, "TLS certificate validity 180 days remaining.", SeverityLevel.INFO, "cert-monitor", days_left=180),
            ),
            notes="Continuous consumer group rebalancing halted offset commits and built 124k lag.",
        ),
    ]


def _format_timestamp_variant(ts: datetime, tz_variant: int) -> str:
    """Format timestamp deterministically as Z, +00:00, or +05:30 ISO-8601 string."""
    if tz_variant == 1:
        return ts.astimezone(timezone.utc).isoformat()
    if tz_variant == 2:
        ist_tz = timezone(timedelta(hours=5, minutes=30))
        return ts.astimezone(ist_tz).isoformat()
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_synthetic_dataset(
    output_dir: Path | str = DEFAULT_SYNTHETIC_DIR,
    *,
    seed: int = DEFAULT_SEED,
    overwrite: bool = True,
) -> DatasetManifest:
    """Generate 30 deterministic synthetic incidents and isolated evaluator ground-truth files."""
    rng = random.Random(seed)
    base_dir = Path(output_dir)
    incidents_dir = base_dir / "incidents"
    gt_dir = base_dir / "ground_truth"
    incidents_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    blueprints = _build_blueprints()
    if len(blueprints) != 30:
        raise RuntimeError(f"Expected 30 scenario blueprints, found {len(blueprints)}")

    category_counts: dict[str, int] = {cat: 0 for cat in INCIDENT_CATEGORIES}
    manifest_entries: list[ManifestEntry] = []
    shuffled_ids: list[str] = []

    base_anchor = datetime(2026, 1, 15, 8, 0, 0, tzinfo=timezone.utc)

    for idx, blueprint in enumerate(blueprints, start=1):
        incident_id = f"INC-{idx:03d}"
        category_counts[blueprint.category] = category_counts.get(blueprint.category, 0) + 1

        # Deterministic incident start window spaced across Jan-Feb 2026
        incident_start = base_anchor + timedelta(hours=idx * 17, minutes=rng.randint(0, 45))
        tz_variant = 2 if idx % 7 == 0 else (1 if idx % 5 == 0 else 0)

        # Build event items with small deterministic jitter (+0..4s) preserving causal order
        jittered_events: list[tuple[EventSpec, datetime]] = []
        last_offset = -1
        for ev_spec in blueprint.events:
            jitter = rng.randint(0, 3)
            eff_offset = max(last_offset + 2, ev_spec.offset_seconds + jitter)
            last_offset = eff_offset
            ev_ts = incident_start + timedelta(seconds=eff_offset)
            jittered_events.append((ev_spec, ev_ts))

        # Deterministically shuffle raw arrival order on ~50% of scenarios so timeline
        # sorting is genuinely tested and evidence IDs do not leak chronological order.
        should_shuffle = rng.random() < 0.55
        if should_shuffle:
            rng.shuffle(jittered_events)
            # Verify shuffle actually perturbed order; if not, swap two items cleanly.
            if len(jittered_events) >= 2 and all(
                jittered_events[i][1] <= jittered_events[i + 1][1]
                for i in range(len(jittered_events) - 1)
            ):
                jittered_events[0], jittered_events[-1] = jittered_events[-1], jittered_events[0]
            shuffled_ids.append(incident_id)

        evidence_dicts: list[dict[str, Any]] = []
        critical_ids: list[str] = []
        supporting_ids: list[str] = []

        for ev_num, (ev_spec, ev_ts) in enumerate(jittered_events, start=1):
            ev_id = f"E{ev_num:03d}"
            evidence_dicts.append(
                {
                    "id": ev_id,
                    "timestamp": _format_timestamp_variant(ev_ts, tz_variant),
                    "service": ev_spec.service,
                    "event_type": ev_spec.event_type.value,
                    "description": ev_spec.description,
                    "severity": ev_spec.severity.value,
                    "source": ev_spec.source,
                    "metadata": dict(ev_spec.metadata),
                }
            )
            if ev_spec.role == "critical":
                critical_ids.append(ev_id)
            elif ev_spec.role in {"symptom_specific", "symptom_generic"}:
                supporting_ids.append(ev_id)

        reported_at = incident_start + timedelta(seconds=last_offset + 30)
        incident_payload: dict[str, Any] = {
            "incident_id": incident_id,
            "title": blueprint.title,
            "description": blueprint.description,
            "reported_at": _format_timestamp_variant(reported_at, tz_variant),
            "severity": blueprint.severity.value,
            "services_involved": list(blueprint.services_involved),
            "evidence": evidence_dicts,
        }

        # Enforce strict Phase 2 schema validation & zero ground-truth leakage before writing
        validation_res = validate_incident_data(incident_payload, source_format="dict")
        if not validation_res.is_valid or validation_res.incident is None:
            raise ValueError(
                f"Generated incident {incident_id} failed validation: {validation_res.issues}"
            )

        gt_record = GroundTruthRecord(
            incident_id=incident_id,
            root_cause=blueprint.root_cause,
            critical_evidence_ids=critical_ids,
            supporting_evidence_ids=supporting_ids,
            contradictory_evidence_ids=[],
            expected_abstain=False,
            category=blueprint.category,
            notes=blueprint.notes,
        )

        inc_path = incidents_dir / f"{incident_id}.json"
        gt_path = gt_dir / f"{incident_id}_gt.json"

        if not overwrite and (inc_path.exists() or gt_path.exists()):
            raise FileExistsError(f"Refusing to overwrite existing dataset file for {incident_id}")

        inc_path.write_text(json.dumps(incident_payload, indent=2), encoding="utf-8")
        gt_path.write_text(gt_record.model_dump_json(indent=2), encoding="utf-8")

        manifest_entries.append(
            ManifestEntry(
                incident_id=incident_id,
                category=blueprint.category,
                root_cause=blueprint.root_cause,
                incident_file=str(Path("incidents") / inc_path.name),
                ground_truth_file=str(Path("ground_truth") / gt_path.name),
                evidence_count=len(evidence_dicts),
                shuffled_raw_order=should_shuffle,
            )
        )

    manifest = DatasetManifest(
        dataset_version=DATASET_VERSION,
        seed=seed,
        total_incidents=len(manifest_entries),
        category_counts=category_counts,
        shuffled_incident_ids=shuffled_ids,
        entries=manifest_entries,
    )
    manifest_path = gt_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        "synthetic_dataset_generated dir=%s total=%d seed=%d shuffled=%d",
        base_dir,
        len(manifest_entries),
        seed,
        len(shuffled_ids),
    )
    return manifest


def load_synthetic_incidents(
    incidents_dir: Path | str = DEFAULT_INCIDENTS_DIR,
) -> list[IncidentInput]:
    """Load and strictly validate all LLM-visible synthetic incident JSON files."""
    dir_path = Path(incidents_dir)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Incidents directory not found: {dir_path}")

    incidents: list[IncidentInput] = []
    for file_path in sorted(dir_path.glob("INC-*.json")):
        result = load_incident_file(file_path, strict=True)
        if result.incident is None:
            raise ValueError(f"Incident file {file_path} produced no validated IncidentInput")
        incidents.append(result.incident)

    logger.info("loaded_synthetic_incidents dir=%s count=%d", dir_path, len(incidents))
    return incidents


def load_synthetic_ground_truth(
    gt_dir: Path | str = DEFAULT_GROUND_TRUTH_DIR,
) -> dict[str, GroundTruthRecord]:
    """Load all evaluator-only synthetic ground-truth files keyed by incident_id."""
    dir_path = Path(gt_dir)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Ground-truth directory not found: {dir_path}")

    records: dict[str, GroundTruthRecord] = {}
    for file_path in sorted(dir_path.glob("INC-*_gt.json")):
        gt = load_ground_truth(file_path)
        if gt.incident_id in records:
            raise ValueError(f"Duplicate ground-truth incident_id: {gt.incident_id}")
        records[gt.incident_id] = gt

    logger.info("loaded_synthetic_ground_truth dir=%s count=%d", dir_path, len(records))
    return records


def verify_dataset_integrity(
    synthetic_dir: Path | str = DEFAULT_SYNTHETIC_DIR,
) -> DatasetVerificationSummary:
    """Verify strict isolation, 1-to-1 GT pairing, and valid cited evidence IDs across dataset."""
    base_dir = Path(synthetic_dir)
    incidents_dir = base_dir / "incidents"
    gt_dir = base_dir / "ground_truth"

    errors: list[str] = []
    incidents = load_synthetic_incidents(incidents_dir)
    ground_truths = load_synthetic_ground_truth(gt_dir)

    incident_map = {inc.incident_id: inc for inc in incidents}

    # Verify zero ground-truth keys anywhere inside raw incident JSON files
    for file_path in sorted(incidents_dir.glob("INC-*.json")):
        raw_obj = json.loads(file_path.read_text(encoding="utf-8"))
        leaked_top = set(raw_obj.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS
        if leaked_top:
            errors.append(f"{file_path.name} leaked top-level fields: {sorted(leaked_top)}")
        for ev in raw_obj.get("evidence", []):
            leaked_ev = set(ev.keys()) & GROUND_TRUTH_FORBIDDEN_FIELDS
            if leaked_ev:
                errors.append(f"{file_path.name} leaked event fields: {sorted(leaked_ev)}")

    if set(incident_map.keys()) != set(ground_truths.keys()):
        missing_gt = sorted(set(incident_map.keys()) - set(ground_truths.keys()))
        extra_gt = sorted(set(ground_truths.keys()) - set(incident_map.keys()))
        errors.append(f"Mismatched IDs: missing_gt={missing_gt}, extra_gt={extra_gt}")

    for inc_id, inc in sorted(incident_map.items()):
        gt = ground_truths.get(inc_id)
        if gt is None:
            continue
        evidence_ids = {rec.id for rec in inc.evidence}
        for ref_list_name, ref_ids in (
            ("critical_evidence_ids", gt.critical_evidence_ids),
            ("supporting_evidence_ids", gt.supporting_evidence_ids),
            ("contradictory_evidence_ids", gt.contradictory_evidence_ids),
        ):
            missing_refs = [eid for eid in ref_ids if eid not in evidence_ids]
            if missing_refs:
                errors.append(
                    f"{inc_id} ground truth {ref_list_name} references missing IDs: {missing_refs}"
                )
        if not gt.critical_evidence_ids:
            errors.append(f"{inc_id} ground truth has no critical_evidence_ids")
        if len(gt.supporting_evidence_ids) < 2:
            errors.append(f"{inc_id} ground truth has fewer than 2 supporting_evidence_ids")

    return DatasetVerificationSummary(
        incident_count=len(incidents),
        ground_truth_count=len(ground_truths),
        all_valid=len(errors) == 0,
        errors=errors,
    )


if __name__ == "__main__":
    from src.ingestion import configure_logging

    configure_logging()
    manifest = generate_synthetic_dataset()
    summary = verify_dataset_integrity()
    print(
        f"Generated {manifest.total_incidents} incidents (seed={manifest.seed}, "
        f"shuffled={len(manifest.shuffled_incident_ids)}, all_valid={summary.all_valid})"
    )
    if not summary.all_valid:
        raise SystemExit(f"Dataset verification failed: {summary.errors}")
