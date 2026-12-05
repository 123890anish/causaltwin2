"""Controlled synthetic telemetry & ground truth for all 15 cloud incident categories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: int
    name: str
    prompt: str
    service: str
    variables: tuple[str, ...]
    variable_to_service: dict[str, str]
    service_dependencies: tuple[tuple[str, str], ...]
    treatment: str
    outcome: str
    common_causes: tuple[str, ...]
    expected_causal_edge: tuple[str, str, int]  # (src, dst, lag)
    is_deployment_or_infra: bool = False


SCENARIOS_15: list[ScenarioSpec] = [
    ScenarioSpec(
        1, "AWS Elastic Beanstalk deployment failure",
        "AWS Elastic Beanstalk deployment failure on Bean pipeline",
        "aws-deployment-service",
        ("deployment_version", "startup_duration_s", "health_check_failures", "error_rate_pct"),
        {"deployment_version": "release-ctrl", "startup_duration_s": "aws-deployment-service", "health_check_failures": "aws-deployment-service", "error_rate_pct": "aws-deployment-service"},
        (("release-ctrl", "aws-deployment-service"),),
        "deployment_version", "error_rate_pct", ("startup_duration_s",),
        ("deployment_version", "error_rate_pct", 1), is_deployment_or_infra=True,
    ),
    ScenarioSpec(
        2, "AWS CodePipeline build failure",
        "AWS CodePipeline CodeBuild stage failed during build",
        "aws-deployment-service",
        ("build_failures", "artifact_size_mb", "deploy_delay_s", "error_rate_pct"),
        {"build_failures": "codebuild", "artifact_size_mb": "codebuild", "deploy_delay_s": "codepipeline", "error_rate_pct": "aws-deployment-service"},
        (("codebuild", "codepipeline"), ("codepipeline", "aws-deployment-service")),
        "build_failures", "deploy_delay_s", ("artifact_size_mb",),
        ("build_failures", "deploy_delay_s", 1), is_deployment_or_infra=True,
    ),
    ScenarioSpec(
        3, "Microservice high latency",
        "High p99 latency on payment-service",
        "payment-service",
        ("request_rate_rps", "cpu_usage_pct", "db_query_time_ms", "api_latency_ms"),
        {"request_rate_rps": "api-gateway", "cpu_usage_pct": "payment-service", "db_query_time_ms": "postgres-db", "api_latency_ms": "payment-service"},
        (("api-gateway", "payment-service"), ("payment-service", "postgres-db")),
        "cpu_usage_pct", "api_latency_ms", ("request_rate_rps",),
        ("cpu_usage_pct", "api_latency_ms", 1),
    ),
    ScenarioSpec(
        4, "HTTP 5xx error spike",
        "HTTP 5xx error rate spike on checkout-service",
        "checkout-service",
        ("request_rate_rps", "upstream_timeout_ms", "http_5xx_rate", "retry_count"),
        {"request_rate_rps": "api-gateway", "upstream_timeout_ms": "payment-service", "http_5xx_rate": "checkout-service", "retry_count": "api-gateway"},
        (("api-gateway", "checkout-service"), ("checkout-service", "payment-service")),
        "upstream_timeout_ms", "http_5xx_rate", ("request_rate_rps",),
        ("upstream_timeout_ms", "http_5xx_rate", 1),
    ),
    ScenarioSpec(
        5, "CPU overload",
        "CPU overload saturation on worker-service",
        "worker-service",
        ("request_concurrency", "cpu_utilization_pct", "queue_wait_ms", "processing_latency_ms"),
        {"request_concurrency": "api-gateway", "cpu_utilization_pct": "worker-service", "queue_wait_ms": "worker-service", "processing_latency_ms": "worker-service"},
        (("api-gateway", "worker-service"),),
        "cpu_utilization_pct", "processing_latency_ms", ("request_concurrency",),
        ("cpu_utilization_pct", "processing_latency_ms", 1),
    ),
    ScenarioSpec(
        6, "Memory exhaustion",
        "Memory exhaustion OOM pressure on cache-service",
        "cache-service",
        ("cache_items", "memory_utilization_pct", "gc_pause_ms", "api_latency_ms"),
        {"cache_items": "cache-service", "memory_utilization_pct": "cache-service", "gc_pause_ms": "cache-service", "api_latency_ms": "cache-service"},
        (("api-gateway", "cache-service"),),
        "memory_utilization_pct", "gc_pause_ms", ("cache_items",),
        ("memory_utilization_pct", "gc_pause_ms", 1),
    ),
    ScenarioSpec(
        7, "Database connection exhaustion",
        "PostgreSQL database connection pool exhaustion",
        "postgres-db",
        ("db_request_rate_rps", "db_connection_utilization_pct", "connection_waiting_time_ms", "service_latency_ms"),
        {"db_request_rate_rps": "order-service", "db_connection_utilization_pct": "postgres-db", "connection_waiting_time_ms": "postgres-db", "service_latency_ms": "order-service"},
        (("order-service", "postgres-db"),),
        "db_connection_utilization_pct", "connection_waiting_time_ms", ("db_request_rate_rps",),
        ("db_connection_utilization_pct", "connection_waiting_time_ms", 1),
    ),
    ScenarioSpec(
        8, "Database query latency",
        "Slow SQL query execution latency in postgres-db",
        "postgres-db",
        ("db_request_rate_rps", "lock_wait_ms", "query_execution_time_ms", "service_latency_ms"),
        {"db_request_rate_rps": "order-service", "lock_wait_ms": "postgres-db", "query_execution_time_ms": "postgres-db", "service_latency_ms": "order-service"},
        (("order-service", "postgres-db"),),
        "query_execution_time_ms", "service_latency_ms", ("db_request_rate_rps",),
        ("query_execution_time_ms", "service_latency_ms", 1),
    ),
    ScenarioSpec(
        9, "Network connectivity failure",
        "Packet loss and network connectivity failure in service-mesh",
        "service-mesh",
        ("packet_loss_pct", "tcp_retransmits", "network_latency_ms", "api_latency_ms"),
        {"packet_loss_pct": "service-mesh", "tcp_retransmits": "service-mesh", "network_latency_ms": "service-mesh", "api_latency_ms": "api-gateway"},
        (("api-gateway", "service-mesh"),),
        "packet_loss_pct", "network_latency_ms", ("tcp_retransmits",),
        ("packet_loss_pct", "network_latency_ms", 1),
    ),
    ScenarioSpec(
        10, "Cascading microservice failure",
        "Cascading failure from payment-service to checkout-service",
        "checkout-service",
        ("downstream_latency_ms", "request_timeout_count", "retry_count", "service_availability_pct"),
        {"downstream_latency_ms": "payment-service", "request_timeout_count": "checkout-service", "retry_count": "api-gateway", "service_availability_pct": "checkout-service"},
        (("api-gateway", "checkout-service"), ("checkout-service", "payment-service")),
        "downstream_latency_ms", "request_timeout_count", ("retry_count",),
        ("downstream_latency_ms", "request_timeout_count", 1),
    ),
    ScenarioSpec(
        11, "Sudden traffic spike",
        "Sudden incoming traffic spike on api-gateway",
        "api-gateway",
        ("request_rate_rps", "cpu_usage_pct", "queue_depth", "api_latency_ms"),
        {"request_rate_rps": "api-gateway", "cpu_usage_pct": "api-gateway", "queue_depth": "api-gateway", "api_latency_ms": "api-gateway"},
        (("api-gateway", "payment-service"),),
        "request_rate_rps", "api_latency_ms", ("cpu_usage_pct",),
        ("request_rate_rps", "api_latency_ms", 1),
    ),
    ScenarioSpec(
        12, "Docker container crash loop",
        "Docker container CrashLoopBackOff restarts on auth-service",
        "auth-service",
        ("memory_leak_mb", "container_restarts", "startup_duration_s", "error_rate_pct"),
        {"memory_leak_mb": "auth-service", "container_restarts": "auth-service", "startup_duration_s": "auth-service", "error_rate_pct": "auth-service"},
        (("api-gateway", "auth-service"),),
        "container_restarts", "error_rate_pct", ("memory_leak_mb",),
        ("container_restarts", "error_rate_pct", 1),
    ),
    ScenarioSpec(
        13, "Disk space exhaustion",
        "Disk space exhaustion and I/O stall on logging-service",
        "logging-service",
        ("disk_usage_pct", "disk_io_wait_ms", "write_failures", "service_latency_ms"),
        {"disk_usage_pct": "logging-service", "disk_io_wait_ms": "logging-service", "write_failures": "logging-service", "service_latency_ms": "logging-service"},
        (("api-gateway", "logging-service"),),
        "disk_usage_pct", "disk_io_wait_ms", ("write_failures",),
        ("disk_usage_pct", "disk_io_wait_ms", 1),
    ),
    ScenarioSpec(
        14, "Message queue backlog",
        "Kafka message queue consumer backlog growing on notification-service",
        "notification-service",
        ("publish_rate_rps", "consumer_lag", "queue_depth", "processing_delay_ms"),
        {"publish_rate_rps": "order-service", "consumer_lag": "notification-service", "queue_depth": "notification-service", "processing_delay_ms": "notification-service"},
        (("order-service", "notification-service"),),
        "consumer_lag", "processing_delay_ms", ("publish_rate_rps",),
        ("consumer_lag", "processing_delay_ms", 1),
    ),
    ScenarioSpec(
        15, "Cloud service availability outage",
        "Cloud region availability outage affecting frontend-service",
        "frontend-service",
        ("health_check_failures", "error_rate_pct", "dns_failures", "availability_pct"),
        {"health_check_failures": "frontend-service", "error_rate_pct": "frontend-service", "dns_failures": "cloud-dns", "availability_pct": "frontend-service"},
        (("cloud-dns", "frontend-service"),),
        "health_check_failures", "availability_pct", ("dns_failures",),
        ("health_check_failures", "availability_pct", 1),
    ),
]


def generate_controlled_incident_df(
    spec: ScenarioSpec,
    *,
    n_obs: int = 160,
    fault_start: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate baseline (0..fault_start) + incident (fault_start..n_obs) with known lag=1 edge."""
    rng = np.random.default_rng(seed + spec.scenario_id)
    v0, v1, v2, v3 = spec.variables
    start = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    ts = [(start + timedelta(seconds=10 * i)).isoformat() for i in range(n_obs)]

    c_arr = rng.normal(50.0, 6.0, n_obs)
    x_arr = np.zeros(n_obs)
    m_arr = rng.normal(20.0, 3.0, n_obs)
    y_arr = np.zeros(n_obs)

    src, dst, _lag = spec.expected_causal_edge
    # Inject fault impulse into treatment/source variable after fault_start
    for t in range(1, n_obs):
        fault_boost = 25.0 if t >= fault_start else 0.0
        x_arr[t] = 0.5 * c_arr[t - 1] + fault_boost + rng.normal(0, 1.5)
        y_arr[t] = 1.4 * x_arr[t - 1] + 0.4 * c_arr[t - 1] + 0.3 * m_arr[t - 1] + rng.normal(0, 1.2)

    col_map = {
        spec.common_causes[0]: c_arr,
        src: x_arr,
        dst: y_arr,
    }
    for v in spec.variables:
        if v not in col_map:
            col_map[v] = m_arr

    return pd.DataFrame({"timestamp": ts, **{v: col_map[v] for v in spec.variables}})
