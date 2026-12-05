"""Cloud microservices variable registry and domain knowledge priors."""

from __future__ import annotations

from dataclasses import dataclass

from causal_engine.schemas import ScenarioCategory


@dataclass(frozen=True)
class ScenarioDefinition:
    category: ScenarioCategory
    variables: tuple[str, ...]
    variable_to_service: dict[str, str]
    default_service_dependencies: tuple[tuple[str, str], ...]
    default_treatment: str
    default_outcome: str
    default_confounders: tuple[str, ...]


SCENARIO_REGISTRY: dict[ScenarioCategory, ScenarioDefinition] = {
    ScenarioCategory.MICROSERVICE_LATENCY: ScenarioDefinition(
        category=ScenarioCategory.MICROSERVICE_LATENCY,
        variables=(
            "api_latency_ms",
            "cpu_usage_pct",
            "request_rate_rps",
            "db_query_time_ms",
            "network_latency_ms",
        ),
        variable_to_service={
            "api_latency_ms": "api-gateway",
            "cpu_usage_pct": "order-service",
            "request_rate_rps": "api-gateway",
            "db_query_time_ms": "postgres-db",
            "network_latency_ms": "service-mesh",
        },
        default_service_dependencies=(
            ("api-gateway", "order-service"),
            ("order-service", "postgres-db"),
            ("api-gateway", "service-mesh"),
        ),
        default_treatment="cpu_usage_pct",
        default_outcome="api_latency_ms",
        default_confounders=("request_rate_rps",),
    ),
    ScenarioCategory.CASCADING_FAILURES: ScenarioDefinition(
        category=ScenarioCategory.CASCADING_FAILURES,
        variables=(
            "service_availability_pct",
            "request_timeout_count",
            "retry_count",
            "circuit_breaker_state",
            "downstream_service_latency_ms",
        ),
        variable_to_service={
            "service_availability_pct": "checkout-service",
            "request_timeout_count": "checkout-service",
            "retry_count": "api-gateway",
            "circuit_breaker_state": "api-gateway",
            "downstream_service_latency_ms": "payment-service",
        },
        default_service_dependencies=(
            ("api-gateway", "checkout-service"),
            ("checkout-service", "payment-service"),
        ),
        default_treatment="downstream_service_latency_ms",
        default_outcome="service_availability_pct",
        default_confounders=("retry_count",),
    ),
    ScenarioCategory.CPU_MEMORY_BOTTLENECKS: ScenarioDefinition(
        category=ScenarioCategory.CPU_MEMORY_BOTTLENECKS,
        variables=(
            "cpu_utilization_pct",
            "memory_utilization_pct",
            "container_restarts",
            "request_concurrency",
            "processing_latency_ms",
        ),
        variable_to_service={
            "cpu_utilization_pct": "worker-service",
            "memory_utilization_pct": "worker-service",
            "container_restarts": "worker-service",
            "request_concurrency": "api-gateway",
            "processing_latency_ms": "worker-service",
        },
        default_service_dependencies=(("api-gateway", "worker-service"),),
        default_treatment="request_concurrency",
        default_outcome="processing_latency_ms",
        default_confounders=("cpu_utilization_pct", "memory_utilization_pct"),
    ),
    ScenarioCategory.DATABASE_OVERLOAD: ScenarioDefinition(
        category=ScenarioCategory.DATABASE_OVERLOAD,
        variables=(
            "db_connection_utilization_pct",
            "query_execution_time_ms",
            "db_request_rate_rps",
            "connection_waiting_time_ms",
            "service_latency_ms",
        ),
        variable_to_service={
            "db_connection_utilization_pct": "postgres-db",
            "query_execution_time_ms": "postgres-db",
            "db_request_rate_rps": "inventory-service",
            "connection_waiting_time_ms": "postgres-db",
            "service_latency_ms": "inventory-service",
        },
        default_service_dependencies=(("inventory-service", "postgres-db"),),
        default_treatment="db_connection_utilization_pct",
        default_outcome="service_latency_ms",
        default_confounders=("db_request_rate_rps",),
    ),
    ScenarioCategory.DEPLOYMENT_FAILURES: ScenarioDefinition(
        category=ScenarioCategory.DEPLOYMENT_FAILURES,
        variables=(
            "deployment_version",
            "startup_duration_s",
            "health_check_failures",
            "error_rate_pct",
            "resource_usage_pct",
        ),
        variable_to_service={
            "deployment_version": "release-controller",
            "startup_duration_s": "auth-service",
            "health_check_failures": "auth-service",
            "error_rate_pct": "api-gateway",
            "resource_usage_pct": "auth-service",
        },
        default_service_dependencies=(
            ("release-controller", "auth-service"),
            ("api-gateway", "auth-service"),
        ),
        default_treatment="deployment_version",
        default_outcome="error_rate_pct",
        default_confounders=("resource_usage_pct",),
    ),
}


def get_scenario_definition(category: ScenarioCategory) -> ScenarioDefinition:
    return SCENARIO_REGISTRY[category]
