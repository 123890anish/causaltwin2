"""Provider-independent Cloud Infrastructure Ontology & Incident Classifier.

Maps AWS, Microsoft Azure, GCP, and provider-independent technologies across
7 core infrastructure domains (compute, containers, databases, networking,
storage, queues, caches) plus deployment/CI-CD and microservice runtime.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DomainSpec:
    domain: str
    default_service: str
    scenario_label: str
    treatment: str
    outcome: str
    relevant_metrics: tuple[str, ...]
    possible_root_causes: tuple[str, ...]
    dependencies: tuple[str, ...]
    required_evidence: tuple[str, ...]
    suitable_interventions: tuple[str, ...]
    safety_constraints: tuple[str, ...]
    corpus: tuple[tuple[str, str], ...]


CLOUD_ONTOLOGY: dict[str, DomainSpec] = {
    "compute": DomainSpec(
        domain="compute",
        default_service="compute-node",
        scenario_label="Compute Resource Saturation",
        treatment="replicas",
        outcome="latency_p99",
        relevant_metrics=("cpu_utilization", "load_average", "run_queue_depth", "steal_time", "latency_p99"),
        possible_root_causes=(
            "Traffic surge exceeding compute capacity",
            "Inefficient hot-loop or runaway worker process",
            "Missing or stalled horizontal autoscaling",
        ),
        dependencies=("load_balancer", "autoscaling_group", "downstream_database"),
        required_evidence=("cpu_utilization_timeseries", "instance_count_history", "autoscaling_events"),
        suitable_interventions=("scale_replicas", "increase_cpu_limit", "rate_limiting"),
        safety_constraints=("max_cpu_utilization <= 85%", "respect_autoscaling_cooldown", "budget_limit"),
        corpus=(
            ("runbook_compute_cpu", "Compute CPU saturation across EC2, Azure VM, or GCP Compute Engine increases run-queue latency; scale instances/replicas or shed load safely."),
            ("runbook_autoscaling", "Verify autoscaling group / VMSS / MIG scaling policies and cooldown timers before manual intervention."),
        ),
    ),
    "containers": DomainSpec(
        domain="containers",
        default_service="container-workload",
        scenario_label="Container & Orchestration Failure",
        treatment="replicas",
        outcome="latency_p99",
        relevant_metrics=("container_restarts", "oom_killed_count", "cpu_throttling_pct", "memory_working_set", "pod_ready_ratio"),
        possible_root_causes=(
            "Memory leak or undersized memory limit causing OOMKilled",
            "Aggressive CPU cgroup limits causing throttling",
            "Failing readiness/liveness probes triggering CrashLoopBackOff",
        ),
        dependencies=("container_runtime", "orchestrator_scheduler", "ingress_load_balancer"),
        required_evidence=("pod_or_task_events", "container_exit_codes", "memory_and_cpu_limits"),
        suitable_interventions=("increase_mem_limit", "increase_cpu_limit", "scale_replicas"),
        safety_constraints=("mem_utilization <= 85%", "preserve_min_ready_replicas", "budget_limit"),
        corpus=(
            ("runbook_containers_oom", "Container OOMKilled or CrashLoopBackOff on Docker, ECS, EKS, AKS, GKE, or Cloud Run requires checking memory limits, exit code 137, and probe thresholds."),
            ("runbook_cpu_throttle", "Container CPU cgroup throttling degrades tail latency without high node CPU; tune cpu_limit or scale pods."),
        ),
    ),
    "databases": DomainSpec(
        domain="databases",
        default_service="postgres-db",
        scenario_label="Database Overload",
        treatment="pool_size",
        outcome="latency_p99",
        relevant_metrics=("active_connections", "connection_wait_ms", "query_latency_p99", "lock_wait_count", "db_cpu_pct"),
        possible_root_causes=(
            "Connection pool exhaustion from upstream services",
            "Slow unindexed queries or lock contention",
            "Insufficient database IOPS or read-replica capacity",
        ),
        dependencies=("application_connection_pools", "storage_volume", "read_replicas"),
        required_evidence=("active_connection_count", "slow_query_logs", "pool_wait_time"),
        suitable_interventions=("tune_pool_size", "scale_read_replicas", "rate_limiting"),
        safety_constraints=("max_connections_pct <= 85%", "avoid_connection_storm", "latency_slo"),
        corpus=(
            ("runbook_db_pool", "Database connection pool saturation on PostgreSQL, RDS, Azure SQL, or Cloud SQL increases connection wait time and p99 latency; tune pool_size or scale downstream replicas."),
        ),
    ),
    "networking": DomainSpec(
        domain="networking",
        default_service="network-ingress",
        scenario_label="Networking & Load Balancing Failure",
        treatment="traffic_shift_frac",
        outcome="error_rate_pct",
        relevant_metrics=("packet_loss_pct", "tcp_retransmits", "lb_5xx_count", "healthy_target_count", "dns_lookup_ms"),
        possible_root_causes=(
            "Load balancer health-check failures removing healthy targets",
            "Cross-AZ or cross-region packet loss and TCP retransmissions",
            "Upstream 502/504 gateway timeouts or connection resets",
        ),
        dependencies=("load_balancer", "target_instances", "dns_and_vpc_routing"),
        required_evidence=("lb_access_and_healthcheck_logs", "packet_loss_or_retransmit_metrics", "target_group_health"),
        suitable_interventions=("traffic_shift", "circuit_breaking", "scale_healthy_targets"),
        safety_constraints=("destination_capacity_check", "error_rate_slo <= 2%", "preserve_healthy_az_capacity"),
        corpus=(
            ("runbook_networking_lb", "Load balancer 5xx/502 health-check failures on ELB, Application Gateway, Cloud Load Balancing, or Nginx require verifying target health probes and shifting traffic to healthy zones."),
            ("runbook_packet_loss", "Network packet loss and TCP retransmissions cause tail latency and timeouts between app and database tiers."),
        ),
    ),
    "storage": DomainSpec(
        domain="storage",
        default_service="storage-volume",
        scenario_label="Storage & I/O Bottleneck",
        treatment="rate_limit_frac",
        outcome="latency_p99",
        relevant_metrics=("disk_iops", "disk_queue_depth", "read_write_latency_ms", "disk_usage_pct", "iowait_pct"),
        possible_root_causes=(
            "EBS/managed disk IOPS or throughput throttling",
            "Disk space exhaustion from unrotated logs or WAL growth",
            "Heavy sequential compaction or backup I/O contention",
        ),
        dependencies=("block_storage", "object_storage", "database_wal"),
        required_evidence=("disk_iops_and_throughput", "disk_free_space_pct", "iowait_metrics"),
        suitable_interventions=("rate_limiting", "storage_iops_scaling", "log_cleanup"),
        safety_constraints=("disk_usage <= 90%", "preserve_data_durability", "latency_slo"),
        corpus=(
            ("runbook_storage_io", "Storage I/O bottlenecks and disk exhaustion on block volumes or S3/Blob/Cloud Storage backends increase iowait and query latency."),
        ),
    ),
    "queues": DomainSpec(
        domain="queues",
        default_service="message-queue",
        scenario_label="Message Queue Backlog & Lag",
        treatment="consumer_count",
        outcome="queue_depth",
        relevant_metrics=("producer_rate", "consumer_throughput", "consumer_count", "downstream_latency", "queue_depth"),
        possible_root_causes=(
            "Producer ingestion rate exceeding consumer throughput",
            "Insufficient consumer_count for current partition/queue load",
            "Downstream dependency latency slowing consumer acknowledgements",
        ),
        dependencies=("producer-service", "message-broker", "consumer-workers", "downstream-service"),
        required_evidence=("producer_rate", "consumer_throughput", "consumer_count", "downstream_latency", "queue_depth"),
        suitable_interventions=("scale_consumer_count", "rate_limit_producers", "reduce_downstream_latency"),
        safety_constraints=("max_consumer_replicas", "preserve_message_ordering", "dlq_safety"),
        corpus=(
            ("runbook_queue_lag", "Queue backlog (queue_depth / consumer_lag) is driven by producer_rate exceeding consumer_throughput, insufficient consumer_count, or downstream_latency bottlenecks; distinguish producer spikes from consumer slowdown before scaling."),
        ),
    ),
    "caches": DomainSpec(
        domain="caches",
        default_service="cache-cluster",
        scenario_label="Distributed Cache Failure",
        treatment="replicas",
        outcome="latency_p99",
        relevant_metrics=("cache_hit_ratio", "eviction_rate", "cache_memory_pct", "cache_connections", "backend_db_qps"),
        possible_root_causes=(
            "Cache node failure or eviction storm reducing hit ratio",
            "Cache stampede / thundering herd hitting backend database",
            "Hot-key saturation or connection exhaustion on Redis",
        ),
        dependencies=("application_tier", "cache_nodes", "backing_database"),
        required_evidence=("cache_hit_miss_rate", "evictions_and_memory", "downstream_db_qps_spike"),
        suitable_interventions=("scale_cache_or_replicas", "rate_limiting", "circuit_breaker"),
        safety_constraints=("protect_backing_database", "memory_pct <= 85%", "latency_slo"),
        corpus=(
            ("runbook_cache_redis", "Redis or distributed cache failure drops cache hit ratio and drives a thundering herd to the database; rate-limit or restore cache capacity."),
        ),
    ),
    "microservice_runtime": DomainSpec(
        domain="microservice_runtime",
        default_service="payment-service",
        scenario_label="Microservice Latency",
        treatment="replicas",
        outcome="latency_p99",
        relevant_metrics=("latency_p99", "error_rate_pct", "req_per_sec", "cpu_utilization", "saturation_risk"),
        possible_root_causes=(
            "Traffic spike or cascading downstream latency",
            "Thread/worker pool saturation under elevated load",
            "Multi-region or cross-service availability degradation",
        ),
        dependencies=("api_gateway", "downstream_microservices", "database_and_cache"),
        required_evidence=("service_latency_p99", "error_rate_timeseries", "downstream_trace_spans"),
        suitable_interventions=("scale_replicas", "rate_limiting", "traffic_shift"),
        safety_constraints=("cpu_sat <= 85%", "mem_sat <= 85%", "error_slo <= 2%"),
        corpus=(
            ("runbook_latency", "If payment-service p99 latency spikes under CPU load, scale replicas or tune connection pool_size."),
            ("runbook_rate_limit", "Aggressive rate limiting below 0.7 can cause retry storms and CPU saturation."),
        ),
    ),
}


_DEPLOYMENT_MISSING_EVIDENCE = [
    "pipeline execution status",
    "failed deployment stage",
    "build logs",
    "Elastic Beanstalk events",
    "application logs",
    "health-check results",
]


def _detect_provider_and_platform(pl: str) -> tuple[str, str, str]:
    """Return (cloud_provider, platform_service, telemetry_source) from prompt text."""
    # AWS
    if any(k in pl for k in ("codepipeline", "codebuild", "beanstalk", "bean", "eb ")):
        return "aws", "aws-deployment", "AWS CloudWatch / CodePipeline"
    if "eks" in pl:
        return "aws", "aws-eks", "AWS CloudWatch Container Insights"
    if "ecs" in pl:
        return "aws", "aws-ecs", "AWS CloudWatch Container Insights"
    if "ec2" in pl:
        return "aws", "aws-ec2", "AWS CloudWatch"
    if "rds" in pl:
        return "aws", "aws-rds", "AWS CloudWatch / RDS Performance Insights"
    if "elb" in pl or "elastic load" in pl or "alb" in pl:
        return "aws", "aws-elb", "AWS CloudWatch ELB Metrics"
    if "lambda" in pl:
        return "aws", "aws-lambda", "AWS CloudWatch Logs & Metrics"
    if "s3" in pl or "cloudwatch" in pl or "aws" in pl:
        return "aws", "aws-workload", "AWS CloudWatch"

    # Azure
    if "aks" in pl:
        return "azure", "azure-aks", "Azure Monitor Container Insights"
    if "azure sql" in pl:
        return "azure", "azure-sql", "Azure Monitor / SQL Insights"
    if "application gateway" in pl or "app gateway" in pl:
        return "azure", "azure-app-gateway", "Azure Monitor"
    if "vmss" in pl or "virtual machine scale" in pl:
        return "azure", "azure-vmss", "Azure Monitor"
    if "azure functions" in pl:
        return "azure", "azure-functions", "Azure Monitor / Application Insights"
    if "blob storage" in pl:
        return "azure", "azure-blob-storage", "Azure Monitor"
    if "azure" in pl or "virtual machine" in pl or re.search(r"\bvm\b", pl):
        return "azure", "azure-vm", "Azure Monitor"

    # GCP
    if "gke" in pl:
        return "gcp", "gcp-gke", "GCP Cloud Monitoring"
    if "cloud run" in pl:
        return "gcp", "gcp-cloud-run", "GCP Cloud Monitoring"
    if "cloud sql" in pl:
        return "gcp", "gcp-cloud-sql", "GCP Cloud Monitoring"
    if "cloud load balancing" in pl or "cloud lb" in pl:
        return "gcp", "gcp-cloud-lb", "GCP Cloud Monitoring"
    if "managed instance group" in pl or re.search(r"\bmig\b", pl):
        return "gcp", "gcp-mig", "GCP Cloud Monitoring"
    if "cloud storage" in pl:
        return "gcp", "gcp-cloud-storage", "GCP Cloud Monitoring"
    if "compute engine" in pl or "gcp" in pl or "google cloud" in pl:
        return "gcp", "gcp-compute-engine", "GCP Cloud Monitoring"

    # Provider-independent
    if "kubernetes" in pl or "k8s" in pl or "crashloopbackoff" in pl:
        return "cloud_agnostic", "kubernetes", "Prometheus / OpenTelemetry"
    if "docker" in pl:
        return "cloud_agnostic", "docker", "Prometheus / cAdvisor"
    if "kafka" in pl:
        return "cloud_agnostic", "kafka", "Prometheus / JMX Exporter"
    if "rabbitmq" in pl:
        return "cloud_agnostic", "rabbitmq", "Prometheus / RabbitMQ Exporter"
    if "redis" in pl:
        return "cloud_agnostic", "redis", "Prometheus / Redis Exporter"
    if "postgres" in pl or "postgresql" in pl:
        return "cloud_agnostic", "postgres-db", "Prometheus / PostgreSQL Exporter"
    if "nginx" in pl:
        return "cloud_agnostic", "nginx", "Prometheus / OpenTelemetry"

    return "cloud_agnostic", "microservice", "Prometheus / OpenTelemetry"


def _detect_domain(pl: str) -> tuple[str, str]:
    """Return (infrastructure_domain, canonical_problem) independent of cloud vendor.

    Specific symptom signals (packet loss, disk IOPS, OOM, consumer lag, cache eviction)
    take precedence over hosting platform names (e.g. AKS, Cloud SQL, EC2).
    """
    # 1. Explicit symptom-level signals first
    if any(k in pl for k in ("packet loss", "retransmit", "dns", "502", "504")):
        if "health" in pl or "502" in pl or "5xx" in pl:
            return "networking", "load_balancer_health_check_failure"
        return "networking", "network_packet_loss_or_latency"

    if any(k in pl for k in ("disk", "iops", "i/o", "iowait", "storage")):
        return "storage", "storage_io_bottleneck"

    if any(k in pl for k in ("consumer lag", "backlog", "kafka", "rabbitmq", "sqs", "pubsub", "queue")):
        return "queues", "queue_consumer_lag"

    if any(k in pl for k in ("redis", "memcached", "cache", "eviction", "cache hit")):
        return "caches", "cache_failure"

    if any(k in pl for k in ("oomkilled", "oom", "crashloop", "crash loop", "cgroup", "resource limit")):
        if "oom" in pl or "memory" in pl:
            return "containers", "memory_exhaustion_oom"
        if "crashloop" in pl or "crash loop" in pl:
            return "containers", "pod_crash_loop"
        return "containers", "container_resource_throttling"

    # 2. Platform / infrastructure layer fallback
    if any(k in pl for k in ("load balancer", "elb", "alb", "application gateway", "cloud load balancing", "cloud lb", "nginx", "network")):
        if "health" in pl or "5xx" in pl:
            return "networking", "load_balancer_health_check_failure"
        return "networking", "network_packet_loss_or_latency"

    if any(k in pl for k in ("kubernetes", "k8s", "eks", "aks", "gke", "ecs", "docker", "cloud run", "pod", "container")):
        if "memory" in pl:
            return "containers", "memory_exhaustion_oom"
        return "containers", "container_runtime_degradation"

    if any(k in pl for k in ("db", "database", "sql", "postgres", "postgresql", "rds", "query", "pool")):
        return "databases", "connection_pool_or_query_overload"

    if any(
        k in pl
        for k in (
            "ec2",
            "virtual machine",
            "compute engine",
            "vmss",
            "autoscal",
            "auto scaling",
            "cpu",
            "saturation",
            "overload",
        )
    ) or re.search(r"\bvm\b", pl):
        if "autoscal" in pl or "auto scaling" in pl:
            return "compute", "autoscaling_failure"
        return "compute", "cpu_saturation"

    return "microservice_runtime", "runtime_request_or_latency_anomaly"


def _extract_named_service(pl: str) -> str | None:
    """Extract explicit `<name>-service` if mentioned (excluding generic words)."""
    m = re.search(r"\b([a-z0-9][a-z0-9-]*-service)\b", pl)
    if m:
        return m.group(1)
    return None


def classify_cloud_incident(
    prompt: str,
    deployment_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify an incident across cloud providers using the infrastructure ontology.

    Deployment/CI-CD classification only triggers on explicit deployment/pipeline
    keywords—never merely because a prompt mentions a cloud provider like 'aws'.
    """
    pl = prompt.lower()
    cloud_provider, platform_service, telemetry_source = _detect_provider_and_platform(pl)

    # 1. Explicit deployment / CI-CD pipeline failures
    is_explicit_deploy = (
        any(k in pl for k in ("codepipeline", "codebuild", "build log", "beanstalk", "bean", "eb ", "instance startup"))
        or any(k in pl for k in ("deploy", "deployment", "pipeline", "release", "rollout"))
    )
    if is_explicit_deploy:
        if "codepipeline" in pl:
            subtype = "codepipeline_failure"
        elif "codebuild" in pl or "build log" in pl:
            subtype = "codebuild_failure"
        elif any(k in pl for k in ("beanstalk", "bean", "eb ")):
            subtype = "elastic_beanstalk_deployment_failure"
        elif "instance startup" in pl:
            subtype = "ec2_instance_startup_failure"
        elif any(k in pl for k in ("health check", "health-check", "5xx")):
            subtype = "application_health_check_failure"
        else:
            subtype = "elastic_beanstalk_deployment_failure"

        has_deploy_logs = bool(deployment_evidence and deployment_evidence.get("pipeline_status"))
        classification = subtype if has_deploy_logs else "deployment_issue_unverified"
        missing = [] if has_deploy_logs else list(_DEPLOYMENT_MISSING_EVIDENCE)
        return {
            "service": "aws-deployment-service",
            "cloud_provider": cloud_provider,
            "platform_service": platform_service,
            "infrastructure_domain": "deployment",
            "canonical_problem": subtype,
            "telemetry_source": telemetry_source,
            "scenario_label": "AWS Deployment / Pipeline",
            "subtype": subtype,
            "incident_classification": classification,
            "is_deployment_issue": True,
            "missing_evidence": missing,
            "confidence": "low" if not has_deploy_logs else "high",
            "treatment": "deployment_version",
            "outcome": "error_rate_pct",
            "causal_variables": ["req", "replicas", "cpu", "error_rate_pct"],
            "common_causes": ["req"],
            "variable_to_service": {
                "req": "api-gateway",
                "replicas": "aws-deployment-service",
                "cpu": "aws-deployment-service",
                "error_rate_pct": "aws-deployment-service",
            },
            "service_dependencies": [("api-gateway", "aws-deployment-service")],
            "promql_queries": {},
            "relevant_metrics": ["deployment_version", "startup_duration_s", "health_check_failures", "error_rate_pct"],
            "possible_root_causes": ["Failed deployment artifact, build step, or startup health check"],
            "dependencies": ["ci_cd_pipeline", "artifact_registry", "target_instances"],
            "required_evidence": list(_DEPLOYMENT_MISSING_EVIDENCE),
            "suitable_interventions": ["rollback_deployment", "fix_pipeline_stage"],
            "safety_constraints": ["verify_pipeline_logs_before_scaling"],
            "corpus": [
                ("runbook_aws_deploy", "AWS Beanstalk / CodePipeline failures require inspecting pipeline execution status, failed stage, build logs, and Elastic Beanstalk events."),
                ("runbook_rollback", "Do not scale runtime replicas for a deployment/build failure until deployment logs confirm capacity saturation."),
            ],
        }

    # 2. Provider-independent infrastructure domain classification
    domain, canonical_problem = _detect_domain(pl)
    spec = CLOUD_ONTOLOGY[domain]
    explicit_svc = _extract_named_service(pl)

    if explicit_svc:
        service_name = explicit_svc
    elif domain == "databases":
        service_name = "postgres-db"
    elif domain == "microservice_runtime":
        service_name = "payment-service"
    else:
        service_name = spec.default_service

    if spec.domain == "queues":
        causal_variables = ["producer_rate", "consumer_count", "consumer_throughput", "downstream_latency", "queue_depth"]
        common_causes = ["producer_rate", "downstream_latency"]
        var_to_service = {
            "producer_rate": "producer-service",
            "consumer_count": "consumer-workers",
            "consumer_throughput": "consumer-workers",
            "downstream_latency": "downstream-service",
            "queue_depth": service_name,
        }
        service_deps = [
            ("producer-service", service_name),
            (service_name, "consumer-workers"),
            ("consumer-workers", "downstream-service"),
        ]
        promql_queries = {
            "producer_rate": f'sum(rate(messages_published_total{{service="{service_name}"}}[1m]))',
            "consumer_count": f'count(up{{service="consumer-workers"}} == 1)',
            "consumer_throughput": f'sum(rate(messages_consumed_total{{service="{service_name}"}}[1m]))',
            "downstream_latency": f'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{{service="downstream-service"}}[1m])) by (le))',
            "queue_depth": f'sum(kafka_consumergroup_lag{{topic="{service_name}"}}) or sum(rabbitmq_queue_messages{{queue="{service_name}"}})',
        }
    else:
        causal_variables = ["req", "replicas", "cpu", spec.outcome]
        common_causes = ["req"]
        var_to_service = {
            "req": "api-gateway",
            "replicas": service_name,
            "cpu": service_name,
            spec.outcome: service_name,
        }
        service_deps = [("api-gateway", service_name)]
        promql_queries = {
            "req": f'sum(rate(http_requests_total{{service="{service_name}"}}[1m]))',
            "replicas": f'kube_deployment_status_replicas_available{{deployment="{service_name}"}}',
            "cpu": f'avg(rate(container_cpu_usage_seconds_total{{pod=~"{service_name}.*"}}[1m])) * 100',
            spec.outcome: f'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{{service="{service_name}"}}[1m])) by (le)) * 1000',
        }

    return {
        "service": service_name,
        "cloud_provider": cloud_provider,
        "platform_service": platform_service,
        "infrastructure_domain": spec.domain,
        "canonical_problem": canonical_problem,
        "telemetry_source": telemetry_source,
        "scenario_label": spec.scenario_label,
        "subtype": canonical_problem,
        "incident_classification": canonical_problem,
        "is_deployment_issue": False,
        "missing_evidence": [],
        "confidence": "moderate",
        "treatment": spec.treatment,
        "outcome": spec.outcome,
        "causal_variables": causal_variables,
        "common_causes": common_causes,
        "variable_to_service": var_to_service,
        "service_dependencies": service_deps,
        "promql_queries": promql_queries,
        "relevant_metrics": list(spec.relevant_metrics),
        "possible_root_causes": list(spec.possible_root_causes),
        "dependencies": list(spec.dependencies),
        "required_evidence": list(spec.required_evidence),
        "suitable_interventions": list(spec.suitable_interventions),
        "safety_constraints": list(spec.safety_constraints),
        "corpus": list(spec.corpus),
    }
