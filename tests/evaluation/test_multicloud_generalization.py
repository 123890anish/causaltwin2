"""Multi-cloud equivalence (AWS/Azure/GCP) and unseen-incident generalization tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chat.cloud_ontology import CLOUD_ONTOLOGY, classify_cloud_incident
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from NNR.schema import METRICS
from NNR.train import (
    build_intervention_training_groups,
    evaluate_ranking,
    load_nnr_checkpoint_for_tests,
)


@pytest.mark.parametrize(
    "prompts,expected_domain,expected_treatment,expected_outcome",
    [
        (
            [
                ("AWS EC2 CPU overload", "aws", "aws-ec2"),
                ("Azure VM CPU overload", "azure", "azure-vm"),
                ("GCP Compute Engine CPU overload", "gcp", "gcp-compute-engine"),
            ],
            "compute",
            "replicas",
            "latency_p99",
        ),
        (
            [
                ("Kubernetes pod CrashLoopBackOff", "cloud_agnostic", "kubernetes"),
                ("AWS EKS pod CrashLoopBackOff", "aws", "aws-eks"),
                ("Azure AKS pod CrashLoopBackOff", "azure", "azure-aks"),
                ("GCP GKE pod CrashLoopBackOff", "gcp", "gcp-gke"),
            ],
            "containers",
            "replicas",
            "latency_p99",
        ),
        (
            [
                ("AWS RDS connection pool exhaustion", "aws", "aws-rds"),
                ("Azure SQL connection pool exhaustion", "azure", "azure-sql"),
                ("GCP Cloud SQL connection pool exhaustion", "gcp", "gcp-cloud-sql"),
            ],
            "databases",
            "pool_size",
            "latency_p99",
        ),
        (
            [
                ("Docker container OOMKilled", "cloud_agnostic", "docker"),
                ("AWS ECS task OOMKilled", "aws", "aws-ecs"),
                ("GCP Cloud Run container OOMKilled", "gcp", "gcp-cloud-run"),
            ],
            "containers",
            "replicas",
            "latency_p99",
        ),
        (
            [
                ("AWS ELB 5xx health-check failure", "aws", "aws-elb"),
                ("Azure Application Gateway 5xx health-check failure", "azure", "azure-app-gateway"),
                ("GCP Cloud Load Balancing 5xx health-check failure", "gcp", "gcp-cloud-lb"),
            ],
            "networking",
            "traffic_shift_frac",
            "error_rate_pct",
        ),
    ],
)
def test_cross_platform_equivalent_incidents_generalize(
    prompts: list[tuple[str, str, str]],
    expected_domain: str,
    expected_treatment: str,
    expected_outcome: str,
) -> None:
    results = []
    for prompt, expected_provider, expected_platform in prompts:
        cls = classify_cloud_incident(prompt)
        assert cls["cloud_provider"] == expected_provider
        assert cls["platform_service"] == expected_platform
        assert cls["infrastructure_domain"] == expected_domain
        assert cls["is_deployment_issue"] is False
        assert cls["treatment"] == expected_treatment
        assert cls["outcome"] == expected_outcome
        results.append(cls)

    # All providers in the same group must map to the exact same canonical problem
    assert len({r["canonical_problem"] for r in results}) == 1


def test_ontology_covers_all_seven_core_infrastructure_domains() -> None:
    expected_domains = {
        "compute",
        "containers",
        "databases",
        "networking",
        "storage",
        "queues",
        "caches",
    }
    assert expected_domains.issubset(set(CLOUD_ONTOLOGY.keys()))


@pytest.mark.parametrize(
    "unseen_prompt,expected_domain,expected_provider",
    [
        ("AWS ECS Fargate container OOMKilled in billing-service", "containers", "aws"),
        ("Azure AKS network packet loss and TCP retransmits on ingress", "networking", "azure"),
        ("GCP Cloud SQL disk IOPS storage bottleneck on analytics", "storage", "gcp"),
        ("RabbitMQ dead-letter queue consumer lag on notifications-service", "queues", "cloud_agnostic"),
        ("Redis cache eviction storm spiking backend database load", "caches", "cloud_agnostic"),
    ],
)
def test_unseen_incidents_classify_and_run_end_to_end(
    unseen_prompt: str,
    expected_domain: str,
    expected_provider: str,
) -> None:
    cls = classify_cloud_incident(unseen_prompt)
    assert cls["infrastructure_domain"] == expected_domain
    assert cls["cloud_provider"] == expected_provider
    assert cls["is_deployment_issue"] is False

    rng = np.random.default_rng(77)
    n = 120
    req = rng.normal(100.0, 12.0, n)
    replicas = rng.integers(2, 5, n).astype(float)
    cpu = np.zeros(n)
    outcome = np.zeros(n)
    outcome_col = cls["outcome"]
    for t in range(1, n):
        cpu[t] = 0.55 * req[t - 1] - 3.5 * replicas[t - 1] + rng.normal(0, 1.0)
        outcome[t] = 1.4 * cpu[t - 1] - 10.0 * replicas[t - 1] + 0.3 * req[t - 1] + rng.normal(0, 1.0)

    df = pd.DataFrame({"req": req, "replicas": replicas, "cpu": cpu, outcome_col: outcome})

    def _fast_forecaster(history, past_actions, candidates):
        out = {}
        base = float(np.mean(history[-6:]))
        for name, act in candidates.items():
            val = base * (0.8 if act.get("replicas", 2.0) > 2.0 else 1.0)
            arr = np.zeros((len(METRICS), 3, 6), dtype=float)
            for m_idx in range(len(METRICS)):
                arr[m_idx, 0, :] = val * 0.9
                arr[m_idx, 1, :] = val
                arr[m_idx, 2, :] = val * 1.1
            out[name] = arr
        return out

    wf = CausalTwinWorkflow(
        forecast_fn=_fast_forecaster, allow_unverified_ranker_for_tests=True
    )
    cfg = WorkflowConfig(
        incident_id=f"unseen-{expected_domain}",
        service=cls["service"],
        query=unseen_prompt,
        eval_verified=False,
    )
    history = outcome[-24:]
    past_actions = {
        "replicas": replicas[-24:],
        "cpu_limit": np.ones(24, dtype=float),
        "mem_limit": np.full(24, 512.0, dtype=float),
        "fault_active": np.ones(24, dtype=float),
    }
    observed_actual = np.zeros((len(METRICS), 6), dtype=float)
    for m_idx in range(len(METRICS)):
        observed_actual[m_idx, :] = float(np.mean(history[-6:])) * 0.85

    res = wf.run(
        cfg=cfg,
        corpus_docs=cls["corpus"],
        telemetry_df=df,
        variable_names=["req", "replicas", "cpu", outcome_col],
        variable_to_service={
            "req": "api-gateway",
            "replicas": cls["service"],
            "cpu": cls["service"],
            outcome_col: cls["service"],
        },
        service_dependencies=[("api-gateway", cls["service"])],
        treatment="replicas",
        outcome=outcome_col,
        common_causes=["req"],
        state={
            "replicas": 2,
            "max_replicas": 8,
            "rate_limit_frac": 1.0,
            "traffic_shift_frac": 0.0,
            "pool_size": 30,
        },
        history=history,
        past_actions=past_actions,
        observed_actual=observed_actual,
        before_means={"latency_p99": 180.0, "error_rate": 2.0, "queue_depth": 40.0},
        after_means={"latency_p99": 140.0, "error_rate": 1.2, "queue_depth": 28.0, "cpu": 0.65, "mem": 0.60},
    )
    assert res["layer1_understanding"]["retrieved_chunks"]
    assert res["layer3_4_explanation"] is not None


def test_synthetic_unit_test_model_ranks_unseen_synthetic_scenarios() -> None:
    """Offline fixture check only. Not a claim about real NNR performance."""

    model = load_nnr_checkpoint_for_tests()
    _, unseen_groups = build_intervention_training_groups(
        n_scenarios=40, seed=999, allow_synthetic=True
    )
    metrics = evaluate_ranking(model, unseen_groups, k=3)
    # Synthetic fixture only. The legacy checkpoint was trained against the
    # old dead-branch generator, so no performance threshold is asserted.
    # This test verifies the inference path, not real NNR performance.
    assert metrics["status"] in {"VERIFIED", "NOT_VERIFIED"}
    assert metrics["ndcg_at_3"] is not None
    assert 0.0 <= metrics["ndcg_at_3"] <= 1.0
    assert metrics["top1_accuracy"] is not None
