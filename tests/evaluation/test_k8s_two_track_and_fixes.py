"""Tests for Two-Track K8s diagnostics, YAML chunking, dynamic limits, and decoding/action fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chronous.schemas import normalize_action_covariates
from data_pipeline.k8s_diagnostics import K8sDiagnosticSnapshot, diagnose_k8s_control_plane
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from embeddging.chunker import chunk_documents
from optimization.config import load_limits_for_service
from transformer.qwen_runner import parse_qwen_json_output
from validation.docker_runner import KubernetesStagingSpec, run_k8s_staging_experiment


def test_qwen_unclosed_think_tag_stripped_before_json_parse() -> None:
    raw = '<think>long unclosed reasoning...\n{"answer": "Rollback Helm release.", "confidence": "high", "key_points": ["ImagePullBackOff"], "cited_chunk_ids": ["k8s::chunk_0"]}'
    parsed = parse_qwen_json_output(raw, query="Why is pod failing?", fallback_chunk_ids=["fb::0"])
    assert parsed.answer == "Rollback Helm release."
    assert parsed.confidence == "high"
    assert parsed.cited_chunk_ids == ["k8s::chunk_0"]


def test_continuous_normalized_action_covariates() -> None:
    norm = normalize_action_covariates({"replicas": 4.0, "cpu_limit": 2.0, "mem_limit": 1024.0, "fault_active": 1.0})
    assert all(0.0 <= v <= 1.0 for v in norm.values())
    assert norm["replicas"] == 0.25
    assert norm["cpu_limit"] == 0.25
    assert norm["mem_limit"] == 0.25
    assert norm["fault_active"] == 1.0


def test_syntax_aware_yaml_chunking_keeps_selector_and_ports_together() -> None:
    yaml_doc = (
        "apiVersion: v1\nkind: Service\nmetadata:\n  name: orders-svc\nspec:\n"
        "  selector:\n    app: orders\n  ports:\n    - port: 80\n      targetPort: 8080\n"
    )
    chunks = chunk_documents([("orders-service.yaml", yaml_doc)])
    assert len(chunks) == 1
    assert "selector:" in chunks[0].text
    assert "targetPort: 8080" in chunks[0].text
    assert chunks[0].metadata.get("syntax_aware") is True


def test_k8s_control_plane_diagnoses_all_six_deployment_failure_modes() -> None:
    # 1. ImagePullBackOff
    d1 = diagnose_k8s_control_plane(K8sDiagnosticSnapshot(service="orders", waiting_reason="ImagePullBackOff"))
    assert d1["failure_mode"] == "ImagePullBackOff"
    assert d1["suppress_scale_replicas"] is True
    assert d1["recommended_deployment_interventions"][0]["action"] == "rollback_helm_release"

    # 2. CreateContainerConfigError
    d2 = diagnose_k8s_control_plane(K8sDiagnosticSnapshot(service="orders", waiting_reason="CreateContainerConfigError"))
    assert d2["failure_mode"] == "CreateContainerConfigError"
    assert d2["recommended_deployment_interventions"][0]["action"] == "sync_configmap_secret_ref"

    # 3. CrashLoopBackOff with probe failure
    d3 = diagnose_k8s_control_plane(
        K8sDiagnosticSnapshot(service="orders", waiting_reason="CrashLoopBackOff", events=["Liveness probe failed"])
    )
    assert d3["failure_mode"] == "CrashLoopBackOff"
    actions3 = [iv["action"] for iv in d3["recommended_deployment_interventions"]]
    assert "adjust_liveness_startup_probe" in actions3

    # 4. OOMKilled (Exit 137 + JVM)
    d4 = diagnose_k8s_control_plane(
        K8sDiagnosticSnapshot(service="orders", terminated_reason="OOMKilled", exit_code=137, jvm_flags="-Xmx2g")
    )
    assert d4["failure_mode"] == "OOMKilled"
    assert d4["recommended_deployment_interventions"][0]["action"] == "patch_resource_limits"

    # 5. Pending pod
    d5 = diagnose_k8s_control_plane(
        K8sDiagnosticSnapshot(service="orders", pod_phase="Pending", events=["0/3 nodes are available: 3 node(s) had taint"])
    )
    assert d5["failure_mode"] == "Pending"
    assert d5["suppress_scale_replicas"] is True

    # 6. Service selector / port / NetworkPolicy unreachable
    d6 = diagnose_k8s_control_plane(
        K8sDiagnosticSnapshot(
            service="orders",
            pod_labels={"app": "orders-v2"},
            container_port=8080,
            service_selector={"app": "orders-v1"},
            service_target_port=9090,
            endpoints_ready=[],
            network_policy_blocks_ingress=True,
        )
    )
    assert d6["failure_mode"] == "ServiceUnreachable"
    assert d6["topology"]["reachable"] is False
    assert "service_selector_mismatch" in d6["topology"]["issues"]
    assert d6["recommended_deployment_interventions"][0]["action"] == "repair_service_selector_or_port"


def test_two_track_workflow_routes_k8s_deployment_failures_deterministically() -> None:
    wf = CausalTwinWorkflow(
        forecast_fn=lambda *_: {}, allow_unverified_ranker_for_tests=True
    )
    cfg = WorkflowConfig(
        incident_id="k8s-pull-1",
        service="checkout-service",
        query="checkout-service pod stuck in ImagePullBackOff",
        k8s_snapshot=K8sDiagnosticSnapshot(service="checkout-service", waiting_reason="ImagePullBackOff"),
    )
    res = wf.run(
        cfg=cfg,
        corpus_docs=[("k8s_runbook", "ImagePullBackOff indicates invalid tag or missing imagePullSecrets.")],
        telemetry_df=pd.DataFrame(),
        variable_names=[],
        variable_to_service={},
        service_dependencies=[],
        treatment="replicas",
        outcome="latency_p99",
        common_causes=[],
        state={},
        history=np.zeros(6),
        past_actions={},
        observed_actual=np.zeros((6, 6)),
        before_means={},
        after_means={},
    )
    assert res["diagnostic_track"] == "deterministic_deployment_diagnostics"
    assert res["suppress_scale_replicas"] is True
    assert res["deployment_interventions"][0]["action"] == "rollback_helm_release"


def test_dynamic_limits_eliminate_single_service_yaml_lockin() -> None:
    limits = load_limits_for_service(
        "cart-service",
        fallback_path="optimization/configs/payment-service.yaml",
        k8s_resources={"min_replicas": 2, "max_replicas": 16},
    )
    assert limits.service == "cart-service"
    assert limits.min_replicas == 2
    assert limits.max_replicas == 16


def test_k8s_staging_harness_dry_run_never_mutates_cluster() -> None:
    res = run_k8s_staging_experiment(
        KubernetesStagingSpec(service="checkout-service", fault_type="helm_rollback"),
        execute_live=False,
    )
    assert res["executed"] is False
    assert res["mode"] == "dry_run"
    assert res["planned_command"][:2] == ["helm", "rollback"]
