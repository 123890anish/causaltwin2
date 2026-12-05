"""Kubernetes control-plane diagnostic ingestion, NetworkX topology checks, and DeploymentInterventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx


@dataclass(frozen=True)
class DeploymentIntervention:
    """Discrete software/configuration remediation for control-plane & deployment failures."""

    action: str
    target: str
    params: dict[str, Any]
    rationale: str
    safety_notes: tuple[str, ...] = ()


@dataclass
class K8sDiagnosticSnapshot:
    """Structured Kubernetes cluster state collected from pods, events, logs, and networking."""

    service: str
    namespace: str = "default"
    pod_phase: str = "Running"
    waiting_reason: str | None = None  # ImagePullBackOff, ErrImagePull, CreateContainerConfigError, CrashLoopBackOff
    terminated_reason: str | None = None  # OOMKilled
    exit_code: int | None = None
    events: list[str] = field(default_factory=list)
    previous_logs: str = ""
    container_command: str = ""
    jvm_flags: str = ""
    pod_labels: dict[str, str] = field(default_factory=dict)
    container_port: int | None = None
    service_selector: dict[str, str] = field(default_factory=dict)
    service_target_port: int | None = None
    endpoints_ready: list[str] = field(default_factory=list)
    network_policy_blocks_ingress: bool = False
    helm_release: str | None = None


def check_k8s_service_topology(snapshot: K8sDiagnosticSnapshot) -> dict[str, Any]:
    """Deterministic NetworkX check of Service -> Endpoints -> Pod labels/ports and NetworkPolicy."""
    graph = nx.DiGraph()
    svc_node = f"service:{snapshot.service}"
    ep_node = f"endpoints:{snapshot.service}"
    pod_node = f"pod:{snapshot.service}"

    graph.add_node(svc_node, kind="Service", selector=snapshot.service_selector, targetPort=snapshot.service_target_port)
    graph.add_node(ep_node, kind="Endpoints", ready=snapshot.endpoints_ready)
    graph.add_node(pod_node, kind="Pod", labels=snapshot.pod_labels, containerPort=snapshot.container_port)

    selector_match = bool(snapshot.service_selector) and all(
        snapshot.pod_labels.get(k) == v for k, v in snapshot.service_selector.items()
    )
    port_match = (
        snapshot.service_target_port is None
        or snapshot.container_port is None
        or snapshot.service_target_port == snapshot.container_port
    )
    has_endpoints = len(snapshot.endpoints_ready) > 0

    if selector_match and has_endpoints:
        graph.add_edge(svc_node, ep_node, status="routed")
        if port_match and not snapshot.network_policy_blocks_ingress:
            graph.add_edge(ep_node, pod_node, status="reachable")

    issues: list[str] = []
    if snapshot.service_selector and not selector_match:
        issues.append("service_selector_mismatch")
    if not port_match:
        issues.append("target_port_mismatch")
    if snapshot.service_selector and not has_endpoints:
        issues.append("empty_endpoints")
    if snapshot.network_policy_blocks_ingress:
        issues.append("network_policy_ingress_blocked")

    reachable = nx.has_path(graph, svc_node, pod_node)
    return {
        "reachable": reachable,
        "selector_match": selector_match,
        "port_match": port_match,
        "has_endpoints": has_endpoints,
        "network_policy_blocks_ingress": snapshot.network_policy_blocks_ingress,
        "issues": issues,
        "edge_count": graph.number_of_edges(),
    }


def diagnose_k8s_control_plane(snapshot: K8sDiagnosticSnapshot) -> dict[str, Any]:
    """Classify discrete Kubernetes deployment/tool failures and propose DeploymentInterventions."""
    events_text = " ".join(snapshot.events).lower()
    logs_text = snapshot.previous_logs.lower()
    reason = (snapshot.waiting_reason or "").strip()
    term_reason = (snapshot.terminated_reason or "").strip()
    topology = check_k8s_service_topology(snapshot)

    failure_mode: str | None = None
    root_causes: list[str] = []
    interventions: list[DeploymentIntervention] = []
    suppress_scale_replicas = False

    if reason in {"ImagePullBackOff", "ErrImagePull"} or "imagepullbackoff" in events_text or "errimagepull" in events_text:
        failure_mode = "ImagePullBackOff"
        suppress_scale_replicas = True
        root_causes.append("Invalid image tag, missing/expired imagePullSecrets, or registry pull denial.")
        interventions.append(
            DeploymentIntervention(
                action="rollback_helm_release",
                target=snapshot.helm_release or snapshot.service,
                params={"revision": "previous_healthy"},
                rationale="Roll back to last known-good image tag/manifest while fixing registry pull secret.",
                safety_notes=("verify_image_digest_and_pull_secret",),
            )
        )

    elif reason == "CreateContainerConfigError" or "createcontainerconfigerror" in events_text:
        failure_mode = "CreateContainerConfigError"
        suppress_scale_replicas = True
        root_causes.append("Missing or misspelled ConfigMap or Secret key reference in container spec.")
        interventions.append(
            DeploymentIntervention(
                action="sync_configmap_secret_ref",
                target=snapshot.service,
                params={"namespace": snapshot.namespace},
                rationale="Reconcile missing ConfigMap/Secret keys referenced by pod env/volumeMounts.",
                safety_notes=("validate_manifest_schema_before_apply",),
            )
        )

    elif snapshot.exit_code == 137 or term_reason == "OOMKilled" or "oomkilled" in events_text:
        failure_mode = "OOMKilled"
        root_causes.append("Container working set exceeded cgroup memory limit (exit code 137).")
        if "-xmx" in snapshot.jvm_flags.lower() or "maxrampercentage" in snapshot.jvm_flags.lower():
            root_causes.append("JVM heap flags may be misconfigured relative to container cgroup memory limits.")
        interventions.append(
            DeploymentIntervention(
                action="patch_resource_limits",
                target=snapshot.service,
                params={"memory_multiplier": 1.5, "align_jvm_max_ram_pct": 75.0},
                rationale="Increase container memory limit and align JVM cgroup heap flags instead of horizontal scaling.",
                safety_notes=("enforce_namespace_resource_quota",),
            )
        )

    elif reason == "CrashLoopBackOff" or "crashloopbackoff" in events_text:
        failure_mode = "CrashLoopBackOff"
        suppress_scale_replicas = True
        root_causes.append("Container crashes repeatedly on startup or fails aggressive livenessProbe.")
        if "liveness" in events_text or "probe failed" in events_text or "startup" in logs_text:
            interventions.append(
                DeploymentIntervention(
                    action="adjust_liveness_startup_probe",
                    target=snapshot.service,
                    params={"add_startup_probe": True, "remove_external_dep_from_liveness": True},
                    rationale="Add startupProbe for slow-starting container and keep external checks out of livenessProbe.",
                    safety_notes=("preserve_readiness_probe_for_traffic_gating",),
                )
            )
        interventions.append(
            DeploymentIntervention(
                action="rollback_helm_release",
                target=snapshot.helm_release or snapshot.service,
                params={"revision": "previous_healthy"},
                rationale="Roll back broken container entrypoint, args, or environment configuration.",
                safety_notes=("inspect_previous_container_logs",),
            )
        )

    elif snapshot.pod_phase == "Pending" or any(
        k in events_text for k in ("0/", "nodes are available", "taint", "nodeselector", "unbound immediate persistentvolumeclaims")
    ):
        failure_mode = "Pending"
        suppress_scale_replicas = True
        root_causes.append("Pod unschedulable due to node resource exhaustion, taints/tolerations, nodeSelector, or unbound PVC.")
        interventions.append(
            DeploymentIntervention(
                action="patch_resource_limits",
                target=snapshot.service,
                params={"fix_scheduling_constraints": True},
                rationale="Align pod requests/tolerations/PVC binding; suppress replica scaling until pods are schedulable.",
                safety_notes=("suppress_scale_replicas_when_pending",),
            )
        )

    elif topology["issues"]:
        failure_mode = "ServiceUnreachable"
        suppress_scale_replicas = True
        root_causes.append(f"Deterministic topology check failed: {', '.join(topology['issues'])}.")
        interventions.append(
            DeploymentIntervention(
                action="repair_service_selector_or_port",
                target=snapshot.service,
                params={"issues": topology["issues"]},
                rationale="Align Service selector/targetPort with Pod labels/containerPort and verify NetworkPolicy ingress.",
                safety_notes=("verify_endpoints_populated_after_patch",),
            )
        )

    return {
        "is_control_plane_failure": failure_mode is not None,
        "failure_mode": failure_mode,
        "root_causes": root_causes,
        "topology": topology,
        "suppress_scale_replicas": suppress_scale_replicas,
        "recommended_deployment_interventions": [
            {
                "action": iv.action,
                "target": iv.target,
                "params": iv.params,
                "rationale": iv.rationale,
                "safety_notes": list(iv.safety_notes),
            }
            for iv in interventions
        ],
    }
