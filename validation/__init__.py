"""Layer 5 Validation Layer: Docker fault injection, controlled experiments, and feedback."""

from validation.docker_runner import (
    DockerFaultSpec,
    KubernetesStagingSpec,
    run_docker_fault_experiment,
    run_k8s_staging_experiment,
)
from validation.experiments import evaluate_controlled_experiment

try:
    from validation.feedback import apply_validation_feedback
except ImportError:  # pragma: no cover
    apply_validation_feedback = None  # type: ignore[assignment]

__all__ = [
    "DockerFaultSpec",
    "KubernetesStagingSpec",
    "apply_validation_feedback",
    "evaluate_controlled_experiment",
    "run_docker_fault_experiment",
    "run_k8s_staging_experiment",
]
