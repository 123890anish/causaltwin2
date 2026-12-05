"""Integration adapters between CausalTwin's Transformer, Simulator, Optimizer, and Explanation Engine."""

from __future__ import annotations

from typing import Any

from causal_engine.models import CausalAnalysisRun
from causal_engine.schemas import EffectEvaluationInput
from causal_engine.service import build_report_from_run, evaluate_proposed_effect


def evaluate_transformer_hypothesis(
    *,
    incident_id: str,
    treatment: str,
    outcome: str,
    common_causes: list[str] | None = None,
    analysis_id: int | None = None,
) -> dict[str, Any]:
    """Allow the Transformer engine to submit a candidate intervention for causal verification.

    Does NOT approve or execute production infrastructure changes.
    """
    estimate = evaluate_proposed_effect(
        EffectEvaluationInput(
            incident_id=incident_id,
            analysis_id=analysis_id,
            treatment=treatment,
            outcome=outcome,
            common_causes=common_causes or [],
        )
    )
    return {
        "treatment": estimate.treatment,
        "outcome": estimate.outcome,
        "identifiability_status": estimate.identifiability_status,
        "estimated_effect": estimate.estimated_effect,
        "confidence_interval": estimate.confidence_interval,
        "evidence_status": estimate.evidence_status,
        "auto_apply_permitted": False,
    }


def export_for_what_if_simulator(analysis: CausalAnalysisRun) -> dict[str, Any]:
    """Provide validated graph and effect estimates to the What-If Simulator."""
    report = build_report_from_run(analysis)
    return {
        "incident_id": report.incident_id,
        "analysis_id": report.analysis_id,
        "graph_representation": report.graph_representation,
        "estimated_causal_effect": report.estimated_causal_effect,
        "overall_evidence_status": report.overall_evidence_status.value,
    }


def export_for_intervention_optimizer(analysis: CausalAnalysisRun) -> dict[str, Any]:
    """Provide effect estimates, uncertainty, and constraints to the Intervention Optimizer."""
    report = build_report_from_run(analysis)
    return {
        "incident_id": report.incident_id,
        "treatment": report.proposed_treatment,
        "outcome": report.proposed_outcome,
        "estimated_causal_effect": report.estimated_causal_effect,
        "identifiability_status": report.identifiability_status,
        "auto_apply_permitted": False,
    }


def export_for_explanation_engine(analysis: CausalAnalysisRun) -> dict[str, Any]:
    """Provide statistical evidence, assumptions, and refutations to the Explanation Engine."""
    report = build_report_from_run(analysis)
    return report.model_dump(mode="json")
