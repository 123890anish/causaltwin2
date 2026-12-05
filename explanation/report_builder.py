"""Final structured explanation report builder with audit metadata."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from explanation.consistency import check_consistency
from explanation.evidence_collector import assess, overall_status
from explanation.human_translator import build_human_view
from explanation.rationale_generator import generate_rationale
from explanation.schemas import EvidenceBundle


def build_report(
    bundle: EvidenceBundle,
    decision_id: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic, auditable explanation report with human & technical views."""
    assessment = assess(bundle)
    findings = check_consistency(bundle)
    status = overall_status(assessment["sections"])
    if any(not f["ok"] for f in findings) and status == "evidence_available":
        status = "partial_evidence"

    rationale = generate_rationale(bundle, assessment, findings)
    # Raw utility scores are relative ranking values. Their sign is not
    # evidence of benefit, and no recommendation is ever auto-executed.
    decision_available = (
        bundle.optimization is not None
        and bundle.optimization.status == "SELECTED"
        and bundle.optimization.selected_action is not None
        and status == "evidence_available"
    )
    execution_status = (
        "pending_human_approval"
        if decision_available
        else "blocked_by_safety_controls"
    )
    audit_metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "telemetry_window": bundle.audit.get("telemetry_window"),
        "forecast_model_version": bundle.forecast.model_version if bundle.forecast else None,
        "forecast_horizon": bundle.forecast.horizon if bundle.forecast else None,
        "forecast_eval_verified": bundle.forecast.eval_verified if bundle.forecast else None,
        "ranker_version": bundle.audit.get("ranker_version"),
        "causal_graph_version": bundle.causal.graph_version if bundle.causal else None,
        "dowhy_estimand": bundle.intervention.estimand if bundle.intervention else None,
        "dowhy_version": bundle.intervention.dowhy_version if bundle.intervention else None,
        "optimizer_limits_version": bundle.optimization.limits_version if bundle.optimization else None,
    }
    human_view = build_human_view(
        bundle, assessment, findings, status, execution_status
    )

    return {
        "decision_id": decision_id or f"decision_{uuid.uuid4().hex[:10]}",
        "selected_action": bundle.optimization.selected_action if bundle.optimization else None,
        "explanation_status": status,
        "evidence_gaps": assessment["gaps"],
        "evidence_sections": {k: v.value for k, v in assessment["sections"].items()},
        **rationale,
        "audit_metadata": audit_metadata,
        "execution_status": execution_status,
        "human_view": human_view,
        "technical_view": {
            "explanation_status": status,
            "execution_status": execution_status,
            "evidence_sections": {k: v.value for k, v in assessment["sections"].items()},
            "sections": rationale.get("sections", {}),
            "consistency_findings": findings,
            "audit_metadata": audit_metadata,
        },
    }
