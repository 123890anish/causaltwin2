"""Deterministic human-readable translator for all four CausalTwin layers."""

from __future__ import annotations

from typing import Any

from explanation.rationale_generator import _violation_text, forecast_table
from explanation.schemas import EvidenceBundle

HUMAN_STATUS_LABELS: dict[str, str] = {
    "evidence_available": "Awaiting human approval",
    "partial_evidence": "Investigation required",
    "insufficient_evidence": "Insufficient evidence",
    "NO_FEASIBLE_ACTION": "Action rejected by safety checks",
    "no_beneficial_action": "No beneficial action found",
    "pending_human_approval": "Awaiting human approval",
    "auto_executed_with_safety_controls": "Awaiting human approval",
    "blocked_by_safety_controls": "Action rejected by safety checks",
    "execution_successful": "Execution successful",
    "execution_failed": "Execution failed",
    "rollback_initiated": "Rollback initiated",
    "rollback_successful": "Rollback successful",
    "rollback_failed": "Rollback failed",
}


def translate_status(
    explanation_status: str,
    execution_status: str,
    opt_status: str | None = None,
    utility_score: float | None = None,
    post_execution: dict[str, Any] | None = None,
) -> str:
    """Translate internal status codes into clear operator-facing status labels."""
    if post_execution and post_execution.get("status") in HUMAN_STATUS_LABELS:
        return HUMAN_STATUS_LABELS[post_execution["status"]]
    if opt_status == "no_beneficial_action":
        return "No beneficial action found"
    if opt_status == "NO_FEASIBLE_ACTION":
        return "Action rejected by safety checks"
    # Utility sign is a relative ranking value, not evidence of benefit.
    if explanation_status == "insufficient_evidence":
        return "Insufficient evidence"
    if explanation_status == "partial_evidence":
        return "Investigation required"
    return HUMAN_STATUS_LABELS.get(execution_status, "Investigation required")


def translate_understanding(b: EvidenceBundle) -> dict[str, Any]:
    """Layer 1 human-readable summary of incident detection and missing info."""
    u = b.audit.get("understanding") or {}
    service = u.get("service") or (b.causal.affected_service if b.causal else "unknown service")
    category = u.get("incident_classification") or u.get("scenario_label") or "Unspecified incident"
    symptoms = u.get("symptoms") or (
        [f"Elevated or anomalous {b.causal.root_cause_metric}"] if b.causal else []
    )
    metrics = u.get("observed_metrics") or (b.forecast.metrics if b.forecast else [])
    missing = list(u.get("missing_evidence") or [])
    if b.causal is None and not missing:
        missing.append("Causal driver or telemetry context is incomplete.")
    confidence = u.get("confidence") or ("moderate" if b.causal else "low")

    if u.get("incident_classification") == "deployment_issue_unverified":
        summary = (
            f"Reported deployment issue on {service} ({u.get('subtype', 'deployment')}) "
            "cannot yet be verified from runtime telemetry alone. "
            f"Missing deployment evidence: {', '.join(missing)}."
        )
    elif b.causal is None and not u:
        summary = (
            f"The {service} incident was logged, but the available information is not "
            "sufficient to classify symptoms or determine the root cause."
        )
    else:
        sym_txt = ", ".join(symptoms) if symptoms else "anomalous service behavior"
        summary = (
            f"The {service} is experiencing {sym_txt} ({category}). "
            + (
                f"Observed metrics: {', '.join(metrics)}. "
                if metrics
                else "Observed metric details are limited. "
            )
            + (
                f"Missing information: {'; '.join(missing)}."
                if missing
                else f"Classification confidence is {confidence}."
            )
        )

    return {
        "summary": summary.strip(),
        "affected_service": service,
        "incident_category": category,
        "observed_symptoms": symptoms,
        "indicating_metrics": metrics,
        "missing_information": missing,
        "confidence": confidence,
    }


def translate_causal(
    b: EvidenceBundle,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Layer 2 human-readable explanation of causal discovery, DoWhy, and refutations."""
    c = b.causal
    i = b.intervention
    failed_checks = [f for f in findings if not f.get("ok", True)]

    if c is None and (i is None or i.estimated_effect is None):
        return {
            "summary": "No reliable causal driver or intervention effect could be established from the available data.",
            "possible_root_causes": [],
            "affected_services": [],
            "failed_validation_checks": [f["check"] for f in failed_checks],
            "effect_inconclusive": True,
        }

    parts: list[str] = []
    possible_causes: list[str] = []
    affected_services: list[str] = []
    effect_inconclusive = False

    if c is not None:
        possible_causes.append(c.root_cause_metric)
        affected_services = list(dict.fromkeys(c.causal_path or [c.affected_service]))
        parts.append(
            f"Tigramite detected a statistical association between '{c.root_cause_metric}' "
            f"and '{c.affected_service}' (not causal proof on its own)."
        )
        if c.causal_path:
            parts.append(
                f"Service dependency path (structural topology, not causal proof): {' -> '.join(c.causal_path)}."
            )

    if i is not None and i.estimated_effect is not None:
        direction = "reduce" if i.estimated_effect < 0 else "increase"
        ci = i.confidence_interval
        if ci is not None and ci[0] <= 0.0 <= ci[1]:
            effect_inconclusive = True
            parts.append(
                f"DoWhy estimated an effect of {i.estimated_effect:+.3g} on '{i.outcome_metric}', "
                f"but the confidence interval [{ci[0]:.3g}, {ci[1]:.3g}] includes zero, so the effect is inconclusive."
            )
        else:
            ci_txt = f" (CI [{ci[0]:.3g}, {ci[1]:.3g}])" if ci else " (no confidence interval)"
            parts.append(
                f"DoWhy estimates that changing '{i.action}' may {direction} '{i.outcome_metric}'{ci_txt}."
            )

    if failed_checks:
        parts.append(
            "Limitation: causal validation checks failed or disagreed "
            f"({', '.join(f['check'] for f in failed_checks)}), so this relationship has not "
            "been sufficiently validated as the root cause."
        )
    elif i is None or not i.refutations:
        parts.append(
            "Limitation: robustness refutation tests are incomplete, so causality is not yet confirmed."
        )

    return {
        "summary": " ".join(parts),
        "possible_root_causes": possible_causes,
        "affected_services": affected_services,
        "failed_validation_checks": [f["check"] for f in failed_checks],
        "effect_inconclusive": effect_inconclusive,
    }


def translate_prediction(b: EvidenceBundle) -> dict[str, Any]:
    """Layer 3 human-readable explanation of forecast benefits, risks, and uncertainty."""
    f = b.forecast
    o = b.optimization

    if f is None or not f.baseline or not f.intervention:
        return {
            "summary": "No counterfactual forecast is available, so the system cannot predict how an action will affect performance.",
            "predicted_benefits": [],
            "possible_side_effects": [],
            "reliable": False,
            "forecast_status": "forecast_evaluation_unverified",
        }

    rows = forecast_table(f)
    benefits: list[str] = []
    side_effects: list[str] = []
    for row in rows:
        m = row["metric"]
        delta = row["intervention_p50_mean"] - row["baseline_p50_mean"]
        if m in {"latency_p99", "error_rate", "queue_depth"}:
            if delta < 0:
                benefits.append(f"Predicted {m} reduction ({row['baseline_p50_mean']:.2f} -> {row['intervention_p50_mean']:.2f})")
            elif delta > 0:
                side_effects.append(f"Predicted {m} increase ({row['baseline_p50_mean']:.2f} -> {row['intervention_p50_mean']:.2f})")
        elif m in {"cpu", "mem"} and delta > 0:
            side_effects.append(f"Predicted {m} increase ({row['baseline_p50_mean']:.2f} -> {row['intervention_p50_mean']:.2f})")

    if o and o.status == "no_beneficial_action":
        benefits_note = (
            "No calibrated, measured beneficial action was available among "
            "the evaluated candidates. A negative expected utility or relative "
            "score sign is not evidence of benefit."
        )
    elif benefits and o and o.selected_action:
        benefits_note = f"Evaluating '{o.selected_action}': " + "; ".join(benefits) + "."
    else:
        benefits_note = (
            "No clear predicted improvement was found among evaluated candidates; "
            "a negative expected utility or relative score sign is not benefit evidence."
        )

    if not f.eval_verified:
        reliability = (
            "Forecast status: forecast_evaluation_unverified — model evaluation is not verified, "
            "so this prediction is uncertain and cannot authorize automated remediation."
        )
    else:
        reliability = "This is a probabilistic model forecast (not a guaranteed outcome)."

    return {
        "summary": f"{benefits_note} {reliability}".strip(),
        "predicted_benefits": benefits,
        "possible_side_effects": side_effects,
        "reliable": bool(f.eval_verified),
        "forecast_status": "forecast_evaluation_verified" if f.eval_verified else "forecast_evaluation_unverified",
    }


def translate_decision(
    b: EvidenceBundle,
    explanation_status: str,
    execution_status: str,
) -> dict[str, Any]:
    """Layer 4 human-readable decision, rejections, safety checks, and execution state."""
    o = b.optimization
    post_exec = b.audit.get("post_execution")

    if o is None:
        return {
            "human_status": "Insufficient evidence",
            "beneficial_action_exists": False,
            "summary": "No optimizer decision was produced, so no action was selected or executed.",
            "rejected_alternatives": [],
            "executed": False,
            "post_execution_summary": "No action was executed.",
            "diagnostic_details": None,
        }

    human_status = translate_status(
        explanation_status,
        execution_status,
        opt_status=o.status,
        utility_score=o.utility_score,
        post_execution=post_exec,
    )

    rejected_list = [
        {
            "action": item["action_id"],
            "reasons": [_violation_text(v) for v in item.get("violations", [])],
        }
        for item in o.rejected
    ]

    evidence_supports_rec = explanation_status == "evidence_available"
    # Sign of a relative NNR score is never evidence of benefit.
    beneficial_exists = (
        evidence_supports_rec
        and o.status == "SELECTED"
        and o.selected_action is not None
    )

    diagnostic_info = o.highest_ranked_diagnostic
    if not beneficial_exists and o.status == "SELECTED" and o.selected_action is not None and diagnostic_info is None:
        diagnostic_info = {
            "action_id": o.selected_action,
            "action_type": o.action_type,
            "utility_score": o.utility_score,
            "label": "Candidate passed constraints, not recommended (evidence unverified)",
        }

    if o.status == "no_beneficial_action":
        summary = (
            "No calibrated, measured beneficial action was found, so no action "
            "is recommended or executed."
        )
        executed = False
    elif post_exec and post_exec.get("executed"):
        # A recorded execution is reported factually; it is not an
        # authorization for automatic execution.
        summary = (
            f"Recorded execution of '{o.selected_action}': "
            f"{post_exec.get('summary', 'actual outcome recorded separately')}. "
            "Any future action still requires human approval."
        )
        executed = True
    elif not evidence_supports_rec:
        summary = (
            "No beneficial recommendation can be made because forecast evaluation or causal/incident "
            "evidence is incomplete or unverified. Passing hard constraints alone does not prove benefit."
        )
        executed = False
    elif execution_status == "pending_human_approval":
        summary = (
            f"'{o.selected_action}' ranked first after passing "
            f"{len(o.constraints_checked)} safety checks; awaiting human approval. "
            "No automated execution is authorized."
        )
        executed = False
    else:
        summary = (
            f"'{o.selected_action}' passed hard constraints, "
            "but automated execution was blocked by safety controls."
        )
        executed = False

    if post_exec and post_exec.get("executed"):
        post_summary = (
            f"Observed post-execution outcome ({post_exec.get('status', 'recorded')}): "
            f"{post_exec.get('summary', 'actual telemetry recorded separately from predictions.')}"
        )
    else:
        post_summary = "No live infrastructure change was executed (dry-run / blocked by safety controls)."

    return {
        "human_status": human_status,
        "beneficial_action_exists": beneficial_exists,
        "summary": summary,
        "rejected_alternatives": rejected_list,
        "executed": executed,
        "post_execution_summary": post_summary,
        "diagnostic_details": diagnostic_info,
    }


def build_human_view(
    b: EvidenceBundle,
    assessment: dict[str, Any],
    findings: list[dict[str, Any]],
    explanation_status: str,
    execution_status: str,
) -> dict[str, Any]:
    """Assemble the complete 11-section operator-friendly report from verified evidence."""
    l1 = translate_understanding(b)
    l2 = translate_causal(b, findings)
    l3 = translate_prediction(b)
    l4 = translate_decision(b, explanation_status, execution_status)

    missing_evidence = list(dict.fromkeys([*assessment["gaps"], *l1["missing_information"]]))

    next_steps: list[str] = []
    if missing_evidence:
        next_steps.append("Collect missing evidence: " + "; ".join(missing_evidence))
    if not l4["beneficial_action_exists"]:
        next_steps.append("Do not apply automated scaling/remediation; investigate root cause manually.")
    elif l4["human_status"] in {"Investigation required", "Insufficient evidence", "Action rejected by safety checks"}:
        next_steps.append("Review causal findings and verify telemetry before applying changes.")
    elif l4["human_status"] == "Ready for automatic execution":
        next_steps.append("Monitor post-execution SLOs and record actual outcomes for model calibration.")

    executive_summary = (
        f"[{l4['human_status']}] {l1['summary']} {l2['summary']} {l4['summary']}"
    ).strip()

    actions_evaluated = list(
        dict.fromkeys(
            ([b.optimization.selected_action] if b.optimization and b.optimization.selected_action else [])
            + (b.optimization.feasible_candidates if b.optimization else [])
            + [r["action"] for r in l4["rejected_alternatives"]]
        )
    )

    return {
        "executive_summary": executive_summary,
        "incident_summary": l1["summary"],
        "affected_services": l2["affected_services"] or [l1["affected_service"]],
        "what_system_detected": l1["observed_symptoms"] or [l1["incident_category"]],
        "detected_symptoms": l1["observed_symptoms"],
        "possible_root_cause": l2["possible_root_causes"],
        "possible_root_causes": l2["possible_root_causes"],
        "supporting_evidence": l2["summary"],
        "missing_evidence": missing_evidence,
        "evidence_gaps": assessment["gaps"],
        "actions_evaluated": actions_evaluated,
        "candidate_interventions": actions_evaluated,
        "predicted_outcomes": l3["summary"],
        "beneficial_action_exists": l4["beneficial_action_exists"],
        "selected_decision": {
            "action": b.optimization.selected_action if l4["beneficial_action_exists"] and b.optimization else None,
            "status": l4["human_status"],
            "rationale": l4["summary"],
        },
        "rejected_alternatives": l4["rejected_alternatives"],
        "safety_validation": {
            "constraints_checked": b.optimization.constraints_checked if b.optimization else [],
            "consistency_issues": l2["failed_validation_checks"],
            "forecast_status": l3["forecast_status"],
        },
        "execution_status": l4["human_status"],
        "executed": l4["executed"],
        "post_execution_results": l4["post_execution_summary"],
        "recommended_next_steps": next_steps,
        "diagnostic_details": {
            "highest_ranked_diagnostic": l4["diagnostic_details"],
        },
        "layer_explanations": {
            "understanding": l1,
            "causal_analysis": l2,
            "intervention_prediction": l3,
            "decision": l4,
        },
    }
