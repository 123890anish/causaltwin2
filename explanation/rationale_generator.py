"""Deterministic template-based rationale generator (zero free-text fabrication)."""

from __future__ import annotations

from typing import Any

import numpy as np

from explanation.schemas import EvidenceBundle, ForecastEvidence

VIOLATION_TEXT: dict[str, str] = {
    "ACTION_NOT_ALLOWED": "action type is not permitted for this service",
    "REPLICA_LIMIT_EXCEEDED": "would exceed the replica cap",
    "BELOW_MIN_REPLICAS": "would drop below minimum replicas",
    "REPLICA_STEP_LIMIT_EXCEEDED": "replica change larger than allowed per interval",
    "CPU_LIMIT_EXCEEDED": "forecast CPU (q90) exceeds the limit",
    "MEMORY_LIMIT_EXCEEDED": "forecast memory (q90) exceeds the limit",
    "INSUFFICIENT_CPU_HEADROOM": "forecast CPU headroom below the minimum",
    "INSUFFICIENT_MEMORY_HEADROOM": "forecast memory headroom below the minimum",
    "BUDGET_LIMIT_EXCEEDED": "hourly cost exceeds the budget",
    "LATENCY_SLO_VIOLATION": "forecast p99 latency (q90) exceeds the SLO",
    "ERROR_RATE_SLO_VIOLATION": "forecast error rate (q90) exceeds the SLO",
    "COOLDOWN_ACTIVE": "cooldown period still active",
    "DESTINATION_CAPACITY_EXCEEDED": "destination service forecast exceeds capacity",
}


def _violation_text(code: str) -> str:
    if code.startswith("MISSING_DATA:"):
        return (
            "required forecast data was missing, so the action was rejected (fail closed): "
            + code.split(":", 1)[1]
        )
    return VIOLATION_TEXT.get(code, f"constraint {code} (no description registered)")


def forecast_table(f: ForecastEvidence) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in f.metrics:
        if m in f.baseline and m in f.intervention:
            b, i = f.baseline[m], f.intervention[m]
            rows.append(
                {
                    "metric": m,
                    "baseline_p50_mean": float(np.mean(b["p50"])),
                    "intervention_p50_mean": float(np.mean(i["p50"])),
                    "baseline_p90_max": float(np.max(b["p90"])),
                    "intervention_p90_max": float(np.max(i["p90"])),
                    "horizon_steps": f.horizon,
                }
            )
    return rows


def generate_rationale(
    b: EvidenceBundle,
    assessment: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    sec = assessment["sections"]
    r: dict[str, Any] = {"sections": {}}

    if sec["causal"].value != "missing" and b.causal is not None:
        c = b.causal
        r["sections"]["causal_driver"] = {
            "statement": (
                f"Tigramite reports a statistical relationship ({c.relationship}) "
                f"from '{c.root_cause_metric}' affecting '{c.affected_service}'"
                + (f" (p={c.p_value:.4g})" if c.p_value is not None else "")
                + (
                    f". Dependency path from the service graph: {' -> '.join(c.causal_path)}."
                    if c.causal_path
                    else "."
                )
            ),
            "caveat": "A statistical association under Tigramite's assumptions. Not proof of causation.",
        }
    else:
        r["sections"]["causal_driver"] = {
            "statement": "Insufficient evidence: no causal driver identified."
        }

    if sec["intervention"].value != "missing" and b.intervention is not None:
        i = b.intervention
        ci = (
            f"CI [{i.confidence_interval[0]:.3g}, {i.confidence_interval[1]:.3g}]"
            if i.confidence_interval
            else "no confidence interval available"
        )
        ref = (
            "; ".join(
                f"{k}: {'passed' if v.get('passed') else 'FAILED'}"
                for k, v in i.refutations.items()
            )
            or "no refutation tests recorded"
        )
        r["sections"]["intervention_effect"] = {
            "statement": (
                f"DoWhy estimates an effect of {i.estimated_effect:+.3g} on {i.outcome_metric} "
                f"for '{i.action}' ({ci}). Refutations: {ref}."
            ),
            "caveat": "Holds only under the stated estimand and causal graph.",
        }
    else:
        r["sections"]["intervention_effect"] = {
            "statement": "Insufficient evidence: no estimated intervention effect."
        }

    if sec["forecast"].value != "missing" and b.forecast is not None:
        r["sections"]["forecast_comparison"] = {
            "table": forecast_table(b.forecast),
            "caveat": "Model forecasts, not observed results."
            + (
                ""
                if b.forecast.eval_verified
                else " Forecast model evaluation is NOT verified."
            ),
        }
    else:
        r["sections"]["forecast_comparison"] = {
            "statement": "Insufficient evidence: no forecast comparison."
        }

    o = b.optimization
    if o:
        if o.status == "SELECTED" and o.selected_action is not None:
            score_text = (
                f"relative score {o.utility_score:.3f}"
                if o.utility_score is not None
                else "no calibrated score"
            )
            stmt = (
                f"'{o.selected_action}' ranked first among candidates that passed "
                f"all {len(o.constraints_checked)} checked constraints ({score_text}); "
                "utility sign is not benefit evidence and human approval is required."
            )
        elif o.status == "no_beneficial_action":
            stmt = (
                "No calibrated, measured beneficial action was available "
                "(no_beneficial_action). No action was recommended."
            )
        else:
            stmt = "No candidate passed the hard constraints. No action was selected."
        r["sections"]["decision"] = {
            "statement": stmt,
            "rejected": [
                {
                    "action_id": x["action_id"],
                    "reasons": [_violation_text(v) for v in x["violations"]],
                }
                for x in o.rejected
            ],
            "alternatives_considered": o.alternatives,
        }

    r["consistency_findings"] = findings
    return r
