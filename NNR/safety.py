"""Hard feasibility filtering and human-approval gate for recommendations.

Ranking and execution are separate.  The ranker never overrides safety
restrictions: infeasible actions are removed *before* scoring, and no
recommendation is ever authorized for automatic execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from NNR.enums import (
    CanonicalIntervention,
    canonicalize_intervention,
    require_action_id,
)
from NNR.features import extract_features
from NNR.schema import TrajectoryBundle

NO_VALID_RECOMMENDATION = "NO_VALID_RECOMMENDATION"
HUMAN_APPROVAL_REQUIRED = True
AUTOMATIC_EXECUTION_ALLOWED = False

REQUIRED_TELEMETRY = ("cpu", "mem", "latency_p99", "error_rate", "queue_depth")


class SafetyError(ValueError):
    """Raised when an action would violate a hard safety restriction."""


@dataclass(frozen=True)
class FeasibilityResult:
    feasible: tuple[dict[str, Any], ...]
    rejected: tuple[dict[str, Any], ...] = ()
    issues: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.feasible


def filter_feasible_actions(
    candidates: Sequence[Mapping[str, Any]],
    *,
    limits: Mapping[str, float],
    telemetry: Mapping[str, Any] | None = None,
    required_telemetry: Sequence[str] = REQUIRED_TELEMETRY,
) -> FeasibilityResult:
    """Apply hard safety checks before any ranking score is computed."""

    telemetry = dict(telemetry or {})
    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    issues: list[str] = []

    missing_signals = [s for s in required_telemetry if s not in telemetry]
    if missing_signals:
        issues.append("missing required telemetry: " + ", ".join(missing_signals))

    for cand in candidates:
        reasons: list[str] = []
        try:
            action_id = require_action_id(cand)
            iv = canonicalize_intervention(cand.get("intervention"))
        except ValueError as exc:
            rejected.append(
                {"action_id": cand.get("action_id"), "reasons": [str(exc)]}
            )
            issues.append(str(exc))
            continue

        if cand.get("applicable") is False:
            reasons.append("ACTION_NOT_APPLICABLE")
        if cand.get("human_review_required") is True:
            reasons.append("REQUIRES_REVIEW")

        replicas_after = cand.get("replicas_after")
        if replicas_after is not None:
            new_r = int(replicas_after)
            if new_r > limits.get("max_replicas", float("inf")):
                reasons.append("MAX_REPLICAS_EXCEEDED")
            if new_r < limits.get("min_replicas", 1):
                reasons.append("BELOW_MIN_REPLICAS")

        for key, limit_key in (("cpu", "max_cpu"), ("mem", "max_memory")):
            value = cand.get(key)
            if value is not None:
                try:
                    if float(value) > float(limits[limit_key]):
                        reasons.append(f"{limit_key.upper()}_EXCEEDED")
                except (KeyError, TypeError, ValueError):
                    reasons.append(f"INVALID_{key.upper()}")
        if cand.get("latency_p99") is not None and float(cand["latency_p99"]) > float(
            limits.get("latency_slo", float("inf"))
        ):
            reasons.append("LATENCY_SLO_VIOLATION")
        if cand.get("error_rate") is not None and float(cand["error_rate"]) > float(
            limits.get("error_slo", float("inf"))
        ):
            reasons.append("ERROR_SLO_VIOLATION")
        if cand.get("cost") is not None and float(cand["cost"]) > float(
            limits.get("max_cost", float("inf"))
        ):
            reasons.append("BUDGET_EXCEEDED")

        if iv is CanonicalIntervention.COMBINED_CPU_REPLICA and not cand.get(
            "combined_capability_verified", False
        ):
            reasons.append("COMBINED_ACTION_NOT_VERIFIED")
        if iv in (
            CanonicalIntervention.CPU_LIMIT_ADJUSTMENT,
            CanonicalIntervention.MEMORY_LIMIT_ADJUSTMENT,
        ) and not cand.get("limit_adjustment_supported", True):
            reasons.append("LIMIT_ADJUSTMENT_NOT_SUPPORTED")

        missing = [s for s in required_telemetry if s not in telemetry]
        if missing:
            reasons.append("TELEMETRY_UNAVAILABLE")
        if telemetry.get("healthy") is False and iv is not CanonicalIntervention.REPLICA_SCALING:
            reasons.append("SERVICE_UNHEALTHY")

        if reasons:
            rejected.append({"action_id": action_id, "reasons": reasons})
        else:
            entry = dict(cand)
            entry["intervention"] = iv.value
            entry["action_id"] = action_id
            feasible.append(entry)

    if not feasible:
        issues.append(NO_VALID_RECOMMENDATION)
    return FeasibilityResult(
        feasible=tuple(feasible),
        rejected=tuple(rejected),
        issues=tuple(issues),
    )


def build_recommendation(
    feasible: FeasibilityResult,
    ranked: Sequence[Mapping[str, Any]],
    *,
    model_eval_verified: bool,
) -> dict[str, Any]:
    """Wrap a ranked list as a recommendation with an explicit approval gate."""

    if feasible.empty or not ranked or not model_eval_verified:
        status = NO_VALID_RECOMMENDATION
        return {
            "status": status,
            "recommended_action": None,
            "ranked": [],
            "human_approval_required": HUMAN_APPROVAL_REQUIRED,
            "auto_execute": AUTOMATIC_EXECUTION_ALLOWED,
            "execution_status": "blocked_by_safety_controls",
            "issues": list(feasible.issues)
            or (["model checkpoint not verified"] if not model_eval_verified else []),
        }
    return {
        "status": "RANKING_AVAILABLE",
        "recommended_action": ranked[0].get("action_id"),
        "ranked": list(ranked),
        "human_approval_required": HUMAN_APPROVAL_REQUIRED,
        "auto_execute": AUTOMATIC_EXECUTION_ALLOWED,
        "execution_status": "pending_human_approval",
        "issues": [],
    }


def assert_no_automatic_execution(recommendation: Mapping[str, Any]) -> None:
    """Fail if a recommendation attempts to authorize automatic execution."""

    if recommendation.get("auto_execute") is not False:
        raise SafetyError("automatic execution is never authorized")
    if recommendation.get("human_approval_required") is not True:
        raise SafetyError("human approval is mandatory")


def score_feasible_candidates(
    feasible: FeasibilityResult,
    model: Any,
    baseline: TrajectoryBundle,
    bundles_by_action: Mapping[str, TrajectoryBundle],
    limits: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Score already-filtered candidates and return them in relative order."""

    if feasible.empty:
        return []
    rows: list[tuple[dict[str, Any], np.ndarray]] = []
    for cand in feasible.feasible:
        action_id = cand["action_id"]
        bundle = bundles_by_action.get(action_id)
        if bundle is None:
            continue
        features = extract_features(baseline, bundle, dict(limits))
        rows.append((cand, features))
    if not rows:
        return []
    import torch

    X = torch.tensor(np.stack([f for _, f in rows]), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        scores = model(X).cpu().numpy()
    order = np.argsort(-scores, kind="stable")
    return [
        {
            "action_id": rows[k][0]["action_id"],
            "intervention": rows[k][0]["intervention"],
            "score": float(scores[k]),
            "features": rows[k][1].tolist(),
        }
        for k in order
    ]
