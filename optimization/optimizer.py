"""Deterministic constrained intervention selector with beneficial-utility gate."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Sequence

from optimization.constraints import CHECKS_RUN, check_constraints
from optimization.schemas import ActionHistory, CandidateAction, OperationalLimits


def optimize_interventions(
    candidates: Sequence[CandidateAction],
    limits: OperationalLimits,
    history: ActionHistory,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Filter candidates and select the best *calibrated* beneficial action.

    Raw NNR utility scores are relative ranking values: their sign is not
    evidence of benefit. A beneficial recommendation requires a separately
    calibrated/measured utility basis. Even then, execution is never
    automatic; human approval is mandatory.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    feasible: list[CandidateAction] = []
    rejected: list[dict[str, Any]] = []
    history_meta: dict[str, Any] = {
        "history_status": getattr(history, "history_status", "unavailable"),
        "history_verified": bool(getattr(history, "verified", False)),
        "history_source": getattr(history, "source", "unspecified"),
        "history_issues": list(getattr(history, "issues", ())),
    }

    for a in candidates:
        r = check_constraints(a, limits, history, now)
        if r["feasible"]:
            feasible.append(a)
        else:
            rejected.append({"action_id": a.action_id, "violations": r["violations"]})

    if not feasible:
        return {
            "status": "NO_FEASIBLE_ACTION",
            "selected_action": None,
            "beneficial_recommendation": None,
            "highest_ranked_candidate": None,
            "highest_ranked_diagnostic": None,
            "action_type": None,
            "utility_score": None,
            "feasible_candidates": [],
            "beneficial_candidates": [],
            "rejected_actions": rejected,
            "constraints_checked": CHECKS_RUN,
            "evaluated_at": now.isoformat(),
            "execution_status": "blocked_by_safety_controls",
            **history_meta,
        }

    feasible.sort(
        key=lambda a: (
            -(a.utility_score if a.utility_score is not None else float("-inf")),
            a.hourly_cost if a.hourly_cost is not None else float("inf"),
            abs(a.replica_change),
        )
    )
    best = feasible[0]
    beneficial = [
        a
        for a in feasible
        if a.utility_basis == "calibrated_measured"
        and a.utility_score is not None
        and math.isfinite(a.utility_score)
    ]

    # No sign threshold: only calibrated, measured utility authorizes benefit.
    if not beneficial:
        return {
            "status": "no_beneficial_action",
            "selected_action": None,
            "beneficial_recommendation": None,
            "highest_ranked_candidate": best.action_id,
            "highest_ranked_diagnostic": {
                "action_id": best.action_id,
                "action_type": best.action_type,
                "utility_score": best.utility_score,
                "label": "Best-ranked candidate, not recommended",
            },
            "action_type": None,
            "utility_score": best.utility_score,
            "feasible_candidates": [a.action_id for a in feasible],
            "beneficial_candidates": [],
            "feasibility": "passed_constraints_but_no_calibrated_utility_evidence",
            "benefit_basis": "relative_uncalibrated_scores_are_not_benefit_evidence",
            "constraints_checked": CHECKS_RUN,
            "alternatives": [],
            "rejected_actions": rejected,
            "forecast_model_version": best.forecast_model_version,
            "evaluated_at": now.isoformat(),
            "execution_status": "blocked_by_safety_controls",
            **history_meta,
        }

    winner = beneficial[0]
    return {
        "status": "SELECTED",
        "selected_action": winner.action_id,
        "beneficial_recommendation": winner.action_id,
        "highest_ranked_candidate": best.action_id,
        "highest_ranked_diagnostic": None,
        "action_type": winner.action_type,
        "utility_score": winner.utility_score,
        "feasible_candidates": [a.action_id for a in feasible],
        "beneficial_candidates": [a.action_id for a in beneficial],
        "feasibility": "passed",
        "constraints_checked": CHECKS_RUN,
        "alternatives": [
            {"action_id": a.action_id, "utility_score": a.utility_score}
            for a in beneficial[1:4]
        ],
        "rejected_actions": rejected,
        "forecast_model_version": winner.forecast_model_version,
        "evaluated_at": now.isoformat(),
        "execution_status": "pending_human_approval",
        "human_approval_required": True,
        "auto_execute": False,
        **history_meta,
    }
