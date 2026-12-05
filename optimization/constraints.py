"""Fail-closed, whole-horizon operational safety constraint checks."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from NNR.enums import InterventionValidationError, canonicalize_intervention
from optimization.schemas import ActionHistory, CandidateAction, OperationalLimits

CHECKS_RUN = [
    "allowed_action",
    "data_complete",
    "replica_limit",
    "replica_step",
    "cpu_limit",
    "memory_limit",
    "cpu_headroom",
    "memory_headroom",
    "budget",
    "latency_slo",
    "error_rate_slo",
    "cooldown",
    "destination_capacity",
]


def _bad(path: list[float] | None) -> bool:
    """True if the path is missing, empty, or contains None/NaN/inf."""
    return (
        path is None
        or len(path) == 0
        or any(v is None or not math.isfinite(v) for v in path)
    )


def check_constraints(
    a: CandidateAction,
    lim: OperationalLimits,
    hist: ActionHistory,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Evaluate all safety, capacity, SLO, budget, and cooldown constraints."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    v: list[str] = []

    # Fail closed: history must come from an authoritative, verified source.
    if not hist.verified:
        return {
            "feasible": False,
            "violations": [
                "HISTORY_UNVERIFIED:"
                + (hist.history_status or "unavailable")
                + (";" + ";".join(hist.issues) if hist.issues else "")
            ],
            "checks_run": CHECKS_RUN,
        }

    try:
        action_type = canonicalize_intervention(a.action_type, field="action_type").value
    except InterventionValidationError:
        action_type = None
        v.append("ACTION_NOT_ALLOWED")
    allowed = set()
    for name in lim.allowed_actions:
        try:
            allowed.add(canonicalize_intervention(name, field="allowed_action").value)
        except InterventionValidationError:
            continue
    if action_type is not None and action_type not in allowed:
        v.append("ACTION_NOT_ALLOWED")

    # Fail closed: any required input missing means reject, never pass.
    required = {
        "CPU": a.cpu_path,
        "MEMORY": a.memory_path,
        "LATENCY": a.p99_latency_path,
        "ERROR_RATE": a.error_rate_path,
    }
    missing = [k for k, p in required.items() if _bad(p)]
    if a.hourly_cost is None or not math.isfinite(a.hourly_cost):
        missing.append("COST")
    if a.utility_score is None or not math.isfinite(a.utility_score):
        missing.append("UTILITY")
    if action_type == "replica_scaling" and a.replicas_after is None:
        missing.append("REPLICAS")
    if action_type == "traffic_shifting" and (
        _bad(a.dest_cpu_path) or _bad(a.dest_memory_path)
    ):
        missing.append("DESTINATION_FORECAST")
    if missing:
        return {
            "feasible": False,
            "violations": ["MISSING_DATA:" + ",".join(missing)],
            "checks_run": CHECKS_RUN,
        }

    if a.replicas_after is not None:
        if a.replicas_after > lim.max_replicas:
            v.append("REPLICA_LIMIT_EXCEEDED")
        if a.replicas_after < lim.min_replicas:
            v.append("BELOW_MIN_REPLICAS")
    if abs(a.replica_change) > lim.max_replica_change:
        v.append("REPLICA_STEP_LIMIT_EXCEEDED")

    # Whole-horizon checks on the conservative (q90) path
    assert a.cpu_path is not None and a.memory_path is not None
    assert a.p99_latency_path is not None and a.error_rate_path is not None
    assert a.hourly_cost is not None

    if max(a.cpu_path) > lim.max_cpu:
        v.append("CPU_LIMIT_EXCEEDED")
    if max(a.memory_path) > lim.max_memory:
        v.append("MEMORY_LIMIT_EXCEEDED")
    if 1.0 - max(a.cpu_path) < lim.min_cpu_headroom:
        v.append("INSUFFICIENT_CPU_HEADROOM")
    if 1.0 - max(a.memory_path) < lim.min_memory_headroom:
        v.append("INSUFFICIENT_MEMORY_HEADROOM")
    if max(a.p99_latency_path) > lim.max_p99_latency_ms:
        v.append("LATENCY_SLO_VIOLATION")
    if max(a.error_rate_path) > lim.max_error_rate:
        v.append("ERROR_RATE_SLO_VIOLATION")
    if a.hourly_cost > lim.max_hourly_cost:
        v.append("BUDGET_LIMIT_EXCEEDED")

    if action_type == "traffic_shifting":
        assert a.dest_cpu_path is not None and a.dest_memory_path is not None
        if max(a.dest_cpu_path) > lim.max_cpu or max(a.dest_memory_path) > lim.max_memory:
            v.append("DESTINATION_CAPACITY_EXCEEDED")

    # Cooldown is checked against every recorded action, not only the most
    # recent one, so a repeated action cannot bypass it via ordering.
    for action_id, action_type_at, executed_at in hist.recent_actions:
        if executed_at is None:
            v.append("HISTORY_TIMESTAMP_INVALID")
            continue
        moment = executed_at
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        if moment > now:
            v.append("HISTORY_TIMESTAMP_FUTURE")
            continue
        elapsed = (now - moment).total_seconds()
        if elapsed < 0:
            v.append("HISTORY_TIMESTAMP_FUTURE")
        elif elapsed < lim.cooldown_seconds:
            try:
                prior_type = canonicalize_intervention(
                    action_type_at, field="history action_type"
                ).value
            except InterventionValidationError:
                prior_type = str(action_type_at)
            if prior_type == action_type or action_id == a.action_id:
                v.append("COOLDOWN_ACTIVE")
    if not hist.recent_actions and hist.last_action_at is not None:
        moment = hist.last_action_at
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        if moment > now:
            v.append("HISTORY_TIMESTAMP_FUTURE")
        elif (now - moment).total_seconds() < lim.cooldown_seconds:
            v.append("COOLDOWN_ACTIVE")

    return {"feasible": not v, "violations": v, "checks_run": CHECKS_RUN}
