"""Dataclasses for operational limits, candidate actions, and action history."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass(frozen=True)
class OperationalLimits:
    service: str
    min_replicas: int
    max_replicas: int
    max_cpu: float  # fractions, 0..1
    max_memory: float  # fractions, 0..1
    max_hourly_cost: float
    max_p99_latency_ms: float
    max_error_rate: float
    min_cpu_headroom: float  # fractions, 0..1
    min_memory_headroom: float  # fractions, 0..1
    cooldown_seconds: int
    max_replica_change: int
    allowed_actions: frozenset[str]
    allowed_combinations: tuple[tuple[str, ...], ...] = ()


@dataclass
class CandidateAction:
    action_id: str
    action_type: str  # scale_replicas | rate_limit | traffic_shift | parameter_tuning
    utility_score: Optional[float]
    replicas_after: Optional[int]
    replica_change: int
    hourly_cost: Optional[float]
    # Full-horizon conservative paths (q90), one value per step. None = missing.
    cpu_path: Optional[list[float]] = None
    memory_path: Optional[list[float]] = None
    p99_latency_path: Optional[list[float]] = None  # ms
    error_rate_path: Optional[list[float]] = None
    # Destination service, for traffic shifting
    dest_cpu_path: Optional[list[float]] = None
    dest_memory_path: Optional[list[float]] = None
    forecast_model_version: str = ""
    trajectory: dict[str, Any] = field(default_factory=dict)
    # Raw NNR scores are relative ranking values, not calibrated benefit
    # estimates. Only measured, validated utility may authorize a beneficial
    # recommendation.
    utility_basis: str = "relative_uncalibrated"


@dataclass
class ActionHistory:
    """Executed-action history snapshot used by cooldown checks.

    Constructing this directly with defaults is deliberately *unverified*:
    callers must resolve history through ``optimization.history`` before an
    action can be authorized. An empty in-memory list is not evidence that no
    action was previously executed.
    """

    last_action_at: Optional[datetime] = None
    last_action_type: Optional[str] = None
    verified: bool = False
    history_status: str = "unavailable"
    service: str = ""
    source: str = "unspecified"
    issues: tuple[str, ...] = ()
    recent_actions: tuple[tuple[str, str, datetime], ...] = ()
