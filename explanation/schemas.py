"""Typed evidence schemas for the explanation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class EvidenceStatus(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    MISSING = "missing"


@dataclass
class CausalEvidence:
    root_cause_metric: str
    affected_service: str
    causal_path: list[str]
    relationship: str
    p_value: Optional[float] = None
    lag: Optional[int] = None
    graph_version: str = ""
    method: str = "tigramite"


@dataclass
class InterventionEvidence:
    action: str
    outcome_metric: str
    estimated_effect: Optional[float] = None
    confidence_interval: Optional[tuple[float, float]] = None
    estimand: str = ""
    refutations: dict[str, dict[str, Any]] = field(default_factory=dict)
    dowhy_version: str = ""


@dataclass
class ForecastEvidence:
    metrics: list[str]
    quantile_levels: list[float]
    baseline: dict[str, dict[str, list[float]]]
    intervention: dict[str, dict[str, list[float]]]
    horizon: int
    model_version: str = ""
    eval_verified: bool = False  # set True only after zero-MAE/constant-target issues are resolved


@dataclass
class OptimizationEvidence:
    selected_action: Optional[str]
    action_type: Optional[str]
    utility_score: Optional[float]
    status: str  # SELECTED | NO_FEASIBLE_ACTION | no_beneficial_action
    constraints_checked: list[str] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    limits_version: str = ""
    highest_ranked_diagnostic: Optional[dict[str, Any]] = None
    feasible_candidates: list[str] = field(default_factory=list)
    beneficial_candidates: list[str] = field(default_factory=list)


@dataclass
class EvidenceBundle:
    causal: Optional[CausalEvidence]
    intervention: Optional[InterventionEvidence]
    forecast: Optional[ForecastEvidence]
    optimization: Optional[OptimizationEvidence]
    audit: dict[str, Any] = field(default_factory=dict)
