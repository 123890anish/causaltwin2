"""Schemas and constants for Chronos-2 multivariate counterfactual forecasting."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

TARGETS: list[str] = ["cpu", "mem", "latency_p50", "latency_p90", "error_rate", "rps"]
LEGACY_TARGETS_V1: list[str] = ["cpu", "mem", "latency_p95", "error_rate", "rps"]
ACTIONS: list[str] = ["replicas", "cpu_limit", "mem_limit", "fault_active"]
QUANTILES: list[float] = [0.1, 0.5, 0.9]
SCHEMA_VERSION: str = "v2_canonical_p50_p90"


class DatasetPurpose(str, Enum):
    """Explicit separation of datasets by causal role."""

    OBSERVATIONAL = "observational"
    FAULT_TELEMETRY = "fault_telemetry"
    VALIDATED_INTERVENTION = "validated_intervention"


class InterventionEpisodeRecord(BaseModel):
    """Validated schema for paired treatment/control intervention episodes."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1)
    pair_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    service_id: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    treatment_action: dict[str, float] = Field(min_length=1)
    control_action: dict[str, float] = Field(min_length=1)
    pre_intervention_telemetry: dict[str, list[float]] = Field(min_length=1)
    post_intervention_telemetry: dict[str, list[float]] = Field(min_length=1)
    sampling_interval: float = Field(gt=0.0)
    outcome_metrics: dict[str, float] = Field(min_length=1)


def normalize_action_covariates(
    action: dict[str, float],
    *,
    max_replicas: float = 16.0,
    max_cpu_limit: float = 8.0,
    max_mem_limit: float = 4096.0,
) -> dict[str, float]:
    """Encode discrete/raw action knobs as continuous normalized intensities in [0.0, 1.0]."""
    return {
        "replicas": max(0.0, min(1.0, float(action.get("replicas", 1.0)) / max_replicas)),
        "cpu_limit": max(0.0, min(1.0, float(action.get("cpu_limit", 1.0)) / max_cpu_limit)),
        "mem_limit": max(0.0, min(1.0, float(action.get("mem_limit", 512.0)) / max_mem_limit)),
        "fault_active": max(0.0, min(1.0, float(action.get("fault_active", 0.0)))),
    }


PRED_LEN: int = 24
CTX_LEN: int = 192
FREQ: str = "5s"
MIN_LEN: int = 256


class CandidateAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    replicas: float = 2.0
    cpu_limit: float = 1.0
    mem_limit: float = 512.0
    fault_active: float = 0.0


class ForecastRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1, max_length=64)
    episode_id: str | None = None
    candidates: dict[str, dict[str, float]] = Field(min_length=1)
    prediction_length: int = Field(default=PRED_LEN, ge=1, le=96)


class RankedInterventionOut(BaseModel):
    action_name: str
    latency_channel: str = "latency_p90"
    median_latency_p50: float | None = None
    median_latency_p90: float
    q90_latency_p90: float
    uncertainty_spread: float
    slo_breach_risk: float
    estimated_cost: float
    feasible: bool
    score: float
    raw_quantiles: dict[str, Any] = Field(default_factory=dict)
