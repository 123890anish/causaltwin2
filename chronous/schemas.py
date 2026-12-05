"""Schemas and constants for Chronos-2 multivariate counterfactual forecasting."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

TARGETS: list[str] = ["cpu", "mem", "latency_p50", "latency_p90", "error_rate", "rps"]
PRIMARY_LATENCY_TARGET: str = "latency_p90"
SUPPORTED_LATENCY_TARGETS: tuple[str, ...] = ("latency_p50", "latency_p90")
PROHIBITED_SUBSTITUTE_TARGETS: frozenset[str] = frozenset({"latency_p95"})
LEGACY_TARGETS_V1: list[str] = ["cpu", "mem", "latency_p95", "error_rate", "rps"]
ACTIONS: list[str] = ["replicas", "cpu_limit", "mem_limit", "fault_active"]
QUANTILES: list[float] = [0.1, 0.5, 0.9]
SCHEMA_VERSION: str = "v2_canonical_p50_p90"

CANONICAL_TARGET_CONTRACT: dict[str, dict[str, Any]] = {
    "cpu": {
        "unit": "%",
        "definition": "CPU utilization (%)",
        "required": True,
        "allow_zero_fill_when_missing": False,
        "conversion_rules": "ratio [0,1] -> % (multiply by 100 when source is documented ratio); preserve raw % otherwise",
    },
    "mem": {
        "unit": "MB",
        "definition": "Memory usage (MB)",
        "required": True,
        "allow_zero_fill_when_missing": False,
        "conversion_rules": "bytes -> MB (divide by 1024^2 when source is in bytes)",
    },
    "latency_p50": {
        "unit": "ms",
        "definition": "50th percentile request latency P50 (ms)",
        "percentile": 50,
        "required": True,
        "allow_zero_fill_when_missing": False,
        "conversion_rules": "seconds -> ms (multiply by 1000 when source is in seconds); never map into P90 or P95",
    },
    "latency_p90": {
        "unit": "ms",
        "definition": "90th percentile request latency P90 (ms)",
        "percentile": 90,
        "required": True,
        "allow_zero_fill_when_missing": False,
        "conversion_rules": "seconds -> ms (multiply by 1000 when source is in seconds); primary ranking percentile; never map into P95",
    },
    "error_rate": {
        "unit": "%",
        "definition": "Error percentage (%) = (error_count / request_count) * 100",
        "required": False,
        "allow_zero_fill_when_missing": False,
        "conversion_rules": "computed from error_count and request_count denominator; marked unavailable (NaN) until valid measurements exist",
    },
    "rps": {
        "unit": "req/s",
        "definition": "Actual requests per second",
        "required": True,
        "allow_zero_fill_when_missing": False,
        "conversion_rules": "must measure request rate (req/s); never substitute network byte traffic (network_rx/tx)",
    },
}

CANONICAL_ACTION_CONTRACT: dict[str, dict[str, Any]] = {
    "replicas": {
        "unit": "count",
        "definition": "Active service replica count",
        "allow_default_fabrication": False,
    },
    "cpu_limit": {
        "unit": "cores",
        "definition": "Container CPU limit in cores",
        "allow_default_fabrication": False,
    },
    "mem_limit": {
        "unit": "MB",
        "definition": "Container memory limit in MB",
        "allow_default_fabrication": False,
    },
    "fault_active": {
        "unit": "state",
        "definition": "Fault injection state (1.0=active, 0.0=inactive, NaN=unknown)",
        "allow_default_fabrication": False,
    },
}


class DatasetPurpose(str, Enum):
    """Explicit separation of datasets by causal role."""

    OBSERVATIONAL = "observational"
    FAULT_TELEMETRY = "fault_telemetry"
    VALIDATED_INTERVENTION = "validated_intervention"


class ModelingTask(str, Enum):
    """Architectural separation between ordinary telemetry forecasting and intervention-effect prediction."""

    OBSERVATIONAL_FORECASTING = "observational_forecasting"
    INTERVENTION_EFFECT_PREDICTION = "intervention_effect_prediction"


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
    control_pre_telemetry: dict[str, list[float]] | None = None
    control_post_telemetry: dict[str, list[float]] | None = None
    sampling_interval: float = Field(gt=0.0)
    outcome_metrics: dict[str, float] = Field(min_length=1)


def validate_canonical_target_schema(
    targets: Sequence[str],
    *,
    require_latency_p90: bool = True,
) -> dict[str, Any]:
    """Validate target names against the canonical schema and reject incompatible definitions.

    Safeguards:
    - Never allows mapping P50 or P90 into a P95 field.
    - Rejects unknown or incompatible target names before training.
    - Records units and conversion rules for dataset/checkpoint metadata.
    """
    t_list = [str(t) for t in targets]
    prohibited = [t for t in t_list if t in PROHIBITED_SUBSTITUTE_TARGETS]
    if prohibited:
        raise ValueError(
            f"Incompatible target definition(s) {prohibited}: P50/P90 must never be mapped into a P95 field. "
            f"Use canonical targets {TARGETS}."
        )
    unknown = [t for t in t_list if t not in CANONICAL_TARGET_CONTRACT]
    if unknown:
        raise ValueError(
            f"Unknown target definition(s) {unknown}; supported canonical targets are {list(CANONICAL_TARGET_CONTRACT)}."
        )
    if require_latency_p90 and PRIMARY_LATENCY_TARGET not in t_list:
        raise ValueError(
            f"Canonical schema requires '{PRIMARY_LATENCY_TARGET}' so forecasting and ranking layers share the same latency percentile."
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "targets": t_list,
        "primary_latency_target": PRIMARY_LATENCY_TARGET if PRIMARY_LATENCY_TARGET in t_list else (
            "latency_p50" if "latency_p50" in t_list else None
        ),
        "units": {t: CANONICAL_TARGET_CONTRACT[t]["unit"] for t in t_list},
        "conversion_rules": {t: CANONICAL_TARGET_CONTRACT[t]["conversion_rules"] for t in t_list},
    }


def parse_sampling_frequency_seconds(freq: str) -> float:
    """Parse a pandas-style frequency string (e.g. '5s', '60s', '1min', '500ms') into seconds."""
    raw = str(freq).strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hour|hours)", raw)
    if not m:
        raise ValueError(f"Unsupported sampling frequency format: {freq!r}")
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "ms":
        return val / 1000.0
    if unit in {"s", "sec", "secs", "second", "seconds"}:
        return val
    if unit in {"m", "min", "mins", "minute", "minutes"}:
        return val * 60.0
    return val * 3600.0


def compute_window_durations(
    *,
    ctx_len: int,
    pred_len: int,
    freq: str,
) -> dict[str, Any]:
    """Compute exact physical durations for context and prediction windows at sampling frequency `freq`."""
    step_s = parse_sampling_frequency_seconds(freq)
    if step_s <= 0 or ctx_len <= 0 or pred_len <= 0:
        raise ValueError(f"Invalid window parameters: ctx_len={ctx_len}, pred_len={pred_len}, freq={freq!r}")
    ctx_s = float(ctx_len) * step_s
    pred_s = float(pred_len) * step_s
    return {
        "freq": str(freq),
        "sampling_interval_seconds": round(step_s, 6),
        "ctx_len": int(ctx_len),
        "pred_len": int(pred_len),
        "min_required_series_len": int(ctx_len + pred_len),
        "context_duration_seconds": round(ctx_s, 3),
        "prediction_duration_seconds": round(pred_s, 3),
        "context_duration_minutes": round(ctx_s / 60.0, 4),
        "prediction_duration_minutes": round(pred_s / 60.0, 4),
    }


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
    latency_channel: str = PRIMARY_LATENCY_TARGET
    median_latency_p50: float | None = None
    median_latency_p90: float
    q90_latency_p90: float
    uncertainty_spread: float
    slo_breach_risk: float
    estimated_cost: float
    feasible: bool
    score: float
    raw_quantiles: dict[str, Any] = Field(default_factory=dict)
