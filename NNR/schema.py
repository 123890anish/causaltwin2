"""Intervention, TrajectoryBundle, and feature schema for NNR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from NNR.enums import (
    INTERVENTION_ENUM_VERSION,
    CanonicalIntervention,
    InterventionValidationError,
    canonicalize_intervention,
)

# One centralized canonical enum.  ``InterventionType`` is kept as an alias so
# existing imports keep working while every component uses the same taxonomy.
InterventionType = CanonicalIntervention

FEATURE_SCHEMA_VERSION = "nnr_features_v1"


@dataclass(frozen=True)
class Intervention:
    type: InterventionType
    service: str
    params: dict[str, Any]
    magnitude: float
    cost: float
    target_service: str | None = None

    def __post_init__(self) -> None:
        canonical = canonicalize_intervention(self.type, field="intervention type")
        object.__setattr__(self, "type", canonical)
        if not isinstance(self.service, str) or not self.service.strip():
            raise InterventionValidationError("missing service in Intervention")
        if not isinstance(self.params, dict):
            raise InterventionValidationError("Intervention.params must be a mapping")

    @property
    def action_id(self) -> str:
        """Stable identifier derived from the canonical type and parameters."""

        import hashlib
        import json

        payload = json.dumps(
            {"type": self.type.value, "service": self.service, "params": self.params},
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
        return f"{self.type.value}:{self.service}:{digest}"


# Order must match the forecaster adapter's metric rows.
METRICS: list[str] = [
    "cpu",
    "mem",
    "latency_p99",
    "error_rate",
    "rps",
    "queue_depth",
]


@dataclass
class TrajectoryBundle:
    """Forecast for one candidate. Shapes: (n_metrics, n_quantiles, horizon)."""

    intervention: Intervention | None  # None = do-nothing baseline
    quantiles: np.ndarray
    quantile_levels: list[float]


FEATURE_NAMES: list[str] = [
    "latency_delta",
    "error_rate_delta",
    "cpu_headroom",
    "memory_headroom",
    "queue_depth_delta",
    "saturation_risk",
    "intervention_cost",
    "intervention_magnitude",
    "forecast_uncertainty",
]
