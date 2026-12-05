"""Feature extraction from Chronos-2 forecast trajectories relative to baseline."""

from __future__ import annotations

import numpy as np

from NNR.schema import FEATURE_NAMES, METRICS, TrajectoryBundle

IDX = {m: i for i, m in enumerate(METRICS)}


def _median(q: np.ndarray, levels: list[float], m: str) -> np.ndarray:
    return q[IDX[m], levels.index(0.5)]


def _spread(q: np.ndarray, levels: list[float], m: str) -> np.ndarray:
    return q[IDX[m], levels.index(0.9)] - q[IDX[m], levels.index(0.1)]


def extract_features(
    baseline: TrajectoryBundle,
    candidate: TrajectoryBundle,
    limits: dict[str, float],
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute relative improvement, headroom, q90 saturation risk, and uncertainty."""
    if getattr(baseline, "is_post_intervention_observed", False) or getattr(
        candidate, "is_post_intervention_observed", False
    ):
        raise ValueError(
            "Post-intervention measurements must not leak into recommendation-time input features."
        )
    bq, cq, levels = baseline.quantiles, candidate.quantiles, candidate.quantile_levels
    iv = candidate.intervention
    if iv is None:
        raise ValueError("Candidate TrajectoryBundle must have a non-None Intervention.")

    def rel_reduction(m: str) -> float:
        b = _median(bq, levels, m)
        c = _median(cq, levels, m)
        return float((b.mean() - c.mean()) / (abs(b.mean()) + eps))

    cpu = _median(cq, levels, "cpu")
    mem = _median(cq, levels, "mem")
    lat_p90 = cq[IDX["latency_p99"], levels.index(0.9)]
    err_p90 = cq[IDX["error_rate"], levels.index(0.9)]

    breach = (
        (cq[IDX["cpu"], levels.index(0.9)] > limits["cpu_sat"])
        | (cq[IDX["mem"], levels.index(0.9)] > limits["mem_sat"])
        | (lat_p90 > limits["latency_slo"])
        | (err_p90 > limits["error_slo"])
    )
    saturation_risk = float(breach.mean())

    unc = np.mean(
        [
            _spread(cq, levels, m).mean() / (abs(_median(cq, levels, m)).mean() + eps)
            for m in METRICS
        ]
    )

    feats = {
        "latency_delta": rel_reduction("latency_p99"),
        "error_rate_delta": rel_reduction("error_rate"),
        "cpu_headroom": float(1.0 - cpu.max() / max(limits["cpu_sat"], eps)),
        "memory_headroom": float(1.0 - mem.max() / max(limits["mem_sat"], eps)),
        "queue_depth_delta": rel_reduction("queue_depth"),
        "saturation_risk": saturation_risk,
        "intervention_cost": float(iv.cost),
        "intervention_magnitude": float(iv.magnitude),
        "forecast_uncertainty": float(unc),
    }
    return np.array([feats[k] for k in FEATURE_NAMES], dtype="float32")
