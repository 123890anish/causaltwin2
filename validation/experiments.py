"""Controlled A/B, shadow, and canary experiment evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np


def evaluate_controlled_experiment(
    control_metrics: dict[str, list[float]],
    treatment_metrics: dict[str, list[float]],
    *,
    experiment_type: str = "canary",
) -> dict[str, Any]:
    """Compare treatment vs control baseline to measure real causal lift and side effects."""
    lifts: dict[str, dict[str, float]] = {}
    for metric, ctrl_vals in control_metrics.items():
        if metric not in treatment_metrics:
            continue
        c_arr = np.asarray(ctrl_vals, dtype=float)
        t_arr = np.asarray(treatment_metrics[metric], dtype=float)
        if len(c_arr) == 0 or len(t_arr) == 0:
            continue
        c_mean = float(np.mean(c_arr))
        t_mean = float(np.mean(t_arr))
        abs_diff = t_mean - c_mean
        rel_diff = abs_diff / (abs(c_mean) + 1e-9)
        lifts[metric] = {
            "control_mean": round(c_mean, 6),
            "treatment_mean": round(t_mean, 6),
            "absolute_lift": round(abs_diff, 6),
            "relative_change": round(rel_diff, 6),
        }

    return {
        "experiment_type": experiment_type,
        "is_experimental_data": True,
        "metric_lifts": lifts,
    }
