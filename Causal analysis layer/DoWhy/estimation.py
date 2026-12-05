"""Stage 3: DoWhy causal effect estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from dowhy import CausalModel


@dataclass
class EstimationResult:
    estimate_obj: Any
    estimation_method: str
    estimated_effect: float
    confidence_interval: list[float] | None
    standard_error: float | None


def estimate_causal_effect(
    model: CausalModel,
    identified_estimand: Any,
    df: pd.DataFrame,
    treatment: str,
) -> EstimationResult:
    """Select an appropriate estimator based on treatment data and estimate effect."""
    unique_vals = df[treatment].dropna().nunique()
    is_binary = unique_vals <= 2

    if is_binary:
        method_name = "backdoor.propensity_score_stratification"
        try:
            estimate = model.estimate_effect(
                identified_estimand,
                method_name=method_name,
            )
        except Exception:
            method_name = "backdoor.linear_regression"
            estimate = model.estimate_effect(
                identified_estimand,
                method_name=method_name,
            )
    else:
        method_name = "backdoor.linear_regression"
        estimate = model.estimate_effect(
            identified_estimand,
            method_name=method_name,
        )

    ci: list[float] | None = None
    try:
        raw_ci = estimate.get_confidence_intervals()
        if raw_ci is not None:
            flat = [float(x) for x in list(raw_ci[0])] if hasattr(raw_ci[0], "__iter__") else [float(x) for x in raw_ci]
            if len(flat) >= 2:
                ci = [round(flat[0], 6), round(flat[1], 6)]
    except Exception:
        ci = None

    se: float | None = None
    try:
        raw_se = estimate.get_standard_error()
        if raw_se is not None:
            se = round(float(raw_se[0] if hasattr(raw_se, "__iter__") else raw_se), 6)
    except Exception:
        se = None

    return EstimationResult(
        estimate_obj=estimate,
        estimation_method=method_name,
        estimated_effect=round(float(estimate.value), 6),
        confidence_interval=ci,
        standard_error=se,
    )
