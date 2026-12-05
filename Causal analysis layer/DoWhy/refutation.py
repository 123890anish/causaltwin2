"""Stage 4: DoWhy refutation and robustness checks."""

from __future__ import annotations

import math
import warnings
from typing import Any

from dowhy import CausalModel


def run_refutations(
    model: CausalModel,
    identified_estimand: Any,
    estimate_obj: Any,
    *,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Run placebo, random common cause, and data subset refuters.

    Note: Passing refutation tests strengthens robustness but does NOT prove causality.
    """
    refuters = [
        ("placebo_treatment_refuter", {"placebo_type": "permute", "num_simulations": 20}),
        ("random_common_cause", {"num_simulations": 20}),
        ("data_subset_refuter", {"subset_fraction": 0.8, "num_simulations": 20}),
    ]

    results: list[dict[str, Any]] = []
    est_val = float(estimate_obj.value)

    for method_name, kwargs in refuters:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="invalid value encountered in scalar divide",
                    category=RuntimeWarning,
                    module=r"dowhy\.causal_refuter",
                )
                ref = model.refute_estimate(
                    identified_estimand,
                    estimate_obj,
                    method_name=method_name,
                    random_seed=random_seed,
                    **kwargs,
                )
            new_eff = float(ref.new_effect)
            p_val = None
            if hasattr(ref, "refutation_result") and isinstance(ref.refutation_result, dict):
                raw_p = ref.refutation_result.get("p_value")
                if raw_p is not None and math.isfinite(float(raw_p)):
                    p_val = round(float(raw_p), 6)

            if method_name == "placebo_treatment_refuter":
                passed = abs(new_eff) < max(0.25 * abs(est_val), 0.15)
            else:
                passed = abs(new_eff - est_val) <= max(0.35 * abs(est_val), 0.15)

            results.append(
                {
                    "refuter_name": method_name,
                    "passed": passed,
                    "estimated_effect": round(est_val, 6),
                    "refuted_effect": round(new_eff, 6),
                    "p_value": p_val,
                    "details": f"Completed {method_name} (does not prove causality).",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "refuter_name": method_name,
                    "passed": None,
                    "estimated_effect": round(est_val, 6),
                    "refuted_effect": None,
                    "p_value": None,
                    "details": f"Refutation skipped: {type(exc).__name__}",
                }
            )
    return results
