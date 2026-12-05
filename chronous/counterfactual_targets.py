"""Step 5: Difference-in-Differences actual intervention effect and residual target calculation."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from chronous.counterfactual_dataset import CANONICAL_PAIR_METRICS, InterventionPairObservation


def compute_actual_intervention_effect(
    raw_pair: InterventionPairObservation | Mapping[str, Any],
    *,
    metrics: Sequence[str] = CANONICAL_PAIR_METRICS,
) -> dict[str, Any]:
    """Compute actual Difference-in-Differences treatment effect independently per target metric:

    tau_actual = (Y_{treatment,post} - Y_{treatment,pre}) - (Y_{control,post} - Y_{control,pre})

    Missing measurements are never silently converted to zero; unmeasured metrics return None.
    """
    pair = InterventionPairObservation.from_mapping(raw_pair)
    tau_actual: dict[str, float | None] = {}
    treatment_delta: dict[str, float | None] = {}
    control_delta: dict[str, float | None] = {}
    metric_status: dict[str, str] = {}

    for metric in metrics:
        t_pre = pair.pre_state.get(metric)
        t_post = pair.treatment_post.get(metric)
        c_pre = pair.control_pre.get(metric)
        c_post = pair.control_post.get(metric)

        if (
            t_pre is None
            or t_post is None
            or c_pre is None
            or c_post is None
            or not (
                np.isfinite(float(t_pre))
                and np.isfinite(float(t_post))
                and np.isfinite(float(c_pre))
                and np.isfinite(float(c_post))
            )
        ):
            tau_actual[metric] = None
            treatment_delta[metric] = None
            control_delta[metric] = None
            metric_status[metric] = "unavailable_missing_measurement"
            continue

        d_treat = float(t_post) - float(t_pre)
        d_ctrl = float(c_post) - float(c_pre)
        did = d_treat - d_ctrl

        treatment_delta[metric] = round(d_treat, 6)
        control_delta[metric] = round(d_ctrl, 6)
        tau_actual[metric] = round(did, 6)
        metric_status[metric] = "measured_did_effect"

    return {
        "pair_id": pair.pair_id,
        "treatment_delta": treatment_delta,
        "control_delta": control_delta,
        "tau_actual": tau_actual,
        "metric_status": metric_status,
    }


def verify_residual_target_calculation(
    tau_actual: Mapping[str, float | None],
    mechanistic_delta: Mapping[str, float | None],
    tau_residual_target: Mapping[str, float | None],
    *,
    tol: float = 1e-5,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Verify tau_residual_target == tau_actual - Delta_Y_mechanistic for every active metric."""
    issues: list[str] = []
    checked_metrics: list[str] = []

    all_keys = sorted(set(tau_actual.keys()) | set(mechanistic_delta.keys()) | set(tau_residual_target.keys()))
    for metric in all_keys:
        actual_val = tau_actual.get(metric)
        mech_val = mechanistic_delta.get(metric)
        res_val = tau_residual_target.get(metric)

        if actual_val is None or mech_val is None:
            if res_val is not None:
                issues.append(
                    f"residual_target_present_for_unavailable_metric:{metric}(actual={actual_val},mech={mech_val},res={res_val})"
                )
            continue

        if res_val is None:
            issues.append(f"missing_residual_target_for_measured_metric:{metric}")
            continue

        if not (np.isfinite(float(actual_val)) and np.isfinite(float(mech_val)) and np.isfinite(float(res_val))):
            issues.append(f"non_finite_residual_target_components:{metric}")
            continue

        expected_res = float(actual_val) - float(mech_val)
        err = abs(float(res_val) - expected_res)
        if err > tol:
            issues.append(
                f"incorrect_residual_target_calculation:{metric}(got={res_val},expected={expected_res:.6f},err={err:.6f})"
            )
        else:
            checked_metrics.append(metric)

    verified = len(issues) == 0 and len(checked_metrics) > 0
    if not verified and raise_on_error:
        raise ValueError(f"Residual target calculation verification failed: {issues}")

    return {
        "verified": verified,
        "checked_metrics": checked_metrics,
        "issues": issues,
    }


def compute_residual_training_targets(
    raw_pair: InterventionPairObservation | Mapping[str, Any],
    *,
    mem_effect_fn: Callable[..., float] | None = None,
    error_effect_fn: Callable[..., float] | None = None,
    service_name: str | None = None,
    metrics: Sequence[str] = CANONICAL_PAIR_METRICS,
) -> dict[str, Any]:
    """Compute actual treatment effect, mechanistic prior, and residual training target:

    tau_{residual,target} = tau_{actual} - Delta_Y_{mechanistic}
    """
    from chronous.counterfactual_effect import (
        build_intervention_transition_features,
        compute_mechanistic_delta,
    )

    pair = InterventionPairObservation.from_mapping(raw_pair)
    actual_res = compute_actual_intervention_effect(pair, metrics=metrics)
    tau_actual = actual_res["tau_actual"]

    features = build_intervention_transition_features(pair.pre_state, pair.treatment_action)
    mech_out = compute_mechanistic_delta(
        features,
        mem_effect_fn=mem_effect_fn,
        error_effect_fn=error_effect_fn,
        service_name=service_name,
    )
    mech_delta = mech_out["delta"]
    mech_avail = mech_out["effect_availability"]

    tau_residual_target: dict[str, float | None] = {}
    residual_target_status: dict[str, str] = {}

    for metric in metrics:
        act_v = tau_actual.get(metric)
        mech_v = mech_delta.get(metric)

        if act_v is None:
            tau_residual_target[metric] = None
            residual_target_status[metric] = "unavailable_missing_actual_measurement"
        elif mech_v is None:
            tau_residual_target[metric] = None
            residual_target_status[metric] = f"unavailable_mechanistic_prior:{mech_avail.get(metric, 'unverified_unavailable')}"
        else:
            tau_residual_target[metric] = round(float(act_v) - float(mech_v), 6)
            residual_target_status[metric] = "verified_residual_target"

    verification = verify_residual_target_calculation(
        tau_actual,
        mech_delta,
        tau_residual_target,
        raise_on_error=True,
    )

    return {
        "pair_id": pair.pair_id,
        "intervention_type": pair.intervention_type,
        "features": features,
        "tau_actual": tau_actual,
        "mechanistic_delta": mech_delta,
        "mechanistic_availability": mech_avail,
        "tau_residual_target": tau_residual_target,
        "residual_target_status": residual_target_status,
        "target_verification": verification,
    }
