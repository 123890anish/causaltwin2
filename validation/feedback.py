"""Closed-loop outcome feedback connecting Layer 5 back to Chronos-2, DoWhy, and NNR."""

from __future__ import annotations

from typing import Any

import numpy as np

from chronous.evaluate import compute_closed_loop_error
from NNR.data_eligibility import (
    TRAINING_BLOCKED_STATUS,
    inspect_intervention_datasets,
)
from NNR.train import realized_utility


def summarize_window_means(
    samples_by_metric: dict[str, list[float] | np.ndarray],
) -> tuple[dict[str, float], dict[str, int]]:
    """Compute np.nanmean per metric while recording observed (finite) step counts."""
    means: dict[str, float] = {}
    counts: dict[str, int] = {}
    for metric, raw in samples_by_metric.items():
        arr = np.asarray(raw, dtype=float)
        finite = np.isfinite(arr)
        n_obs = int(np.sum(finite))
        counts[metric] = n_obs
        means[metric] = float(np.nanmean(arr)) if n_obs > 0 else float("nan")
    return means, counts


def _assert_zero_residual_when_blocked(
    tau_hat_residual: dict[str, float] | list[float] | np.ndarray | None,
    *,
    training_allowed: bool,
) -> None:
    """Fail closed if non-zero residual predictions appear while training_allowed is False."""
    if training_allowed or tau_hat_residual is None:
        return
    if isinstance(tau_hat_residual, dict):
        vals = [v for v in tau_hat_residual.values() if v is not None and np.isfinite(v)]
    else:
        arr = np.asarray(tau_hat_residual, dtype=float)
        vals = arr[np.isfinite(arr)].tolist()
    if any(abs(float(v)) > 1e-9 for v in vals):
        raise ValueError("tau_hat_residual must be 0.0 while training_allowed is False.")


def _assert_additive_identifiability(
    *,
    y1_hat: dict[str, float] | list[float] | np.ndarray | None,
    y0_hat: dict[str, float] | list[float] | np.ndarray | None,
    delta_y_mech: dict[str, float] | list[float] | np.ndarray | None,
    tau_hat_residual: dict[str, float] | list[float] | np.ndarray | None,
    atol: float = 1e-5,
) -> None:
    """Verify y1_hat == y0_hat + delta_y_mech + tau_hat_residual on every finite channel."""
    if y1_hat is None or y0_hat is None or delta_y_mech is None or tau_hat_residual is None:
        return
    if isinstance(y1_hat, dict) and isinstance(y0_hat, dict) and isinstance(delta_y_mech, dict) and isinstance(tau_hat_residual, dict):
        for k, v1 in y1_hat.items():
            if v1 is None or not np.isfinite(v1):
                continue
            v0 = y0_hat.get(k)
            dm = delta_y_mech.get(k)
            tr = tau_hat_residual.get(k)
            if v0 is None or dm is None or tr is None:
                continue
            if all(np.isfinite(x) for x in (v0, dm, tr)):
                if not np.isclose(float(v1), float(v0) + float(dm) + float(tr), atol=atol):
                    raise ValueError(f"Additive counterfactual identifiability violated on channel '{k}'.")
        return
    a1 = np.asarray(y1_hat, dtype=float)
    a0 = np.asarray(y0_hat, dtype=float)
    am = np.asarray(delta_y_mech, dtype=float)
    ar = np.asarray(tau_hat_residual, dtype=float)
    finite = np.isfinite(a1) & np.isfinite(a0) & np.isfinite(am) & np.isfinite(ar)
    if bool(np.any(finite)) and not np.allclose(a1[finite], a0[finite] + am[finite] + ar[finite], atol=atol):
        raise ValueError("Additive counterfactual identifiability violated.")


def compute_paired_model_metrics(
    observed_actual: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    *,
    active_mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate all models on the exact intersection of finite masks (realized_mae & realized_rmse)."""
    obs_arr = np.asarray(observed_actual, dtype=float)
    common_mask = np.isfinite(obs_arr)
    if active_mask is not None:
        active_bool = np.asarray(active_mask, dtype=bool)
        common_mask = common_mask & active_bool
    else:
        active_bool = None

    for name, pred in predictions_by_model.items():
        pred_arr = np.asarray(pred, dtype=float)
        if active_bool is not None and bool(np.any(~np.isfinite(pred_arr[active_bool]))):
            raise ValueError(f"Unexpected non-finite prediction on active features for model '{name}'.")
        common_mask = common_mask & np.isfinite(pred_arr)

    results: dict[str, dict[str, float]] = {}
    for name, pred in predictions_by_model.items():
        pred_arr = np.asarray(pred, dtype=float)
        if bool(np.any(common_mask)):
            results[name] = compute_closed_loop_error(obs_arr[common_mask], pred_arr[common_mask])
        else:
            results[name] = {"realized_mae": float("nan"), "realized_rmse": float("nan")}
    return results


def apply_validation_feedback(
    *,
    predicted_median: np.ndarray,
    observed_actual: np.ndarray,
    before_means: dict[str, float],
    after_means: dict[str, float],
    intervention_cost: float,
    utility_weights: dict[str, float] | None = None,
    before_observed_counts: dict[str, int] | None = None,
    after_observed_counts: dict[str, int] | None = None,
    y1_hat: dict[str, float] | list[float] | np.ndarray | None = None,
    y0_hat: dict[str, float] | list[float] | np.ndarray | None = None,
    delta_y_mech: dict[str, float] | list[float] | np.ndarray | None = None,
    tau_hat_residual: dict[str, float] | list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute paired realized MAE/RMSE, realized utility, and decomposed counterfactual audit fields."""
    weights = utility_weights or {
        "lat": 1.0,
        "err": 1.0,
        "q": 0.5,
        "cost": 0.1,
        "side": 2.0,
    }
    eligibility = inspect_intervention_datasets()
    _assert_zero_residual_when_blocked(tau_hat_residual, training_allowed=bool(eligibility.training_allowed))
    _assert_additive_identifiability(
        y1_hat=y1_hat,
        y0_hat=y0_hat,
        delta_y_mech=delta_y_mech,
        tau_hat_residual=tau_hat_residual,
    )

    obs_arr = np.asarray(observed_actual, dtype=float)
    pred_arr = np.asarray(predicted_median, dtype=float)
    valid_mask = np.isfinite(obs_arr) & np.isfinite(pred_arr)
    if bool(np.any(valid_mask)):
        forecast_err = compute_closed_loop_error(obs_arr[valid_mask], pred_arr[valid_mask])
    else:
        forecast_err = {"realized_mae": float("nan"), "realized_rmse": float("nan")}

    utility = realized_utility(before_means, after_means, intervention_cost, weights)

    return {
        "before_means": dict(before_means),
        "after_means": dict(after_means),
        "before_observed_counts": dict(before_observed_counts) if before_observed_counts is not None else None,
        "after_observed_counts": dict(after_observed_counts) if after_observed_counts is not None else None,
        "forecast_calibration_error": forecast_err,
        "realized_utility": round(float(utility), 6),
        "counterfactual_decomposition": {
            "y1_hat": y1_hat,
            "y0_hat": y0_hat,
            "delta_y_mech": delta_y_mech,
            "tau_hat_residual": tau_hat_residual,
        },
        "ready_for_chronos_retraining": True,
        "ready_for_nnr_finetuning": bool(eligibility.training_allowed),
        "nnr_training_status": (
            TRAINING_BLOCKED_STATUS
            if not eligibility.training_allowed
            else "NNR_TRAINING_ELIGIBLE"
        ),
    }
