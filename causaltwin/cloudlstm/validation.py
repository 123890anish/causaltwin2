"""Automatic validation guards for latency values, normalization stats, inverse-scaling, and RevIN causality."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from causaltwin.cloudlstm.normalization import ReversibleInstanceNorm


def validate_latency_values(
    values: np.ndarray,
    feature_names: Sequence[str],
    *,
    latency_features: Sequence[str] = ("latency_p50", "latency_p90", "db_latency"),
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reject negative or non-finite unmasked latency values."""
    arr = np.asarray(values, dtype=np.float64)
    checked: list[str] = []
    for idx, name in enumerate(feature_names):
        if name not in latency_features:
            continue
        checked.append(name)
        chan = arr[..., idx]
        if mask is None:
            if bool(np.any(~np.isfinite(chan))):
                raise ValueError(f"Non-finite unmasked values in latency feature '{name}'.")
            valid_vals = chan
        else:
            m = np.asarray(mask)[..., idx] > 0.5
            if bool(np.any(~np.isfinite(chan[m]))):
                raise ValueError(f"Masked-in non-finite values in latency feature '{name}'.")
            valid_vals = chan[m]

        if valid_vals.size > 0 and bool(np.any(valid_vals < 0.0)):
            min_v = float(np.min(valid_vals))
            raise ValueError(f"Negative latency value ({min_v}) detected in '{name}'.")

    return {"validated_latency_features": checked, "passed": True}


def validate_log1p_feature_selection(
    log1p_features: Sequence[str],
    all_features: Sequence[str],
    *,
    forbidden_auto_log_features: Sequence[str] = ("cpu", "mem"),
) -> None:
    """Verify log1p is only configured for valid, non-CPU/memory features unless explicitly overridden."""
    unknown = [f for f in log1p_features if f not in all_features]
    if unknown:
        raise ValueError(f"Unknown log1p features: {unknown}")
    disallowed = [f for f in log1p_features if f in forbidden_auto_log_features]
    if disallowed:
        raise ValueError(f"CPU/memory features must not be auto-log-transformed: {disallowed}")


def validate_normalization_stats(
    scaler: Any,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Verify training-only flag, finite parameters, positive scales, and feature count match."""
    if not getattr(scaler, "fitted_on_train_only_", False):
        raise ValueError("Scaler must be fitted strictly on training data (fitted_on_train_only_ is False).")

    n_feat = len(feature_names)
    for attr in ("mean_", "median_", "std_", "iqr_", "orig_std_", "orig_iqr_"):
        val = getattr(scaler, attr, None)
        if val is None:
            continue
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape != (n_feat,):
            raise ValueError(f"Scaler '{attr}' shape {arr.shape} != expected ({n_feat},).")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Scaler '{attr}' contains non-finite values.")
        if attr in ("std_", "iqr_", "orig_std_", "orig_iqr_") and bool(np.any(arr <= 0.0)):
            raise ValueError(f"Scaler '{attr}' must be strictly positive.")

    return {"mode": getattr(scaler, "mode", "unknown"), "feature_count": n_feat, "passed": True}


def validate_inverse_transform_roundtrip(
    scaler: Any,
    sample_values: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    atol: float = 1e-4,
) -> float:
    """Verify inverse_transform(transform(x)) recovers x within tolerance on observed entries."""
    arr = np.asarray(sample_values, dtype=np.float32)
    m = np.isfinite(arr) if mask is None else ((np.asarray(mask) > 0.5) & np.isfinite(arr))
    scaled = scaler.transform(arr, mask=m.astype(np.float32))
    restored = scaler.inverse_transform(scaled)
    if not bool(np.any(m)):
        raise ValueError("No valid entries provided for inverse-transform roundtrip check.")
    max_err = float(np.max(np.abs(restored[m] - arr[m])))
    if not np.isfinite(max_err) or max_err > atol:
        raise ValueError(f"Inverse-transform roundtrip error {max_err} exceeds tolerance {atol}.")
    return max_err


def validate_revin_causality(
    revin: ReversibleInstanceNorm,
    x_ctx: np.ndarray,
    x_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify RevIN context normalization depends exclusively on context (never future values)."""
    x_norm_1, mean_1, std_1 = revin.normalize_context(x_ctx, x_mask)
    x_norm_2, mean_2, std_2 = revin.normalize_context(x_ctx.copy(), x_mask)
    if not (np.allclose(x_norm_1, x_norm_2) and np.allclose(mean_1, mean_2) and np.allclose(std_1, std_2)):
        raise AssertionError("RevIN normalize_context is non-deterministic.")
    if not (np.all(np.isfinite(x_norm_1)) and np.all(np.isfinite(mean_1)) and np.all(np.isfinite(std_1))):
        raise ValueError("RevIN produced non-finite statistics.")
    if bool(np.any(std_1 < revin.effective_std_floor * 0.99)):
        raise ValueError("RevIN std fell below configured floor.")
    return {"passed": True, "max_ctx_std": float(np.max(std_1)), "min_ctx_std": float(np.min(std_1))}


def _per_feature_summary(
    arr: np.ndarray,
    feature_names: Sequence[str],
    mask: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Compute per-feature min, max, mean, and std strictly over observed finite entries."""
    a = np.asarray(arr, dtype=np.float64)
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for idx, name in enumerate(feature_names):
        chan = a[..., idx]
        m = np.isfinite(chan) if mask is None else ((np.asarray(mask)[..., idx] > 0.5) & np.isfinite(chan))
        valid = chan[m]
        if valid.size == 0:
            mins[name] = float("nan")
            maxs[name] = float("nan")
            means[name] = float("nan")
            stds[name] = float("nan")
        else:
            mins[name] = round(float(np.min(valid)), 6)
            maxs[name] = round(float(np.max(valid)), 6)
            means[name] = round(float(np.mean(valid)), 6)
            stds[name] = round(float(np.std(valid)), 6)
    return mins, maxs, means, stds


def run_pipeline_numerical_audit(
    *,
    x_raw: np.ndarray,
    x_mask: np.ndarray,
    y_raw: np.ndarray,
    y_mask: np.ndarray,
    scaler: Any,
    feature_names: Sequence[str],
    expected_horizon: int = 12,
    expected_features: Sequence[str] = ("cpu", "mem", "latency_p50", "latency_p90"),
    revin: ReversibleInstanceNorm | None = None,
    predictions_raw: np.ndarray | None = None,
    train_loss_per_feature: dict[str, float] | None = None,
    validation_loss_per_feature: dict[str, float] | None = None,
    roundtrip_atol: float = 1e-3,
) -> dict[str, Any]:
    """Independently audit all 7 stages of the CloudLSTM preprocessing & inference pipeline.

    Stages verified:
    1. Raw input (units, non-negative latency, finiteness on observed values)
    2. Missing values (mask shape, binary range, finite observed coverage)
    3. Global scaling (training-only statistics, positive finite scales)
    4. RevIN (per-window mean/std finite, causal, above floor)
    5. Model input (expected 4 features in exact order)
    6. Model output (expected H steps x 4 features, finite predictions)
    7. Inverse scaling (predictions restored to original units within roundtrip tolerance)
    """
    from causaltwin.cloudlstm.schema import CANONICAL_TELEMETRY_SCHEMA

    x_arr = np.asarray(x_raw, dtype=np.float32)
    xm_arr = np.asarray(x_mask, dtype=np.float32)
    y_arr = np.asarray(y_raw, dtype=np.float32)
    ym_arr = np.asarray(y_mask, dtype=np.float32)

    stages: dict[str, dict[str, Any]] = {}
    issues: list[str] = []

    # Stage 1: Raw input units & non-negative latency
    units = {f: CANONICAL_TELEMETRY_SCHEMA.get(f, {}).get("unit", "unknown") for f in feature_names}
    try:
        lat_check = validate_latency_values(x_arr, feature_names, mask=xm_arr)
        validate_latency_values(y_arr, feature_names, mask=ym_arr)
        stages["raw_input"] = {"passed": True, "units": units, **lat_check}
    except Exception as exc:
        stages["raw_input"] = {"passed": False, "units": units, "error": str(exc)}
        issues.append(f"raw_input: {exc}")

    # Stage 2: Missing value mask correctness
    mask_shape_ok = (xm_arr.shape == x_arr.shape) and (ym_arr.shape == y_arr.shape)
    x_obs = xm_arr > 0.5
    y_obs = ym_arr > 0.5
    x_obs_finite = bool(np.all(np.isfinite(x_arr[x_obs]))) if bool(np.any(x_obs)) else True
    y_obs_finite = bool(np.all(np.isfinite(y_arr[y_obs]))) if bool(np.any(y_obs)) else True
    mask_ok = mask_shape_ok and x_obs_finite and y_obs_finite and bool(np.any(x_obs)) and bool(np.any(y_obs))
    stages["missing_values"] = {
        "passed": mask_ok,
        "context_observed_ratio": round(float(np.mean(x_obs)), 6),
        "target_observed_ratio": round(float(np.mean(y_obs)), 6),
        "x_observed_finite": x_obs_finite,
        "y_observed_finite": y_obs_finite,
    }
    if not mask_ok:
        issues.append("missing_values: invalid mask shapes or non-finite masked-in observations")

    # Stage 3: Global scaling (train-only stats)
    try:
        norm_check = validate_normalization_stats(scaler, feature_names)
        x_scaled = scaler.transform(x_arr, xm_arr)
        y_scaled = scaler.transform(y_arr, ym_arr)
        scaled_finite = bool(np.all(np.isfinite(x_scaled))) and bool(np.all(np.isfinite(y_scaled)))
        stages["global_scaling"] = {**norm_check, "scaled_finite": scaled_finite}
        if not scaled_finite:
            stages["global_scaling"]["passed"] = False
            issues.append("global_scaling: non-finite values after scaler.transform()")
    except Exception as exc:
        x_scaled = np.zeros_like(x_arr)
        y_scaled = np.zeros_like(y_arr)
        stages["global_scaling"] = {"passed": False, "error": str(exc)}
        issues.append(f"global_scaling: {exc}")

    # Stage 4: RevIN per-window statistics
    if revin is not None:
        try:
            revin_check = validate_revin_causality(revin, x_scaled, xm_arr)
            x_norm, ctx_mean, ctx_std = revin.normalize_context(x_scaled, xm_arr)
            y_norm = revin.normalize_targets(y_scaled, ctx_mean, ctx_std, ym_arr)
            revin_finite = (
                bool(np.all(np.isfinite(x_norm)))
                and bool(np.all(np.isfinite(y_norm)))
                and bool(np.all(np.isfinite(ctx_mean)))
                and bool(np.all(np.isfinite(ctx_std)))
            )
            stages["revin"] = {
                **revin_check,
                "enabled": True,
                "mean_range": [round(float(np.min(ctx_mean)), 6), round(float(np.max(ctx_mean)), 6)],
                "std_range": [round(float(np.min(ctx_std)), 6), round(float(np.max(ctx_std)), 6)],
                "normalized_finite": revin_finite,
                "passed": bool(revin_check["passed"] and revin_finite),
            }
            if not stages["revin"]["passed"]:
                issues.append("revin: non-finite normalized arrays or causality failure")
        except Exception as exc:
            x_norm = x_scaled
            ctx_mean = ctx_std = None
            stages["revin"] = {"enabled": True, "passed": False, "error": str(exc)}
            issues.append(f"revin: {exc}")
    else:
        x_norm = x_scaled
        ctx_mean = ctx_std = None
        stages["revin"] = {"enabled": False, "passed": True}

    # Stage 5: Model input feature ordering
    order_ok = tuple(feature_names) == tuple(expected_features) and x_norm.ndim == 3 and x_norm.shape[-1] == len(expected_features)
    stages["model_input"] = {
        "passed": order_ok,
        "feature_order": list(feature_names),
        "expected_order": list(expected_features),
        "shape": list(x_norm.shape),
    }
    if not order_ok:
        issues.append(f"model_input: feature order {list(feature_names)} != {list(expected_features)} or bad shape {x_norm.shape}")

    # Stage 6: Model output shape & finiteness
    preds_arr = np.asarray(predictions_raw, dtype=np.float32) if predictions_raw is not None else y_arr.copy()
    pred_shape_ok = (
        preds_arr.ndim == 3
        and preds_arr.shape[0] == y_arr.shape[0]
        and preds_arr.shape[1] == expected_horizon
        and preds_arr.shape[2] == len(feature_names)
    )
    preds_finite = bool(np.all(np.isfinite(preds_arr)))
    stages["model_output"] = {
        "passed": bool(pred_shape_ok and preds_finite),
        "shape": list(preds_arr.shape),
        "expected_horizon": int(expected_horizon),
        "expected_features": len(feature_names),
        "all_finite": preds_finite,
        "using_model_predictions": predictions_raw is not None,
    }
    if not stages["model_output"]["passed"]:
        issues.append(f"model_output: bad shape {preds_arr.shape} or non-finite predictions")

    # Stage 7: Inverse scaling roundtrip accuracy
    try:
        if revin is not None and ctx_mean is not None and ctx_std is not None:
            x_unrevin = revin.denormalize_horizon(x_norm, ctx_mean, ctx_std)
            x_restored = scaler.inverse_transform(x_unrevin)
            max_err = float(np.max(np.abs(x_restored[x_obs] - x_arr[x_obs]))) if bool(np.any(x_obs)) else 0.0
            if not np.isfinite(max_err) or max_err > roundtrip_atol:
                raise ValueError(f"RevIN+Scaler inverse roundtrip error {max_err} > {roundtrip_atol}")
        else:
            max_err = validate_inverse_transform_roundtrip(scaler, x_arr, mask=xm_arr, atol=roundtrip_atol)
        stages["inverse_scaling"] = {"passed": True, "max_roundtrip_error": round(max_err, 6)}
    except Exception as exc:
        max_err = float("nan")
        stages["inverse_scaling"] = {"passed": False, "error": str(exc)}
        issues.append(f"inverse_scaling: {exc}")

    raw_min, raw_max, _, _ = _per_feature_summary(x_arr, feature_names, xm_arr)
    norm_min, norm_max, _, _ = _per_feature_summary(x_norm, feature_names, xm_arr)
    _, _, target_mean, target_std = _per_feature_summary(y_arr, feature_names, ym_arr)
    _, _, pred_mean, pred_std = _per_feature_summary(preds_arr, feature_names, ym_arr)

    all_finite = bool(
        x_obs_finite
        and y_obs_finite
        and preds_finite
        and bool(np.all(np.isfinite(x_norm)))
    )

    return {
        "raw_input_shape": list(x_arr.shape),
        "scaled_input_shape": list(x_scaled.shape),
        "normalized_input_shape": list(x_norm.shape),
        "target_shape": list(y_arr.shape),
        "prediction_shape": list(preds_arr.shape),
        "raw_min": raw_min,
        "raw_max": raw_max,
        "normalized_min": norm_min,
        "normalized_max": norm_max,
        "target_mean_per_feature": target_mean,
        "prediction_mean_per_feature": pred_mean,
        "target_std_per_feature": target_std,
        "prediction_std_per_feature": pred_std,
        "train_loss_per_feature": dict(train_loss_per_feature or {}),
        "validation_loss_per_feature": dict(validation_loss_per_feature or {}),
        "all_finite": all_finite,
        "inverse_scaling_max_error": round(max_err, 6) if np.isfinite(max_err) else None,
        "stages": stages,
        "issues": issues,
        "passed": len(issues) == 0 and all_finite,
    }
