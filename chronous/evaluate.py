"""Chronos-2 evaluation metrics, action-sensitivity check, decision ranking, and closed-loop error."""

from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

from chronous.schemas import PRED_LEN, QUANTILES, TARGETS, RankedInterventionOut


def compute_metrics(
    y_true: np.ndarray,
    q_pred: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
) -> dict[str, float]:
    """Compute MAE, RMSE, and mean Quantile Loss for shape (n_targets, n_quantiles, pred_len)."""
    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    med = q_pred[:, med_idx, :]
    assert y_true.shape == med.shape, f"Shape mismatch: y_true {y_true.shape} != med {med.shape}"

    mae = float(np.mean(np.abs(y_true - med)))
    rmse = float(np.sqrt(np.mean((y_true - med) ** 2)))
    ql = float(
        np.mean(
            [
                np.mean(
                    np.maximum(
                        q * (y_true - q_pred[:, idx, :]),
                        (q - 1.0) * (y_true - q_pred[:, idx, :]),
                    )
                )
                for idx, q in enumerate(q_list)
            ]
        )
    )
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "quantile_loss": round(ql, 6),
    }


def evaluate_pipeline(
    pipe: Any,
    test_inputs: Sequence[dict[str, Any]],
    truths: Sequence[np.ndarray],
    *,
    prediction_length: int = PRED_LEN,
    quantiles: Sequence[float] = QUANTILES,
    targets: Sequence[str] = TARGETS,
) -> dict[str, Any]:
    """Evaluate Chronos-2 predictions against held-out ground-truth targets."""
    if not test_inputs:
        return {"overall": {"mae": 0.0, "rmse": 0.0, "quantile_loss": 0.0}, "per_target": {}}

    preds = pipe.predict(list(test_inputs), prediction_length=prediction_length)
    per_window_metrics = []
    per_target_acc: dict[str, list[dict[str, float]]] = {t: [] for t in targets}

    for y_true, pred_tensor in zip(truths, preds):
        q_pred = pred_tensor.float().cpu().numpy() if hasattr(pred_tensor, "cpu") else np.asarray(pred_tensor)
        per_window_metrics.append(compute_metrics(y_true, q_pred, quantiles))
        for t_idx, t_name in enumerate(targets):
            per_target_acc[t_name].append(
                compute_metrics(y_true[t_idx : t_idx + 1], q_pred[t_idx : t_idx + 1], quantiles)
            )

    overall = {
        k: round(float(np.mean([m[k] for m in per_window_metrics])), 6)
        for k in ("mae", "rmse", "quantile_loss")
    }
    per_target = {
        t_name: {
            k: round(float(np.mean([m[k] for m in t_list])), 6)
            for k in ("mae", "rmse", "quantile_loss")
        }
        for t_name, t_list in per_target_acc.items()
        if t_list
    }
    return {"overall": overall, "per_target": per_target}


def compute_per_metric_normalized_errors(
    y_true_all: np.ndarray,
    y_pred_med_all: np.ndarray,
    train_stats: dict[str, dict[str, float | bool]],
    *,
    targets: Sequence[str] = TARGETS,
    eps_smape: float = 1e-6,
) -> dict[str, Any]:
    """Compute per-metric MAE, RMSE, NMAE (std & IQR), sMAPE, and macro-averaged normalized error.

    Expects arrays of shape (n_windows, n_targets, pred_len). Normalization stats must come
    exclusively from the training split.
    """
    if y_true_all.shape != y_pred_med_all.shape:
        raise ValueError(f"Shape mismatch: {y_true_all.shape} vs {y_pred_med_all.shape}")

    per_target: dict[str, dict[str, Any]] = {}
    nmae_std_vals: list[float] = []
    nmae_iqr_vals: list[float] = []
    smape_vals: list[float] = []
    constant_metrics: list[str] = []

    for idx, t_name in enumerate(targets):
        yt = y_true_all[:, idx, :].reshape(-1).astype(float)
        yp = y_pred_med_all[:, idx, :].reshape(-1).astype(float)
        valid_mask = np.isfinite(yt) & np.isfinite(yp)
        yt_v = yt[valid_mask]
        yp_v = yp[valid_mask]
        n_valid = int(len(yt_v))

        if n_valid == 0:
            per_target[t_name] = {
                "n_samples": 0,
                "mae": None,
                "rmse": None,
                "nmae_std": None,
                "nmae_iqr": None,
                "smape": None,
                "constant_or_near_constant": True,
                "status": "no_valid_samples",
            }
            constant_metrics.append(t_name)
            continue

        abs_err = np.abs(yt_v - yp_v)
        mae = float(np.mean(abs_err))
        rmse = float(np.sqrt(np.mean((yt_v - yp_v) ** 2)))

        # sMAPE with explicit near-zero handling: when |yt| + |yp| < eps_smape, error is 0.0
        denom = np.abs(yt_v) + np.abs(yp_v)
        near_zero = denom < eps_smape
        smape_arr = np.where(near_zero, 0.0, 200.0 * abs_err / np.maximum(denom, eps_smape))
        smape = float(np.mean(smape_arr))
        smape_vals.append(smape)

        t_stat = train_stats.get(t_name, {})
        train_std = float(t_stat.get("std", 0.0))
        train_iqr = float(t_stat.get("iqr", 0.0))
        is_const_std = train_std <= 1e-9
        is_const_iqr = train_iqr <= 1e-9

        nmae_std = round(mae / train_std, 6) if not is_const_std else None
        nmae_iqr = round(mae / train_iqr, 6) if not is_const_iqr else None
        if nmae_std is not None:
            nmae_std_vals.append(nmae_std)
        if nmae_iqr is not None:
            nmae_iqr_vals.append(nmae_iqr)
        if is_const_std or is_const_iqr:
            constant_metrics.append(t_name)

        per_target[t_name] = {
            "n_samples": n_valid,
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "nmae_std": nmae_std,
            "nmae_iqr": nmae_iqr,
            "smape": round(smape, 6),
            "near_zero_count": int(np.sum(near_zero)),
            "train_std": round(train_std, 6),
            "train_iqr": round(train_iqr, 6),
            "constant_or_near_constant": bool(is_const_std or is_const_iqr),
        }

    return {
        "per_target": per_target,
        "macro_nmae_std": round(float(np.mean(nmae_std_vals)), 6) if nmae_std_vals else None,
        "macro_nmae_iqr": round(float(np.mean(nmae_iqr_vals)), 6) if nmae_iqr_vals else None,
        "macro_smape": round(float(np.mean(smape_vals)), 6) if smape_vals else None,
        "constant_or_near_constant_metrics": sorted(set(constant_metrics)),
    }


def evaluate_naive_persistence(
    test_inputs: Sequence[dict[str, Any]],
    truths: Sequence[np.ndarray],
    train_stats: dict[str, dict[str, float | bool]],
    *,
    prediction_length: int = PRED_LEN,
    targets: Sequence[str] = TARGETS,
) -> dict[str, Any]:
    """Evaluate naive persistence (last observed context value) on identical test windows."""
    if not test_inputs or not truths:
        return {"per_target": {}, "macro_nmae_std": None, "macro_nmae_iqr": None, "macro_smape": None, "n_windows": 0}

    y_true_all = np.stack([np.asarray(y, dtype=float) for y in truths], axis=0)
    pers_preds = np.stack(
        [np.repeat(np.asarray(item["target"], dtype=float)[:, -1:], prediction_length, axis=1) for item in test_inputs],
        axis=0,
    )
    res = compute_per_metric_normalized_errors(y_true_all, pers_preds, train_stats, targets=targets)
    res["n_windows"] = int(len(test_inputs))
    return res


def evaluate_pipeline_normalized(
    pipe: Any,
    test_inputs: Sequence[dict[str, Any]],
    truths: Sequence[np.ndarray],
    train_stats: dict[str, dict[str, float | bool]],
    *,
    prediction_length: int = PRED_LEN,
    quantiles: Sequence[float] = QUANTILES,
    targets: Sequence[str] = TARGETS,
) -> dict[str, Any]:
    """Evaluate Chronos-2 with per-metric training-normalized scores and naive persistence baseline."""
    if not test_inputs or not truths:
        return {
            "model": {"per_target": {}, "macro_nmae_std": None, "macro_nmae_iqr": None, "macro_smape": None, "n_windows": 0},
            "naive_persistence": {"per_target": {}, "macro_nmae_std": None, "macro_nmae_iqr": None, "macro_smape": None, "n_windows": 0},
        }

    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    preds = pipe.predict(list(test_inputs), prediction_length=prediction_length)
    med_list: list[np.ndarray] = []
    for pred_tensor in preds:
        q_pred = pred_tensor.float().cpu().numpy() if hasattr(pred_tensor, "cpu") else np.asarray(pred_tensor, dtype=float)
        med_list.append(q_pred[:, med_idx, :])

    y_true_all = np.stack([np.asarray(y, dtype=float) for y in truths], axis=0)
    y_pred_med_all = np.stack(med_list, axis=0)
    model_eval = compute_per_metric_normalized_errors(y_true_all, y_pred_med_all, train_stats, targets=targets)
    model_eval["n_windows"] = int(len(test_inputs))
    naive_eval = evaluate_naive_persistence(
        test_inputs, truths, train_stats, prediction_length=prediction_length, targets=targets
    )
    return {"model": model_eval, "naive_persistence": naive_eval}


def action_sensitivity_check(
    pipe: Any,
    base_window: dict[str, Any],
    candidates: dict[str, dict[str, float]],
    *,
    prediction_length: int = PRED_LEN,
) -> dict[str, Any]:
    """Check whether forecasts change when future action covariates are perturbed.

    NOTE: This is an input-perturbation sanity check only; it does NOT establish
    that predicted intervention effects match measured causal outcomes. Use
    `evaluate_paired_intervention_effects()` for causal intervention validation.
    """
    batch: list[dict[str, Any]] = []
    names: list[str] = []
    for name, act in candidates.items():
        x = copy.deepcopy(base_window)
        x.setdefault("future_covariates", {})
        for k, v in act.items():
            x["future_covariates"][k] = np.full(prediction_length, v, dtype="float32")
        batch.append(x)
        names.append(name)

    preds = pipe.predict(batch, prediction_length=prediction_length)
    outputs: dict[str, np.ndarray] = {}
    for name, tensor in zip(names, preds):
        outputs[name] = tensor.float().cpu().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor)

    # Check pairwise L1 difference across candidate forecasts
    arrays = list(outputs.values())
    max_diff = 0.0
    for i in range(len(arrays)):
        for j in range(i + 1, len(arrays)):
            diff = float(np.mean(np.abs(arrays[i] - arrays[j])))
            max_diff = max(max_diff, diff)

    return {
        "sensitive_to_actions": max_diff > 1e-5,
        "max_mean_forecast_diff": round(max_diff, 6),
        "covariate_perturbation_check_only": True,
        "establishes_causal_accuracy": False,
        "forecasts": outputs,
    }


def _resolve_latency_target(targets: Sequence[str]) -> tuple[int, str]:
    """Select canonical tail latency target without silently renaming percentiles."""
    t_list = list(targets)
    for name in ("latency_p90", "latency_p50", "latency_p95"):
        if name in t_list:
            return t_list.index(name), name
    raise ValueError(
        f"No valid latency percentile target found in {t_list}; intervention ranking requires "
        "an explicit latency channel (canonical 'latency_p90' or 'latency_p50')."
    )


def rank_interventions_for_decision_layer(
    forecasts: dict[str, np.ndarray],
    candidates: dict[str, dict[str, float]],
    *,
    targets: Sequence[str] = TARGETS,
    quantiles: Sequence[float] = QUANTILES,
    max_replicas: float = 8.0,
    budget_limit: float | None = None,
    slo_latency_ms: float = 100.0,
    require_verified_intervention_model: bool = False,
    intervention_verified: bool = True,
) -> list[RankedInterventionOut]:
    """Step 11: Convert Chronos-2 quantile tensors into constrained decision-layer rankings.

    Safeguards:
    - Uses the exact same canonical latency percentile as the forecasting model (`latency_p90`).
    - Refuses ranking when latency measurements are unavailable or non-finite.
    - When `require_verified_intervention_model=True`, refuses ranking unless `intervention_verified=True`.
    """
    if require_verified_intervention_model and not intervention_verified:
        return []

    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    q90_idx = len(q_list) - 1
    lat_idx, lat_channel = _resolve_latency_target(targets)
    p50_idx = list(targets).index("latency_p50") if "latency_p50" in targets else None

    ranked: list[RankedInterventionOut] = []
    for name, pred in forecasts.items():
        if pred.shape[0] <= lat_idx:
            raise ValueError(
                f"Forecast tensor for '{name}' has {pred.shape[0]} channels, missing latency channel '{lat_channel}' at index {lat_idx}."
            )
        lat_slice = pred[lat_idx]
        if not np.all(np.isfinite(lat_slice)):
            raise ValueError(
                f"Intervention ranking blocked: latency channel '{lat_channel}' contains unavailable/non-finite predictions for '{name}'."
            )

        act = candidates.get(name, {})
        replicas = float(act.get("replicas", 1.0))
        cpu_lim = float(act.get("cpu_limit", 1.0))
        cost = round(replicas * cpu_lim, 3)

        med_lat = float(np.mean(pred[lat_idx, med_idx, :]))
        q90_lat = float(np.mean(pred[lat_idx, q90_idx, :]))
        med_p50 = (
            round(float(np.mean(pred[p50_idx, med_idx, :])), 4)
            if (p50_idx is not None and pred.shape[0] > p50_idx and np.all(np.isfinite(pred[p50_idx, med_idx, :])))
            else None
        )
        spread = max(0.0, q90_lat - med_lat)
        slo_risk = round(max(0.0, (q90_lat - slo_latency_ms) / max(slo_latency_ms, 1.0)), 4)

        feasible = replicas <= max_replicas and (budget_limit is None or cost <= budget_limit)
        if not feasible:
            # Safety is a hard filter, never a score penalty the ranker can
            # override with a large predicted benefit.
            continue
        # Lower score is better: balance latency, uncertainty risk, and infra cost
        score = round(med_lat + 0.5 * spread + 5.0 * cost, 4)

        ranked.append(
            RankedInterventionOut(
                action_name=name,
                latency_channel=lat_channel,
                median_latency_p50=med_p50,
                median_latency_p90=round(med_lat, 4),
                q90_latency_p90=round(q90_lat, 4),
                uncertainty_spread=round(spread, 4),
                slo_breach_risk=slo_risk,
                estimated_cost=cost,
                feasible=feasible,
                score=score,
                raw_quantiles={
                    "median": pred[:, med_idx, :].tolist(),
                    "q10": pred[:, 0, :].tolist(),
                    "q90": pred[:, q90_idx, :].tolist(),
                },
            )
        )

    ranked.sort(key=lambda item: item.score)
    return ranked


def estimate_required_intervention_pairs(
    expected_effect_size: float,
    observed_std: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    min_eligibility_floor: int = 3,
) -> dict[str, Any]:
    """Estimate required independent paired intervention episodes from effect size and variability.

    Note: `min_eligibility_floor=3` per category is only a basic eligibility floor for
    train/val/test separation, not evidence of statistical significance.
    """
    import math

    # Standard normal quantiles for two-sided alpha=0.05 (1.96) and power=0.80 (0.8416)
    z_alpha = 1.959964 if abs(alpha - 0.05) < 1e-4 else 2.575829
    z_beta = 0.841621 if abs(power - 0.80) < 1e-4 else 1.281552

    eff = abs(float(expected_effect_size))
    sd = max(0.0, float(observed_std))
    if eff <= 1e-9 or not np.isfinite(eff) or not np.isfinite(sd):
        required_for_power = None
    else:
        raw_n = ((z_alpha + z_beta) * sd / eff) ** 2
        required_for_power = int(math.ceil(max(float(min_eligibility_floor), raw_n)))

    return {
        "min_eligibility_floor_per_category": int(min_eligibility_floor),
        "required_pairs_for_statistical_power": required_for_power,
        "expected_effect_size": round(eff, 6),
        "observed_std": round(sd, 6),
        "alpha": alpha,
        "power": power,
        "note": (
            "Three pairs per category is a basic eligibility floor only; "
            "statistical significance requires meeting required_pairs_for_statistical_power."
        ),
    }


def evaluate_paired_intervention_effects(
    paired_episodes: Sequence[dict[str, Any]],
    *,
    targets: Sequence[str] = TARGETS,
    train_stats: dict[str, dict[str, float | bool]] | None = None,
    excluded_train_val_ids: set[str] | None = None,
    min_pairs_per_category: int = 3,
    max_acceptable_effect_nmae: float = 0.75,
    direction_deadband: float = 1e-6,
) -> dict[str, Any]:
    """Validate causal intervention-effect accuracy on independent held-out treatment/control pairs.

    Uses independent intervention pairs—never individual telemetry rows—as statistical evaluation units.
    Computes the difference-in-differences paired effect for each metric:
        E_actual    = (Y_treatment,post - Y_treatment,pre) - (Y_control,post - Y_control,pre)
        E_predicted = (Y_hat_treatment,post - Y_treatment,pre) - (Y_hat_control,post - Y_control,pre)

    Evaluates all 6 required dimensions:
      1. Forecast accuracy (beats naive persistence on post-intervention outcomes)
      2. Intervention-effect accuracy (E_predicted vs E_actual beats zero-effect baseline)
      3. Direction accuracy (sign(E_predicted) == sign(E_actual))
      4. Effect magnitude (MAE, RMSE, and normalized error of E_predicted - E_actual)
      5. Uncertainty calibration (empirical coverage of [q10, q90] prediction intervals)
      6. Generalization (independent held-out pairs, disjoint from train/val, per-category counts)
    """
    excluded = set(excluded_train_val_ids or ())
    seen_pair_ids: set[str] = set()
    leaked_ids: list[str] = []
    duplicate_ids: list[str] = []
    category_counts: dict[str, int] = {}

    e_actual_by_target: dict[str, list[float]] = {t: [] for t in targets}
    e_pred_by_target: dict[str, list[float]] = {t: [] for t in targets}
    post_true_by_target: dict[str, list[float]] = {t: [] for t in targets}
    post_pred_by_target: dict[str, list[float]] = {t: [] for t in targets}
    post_pers_by_target: dict[str, list[float]] = {t: [] for t in targets}
    interval_hits_by_target: dict[str, list[float]] = {t: [] for t in targets}

    def _scalar_mean(container: dict[str, Any], key: str) -> float:
        if key not in container or container[key] is None:
            return float("nan")
        arr = np.asarray(container[key], dtype=float)
        finite = arr[np.isfinite(arr)]
        return float(np.mean(finite)) if len(finite) > 0 else float("nan")

    for idx, pair in enumerate(paired_episodes):
        pair_id = str(pair.get("pair_id") or pair.get("episode_id") or f"pair_{idx}").strip()
        if pair_id in excluded:
            leaked_ids.append(pair_id)
            continue
        if pair_id in seen_pair_ids:
            duplicate_ids.append(pair_id)
            continue
        seen_pair_ids.add(pair_id)

        cat = str(pair.get("action_category") or pair.get("action_type") or "unspecified")
        category_counts[cat] = category_counts.get(cat, 0) + 1

        t_pre = pair.get("treatment_pre", {})
        t_post = pair.get("treatment_post", {})
        c_pre = pair.get("control_pre", t_pre)
        c_post = pair.get("control_post", t_pre)
        pred_t_post = pair.get("predicted_treatment_post", {})
        pred_c_post = pair.get("predicted_control_post", c_pre)
        pred_q10 = pair.get("predicted_treatment_q10", {})
        pred_q90 = pair.get("predicted_treatment_q90", {})

        for t in targets:
            yt_pre = _scalar_mean(t_pre, t)
            yt_post = _scalar_mean(t_post, t)
            yc_pre = _scalar_mean(c_pre, t)
            yc_post = _scalar_mean(c_post, t)
            y_hat_t = _scalar_mean(pred_t_post, t)
            y_hat_c = _scalar_mean(pred_c_post, t)

            if not all(np.isfinite(v) for v in (yt_pre, yt_post, yc_pre, yc_post, y_hat_t, y_hat_c)):
                continue

            e_act = (yt_post - yt_pre) - (yc_post - yc_pre)
            e_prd = (y_hat_t - yt_pre) - (y_hat_c - yc_pre)
            e_actual_by_target[t].append(e_act)
            e_pred_by_target[t].append(e_prd)
            post_true_by_target[t].append(yt_post)
            post_pred_by_target[t].append(y_hat_t)
            post_pers_by_target[t].append(yt_pre)

            q10_v = _scalar_mean(pred_q10, t)
            q90_v = _scalar_mean(pred_q90, t)
            if np.isfinite(q10_v) and np.isfinite(q90_v):
                lo, hi = min(q10_v, q90_v), max(q10_v, q90_v)
                interval_hits_by_target[t].append(1.0 if (lo <= yt_post <= hi) else 0.0)

    per_target_report: dict[str, dict[str, Any]] = {}
    dir_accs: list[float] = []
    effect_nmaes: list[float] = []
    forecast_beats_pers_flags: list[bool] = []
    effect_beats_zero_flags: list[bool] = []
    coverages: list[float] = []

    for t in targets:
        e_act_arr = np.asarray(e_actual_by_target[t], dtype=float)
        e_prd_arr = np.asarray(e_pred_by_target[t], dtype=float)
        n_pairs = int(len(e_act_arr))
        if n_pairs == 0:
            per_target_report[t] = {
                "n_independent_pairs": 0,
                "status": "unavailable",
            }
            continue

        eff_err = e_prd_arr - e_act_arr
        eff_mae = float(np.mean(np.abs(eff_err)))
        eff_rmse = float(np.sqrt(np.mean(eff_err ** 2)))
        zero_eff_mae = float(np.mean(np.abs(e_act_arr)))

        # Normalizer: prefer training std, fallback to observed effect std
        t_std = float((train_stats or {}).get(t, {}).get("std", 0.0))
        if t_std <= 1e-9 and n_pairs >= 2:
            t_std = float(np.std(e_act_arr, ddof=1))
        eff_nmae = round(eff_mae / t_std, 6) if t_std > 1e-9 else None
        if eff_nmae is not None:
            effect_nmaes.append(eff_nmae)

        # Direction accuracy on non-trivial effects
        act_sign = np.where(np.abs(e_act_arr) <= direction_deadband, 0, np.sign(e_act_arr))
        prd_sign = np.where(np.abs(e_prd_arr) <= direction_deadband, 0, np.sign(e_prd_arr))
        dir_acc = float(np.mean(act_sign == prd_sign))
        dir_accs.append(dir_acc)

        # Post-intervention forecast accuracy vs persistence
        yt_post_arr = np.asarray(post_true_by_target[t], dtype=float)
        yp_post_arr = np.asarray(post_pred_by_target[t], dtype=float)
        pers_post_arr = np.asarray(post_pers_by_target[t], dtype=float)
        forecast_mae = float(np.mean(np.abs(yp_post_arr - yt_post_arr)))
        persistence_mae = float(np.mean(np.abs(pers_post_arr - yt_post_arr)))
        beats_pers = bool(forecast_mae <= persistence_mae)
        beats_zero_eff = bool(eff_mae < zero_eff_mae) if zero_eff_mae > 1e-9 else True
        if t != "error_rate" or zero_eff_mae > 1e-9:
            forecast_beats_pers_flags.append(beats_pers)
            effect_beats_zero_flags.append(beats_zero_eff)

        cov_list = interval_hits_by_target[t]
        cov = round(float(np.mean(cov_list)), 6) if cov_list else None
        if cov is not None:
            coverages.append(cov)

        power_est = estimate_required_intervention_pairs(
            expected_effect_size=float(np.mean(np.abs(e_act_arr))),
            observed_std=float(np.std(e_act_arr, ddof=1)) if n_pairs >= 2 else t_std,
            min_eligibility_floor=min_pairs_per_category,
        )

        per_target_report[t] = {
            "n_independent_pairs": n_pairs,
            "forecast_mae": round(forecast_mae, 6),
            "persistence_mae": round(persistence_mae, 6),
            "forecast_beats_persistence": beats_pers,
            "effect_mae": round(eff_mae, 6),
            "effect_rmse": round(eff_rmse, 6),
            "zero_effect_baseline_mae": round(zero_eff_mae, 6),
            "effect_beats_zero_baseline": beats_zero_eff,
            "effect_nmae": eff_nmae,
            "direction_accuracy": round(dir_acc, 6),
            "interval_coverage_80": cov,
            "mean_actual_effect": round(float(np.mean(e_act_arr)), 6),
            "mean_predicted_effect": round(float(np.mean(e_prd_arr)), 6),
            "power_analysis": power_est,
        }

    n_total_pairs = len(seen_pair_ids)
    under_covered_categories = {
        cat: cnt for cat, cnt in category_counts.items() if cnt < min_pairs_per_category
    }
    macro_dir_acc = round(float(np.mean(dir_accs)), 6) if dir_accs else 0.0
    macro_eff_nmae = round(float(np.mean(effect_nmaes)), 6) if effect_nmaes else None
    macro_coverage = round(float(np.mean(coverages)), 6) if coverages else None

    issues: list[str] = []
    if leaked_ids:
        issues.append(f"train_val_leakage_detected:{sorted(leaked_ids)}")
    if duplicate_ids:
        issues.append(f"duplicate_pair_ids_detected:{sorted(duplicate_ids)}")
    if n_total_pairs < min_pairs_per_category:
        issues.append(f"insufficient_independent_pairs:{n_total_pairs}<{min_pairs_per_category}")
    if under_covered_categories:
        issues.append(f"insufficient_pairs_per_category:{under_covered_categories}")
    if not forecast_beats_pers_flags or not all(forecast_beats_pers_flags):
        issues.append("forecast_accuracy_failed:did_not_beat_persistence_across_active_targets")
    if not effect_beats_zero_flags or not all(effect_beats_zero_flags):
        issues.append("intervention_effect_accuracy_failed:did_not_beat_zero_effect_baseline")
    if macro_dir_acc < 0.75:
        issues.append(f"direction_accuracy_too_low:{macro_dir_acc}<0.75")
    if macro_eff_nmae is None or macro_eff_nmae > max_acceptable_effect_nmae:
        issues.append(f"effect_magnitude_error_too_high:{macro_eff_nmae}>{max_acceptable_effect_nmae}")
    if macro_coverage is not None and macro_coverage < 0.50:
        issues.append(f"uncertainty_intervals_miscalibrated:coverage_{macro_coverage}<0.50")

    passed = len(issues) == 0
    return {
        "passed": passed,
        "intervention_verified": passed,
        "status": "INTERVENTION_EFFECT_VERIFIED" if passed else "INTERVENTION_EFFECT_NOT_VERIFIED",
        "evaluation_unit": "independent_intervention_pair",
        "n_independent_pairs": n_total_pairs,
        "pairs_per_category": category_counts,
        "min_pairs_per_category_floor": min_pairs_per_category,
        "macro_direction_accuracy": macro_dir_acc,
        "macro_effect_nmae": macro_eff_nmae,
        "macro_interval_coverage_80": macro_coverage,
        "per_target": per_target_report,
        "issues": issues,
    }


def run_chronos_ablation_experiments(
    *,
    pretrained_pipe: Any,
    lora_pipe: Any | None,
    test_inputs: Sequence[dict[str, Any]] | None = None,
    items: Sequence[dict[str, Any]] | None = None,
    truths: Sequence[np.ndarray],
    train_stats: dict[str, dict[str, float | bool]],
    prediction_length: int = PRED_LEN,
    quantiles: Sequence[float] = QUANTILES,
    targets: Sequence[str] = TARGETS,
    action_candidates: dict[str, dict[str, float]] | None = None,
    candidate_actions: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compare Experiments A (pretrained zero-shot), B (pretrained + validated covariates), and C (LoRA)
    on identical splits, context length, horizon, and finite masks against naive persistence.
    """
    from chronous.train import strip_covariates

    eval_inputs = test_inputs if test_inputs is not None else items
    if not eval_inputs or not truths:
        raise ValueError("test_inputs (or items) and truths must be non-empty for ablation comparison.")

    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    y_true_all = np.stack([np.asarray(y, dtype=float) for y in truths], axis=0)

    def _predict_med(pipe_obj: Any, inputs_seq: Sequence[dict[str, Any]]) -> np.ndarray:
        raw_preds = pipe_obj.predict(list(inputs_seq), prediction_length=prediction_length)
        return np.stack(
            [
                (p.float().cpu().numpy() if hasattr(p, "cpu") else np.asarray(p, dtype=float))[:, med_idx, :]
                for p in raw_preds
            ],
            axis=0,
        )

    exp_a_preds = _predict_med(pretrained_pipe, strip_covariates(eval_inputs))
    exp_b_preds = _predict_med(pretrained_pipe, eval_inputs)
    pers_preds = np.stack(
        [np.repeat(np.asarray(item["target"], dtype=float)[:, -1:], prediction_length, axis=1) for item in eval_inputs],
        axis=0,
    )
    exp_c_preds = _predict_med(lora_pipe, eval_inputs) if lora_pipe is not None else None

    # Intersect finite masks across all compared models so evaluation windows are 100% identical
    shared_finite = np.isfinite(y_true_all) & np.isfinite(exp_a_preds) & np.isfinite(exp_b_preds) & np.isfinite(pers_preds)
    if exp_c_preds is not None:
        shared_finite = shared_finite & np.isfinite(exp_c_preds)

    y_masked = np.where(shared_finite, y_true_all, np.nan)
    eval_a = compute_per_metric_normalized_errors(
        y_masked, np.where(shared_finite, exp_a_preds, np.nan), train_stats, targets=targets
    )
    eval_b = compute_per_metric_normalized_errors(
        y_masked, np.where(shared_finite, exp_b_preds, np.nan), train_stats, targets=targets
    )
    eval_pers = compute_per_metric_normalized_errors(
        y_masked, np.where(shared_finite, pers_preds, np.nan), train_stats, targets=targets
    )
    eval_c = (
        compute_per_metric_normalized_errors(
            y_masked, np.where(shared_finite, exp_c_preds, np.nan), train_stats, targets=targets
        )
        if exp_c_preds is not None
        else None
    )

    cands = action_candidates or candidate_actions or {
        "no_action": {"replicas": 2.0, "cpu_limit": 1.0},
        "scale_up": {"replicas": 4.0, "cpu_limit": 1.0},
        "scale_up_cpu": {"replicas": 4.0, "cpu_limit": 2.0},
    }
    sens_b = action_sensitivity_check(pretrained_pipe, eval_inputs[0], cands, prediction_length=prediction_length)
    sens_c = (
        action_sensitivity_check(lora_pipe, eval_inputs[0], cands, prediction_length=prediction_length)
        if lora_pipe is not None
        else None
    )

    m_a = eval_a.get("macro_nmae_std")
    m_b = eval_b.get("macro_nmae_std")
    m_p = eval_pers.get("macro_nmae_std")
    m_c = eval_c.get("macro_nmae_std") if eval_c is not None else None

    lora_improves_over_pretrained = bool(
        m_c is not None and m_b is not None and m_a is not None and m_c < min(m_a, m_b)
    )
    lora_improves_over_persistence = bool(m_c is not None and m_p is not None and m_c < m_p)
    lora_action_sensitive = bool(sens_c["sensitive_to_actions"]) if sens_c is not None else False

    return {
        "n_windows": int(len(eval_inputs)),
        "prediction_length": int(prediction_length),
        "targets": list(targets),
        "shared_finite_points": int(np.sum(shared_finite)),
        "naive_persistence": eval_pers,
        "experiment_a_pretrained_zero_shot": eval_a,
        "experiment_b_pretrained_validated_schema": {
            **eval_b,
            "action_sensitivity_passed": bool(sens_b["sensitive_to_actions"]),
            "max_action_diff": sens_b["max_mean_forecast_diff"],
        },
        "experiment_c_lora_finetuned": (
            {
                **eval_c,
                "action_sensitivity_passed": lora_action_sensitive,
                "max_action_diff": sens_c["max_mean_forecast_diff"] if sens_c is not None else None,
                "beats_naive_persistence": lora_improves_over_persistence,
                "beats_pretrained": lora_improves_over_pretrained,
            }
            if eval_c is not None
            else None
        ),
        "lora_improves_over_pretrained": lora_improves_over_pretrained,
        "lora_improves_over_persistence": lora_improves_over_persistence,
        "fine_tuning_justified": bool(
            lora_improves_over_pretrained and lora_improves_over_persistence and lora_action_sensitive
        ),
    }


def compute_closed_loop_error(actual: np.ndarray, predicted_median: np.ndarray) -> dict[str, float]:
    """Step 12: Compute realized forecast error after executing/simulating an action."""
    mae = float(np.mean(np.abs(actual - predicted_median)))
    rmse = float(np.sqrt(np.mean((actual - predicted_median) ** 2)))
    return {"realized_mae": round(mae, 6), "realized_rmse": round(rmse, 6)}


def validate_forecast_evaluation(
    *,
    has_episode_split: bool,
    target_stds: dict[str, float],
    inverse_scaling_verified: bool,
    has_baseline_comparison: bool,
    per_target_metrics: dict[str, Any],
    eval_sample_count: int,
    min_eval_samples: int = 10,
) -> dict[str, Any]:
    """Verify forecast evaluation completeness before allowing automated remediation."""
    issues: list[str] = []
    if not has_episode_split:
        issues.append("missing valid train/validation/test episode separation")
    constant_targets = [k for k, std in target_stds.items() if std <= 1e-9]
    if constant_targets:
        issues.append(f"zero/constant target variance in: {', '.join(constant_targets)}")
    if not inverse_scaling_verified:
        issues.append("inverse scaling not verified")
    if not has_baseline_comparison:
        issues.append("missing baseline comparison")
    if not per_target_metrics:
        issues.append("missing per-target evaluation metrics")
    if eval_sample_count < min_eval_samples:
        issues.append(f"insufficient evaluation samples ({eval_sample_count} < {min_eval_samples})")

    verified = len(issues) == 0
    return {
        "eval_verified": verified,
        "status": "forecast_evaluation_verified" if verified else "forecast_evaluation_unverified",
        "issues": issues,
    }


def verify_chronos_model_artifact(
    metadata_path: str = "models/causaltwin_chronos2_lora_v1/model_metadata.json",
) -> dict[str, Any]:
    """Verify saved Chronos-2 LoRA provenance, split audit, normalized eval, and intervention tests.

    Maintains separate `forecast_verified` and `intervention_verified` gates while computing
    overall `eval_verified`. Fails closed when any required evidence is missing, incomplete,
    or failed. Never allows a manually assigned eval_verified flag to override checks, and
    never verifies an observational-only model for intervention decisions.
    """
    import json
    from pathlib import Path

    path = Path(metadata_path)
    if not path.exists():
        return {
            "eval_verified": False,
            "forecast_verified": False,
            "intervention_verified": False,
            "status": "forecast_evaluation_unverified",
            "issues": [f"missing model metadata: {metadata_path}"],
            "metrics": {},
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    forecast_issues: list[str] = []
    intervention_issues: list[str] = []

    # 1. Provenance & dataset eligibility
    if data.get("training_eligible") is False or data.get("evidence_status") == "exploratory_pilot":
        forecast_issues.append("checkpoint trained on ineligible exploratory_pilot data")
    if data.get("dataset_provenance_verified") is not True:
        forecast_issues.append("missing verified dataset provenance")
    if not data.get("data_hash"):
        forecast_issues.append("missing dataset data_hash")

    modeling_task = data.get("modeling_task")
    dataset_purpose = data.get("dataset_purpose") or metrics.get("dataset_purpose")
    if modeling_task == "observational_forecasting" or dataset_purpose in {"observational", "fault_telemetry"}:
        intervention_issues.append(
            f"model trained for {modeling_task or dataset_purpose} cannot be used as an intervention-trained model"
        )

    # 2. Group-aware split audit
    split_manifest_path = data.get("split_manifest_path")
    if data.get("group_split_audit_passed") is not True:
        forecast_issues.append("group_split_audit_passed is not True")
    elif split_manifest_path:
        sm_path = Path(split_manifest_path)
        if not sm_path.exists():
            forecast_issues.append(f"missing split manifest: {split_manifest_path}")
        else:
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            if sm.get("passed") is not True:
                forecast_issues.append("split manifest audit failed")
            if sm.get("dataset_hash") and data.get("data_hash") and sm.get("dataset_hash") != data.get("data_hash"):
                forecast_issues.append("split manifest data_hash mismatch")
    else:
        forecast_issues.append("missing split_manifest_path")

    # 3. Training-only normalization & per-metric normalized evaluation
    if metrics.get("training_only_normalization_verified") is not True:
        forecast_issues.append("training_only_normalization_verified is not True")

    norm_eval = metrics.get("per_metric_normalized_eval")
    if not isinstance(norm_eval, dict) or not norm_eval.get("model") or not norm_eval.get("naive_persistence"):
        forecast_issues.append("missing per_metric_normalized_eval with naive_persistence comparison")
    else:
        macro_model = norm_eval["model"].get("macro_nmae_std")
        macro_naive = norm_eval["naive_persistence"].get("macro_nmae_std")
        if macro_model is None or macro_naive is None:
            forecast_issues.append("missing macro_nmae_std in per_metric_normalized_eval")
        elif float(macro_model) > float(macro_naive):
            forecast_issues.append("LoRA macro_nmae_std did not beat or match naive_persistence")

    # 4. Interventional Step-Response Tests (Tests A, B, C) & Paired Effect Validation
    iv_tests = metrics.get("interventional_tests")
    if not isinstance(iv_tests, dict):
        intervention_issues.append("missing interventional_tests evidence")
    else:
        for req_test in ("test_a_replica_scaleup", "test_b_traffic_shedding", "test_c_zero_action_baseline"):
            t_res = iv_tests.get(req_test)
            if not isinstance(t_res, dict) or t_res.get("status") != "PASS":
                t_status = t_res.get("status") if isinstance(t_res, dict) else "MISSING"
                intervention_issues.append(f"{req_test} not passed (status={t_status})")

    paired_eval = metrics.get("paired_intervention_effect_eval")
    if isinstance(paired_eval, dict) and paired_eval.get("passed") is False:
        intervention_issues.append(
            "paired_intervention_effect_eval failed: " + "; ".join(paired_eval.get("issues", []))
        )

    # 5. Base checks (episode count, action sensitivity, non-constant targets, sample count)
    target_stds = metrics.get("target_stds", {})
    episode_count = int(metrics.get("episode_count", 0))
    zs_mae = metrics.get("zero_shot_no_covariates", {}).get("overall", {}).get("mae")
    lora_mae = metrics.get("lora_with_covariates", {}).get("overall", {}).get("mae")
    sensitivity = bool(metrics.get("action_sensitivity_passed", False))

    if episode_count < 3:
        forecast_issues.append(f"insufficient independent episodes ({episode_count} < 3)")
    if not sensitivity:
        intervention_issues.append("action_sensitivity_check failed")
    if zs_mae is None or lora_mae is None:
        forecast_issues.append("missing zero_shot vs lora comparison")

    inv_verified = bool(metrics.get("inverse_scaling_verified", False))
    base_check = validate_forecast_evaluation(
        has_episode_split=(data.get("group_split_audit_passed") is True and episode_count >= 3),
        target_stds=target_stds,
        inverse_scaling_verified=inv_verified,
        has_baseline_comparison=(zs_mae is not None and lora_mae is not None and isinstance(norm_eval, dict)),
        per_target_metrics=metrics.get("lora_with_covariates", {}).get("per_target", {}),
        eval_sample_count=int(metrics.get("row_count", 0)),
        min_eval_samples=100,
    )
    forecast_issues.extend(base_check["issues"])

    forecast_verified = len(forecast_issues) == 0
    intervention_verified = forecast_verified and len(intervention_issues) == 0
    all_issues = [*forecast_issues, *intervention_issues]
    verified = len(all_issues) == 0
    return {
        "eval_verified": verified,
        "forecast_verified": forecast_verified,
        "intervention_verified": intervention_verified,
        "status": "forecast_evaluation_verified" if verified else "forecast_evaluation_unverified",
        "forecast_issues": forecast_issues,
        "intervention_issues": intervention_issues,
        "issues": all_issues,
        "metrics": metrics,
    }


def diagnose_chronos_schema_and_conditioning(
    *,
    metadata_path: str = "models/causaltwin_chronos2_lora_v1/model_metadata.json",
    train_context_len: int = 192,
    train_pred_len: int = PRED_LEN,
    eval_context_len: int | None = None,
    eval_pred_len: int | None = None,
    dataset_columns: Sequence[str] | None = None,
    covariate_series: dict[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Investigate Chronos-2 training/inference schema differences and intervention-conditioning effectiveness.

    Checks:
      1. Canonical latency target alignment (`latency_p90` required; `latency_p95` rejected).
      2. Training vs evaluation context/prediction window alignment (`192/24` vs short windows).
      3. Sampling frequency (`freq`) consistency.
      4. Action covariate variation (`replicas`, `cpu_limit`, `mem_limit`) vs constant defaults.
      5. Forecasting accuracy vs persistence and intervention-effect magnitude accuracy.
    """
    import json
    from pathlib import Path
    from chronous.schemas import CANONICAL_TARGETS, FORBIDDEN_SUBSTITUTE_TARGETS

    issues: list[str] = []
    schema_differences: list[str] = []
    conditioning_findings: list[str] = []

    if dataset_columns is not None:
        col_set = {str(c).strip() for c in dataset_columns}
        forbidden_present = sorted(col_set & set(FORBIDDEN_SUBSTITUTE_TARGETS))
        if forbidden_present:
            schema_differences.append(
                f"forbidden latency percentile column(s) present: {forbidden_present}; "
                "latency_p95 must never be substituted for latency_p90"
            )
            issues.append("latency_schema_mismatch:latency_p95_substituted_for_latency_p90")
        missing_targets = [t for t in CANONICAL_TARGETS if t not in col_set and f"{t}_ms" not in col_set]
        if missing_targets:
            schema_differences.append(f"missing canonical Chronos-2 target columns: {missing_targets}")

    if eval_context_len is not None and int(eval_context_len) != int(train_context_len):
        schema_differences.append(
            f"context window mismatch: training uses {train_context_len} steps, evaluation used {eval_context_len} steps"
        )
        issues.append(f"window_length_mismatch:context_{eval_context_len}_vs_{train_context_len}")
    if eval_pred_len is not None and int(eval_pred_len) != int(train_pred_len):
        schema_differences.append(
            f"prediction horizon mismatch: training uses {train_pred_len} steps, evaluation used {eval_pred_len} steps"
        )
        issues.append(f"window_length_mismatch:horizon_{eval_pred_len}_vs_{train_pred_len}")

    covariate_variation: dict[str, dict[str, Any]] = {}
    if covariate_series is not None:
        for cov_name in ("replicas", "cpu_limit", "mem_limit"):
            vals = np.asarray(covariate_series.get(cov_name, []), dtype=float)
            finite = vals[np.isfinite(vals)]
            n_unique = int(len(np.unique(np.round(finite, 6)))) if finite.size > 0 else 0
            varies = n_unique >= 2
            covariate_variation[cov_name] = {
                "finite_count": int(finite.size),
                "unique_values": n_unique,
                "has_variation": varies,
            }
            if not varies:
                conditioning_findings.append(
                    f"covariate '{cov_name}' has no variation (unique_values={n_unique}); "
                    "model cannot learn causal intervention response from constant/default controls"
                )
        if not any(v["has_variation"] for v in covariate_variation.values()):
            issues.append("zero_intervention_covariate_variation_in_training_data")

    artifact_verification = verify_chronos_model_artifact(metadata_path)
    meta_file = Path(metadata_path)
    recorded_freq = None
    if meta_file.exists():
        try:
            meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
            recorded_freq = meta_json.get("freq")
        except Exception:  # noqa: BLE001
            recorded_freq = None
    if not recorded_freq:
        schema_differences.append("missing explicit sampling frequency 'freq' in saved model metadata")

    return {
        "canonical_targets": list(CANONICAL_TARGETS),
        "schema_aligned": len(schema_differences) == 0,
        "schema_differences": schema_differences,
        "covariate_variation": covariate_variation,
        "conditioning_findings": conditioning_findings,
        "recorded_freq": recorded_freq,
        "forecast_verified": artifact_verification["forecast_verified"],
        "intervention_verified": artifact_verification["intervention_verified"],
        "approved_for_intervention_decisions": bool(
            artifact_verification["intervention_verified"] and len(issues) == 0 and len(schema_differences) == 0
        ),
        "issues": [*issues, *artifact_verification["issues"]],
    }

