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
    """Verify forecasts differ across candidate actions (not ignoring covariates)."""
    batch: list[dict[str, Any]] = []
    names: list[str] = []
    for name, act in candidates.items():
        x = copy.deepcopy(base_window)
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
        "forecasts": outputs,
    }


def _resolve_latency_target(targets: Sequence[str]) -> tuple[int, str]:
    """Select canonical tail latency target without silently renaming percentiles."""
    t_list = list(targets)
    for name in ("latency_p90", "latency_p50", "latency_p95"):
        if name in t_list:
            return t_list.index(name), name
    return 0, t_list[0] if t_list else "unknown"


def rank_interventions_for_decision_layer(
    forecasts: dict[str, np.ndarray],
    candidates: dict[str, dict[str, float]],
    *,
    targets: Sequence[str] = TARGETS,
    quantiles: Sequence[float] = QUANTILES,
    max_replicas: float = 8.0,
    budget_limit: float | None = None,
    slo_latency_ms: float = 100.0,
) -> list[RankedInterventionOut]:
    """Step 11: Convert Chronos-2 quantile tensors into constrained decision-layer rankings."""
    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    q90_idx = len(q_list) - 1
    lat_idx, lat_channel = _resolve_latency_target(targets)
    p50_idx = list(targets).index("latency_p50") if "latency_p50" in targets else None

    ranked: list[RankedInterventionOut] = []
    for name, pred in forecasts.items():
        act = candidates.get(name, {})
        replicas = float(act.get("replicas", 1.0))
        cpu_lim = float(act.get("cpu_limit", 1.0))
        cost = round(replicas * cpu_lim, 3)

        med_lat = float(np.mean(pred[lat_idx, med_idx, :]))
        q90_lat = float(np.mean(pred[lat_idx, q90_idx, :]))
        med_p50 = round(float(np.mean(pred[p50_idx, med_idx, :])), 4) if p50_idx is not None else None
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


def run_chronos_ablation_experiments(
    *,
    pretrained_pipe: Any,
    lora_pipe: Any | None,
    test_inputs: Sequence[dict[str, Any]],
    truths: Sequence[np.ndarray],
    train_stats: dict[str, dict[str, float | bool]],
    prediction_length: int = PRED_LEN,
    quantiles: Sequence[float] = QUANTILES,
    targets: Sequence[str] = TARGETS,
    action_candidates: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compare Experiments A (pretrained zero-shot), B (pretrained + validated covariates), and C (LoRA)
    on identical splits, context length, horizon, and finite masks against naive persistence.
    """
    from chronous.train import strip_covariates

    if not test_inputs or not truths:
        raise ValueError("test_inputs and truths must be non-empty for ablation comparison.")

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

    exp_a_preds = _predict_med(pretrained_pipe, strip_covariates(test_inputs))
    exp_b_preds = _predict_med(pretrained_pipe, test_inputs)
    pers_preds = np.stack(
        [np.repeat(np.asarray(item["target"], dtype=float)[:, -1:], prediction_length, axis=1) for item in test_inputs],
        axis=0,
    )
    exp_c_preds = _predict_med(lora_pipe, test_inputs) if lora_pipe is not None else None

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

    cands = action_candidates or {
        "no_action": {"replicas": 2.0, "cpu_limit": 1.0},
        "scale_up": {"replicas": 4.0, "cpu_limit": 1.0},
        "scale_up_cpu": {"replicas": 4.0, "cpu_limit": 2.0},
    }
    sens_b = action_sensitivity_check(pretrained_pipe, test_inputs[0], cands, prediction_length=prediction_length)
    sens_c = (
        action_sensitivity_check(lora_pipe, test_inputs[0], cands, prediction_length=prediction_length)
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
        "n_windows": int(len(test_inputs)),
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

    Fails closed when any required evidence is missing, incomplete, or failed.
    Never allows a manually assigned eval_verified or validation_passed flag to override checks.
    """
    import json
    from pathlib import Path

    path = Path(metadata_path)
    if not path.exists():
        return {
            "eval_verified": False,
            "status": "forecast_evaluation_unverified",
            "issues": [f"missing model metadata: {metadata_path}"],
            "metrics": {},
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    issues: list[str] = []

    # 1. Provenance & dataset eligibility
    if data.get("training_eligible") is False or data.get("evidence_status") == "exploratory_pilot":
        issues.append("checkpoint trained on ineligible exploratory_pilot data")
    if data.get("dataset_provenance_verified") is not True:
        issues.append("missing verified dataset provenance")
    if not data.get("data_hash"):
        issues.append("missing dataset data_hash")

    # 2. Group-aware split audit
    split_manifest_path = data.get("split_manifest_path")
    if data.get("group_split_audit_passed") is not True:
        issues.append("group_split_audit_passed is not True")
    elif split_manifest_path:
        sm_path = Path(split_manifest_path)
        if not sm_path.exists():
            issues.append(f"missing split manifest: {split_manifest_path}")
        else:
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            if sm.get("passed") is not True:
                issues.append("split manifest audit failed")
            if sm.get("dataset_hash") and data.get("data_hash") and sm.get("dataset_hash") != data.get("data_hash"):
                issues.append("split manifest data_hash mismatch")
    else:
        issues.append("missing split_manifest_path")

    # 3. Training-only normalization & per-metric normalized evaluation
    if metrics.get("training_only_normalization_verified") is not True:
        issues.append("training_only_normalization_verified is not True")

    norm_eval = metrics.get("per_metric_normalized_eval")
    if not isinstance(norm_eval, dict) or not norm_eval.get("model") or not norm_eval.get("naive_persistence"):
        issues.append("missing per_metric_normalized_eval with naive_persistence comparison")
    else:
        macro_model = norm_eval["model"].get("macro_nmae_std")
        macro_naive = norm_eval["naive_persistence"].get("macro_nmae_std")
        if macro_model is None or macro_naive is None:
            issues.append("missing macro_nmae_std in per_metric_normalized_eval")
        elif float(macro_model) > float(macro_naive):
            issues.append("LoRA macro_nmae_std did not beat or match naive_persistence")

    # 4. Interventional Step-Response Tests (Tests A, B, C)
    iv_tests = metrics.get("interventional_tests")
    if not isinstance(iv_tests, dict):
        issues.append("missing interventional_tests evidence")
    else:
        for req_test in ("test_a_replica_scaleup", "test_b_traffic_shedding", "test_c_zero_action_baseline"):
            t_res = iv_tests.get(req_test)
            if not isinstance(t_res, dict) or t_res.get("status") != "PASS":
                t_status = t_res.get("status") if isinstance(t_res, dict) else "MISSING"
                issues.append(f"{req_test} not passed (status={t_status})")

    # 5. Legacy base checks (episode count, action sensitivity, non-constant targets, sample count)
    target_stds = metrics.get("target_stds", {})
    episode_count = int(metrics.get("episode_count", 0))
    zs_mae = metrics.get("zero_shot_no_covariates", {}).get("overall", {}).get("mae")
    lora_mae = metrics.get("lora_with_covariates", {}).get("overall", {}).get("mae")
    sensitivity = bool(metrics.get("action_sensitivity_passed", False))

    if episode_count < 3:
        issues.append(f"insufficient independent episodes ({episode_count} < 3)")
    if not sensitivity:
        issues.append("action_sensitivity_check failed")
    if zs_mae is None or lora_mae is None:
        issues.append("missing zero_shot vs lora comparison")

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
    issues.extend(base_check["issues"])

    verified = len(issues) == 0
    return {
        "eval_verified": verified,
        "status": "forecast_evaluation_verified" if verified else "forecast_evaluation_unverified",
        "issues": issues,
        "metrics": metrics,
    }
