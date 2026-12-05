"""Per-metric held-out evaluation, naive persistence baseline, and fail-closed verification gate for CloudLSTM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from causaltwin.cloudlstm.model import CloudLSTMWithAttention
from causaltwin.cloudlstm.normalization import TrainOnlyStandardScaler
from causaltwin.cloudlstm.train import load_cloudlstm_checkpoint, resolve_device
from causaltwin.cloudlstm.windows import EpisodeSeries, generate_episode_windows


def _emit_cloudlstm_inference_telemetry(**kwargs: Any) -> None:
    try:
        from config.logging import record_model_inference_span

        record_model_inference_span(**kwargs)
    except Exception:  # noqa: BLE001 - observability must not break offline tests
        return


def predict_cloudlstm_windows(
    model: CloudLSTMWithAttention,
    scaler: Any,
    x_raw: np.ndarray,
    x_mask: np.ndarray,
    *,
    device: str = "cpu",
    batch_size: int = 32,
    use_revin: bool = False,
    revin_min_std: float | None = None,
    revin_clip_normalized: float | None = None,
    checkpoint_hash: str | None = None,
    eval_verified: bool = False,
    model_name: str = "cloudlstm_with_attention",
) -> tuple[np.ndarray, float]:
    """Run inference on raw context windows and inverse-scale predictions to physical units."""
    from causaltwin.cloudlstm.normalization import ReversibleInstanceNorm

    target_device = resolve_device(device)
    model.to(target_device)
    model.eval()

    x_scaled = scaler.transform(x_raw, x_mask)
    if use_revin:
        revin = ReversibleInstanceNorm(
            min_std=revin_min_std,
            clip_normalized=revin_clip_normalized,
        )
        x_model_in, ctx_mean, ctx_std = revin.normalize_context(x_scaled, x_mask)
    else:
        revin = None
        x_model_in = x_scaled
        ctx_mean = ctx_std = None

    preds_scaled: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(x_model_in), batch_size):
            xb = torch.as_tensor(x_model_in[start : start + batch_size], dtype=torch.float32, device=target_device)
            xmb = torch.as_tensor(x_mask[start : start + batch_size], dtype=torch.float32, device=target_device)
            out = model(xb, x_mask=xmb)
            if not bool(torch.isfinite(out).all()):
                raise FloatingPointError("CloudLSTM inference produced NaN/Inf predictions.")
            preds_scaled.append(out.detach().cpu().numpy())
    elapsed_s = time.perf_counter() - t0

    _emit_cloudlstm_inference_telemetry(
        model_name=model_name,
        checkpoint_hash=checkpoint_hash,
        feature_schema=list(model.config.input_features),
        input_shape=list(x_raw.shape),
        device=str(target_device),
        dtype=str(x_raw.dtype),
        prediction_latency=elapsed_s,
        eval_verified=bool(eval_verified),
        residual_active=False,
    )

    stacked = np.concatenate(preds_scaled, axis=0) if preds_scaled else np.zeros((0, model.config.prediction_horizon, model.config.output_dim), dtype=np.float32)
    if revin is not None and ctx_mean is not None and ctx_std is not None and len(stacked) > 0:
        stacked = revin.denormalize_horizon(stacked, ctx_mean, ctx_std)
    return scaler.inverse_transform(stacked), elapsed_s


def naive_persistence_forecast(
    x_raw: np.ndarray,
    x_mask: np.ndarray,
    *,
    horizon: int = 12,
    target_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Repeat the last observed value per channel across the forecast horizon."""
    n_batch, _ctx, n_feat = x_raw.shape
    t_idx = list(target_indices) if target_indices is not None else list(range(n_feat))
    out = np.zeros((n_batch, horizon, len(t_idx)), dtype=np.float32)

    for b in range(n_batch):
        for out_i, f_i in enumerate(t_idx):
            valid_steps = np.where(x_mask[b, :, f_i] > 0.5)[0]
            last_val = float(x_raw[b, valid_steps[-1], f_i]) if valid_steps.size > 0 else float("nan")
            out[b, :, out_i] = last_val
    return out


def compute_per_metric_evaluation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_mask: np.ndarray,
    scaler: Any,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Compute MAE, RMSE, NMAE_std, NMAE_iqr, sMAPE per metric and macro-normalized averages."""
    phys_std = getattr(scaler, "orig_std_", None)
    if phys_std is None:
        phys_std = scaler.std_
    phys_iqr = getattr(scaler, "orig_iqr_", None)
    if phys_iqr is None:
        phys_iqr = scaler.iqr_
    assert phys_std is not None and phys_iqr is not None
    per_metric: dict[str, dict[str, float | int]] = {}
    nmae_stds: list[float] = []
    nmae_iqrs: list[float] = []

    for idx, name in enumerate(feature_names):
        valid = (y_mask[:, :, idx] > 0.5) & np.isfinite(y_true[:, :, idx]) & np.isfinite(y_pred[:, :, idx])
        count = int(np.sum(valid))
        if count == 0:
            per_metric[name] = {
                "mae": float("nan"),
                "rmse": float("nan"),
                "nmae_std": float("nan"),
                "nmae_iqr": float("nan"),
                "smape": float("nan"),
                "valid_count": 0,
            }
            continue

        yt = y_true[:, :, idx][valid].astype(np.float64)
        yp = y_pred[:, :, idx][valid].astype(np.float64)
        err = yp - yt
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        nmae_std = mae / float(phys_std[idx])
        nmae_iqr = mae / float(phys_iqr[idx])
        denom = np.maximum(np.abs(yt) + np.abs(yp), 1e-6)
        smape = float(np.mean(200.0 * np.abs(err) / denom))

        per_metric[name] = {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "nmae_std": round(nmae_std, 6),
            "nmae_iqr": round(nmae_iqr, 6),
            "smape": round(smape, 6),
            "valid_count": count,
        }
        nmae_stds.append(nmae_std)
        nmae_iqrs.append(nmae_iqr)

    return {
        "per_metric": per_metric,
        "macro_nmae_std": round(float(np.mean(nmae_stds)), 6) if nmae_stds else float("nan"),
        "macro_nmae_iqr": round(float(np.mean(nmae_iqrs)), 6) if nmae_iqrs else float("nan"),
    }


def evaluate_cloudlstm_checkpoint(
    checkpoint_dir: str | Path,
    test_episodes: list[EpisodeSeries],
    *,
    extra_model_predictions: dict[str, np.ndarray] | None = None,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate CloudLSTM vs Naive Persistence (and optional Chronos-2) on identical held-out windows."""
    from causaltwin.cloudlstm.normalization import ReversibleInstanceNorm
    from causaltwin.cloudlstm.validation import run_pipeline_numerical_audit

    model, scaler, metadata = load_cloudlstm_checkpoint(checkpoint_dir, device=device)
    x_te, y_te, xm_te, ym_te, win_meta = generate_episode_windows(
        test_episodes,
        context_length=model.config.context_length,
        prediction_horizon=model.config.prediction_horizon,
        stride=model.config.prediction_horizon,
    )
    if len(x_te) == 0:
        raise ValueError("No valid held-out test windows generated.")

    train_cfg_meta = metadata.get("training_config", {})
    use_revin = bool(train_cfg_meta.get("use_revin", False))
    revin_min_std = train_cfg_meta.get("revin_min_std")
    revin_clip_normalized = train_cfg_meta.get("revin_clip_normalized")

    lstm_preds, latency_s = predict_cloudlstm_windows(
        model,
        scaler,
        x_te,
        xm_te,
        device=device,
        batch_size=batch_size,
        use_revin=use_revin,
        revin_min_std=revin_min_std,
        revin_clip_normalized=revin_clip_normalized,
    )
    naive_preds = naive_persistence_forecast(x_te, xm_te, horizon=model.config.prediction_horizon)

    revin_audit = (
        ReversibleInstanceNorm(min_std=revin_min_std, clip_normalized=revin_clip_normalized)
        if use_revin
        else None
    )
    numerical_audit = run_pipeline_numerical_audit(
        x_raw=x_te,
        x_mask=xm_te,
        y_raw=y_te,
        y_mask=ym_te,
        scaler=scaler,
        feature_names=model.config.target_features,
        expected_horizon=model.config.prediction_horizon,
        expected_features=model.config.target_features,
        revin=revin_audit,
        predictions_raw=lstm_preds,
    )

    all_preds: dict[str, np.ndarray] = {
        "cloudlstm": lstm_preds,
        "naive_persistence": naive_preds,
    }
    if extra_model_predictions:
        for k, arr in extra_model_predictions.items():
            if arr.shape != y_te.shape:
                raise ValueError(f"Model '{k}' predictions shape {arr.shape} != test targets shape {y_te.shape}")
            all_preds[k] = arr

    # Intersect finite masks across all evaluated models so windows are 100% identical
    shared_mask = (ym_te > 0.5) & np.isfinite(y_te)
    for arr in all_preds.values():
        shared_mask = shared_mask & np.isfinite(arr)

    model_scores = {
        name: compute_per_metric_evaluation(
            y_te, pred, shared_mask.astype(np.float32), scaler, model.config.target_features
        )
        for name, pred in all_preds.items()
    }
    per_service_scores = compute_per_service_evaluation(
        y_te,
        all_preds["cloudlstm"],
        all_preds["naive_persistence"],
        shared_mask.astype(np.float32),
        scaler,
        model.config.target_features,
        win_meta,
    )

    return {
        "checkpoint_dir": str(checkpoint_dir),
        "test_windows": int(len(x_te)),
        "test_episodes": len({m["episode_id"] for m in win_meta}),
        "inference_latency_s": round(latency_s, 4),
        "device": device,
        "models": model_scores,
        "per_service": per_service_scores,
        "beats_naive_persistence": bool(
            model_scores["cloudlstm"]["macro_nmae_std"] <= model_scores["naive_persistence"]["macro_nmae_std"]
        ),
        "metadata_sha256": metadata.get("checkpoint_sha256"),
        "numerical_audit": numerical_audit,
    }


def compute_per_service_evaluation(
    y_true: np.ndarray,
    y_pred_lstm: np.ndarray,
    y_pred_persistence: np.ndarray,
    y_mask: np.ndarray,
    scaler: Any,
    feature_names: Sequence[str],
    window_meta: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute per-service and per-metric error comparison between CloudLSTM and Naive Persistence."""

    by_service: dict[str, list[int]] = {}
    for idx, meta in enumerate(window_meta):
        svc = str(meta.get("service_name") or meta.get("service") or meta.get("scenario_family") or "unknown")
        by_service.setdefault(svc, []).append(idx)

    per_service: dict[str, dict[str, Any]] = {}
    for svc, indices in sorted(by_service.items()):
        idx_arr = np.asarray(indices, dtype=int)
        lstm_eval = compute_per_metric_evaluation(
            y_true[idx_arr], y_pred_lstm[idx_arr], y_mask[idx_arr], scaler, feature_names
        )
        pers_eval = compute_per_metric_evaluation(
            y_true[idx_arr], y_pred_persistence[idx_arr], y_mask[idx_arr], scaler, feature_names
        )
        lstm_macro = float(lstm_eval["macro_nmae_std"])
        pers_macro = float(pers_eval["macro_nmae_std"])
        per_service[svc] = {
            "window_count": len(indices),
            "cloudlstm_macro_nmae_std": lstm_macro,
            "naive_persistence_macro_nmae_std": pers_macro,
            "macro_nmae_std_delta_vs_persistence": round(lstm_macro - pers_macro, 6),
            "beats_naive_persistence": bool(lstm_macro <= pers_macro),
            "per_metric_mae_ratio_vs_persistence": {
                f: round(
                    float(lstm_eval["per_metric"][f]["mae"])
                    / max(float(pers_eval["per_metric"][f]["mae"]), 1e-9),
                    4,
                )
                for f in feature_names
                if f in lstm_eval["per_metric"] and f in pers_eval["per_metric"]
            },
        }
    return per_service


def diagnose_cloudlstm_v2_vs_persistence(
    checkpoint_dir: str | Path = "models/causaltwin_cloudlstm_v2",
    *,
    eval_report: dict[str, Any] | None = None,
    training_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Diagnose per-metric and per-service errors in CloudLSTM v2 and explain why it loses to persistence."""

    ckpt_dir = Path(checkpoint_dir)
    if eval_report is None and (ckpt_dir / "eval_report.json").exists():
        raw_eval = json.loads((ckpt_dir / "eval_report.json").read_text(encoding="utf-8"))
        eval_report = raw_eval.get("eval", raw_eval)
    if training_history is None and (ckpt_dir / "training_history.json").exists():
        training_history = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))

    if not isinstance(eval_report, dict) or "models" not in eval_report:
        raise ValueError(f"Missing valid eval_report for CloudLSTM diagnostic at {ckpt_dir}")

    lstm_m = eval_report["models"]["cloudlstm"]
    pers_m = eval_report["models"]["naive_persistence"]

    per_metric_comparison: dict[str, dict[str, Any]] = {}
    worse_metrics: list[str] = []
    for metric, l_stats in lstm_m.get("per_metric", {}).items():
        p_stats = pers_m.get("per_metric", {}).get(metric, {})
        l_mae = float(l_stats.get("mae", float("nan")))
        p_mae = float(p_stats.get("mae", float("nan")))
        l_rmse = float(l_stats.get("rmse", float("nan")))
        p_rmse = float(p_stats.get("rmse", float("nan")))
        l_nmae = float(l_stats.get("nmae_std", float("nan")))
        p_nmae = float(p_stats.get("nmae_std", float("nan")))
        mae_ratio = l_mae / max(p_mae, 1e-9)
        rmse_ratio = l_rmse / max(p_rmse, 1e-9)
        beats = l_nmae <= p_nmae
        if not beats:
            worse_metrics.append(metric)
        per_metric_comparison[metric] = {
            "cloudlstm_mae": l_mae,
            "persistence_mae": p_mae,
            "mae_ratio_vs_persistence": round(mae_ratio, 4),
            "cloudlstm_rmse": l_rmse,
            "persistence_rmse": p_rmse,
            "rmse_ratio_vs_persistence": round(rmse_ratio, 4),
            "cloudlstm_nmae_std": l_nmae,
            "persistence_nmae_std": p_nmae,
            "beats_persistence": beats,
        }

    root_causes: list[str] = []
    if worse_metrics:
        root_causes.append(
            f"per_metric_underperformance: CloudLSTM loses to naive persistence on {worse_metrics}"
        )

    lat50 = per_metric_comparison.get("latency_p50", {})
    lat90 = per_metric_comparison.get("latency_p90", {})
    if lat50.get("rmse_ratio_vs_persistence", 1.0) > 2.0 or lat90.get("mae_ratio_vs_persistence", 1.0) > 1.3:
        root_causes.append(
            "log1p_inverse_tail_amplification: expm1 inverse scaling amplifies log-space residual errors "
            "on high-baseline service latency windows (latency_p50 RMSE ratio="
            f"{lat50.get('rmse_ratio_vs_persistence')}, latency_p90 MAE ratio={lat90.get('mae_ratio_vs_persistence')})"
        )

    max_grad_norm = 0.0
    max_val_loss = 0.0
    exploding_epochs = 0
    if isinstance(training_history, list) and training_history:
        max_grad_norm = max(float(e.get("grad_norm_max", 0.0)) for e in training_history)
        max_val_loss = max(float(e.get("val_loss", 0.0)) for e in training_history)
        exploding_epochs = sum(1 for e in training_history if e.get("exploding_grad_flag") is True)
        if max_grad_norm > 100.0 or max_val_loss > 1e4:
            root_causes.append(
                f"revin_near_zero_std_gradient_explosion: max_grad_norm={max_grad_norm:.2f} and "
                f"val_loss={max_val_loss:.2f} across {exploding_epochs} epochs prevented convergence past epoch 1"
            )

    per_service = eval_report.get("per_service", {})
    failing_services = [
        svc for svc, s_data in per_service.items() if not s_data.get("beats_naive_persistence", False)
    ]

    return {
        "checkpoint_dir": str(ckpt_dir),
        "macro_nmae_std_cloudlstm": float(lstm_m.get("macro_nmae_std", float("nan"))),
        "macro_nmae_std_persistence": float(pers_m.get("macro_nmae_std", float("nan"))),
        "beats_naive_persistence": bool(eval_report.get("beats_naive_persistence", False)),
        "per_metric_comparison": per_metric_comparison,
        "worse_metrics": worse_metrics,
        "per_service_comparison": per_service,
        "failing_services": failing_services,
        "training_stability_summary": {
            "max_grad_norm": round(max_grad_norm, 4),
            "max_val_loss": round(max_val_loss, 4),
            "exploding_grad_epochs": exploding_epochs,
        },
        "isolated_root_causes": root_causes,
    }


def verify_cloudlstm_checkpoint(
    checkpoint_dir: str | Path,
    *,
    eval_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed evaluation gate for CloudLSTM checkpoints."""
    from causaltwin.cloudlstm.train import validate_cloudlstm_checkpoint_compatibility

    ckpt_dir = Path(checkpoint_dir)
    issues: list[str] = []

    compat = validate_cloudlstm_checkpoint_compatibility(ckpt_dir)
    if not compat["compatible"]:
        return {
            "eval_verified": False,
            "issues": compat["issues"],
        }

    if not (ckpt_dir / "model.pt").exists() or not (ckpt_dir / "model_metadata.json").exists():
        return {"eval_verified": False, "issues": ["missing checkpoint files"]}

    try:
        _, scaler, metadata = load_cloudlstm_checkpoint(ckpt_dir, device="cpu")
    except Exception as exc:
        return {"eval_verified": False, "issues": [f"checkpoint load failed: {exc}"]}

    if not scaler.fitted_on_train_only_:
        issues.append("normalization not marked fitted_on_train_only")
    if not metadata.get("dataset_provenance"):
        issues.append("missing dataset_provenance")

    split_path = ckpt_dir / "split_manifest.json"
    if not split_path.exists():
        issues.append("missing split_manifest.json")
    else:
        sm = json.loads(split_path.read_text(encoding="utf-8"))
        if sm.get("disjoint_verified") is not True:
            issues.append("split_manifest disjoint_verified is not True")

    if eval_report is None:
        issues.append("missing held-out evaluation report")
    else:
        if not eval_report.get("beats_naive_persistence", False):
            issues.append("CloudLSTM macro_nmae_std did not beat or match naive_persistence")

    return {
        "eval_verified": len(issues) == 0,
        "issues": issues,
    }
