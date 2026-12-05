"""Observational training pipeline and versioned checkpoint management for CloudLSTM."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from causaltwin.cloudlstm.dataset import CloudLSTMDataset
from causaltwin.cloudlstm.model import CloudLSTMConfig, CloudLSTMWithAttention
from causaltwin.cloudlstm.normalization import (
    Log1pStandardScaler,
    ReversibleInstanceNorm,
    TrainOnlyRobustScaler,
    TrainOnlyStandardScaler,
    build_scaler,
)
from causaltwin.cloudlstm.schema import build_feature_schema
from causaltwin.cloudlstm.windows import EpisodeSeries, generate_episode_windows


@dataclass(frozen=True)
class CloudLSTMTrainConfig:
    context_length: int = 256
    prediction_horizon: int = 12
    stride: int = 12
    hidden_size: int = 64
    num_layers: int = 2
    attention_dim: int = 64
    dropout: float = 0.2
    bidirectional: bool = False
    batch_size: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 10
    patience: int = 3
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    normalization_mode: str = "standard"
    use_revin: bool = False
    predict_residual_from_last: bool = False
    loss_type: str = "huber"
    huber_delta: float = 1.0
    revin_min_std: float = 0.05
    revin_clip_normalized: float | None = 20.0
    exploding_grad_threshold: float = 100.0
    stop_on_exploding_grad: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def masked_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute MSE strictly over observed target entries (mask > 0.5)."""
    if preds.shape != targets.shape or preds.shape != mask.shape:
        raise ValueError(f"Shape mismatch: preds={preds.shape}, targets={targets.shape}, mask={mask.shape}")
    if not bool(torch.isfinite(preds).all()):
        raise FloatingPointError("Non-finite predictions encountered in loss calculation.")
    if not bool(torch.isfinite(targets).all()):
        raise FloatingPointError("Non-finite targets encountered in loss calculation.")
    valid = (mask > 0.5).float()
    denom = valid.sum()
    if float(denom.item()) <= 0.0:
        raise ValueError("Target mask has zero valid observations.")
    sq_err = ((preds - targets) ** 2) * valid
    loss = sq_err.sum() / denom
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Loss became NaN/Inf.")
    return loss


def masked_huber_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Compute numerically stable Huber loss strictly over observed target entries (mask > 0.5)."""
    if preds.shape != targets.shape or preds.shape != mask.shape:
        raise ValueError(f"Shape mismatch: preds={preds.shape}, targets={targets.shape}, mask={mask.shape}")
    if delta <= 0.0:
        raise ValueError(f"Huber delta must be strictly positive, got {delta}")
    if not bool(torch.isfinite(preds).all()):
        raise FloatingPointError("Non-finite predictions encountered in Huber loss calculation.")
    if not bool(torch.isfinite(targets).all()):
        raise FloatingPointError("Non-finite targets encountered in Huber loss calculation.")
    valid = (mask > 0.5).float()
    denom = valid.sum()
    if float(denom.item()) <= 0.0:
        raise ValueError("Target mask has zero valid observations.")
    elem_loss = torch.nn.functional.huber_loss(preds, targets, reduction="none", delta=delta) * valid
    loss = elem_loss.sum() / denom
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Huber loss became NaN/Inf.")
    return loss


def compute_masked_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_type: str = "huber",
    huber_delta: float = 1.0,
) -> torch.Tensor:
    if loss_type == "mse":
        return masked_mse_loss(preds, targets, mask)
    if loss_type == "huber":
        return masked_huber_loss(preds, targets, mask, delta=huber_delta)
    raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'huber' or 'mse'.")


def compute_per_feature_masked_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    feature_names: tuple[str, ...] | list[str],
    *,
    loss_type: str = "huber",
    huber_delta: float = 1.0,
) -> dict[str, float]:
    """Compute per-feature masked loss contribution to isolate unstable channels."""
    valid = (mask > 0.5).float()
    if loss_type == "mse":
        elem = ((preds - targets) ** 2) * valid
    elif loss_type == "huber":
        elem = torch.nn.functional.huber_loss(preds, targets, reduction="none", delta=huber_delta) * valid
    else:
        raise ValueError(f"Unsupported loss_type '{loss_type}'.")

    per_feature: dict[str, float] = {}
    for idx, name in enumerate(feature_names):
        denom = float(valid[..., idx].sum().item())
        if denom <= 0.0:
            per_feature[name] = float("nan")
        else:
            per_feature[name] = float(elem[..., idx].sum().item() / denom)
    return per_feature


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_cloudlstm_checkpoint(
    output_dir: str | Path,
    *,
    model: CloudLSTMWithAttention,
    scaler: TrainOnlyStandardScaler | TrainOnlyRobustScaler | Log1pStandardScaler,
    train_cfg: CloudLSTMTrainConfig,
    split_manifest: dict[str, Any],
    dataset_provenance: dict[str, Any],
    training_history: list[dict[str, Any]],
    best_val_loss: float,
    best_epoch: int,
    peak_vram_mb: float,
    numerical_audit: dict[str, Any] | None = None,
) -> Path:
    """Save versioned checkpoint without overwriting an existing checkpoint directory."""
    out_dir = Path(output_dir)
    if out_dir.exists() and (out_dir / "model.pt").exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint at {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = out_dir / "model.pt"
    torch.save(model.state_dict(), weights_path)
    ckpt_sha256 = _sha256_file(weights_path)

    schema = build_feature_schema(model.config.target_features, model.config.target_features)
    (out_dir / "config.json").write_text(json.dumps(model.config.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "feature_schema.json").write_text(
        json.dumps(
            {
                "input_features": list(schema.input_features),
                "target_features": list(schema.target_features),
                "units": schema.units,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "normalization.json").write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    (out_dir / "training_history.json").write_text(json.dumps(training_history, indent=2), encoding="utf-8")
    if numerical_audit is not None:
        (out_dir / "numerical_audit.json").write_text(json.dumps(numerical_audit, indent=2), encoding="utf-8")

    metadata = {
        "model_name": "CausalTwin-CloudLSTM-Attention",
        "role": "Y_hat(0) observational forecaster",
        "checkpoint_sha256": ckpt_sha256,
        "trainable_parameters": model.count_parameters(),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "peak_vram_mb": float(peak_vram_mb),
        "training_config": asdict(train_cfg),
        "dataset_provenance": dataset_provenance,
        "numerical_audit_passed": bool(numerical_audit.get("passed")) if numerical_audit else None,
        "eval_verified": False,
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_dir


def _load_scaler_from_dict(payload: dict[str, Any]) -> TrainOnlyStandardScaler | TrainOnlyRobustScaler | Log1pStandardScaler:
    mode = payload.get("mode", "standard")
    if mode == "robust":
        return TrainOnlyRobustScaler.from_dict(payload)
    if mode == "log1p_standard":
        return Log1pStandardScaler.from_dict(payload)
    return TrainOnlyStandardScaler.from_dict(payload)


FORBIDDEN_EXTERNAL_LSTM_IDENTIFIERS: tuple[str, ...] = (
    "datasynthis_ml_jobtask",
    "datasynthis",
    "tsla",
    "tesla",
    "stock_price",
)

FORBIDDEN_FINANCIAL_FEATURES: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "adj close",
        "adj_close",
        "volume",
        "tsla",
        "sma",
        "ema",
        "rsi",
        "macd",
    }
)


def validate_cloudlstm_checkpoint_compatibility(
    checkpoint_dir: str | Path,
    *,
    config_payload: dict[str, Any] | None = None,
    metadata_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reject incompatible external checkpoints such as the DataSynthis_ML_JobTask Tesla stock model.

    The external DataSynthis_ML_JobTask checkpoint expects:
      * 10 financial input features
      * 60 historical time steps
      * 1 scalar stock-price prediction
    It is incompatible with CausalTwin cloud telemetry forecasting (4 features:
    cpu, mem, latency_p50, latency_p90; multi-step horizon).
    """

    ckpt_dir = Path(checkpoint_dir)
    issues: list[str] = []
    path_lower = str(ckpt_dir).lower()
    if any(token in path_lower for token in FORBIDDEN_EXTERNAL_LSTM_IDENTIFIERS):
        issues.append(
            f"checkpoint path '{ckpt_dir}' references forbidden external stock-price model "
            "(DataSynthis_ML_JobTask / Tesla stock forecaster)"
        )

    if (ckpt_dir / "pytorch_model.bin").exists() and not (ckpt_dir / "model.pt").exists():
        issues.append(
            "external pytorch_model.bin artifact detected without CausalTwin CloudLSTM model.pt bundle"
        )

    cfg = config_payload
    if cfg is None and (ckpt_dir / "config.json").exists():
        try:
            cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            issues.append(f"unreadable config.json: {exc}")

    if isinstance(cfg, dict):
        in_dim = cfg.get("input_dim", cfg.get("input_size", cfg.get("n_features")))
        ctx_len = cfg.get("context_length", cfg.get("seq_length", cfg.get("sequence_length")))
        out_dim = cfg.get("output_dim", cfg.get("output_size"))
        horizon = cfg.get("prediction_horizon", cfg.get("horizon"))
        if in_dim == 10 and ctx_len == 60 and (out_dim == 1 or horizon == 1):
            issues.append(
                "incompatible external LSTM signature (input_dim=10, seq_length=60, scalar output=1) "
                "matches DataSynthis_ML_JobTask Tesla stock-price model"
            )
        if in_dim is not None and int(in_dim) != 4:
            issues.append(f"incompatible CloudLSTM input_dim={in_dim} (expected 4 cloud telemetry features)")
        if out_dim is not None and int(out_dim) != 4:
            issues.append(f"incompatible CloudLSTM output_dim={out_dim} (expected 4 cloud telemetry targets)")

        raw_feats = (
            cfg.get("input_features")
            or cfg.get("target_features")
            or cfg.get("features")
            or cfg.get("feature_columns")
            or []
        )
        if isinstance(raw_feats, (list, tuple)):
            fin_matches = [
                str(f) for f in raw_feats if str(f).strip().lower() in FORBIDDEN_FINANCIAL_FEATURES
            ]
            if fin_matches:
                issues.append(
                    f"financial stock-price features detected in checkpoint config: {fin_matches}"
                )

    meta = metadata_payload
    if meta is None and (ckpt_dir / "model_metadata.json").exists():
        try:
            meta = json.loads((ckpt_dir / "model_metadata.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = None
    if isinstance(meta, dict):
        meta_text = json.dumps(meta).lower()
        if any(token in meta_text for token in FORBIDDEN_EXTERNAL_LSTM_IDENTIFIERS):
            issues.append("metadata references incompatible external DataSynthis_ML_JobTask / TSLA stock model")

    return {
        "compatible": len(issues) == 0,
        "issues": issues,
    }


def load_cloudlstm_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str = "cpu",
) -> tuple[CloudLSTMWithAttention, Any, dict[str, Any]]:
    """Safely load CloudLSTM checkpoint with weights_only=True, compatibility checks, and strict state_dict matching."""
    ckpt_dir = Path(checkpoint_dir)
    compat = validate_cloudlstm_checkpoint_compatibility(ckpt_dir)
    if not compat["compatible"]:
        raise ValueError(
            "Incompatible LSTM checkpoint rejected: " + "; ".join(compat["issues"])
        )
    cfg = CloudLSTMConfig.from_dict(json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8")))
    scaler = _load_scaler_from_dict(
        json.loads((ckpt_dir / "normalization.json").read_text(encoding="utf-8"))
    )
    metadata = json.loads((ckpt_dir / "model_metadata.json").read_text(encoding="utf-8"))

    expected_sha = metadata.get("checkpoint_sha256")
    actual_sha = _sha256_file(ckpt_dir / "model.pt")
    if expected_sha and expected_sha != actual_sha:
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    target_device = resolve_device(device)
    model = CloudLSTMWithAttention(cfg)
    state_dict = torch.load(ckpt_dir / "model.pt", map_location=target_device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(target_device)
    model.eval()
    return model, scaler, metadata


def train_cloudlstm(
    train_episodes: list[EpisodeSeries],
    val_episodes: list[EpisodeSeries],
    *,
    train_cfg: CloudLSTMTrainConfig,
    output_dir: str | Path,
    split_manifest: dict[str, Any],
    dataset_provenance: dict[str, Any],
) -> dict[str, Any]:
    """Train CloudLSTM-Attention on observational training episodes and validate on held-out val episodes."""
    from causaltwin.cloudlstm.validation import run_pipeline_numerical_audit

    if not train_episodes or not val_episodes:
        raise ValueError("Both train_episodes and val_episodes must be non-empty.")

    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)

    x_tr_raw, y_tr_raw, xm_tr, ym_tr, _ = generate_episode_windows(
        train_episodes,
        context_length=train_cfg.context_length,
        prediction_horizon=train_cfg.prediction_horizon,
        stride=train_cfg.stride,
    )
    x_va_raw, y_va_raw, xm_va, ym_va, _ = generate_episode_windows(
        val_episodes,
        context_length=train_cfg.context_length,
        prediction_horizon=train_cfg.prediction_horizon,
        stride=train_cfg.stride,
    )
    if len(x_tr_raw) == 0 or len(x_va_raw) == 0:
        raise ValueError(f"Insufficient windows generated: train={len(x_tr_raw)}, val={len(x_va_raw)}")

    features = train_episodes[0].feature_names
    # Fit normalization strictly on training windows
    scaler = build_scaler(train_cfg.normalization_mode, feature_names=features).fit(x_tr_raw, xm_tr)
    x_tr = scaler.transform(x_tr_raw, xm_tr)
    y_tr = scaler.transform(y_tr_raw, ym_tr)
    x_va = scaler.transform(x_va_raw, xm_va)
    y_va = scaler.transform(y_va_raw, ym_va)

    revin: ReversibleInstanceNorm | None = None
    va_m: np.ndarray | None = None
    va_s: np.ndarray | None = None
    if train_cfg.use_revin:
        revin = ReversibleInstanceNorm(
            min_std=train_cfg.revin_min_std,
            clip_normalized=train_cfg.revin_clip_normalized,
        )
        x_tr, tr_m, tr_s = revin.normalize_context(x_tr, xm_tr)
        y_tr = revin.normalize_targets(y_tr, tr_m, tr_s, ym_tr)
        x_va, va_m, va_s = revin.normalize_context(x_va, xm_va)
        y_va = revin.normalize_targets(y_va, va_m, va_s, ym_va)

    tr_loader = DataLoader(CloudLSTMDataset(x_tr, y_tr, xm_tr, ym_tr), batch_size=train_cfg.batch_size, shuffle=True)
    va_loader = DataLoader(CloudLSTMDataset(x_va, y_va, xm_va, ym_va), batch_size=train_cfg.batch_size, shuffle=False)

    model_cfg = CloudLSTMConfig(
        input_dim=len(features),
        output_dim=len(features),
        target_features=features,
        context_length=train_cfg.context_length,
        prediction_horizon=train_cfg.prediction_horizon,
        hidden_size=train_cfg.hidden_size,
        num_layers=train_cfg.num_layers,
        attention_dim=train_cfg.attention_dim,
        dropout=train_cfg.dropout,
        bidirectional=train_cfg.bidirectional,
        predict_residual_from_last=train_cfg.predict_residual_from_last,
    )
    model = CloudLSTMWithAttention(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    best_train_loss_per_feature: dict[str, float] = {}
    best_val_loss_per_feature: dict[str, float] = {}

    for epoch in range(1, train_cfg.max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_losses: list[float] = []
        grad_norms: list[float] = []
        tr_feat_accum: dict[str, list[float]] = {f: [] for f in features}

        for xb, yb, xmb, ymb in tr_loader:
            xb, yb, xmb, ymb = xb.to(device), yb.to(device), xmb.to(device), ymb.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb, x_mask=xmb)
            loss = compute_masked_loss(
                preds,
                yb,
                ymb,
                loss_type=train_cfg.loss_type,
                huber_delta=train_cfg.huber_delta,
            )
            loss.backward()
            total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item())
            if not np.isfinite(total_norm):
                raise FloatingPointError("Non-finite gradient norm detected.")
            if train_cfg.stop_on_exploding_grad and total_norm > train_cfg.exploding_grad_threshold:
                raise FloatingPointError(
                    f"Exploding gradient norm {total_norm:.4f} exceeded threshold "
                    f"{train_cfg.exploding_grad_threshold:.4f} at epoch {epoch}."
                )
            optimizer.step()
            tr_losses.append(float(loss.item()))
            grad_norms.append(total_norm)
            batch_feat = compute_per_feature_masked_loss(
                preds.detach(),
                yb,
                ymb,
                features,
                loss_type=train_cfg.loss_type,
                huber_delta=train_cfg.huber_delta,
            )
            for f_name, f_val in batch_feat.items():
                if np.isfinite(f_val):
                    tr_feat_accum[f_name].append(f_val)

        model.eval()
        va_losses: list[float] = []
        val_pred_stds: list[float] = []
        va_feat_accum: dict[str, list[float]] = {f: [] for f in features}
        with torch.no_grad():
            for xb, yb, xmb, ymb in va_loader:
                xb, yb, xmb, ymb = xb.to(device), yb.to(device), xmb.to(device), ymb.to(device)
                preds = model(xb, x_mask=xmb)
                v_loss = compute_masked_loss(
                    preds,
                    yb,
                    ymb,
                    loss_type=train_cfg.loss_type,
                    huber_delta=train_cfg.huber_delta,
                )
                va_losses.append(float(v_loss.item()))
                val_pred_stds.append(float(preds.std().item()))
                batch_vfeat = compute_per_feature_masked_loss(
                    preds,
                    yb,
                    ymb,
                    features,
                    loss_type=train_cfg.loss_type,
                    huber_delta=train_cfg.huber_delta,
                )
                for f_name, f_val in batch_vfeat.items():
                    if np.isfinite(f_val):
                        va_feat_accum[f_name].append(f_val)

        mean_tr = float(np.mean(tr_losses))
        mean_va = float(np.mean(va_losses))
        mean_gn = float(np.mean(grad_norms))
        max_gn = float(np.max(grad_norms))
        mean_pstd = float(np.mean(val_pred_stds))
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step(mean_va)

        tr_loss_pf = {
            f: round(float(np.mean(vals)), 6) if vals else float("nan")
            for f, vals in tr_feat_accum.items()
        }
        va_loss_pf = {
            f: round(float(np.mean(vals)), 6) if vals else float("nan")
            for f, vals in va_feat_accum.items()
        }
        finite_va_pf = {f: v for f, v in va_loss_pf.items() if np.isfinite(v)}
        dominant_feature = max(finite_va_pf, key=finite_va_pf.get) if finite_va_pf else None

        history.append(
            {
                "epoch": epoch,
                "loss_type": train_cfg.loss_type,
                "train_loss": round(mean_tr, 6),
                "val_loss": round(mean_va, 6),
                "train_loss_per_feature": tr_loss_pf,
                "val_loss_per_feature": va_loss_pf,
                "dominant_loss_feature": dominant_feature,
                "grad_norm_mean": round(mean_gn, 6),
                "grad_norm_max": round(max_gn, 6),
                "val_pred_std": round(mean_pstd, 6),
                "lr": lr_now,
                "duration_s": round(time.perf_counter() - t0, 3),
                "vanishing_grad_flag": mean_gn < 1e-7,
                "exploding_grad_flag": max_gn > train_cfg.exploding_grad_threshold,
                "constant_pred_flag": mean_pstd < 1e-6,
            }
        )

        if mean_va < best_val_loss:
            best_val_loss = mean_va
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_train_loss_per_feature = tr_loss_pf
            best_val_loss_per_feature = va_loss_pf
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= train_cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Produce validation predictions in physical units for the 7-stage numerical audit report
    model.eval()
    va_pred_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _, xmb, _ in va_loader:
            xb, xmb = xb.to(device), xmb.to(device)
            va_pred_chunks.append(model(xb, x_mask=xmb).detach().cpu().numpy())
    va_preds_norm = np.concatenate(va_pred_chunks, axis=0)
    if revin is not None and va_m is not None and va_s is not None:
        va_preds_scaled = revin.denormalize_horizon(va_preds_norm, va_m, va_s)
    else:
        va_preds_scaled = va_preds_norm
    va_preds_raw = scaler.inverse_transform(va_preds_scaled)

    numerical_audit = run_pipeline_numerical_audit(
        x_raw=x_va_raw,
        x_mask=xm_va,
        y_raw=y_va_raw,
        y_mask=ym_va,
        scaler=scaler,
        feature_names=features,
        expected_horizon=train_cfg.prediction_horizon,
        expected_features=features,
        revin=revin,
        predictions_raw=va_preds_raw,
        train_loss_per_feature=best_train_loss_per_feature,
        validation_loss_per_feature=best_val_loss_per_feature,
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    saved_dir = save_cloudlstm_checkpoint(
        output_dir,
        model=model,
        scaler=scaler,
        train_cfg=train_cfg,
        split_manifest=split_manifest,
        dataset_provenance=dataset_provenance,
        training_history=history,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        peak_vram_mb=peak_vram_mb,
        numerical_audit=numerical_audit,
    )
    return {
        "checkpoint_dir": str(saved_dir),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "train_windows": int(len(x_tr_raw)),
        "val_windows": int(len(x_va_raw)),
        "peak_vram_mb": peak_vram_mb,
        "device": str(device),
        "history": history,
        "train_loss_per_feature": best_train_loss_per_feature,
        "validation_loss_per_feature": best_val_loss_per_feature,
        "numerical_audit": numerical_audit,
    }
