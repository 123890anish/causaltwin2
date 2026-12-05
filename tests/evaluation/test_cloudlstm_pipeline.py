"""Offline unit and integration tests for the CausalTwin-CloudLSTM-Attention pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from causaltwin.cloudlstm.evaluate import (
    compute_per_metric_evaluation,
    evaluate_cloudlstm_checkpoint,
    naive_persistence_forecast,
    predict_cloudlstm_windows,
    verify_cloudlstm_checkpoint,
)
from causaltwin.cloudlstm.model import CloudLSTMConfig, CloudLSTMWithAttention
from causaltwin.cloudlstm.normalization import TrainOnlyStandardScaler
from causaltwin.cloudlstm.preprocessing import handle_missing_values, validate_timestamps_and_sampling
from causaltwin.cloudlstm.schema import RCAEVAL_TARGET_FEATURES, build_feature_schema, check_missing_feature_leakage
from causaltwin.cloudlstm.splitting import split_episodes_disjoint
from causaltwin.cloudlstm.train import (
    CloudLSTMTrainConfig,
    load_cloudlstm_checkpoint,
    masked_mse_loss,
    train_cloudlstm,
)
from causaltwin.cloudlstm.windows import EpisodeSeries, generate_episode_windows
from chronous.counterfactual_effect import CloudLSTMObservationalProvider, HybridCounterfactualPredictor


def _make_synthetic_episodes(n_episodes: int = 4, length: int = 300) -> list[EpisodeSeries]:
    rng = np.random.default_rng(42)
    eps: list[EpisodeSeries] = []
    for i in range(n_episodes):
        t = np.linspace(0, 6 * np.pi, length)
        vals = np.stack(
            [
                40.0 + 10.0 * np.sin(t + i) + rng.normal(0, 0.5, length),
                200.0 + 20.0 * np.cos(t + i) + rng.normal(0, 1.0, length),
                50.0 + 15.0 * np.sin(0.5 * t + i) + rng.normal(0, 0.5, length),
                90.0 + 25.0 * np.sin(0.5 * t + i) + rng.normal(0, 0.5, length),
            ],
            axis=1,
        ).astype(np.float32)
        mask = np.ones_like(vals, dtype=np.float32)
        ts = [f"2026-01-01T00:{idx // 60:02d}:{idx % 60:02d}Z" for idx in range(length)]
        eps.append(
            EpisodeSeries(
                episode_id=f"syn_ep_{i}",
                service_id=f"svc_{i % 2}",
                timestamps=ts,
                values=vals,
                obs_mask=mask,
                feature_names=RCAEVAL_TARGET_FEATURES,
            )
        )
    return eps


def test_01_dataset_schema_inspection_and_leakage_rejection():
    schema = build_feature_schema(RCAEVAL_TARGET_FEATURES, RCAEVAL_TARGET_FEATURES)
    assert schema.units == {"cpu": "%", "mem": "MB", "latency_p50": "ms", "latency_p90": "ms"}
    with pytest.raises(ValueError, match="Leakage-prone"):
        check_missing_feature_leakage(["cpu", "inject_time", "root_cause_label"])
    with pytest.raises(ValueError, match="Unknown telemetry"):
        build_feature_schema(["cpu", "Close"])


def test_02_03_04_25_episode_splitting_disjoint_family_leakage_and_insufficient_groups():
    rows = []
    for fam_idx in range(6):
        for step in range(5):
            rows.append(
                {
                    "episode_id": f"ep_{fam_idx}_{step // 5}",
                    "scenario_family": f"fam_{fam_idx}",
                    "cpu": float(step + fam_idx),
                }
            )
    df = pd.DataFrame(rows)
    tr, va, te, manifest = split_episodes_disjoint(
        df, group_col="episode_id", family_col="scenario_family", val_size=0.2, test_size=0.2, seed=42
    )
    assert manifest["disjoint_verified"] is True
    assert not (set(tr["scenario_family"]) & set(va["scenario_family"]))
    assert not (set(tr["scenario_family"]) & set(te["scenario_family"]))
    assert not (set(va["scenario_family"]) & set(te["scenario_family"]))

    # Insufficient groups (< 3) must fail closed
    df_small = df[df["scenario_family"].isin(["fam_0", "fam_1"])].copy()
    with pytest.raises(ValueError, match="Insufficient independent groups"):
        split_episodes_disjoint(df_small, group_col="episode_id", family_col="scenario_family")


def test_05_21_training_only_normalization_and_inverse_scaling():
    x_tr = np.array([[[10.0, 100.0], [20.0, 200.0]]], dtype=np.float32)
    mask = np.ones_like(x_tr)
    scaler = TrainOnlyStandardScaler().fit(x_tr, mask)
    assert scaler.fitted_on_train_only_ is True
    scaled = scaler.transform(x_tr, mask)
    restored = scaler.inverse_transform(scaled)
    np.testing.assert_allclose(restored, x_tr, atol=1e-5)


def test_06_07_timestamp_validation_and_sampling_gaps():
    df = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:01Z",
                "2026-01-01T00:00:15Z",  # 14s gap > 5s
            ],
            "cpu": [10.0, 12.0, 15.0],
        }
    )
    report = validate_timestamps_and_sampling(df, max_gap_s=5.0)
    assert report["is_monotonic_increasing"] is True
    assert report["gap_count"] == 1
    assert report["max_gap_s"] == 14.0

    with pytest.raises(ValueError, match="unparseable"):
        validate_timestamps_and_sampling(pd.DataFrame({"timestamp": ["not-a-time"], "cpu": [1.0]}))


def test_08_missing_value_handling_rejects_all_missing_episode():
    arr = np.array([[10.0, float("nan")], [12.0, 5.0]], dtype=np.float32)
    cleaned, mask, stats = handle_missing_values(arr, allow_within_window_ffill=0)
    assert mask[0, 1] == 0.0 and cleaned[0, 1] == 0.0
    assert stats["masked_missing_count"] == 1

    with pytest.raises(ValueError, match="entire missing episode"):
        handle_missing_values(np.full((4, 2), float("nan"), dtype=np.float32))


def test_09_window_boundary_correctness():
    eps = _make_synthetic_episodes(n_episodes=2, length=280)
    x, y, xm, ym, meta = generate_episode_windows(eps, context_length=256, prediction_horizon=12, stride=12)
    assert len(x) >= 2
    assert x.shape[1:] == (256, 4)
    assert y.shape[1:] == (12, 4)
    # Every window belongs to a single episode_id
    assert len({m["episode_id"] for m in meta}) == 2


def test_10_11_12_13_14_15_16_model_forward_attention_gradients_loss_and_nan_rejection():
    cfg = CloudLSTMConfig(input_dim=4, output_dim=4, target_features=RCAEVAL_TARGET_FEATURES, context_length=32, prediction_horizon=6, hidden_size=16, num_layers=2)
    model = CloudLSTMWithAttention(cfg)
    x = torch.randn(2, 32, 4)
    xm = torch.ones(2, 32, 4)
    preds, attn = model.forward_with_attention(x, x_mask=xm)
    assert preds.shape == (2, 6, 4)
    assert attn.shape == (2, 32)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2), atol=1e-5)

    targets = torch.randn(2, 6, 4)
    ym = torch.ones(2, 6, 4)
    loss = masked_mse_loss(preds, targets, ym)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.parameters())

    bad_preds = preds.detach().clone()
    bad_preds[0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="Non-finite"):
        masked_mse_loss(bad_preds, targets, ym)


def test_17_18_19_20_22_23_24_train_checkpoint_overwrite_inference_eval_and_integration(tmp_path):
    eps = _make_synthetic_episodes(n_episodes=6, length=280)
    tr_eps, va_eps, te_eps = eps[:3], eps[3:5], eps[5:]
    ckpt_dir = tmp_path / "causaltwin_cloudlstm_syn_v1"

    train_cfg = CloudLSTMTrainConfig(
        context_length=256,
        prediction_horizon=12,
        stride=12,
        hidden_size=16,
        num_layers=2,
        attention_dim=16,
        batch_size=2,
        max_epochs=2,
        patience=2,
        device="cpu",
    )
    train_cloudlstm(
        tr_eps,
        va_eps,
        train_cfg=train_cfg,
        output_dir=ckpt_dir,
        split_manifest={"disjoint_verified": True, "train_groups": ["syn_ep_0", "syn_ep_1", "syn_ep_2"]},
        dataset_provenance={"dataset": "synthetic_unit_test"},
    )

    # Overwrite protection
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train_cloudlstm(
            tr_eps,
            va_eps,
            train_cfg=train_cfg,
            output_dir=ckpt_dir,
            split_manifest={"disjoint_verified": True},
            dataset_provenance={"dataset": "synthetic_unit_test"},
        )

    # Safe load + CPU inference
    model, scaler, _meta = load_cloudlstm_checkpoint(ckpt_dir, device="cpu")
    x_te, y_te, xm_te, ym_te, _ = generate_episode_windows(te_eps, context_length=256, prediction_horizon=12, stride=12)
    preds_cpu, _ = predict_cloudlstm_windows(model, scaler, x_te, xm_te, device="cpu")
    assert preds_cpu.shape == y_te.shape
    assert np.isfinite(preds_cpu).all()

    # GPU inference when CUDA is available
    if torch.cuda.is_available():
        preds_gpu, _ = predict_cloudlstm_windows(model, scaler, x_te, xm_te, device="cuda")
        assert preds_gpu.shape == y_te.shape
        assert np.isfinite(preds_gpu).all()

    # Naive persistence & evaluation gate
    naive = naive_persistence_forecast(x_te, xm_te, horizon=12)
    assert naive.shape == y_te.shape
    eval_rep = evaluate_cloudlstm_checkpoint(ckpt_dir, te_eps, device="cpu")
    assert "cloudlstm" in eval_rep["models"] and "naive_persistence" in eval_rep["models"]
    gate = verify_cloudlstm_checkpoint(ckpt_dir, eval_report=eval_rep)
    assert isinstance(gate["eval_verified"], bool)

    # Counterfactual Y_hat(0) integration & training_eligible=False enforcement
    provider = CloudLSTMObservationalProvider(str(ckpt_dir), device="cpu")
    predictor = HybridCounterfactualPredictor(
        cloudlstm_provider=provider,
        y0_provider="cloudlstm",
        training_eligible=False,
    )
    out = predictor.predict_counterfactual(
        pre_state={
            "replicas": 2,
            "cpu_limit": 1.0,
            "mem_limit": 512.0,
            "cpu_quota_util_pct": 50.0,
            "mem_mb": 200.0,
            "latency_p50_ms": 45.0,
            "latency_p90_ms": 85.0,
            "error_rate_pct": 0.2,
            "request_rate_rps": 120.0,
        },
        action={"replicas": 4, "cpu_limit": 1.0, "mem_limit": 512.0},
        cloudlstm_context=x_te[0],
        cloudlstm_mask=xm_te[0],
        prediction_length=12,
    )
    assert out["residual_active"] is False
    assert all(v == 0.0 for v in out["tau_residual"].values())
    assert set(out["y0_baseline"].keys()) >= {"cpu_quota_util_pct", "mem_mb", "latency_p50_ms", "latency_p90_ms"}
