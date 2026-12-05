"""Regression tests for Problem 1 normalization experiments (RobustScaler, Log1p+Standard, RevIN) and validators."""

from __future__ import annotations

import numpy as np
import pytest

from causaltwin.cloudlstm.normalization import (
    Log1pStandardScaler,
    ReversibleInstanceNorm,
    TrainOnlyRobustScaler,
    TrainOnlyStandardScaler,
    build_scaler,
)
from causaltwin.cloudlstm.schema import RCAEVAL_TARGET_FEATURES
from causaltwin.cloudlstm.validation import (
    validate_inverse_transform_roundtrip,
    validate_latency_values,
    validate_log1p_feature_selection,
    validate_normalization_stats,
    validate_revin_causality,
)


def _sample_telemetry() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    # (4, 16, 4): cpu, mem, latency_p50, latency_p90 (heavy-tailed latency)
    cpu = rng.uniform(1.0, 25.0, size=(4, 16, 1))
    mem = rng.uniform(20.0, 80.0, size=(4, 16, 1))
    lat50 = rng.lognormal(mean=2.0, sigma=1.2, size=(4, 16, 1))
    lat90 = lat50 * rng.uniform(1.5, 3.0, size=(4, 16, 1))
    x = np.concatenate([cpu, mem, lat50, lat90], axis=-1).astype(np.float32)
    mask = np.ones_like(x, dtype=np.float32)
    return x, mask


def test_experiment_a_robust_scaler_fit_constant_and_roundtrip():
    x, mask = _sample_telemetry()
    # Make cpu constant to verify near-constant IQR fallback
    x[:, :, 0] = 5.0
    scaler = build_scaler("robust").fit(x, mask)
    assert isinstance(scaler, TrainOnlyRobustScaler)
    assert scaler.iqr_[0] == 1.0
    validate_normalization_stats(scaler, RCAEVAL_TARGET_FEATURES)
    max_err = validate_inverse_transform_roundtrip(scaler, x, mask=mask, atol=1e-3)
    assert max_err < 1e-3

    reloaded = TrainOnlyRobustScaler.from_dict(scaler.to_dict())
    np.testing.assert_allclose(reloaded.median_, scaler.median_)
    np.testing.assert_allclose(reloaded.iqr_, scaler.iqr_)


def test_experiment_b_log1p_standard_scaler_latency_only_and_guards():
    x, mask = _sample_telemetry()
    validate_log1p_feature_selection(("latency_p50", "latency_p90"), RCAEVAL_TARGET_FEATURES)
    with pytest.raises(ValueError, match="CPU/memory"):
        validate_log1p_feature_selection(("cpu", "latency_p50"), RCAEVAL_TARGET_FEATURES)

    scaler = build_scaler("log1p_standard", feature_names=RCAEVAL_TARGET_FEATURES).fit(x, mask)
    assert isinstance(scaler, Log1pStandardScaler)
    assert scaler.log_indices == (2, 3)  # ONLY latency_p50 and latency_p90
    validate_normalization_stats(scaler, RCAEVAL_TARGET_FEATURES)
    max_err = validate_inverse_transform_roundtrip(scaler, x, mask=mask, atol=1e-3)
    assert max_err < 1e-3

    # Heavy-tail compression: extreme 1500 ms spike stays much better bounded than StandardScaler
    std_scaler = TrainOnlyStandardScaler().fit(x, mask)
    spike = np.array([[[5.0, 40.0, 1500.0, 2300.0]]], dtype=np.float32)
    z_std = std_scaler.transform(spike)[0, 0, 2]
    z_log = scaler.transform(spike)[0, 0, 2]
    assert abs(z_log) < abs(z_std)

    # Reject negative latency values
    neg = x.copy()
    neg[0, 0, 2] = -0.5
    with pytest.raises(ValueError, match="Negative"):
        scaler.transform(neg)
    with pytest.raises(ValueError, match="Negative latency"):
        validate_latency_values(neg, RCAEVAL_TARGET_FEATURES)

    # Overflow protection on inverse_transform
    huge_scaled = np.zeros((1, 1, 4), dtype=np.float32)
    huge_scaled[0, 0, 2] = 100.0
    with pytest.raises(FloatingPointError, match="max_log_bound"):
        scaler.inverse_transform(huge_scaled)

    reloaded = Log1pStandardScaler.from_dict(scaler.to_dict())
    np.testing.assert_allclose(reloaded.mean_, scaler.mean_)
    np.testing.assert_allclose(reloaded.orig_std_, scaler.orig_std_)


def test_experiment_c_revin_context_only_zero_variance_and_causality():
    x, mask = _sample_telemetry()
    # Constant channel in sample 0 to verify eps clamping
    x[0, :, 1] = 42.0
    revin = ReversibleInstanceNorm(eps=1e-5)

    res = validate_revin_causality(revin, x, mask)
    assert res["passed"] is True

    x_norm, ctx_mean, ctx_std = revin.normalize_context(x, mask)
    assert x_norm.shape == x.shape
    assert ctx_mean.shape == (4, 1, 4)
    assert ctx_std.shape == (4, 1, 4)
    assert np.isclose(ctx_std[0, 0, 1], 1e-5)

    y_fut = x[:, -4:, :].copy()
    y_norm = revin.normalize_targets(y_fut, ctx_mean, ctx_std)
    y_restored = revin.denormalize_horizon(y_norm, ctx_mean, ctx_std)
    np.testing.assert_allclose(y_restored, y_fut, atol=1e-4)


def test_validators_reject_unfitted_and_invalid_stats():
    unfitted = TrainOnlyRobustScaler()
    with pytest.raises(ValueError, match="fitted_on_train_only_"):
        validate_normalization_stats(unfitted, RCAEVAL_TARGET_FEATURES)

    bad_scaler = TrainOnlyStandardScaler()
    bad_scaler.fitted_on_train_only_ = True
    bad_scaler.mean_ = np.array([1.0, 2.0, float("nan"), 4.0])
    bad_scaler.std_ = np.array([1.0, 1.0, 1.0, 1.0])
    bad_scaler.iqr_ = np.array([1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="non-finite"):
        validate_normalization_stats(bad_scaler, RCAEVAL_TARGET_FEATURES)
