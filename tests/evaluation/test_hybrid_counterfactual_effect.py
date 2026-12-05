"""Offline unit tests for Option 1: Frozen Chronos-2 Y^(0) + Capacity Ratios + Mechanistic DB Gate + Residual Interface."""

from __future__ import annotations

import math

import numpy as np

from chronous.counterfactual_effect import (
    HybridCounterfactualPredictor,
    ZeroResidualEffectModel,
    build_intervention_transition_features,
    compute_mechanistic_delta,
    predict_frozen_chronos_no_action_baseline,
)
from chronous.schemas import PRED_LEN, QUANTILES, TARGETS


class _MockChronosY0Pipe:
    def predict(self, inputs, prediction_length=PRED_LEN):
        # Verify constant no-action covariates were passed
        inp = inputs[0]
        assert np.all(inp["future_covariates"]["replicas"] == inp["past_covariates"]["replicas"][-1])
        assert np.all(inp["future_covariates"]["cpu_limit"] == inp["past_covariates"]["cpu_limit"][-1])
        arr = np.zeros((len(TARGETS), len(QUANTILES), prediction_length), dtype="float32")
        arr[TARGETS.index("cpu"), :, :] = 80.0
        arr[TARGETS.index("mem"), :, :] = 50.0
        arr[TARGETS.index("latency_p50"), :, :] = 60.0
        arr[TARGETS.index("latency_p90"), :, :] = 100.0
        arr[TARGETS.index("error_rate"), :, :] = 0.0
        arr[TARGETS.index("rps"), :, :] = 10.0
        return [arr]


class _DummyLearnedResidual:
    def predict_residual(self, features):
        return {
            "cpu_quota_util_pct": -5.0,
            "mem_mb": 1.0,
            "latency_p50_ms": -10.0,
            "latency_p90_ms": -15.0,
            "error_rate_pct": 0.0,
            "request_rate_rps": 0.5,
        }


def test_capacity_ratio_and_db_bottleneck_features() -> None:
    pre = {
        "replicas": 1.0,
        "cpu_limit": 0.25,
        "mem_limit_mb": 256.0,
        "cpu_quota_util_pct": 85.0,
        "mem_mb": 64.0,
        "latency_p50_ms": 80.0,
        "latency_p90_ms": 140.0,
        "request_rate_rps": 10.0,
        "db_response_ms": 48.0,
    }
    act = {"replicas": 2.0, "cpu_limit": 0.5}
    feat = build_intervention_transition_features(pre, act)
    assert math.isclose(feat.replica_ratio, 2.0)
    assert math.isclose(feat.rel_replica_delta, 1.0)
    assert math.isclose(feat.per_replica_cpu_ratio, 2.0)
    assert math.isclose(feat.total_cpu_ratio, 4.0)  # (2*0.5)/(1*0.25)
    assert math.isclose(feat.db_latency_share_pre, 0.6)  # 48/80
    assert feat.effect_scope == "combined_intervention"


def test_mechanistic_delta_cpu_bound_vs_db_contention_gate() -> None:
    # 1. CPU-bound case (low DB share = 10%) -> replica scale-up 1 -> 2 halves CPU & cuts worker latency
    cpu_bound_pre = {
        "replicas": 1.0,
        "cpu_limit": 0.5,
        "mem_limit_mb": 256.0,
        "cpu_quota_util_pct": 80.0,
        "mem_mb": 50.0,
        "latency_p50_ms": 100.0,
        "latency_p90_ms": 150.0,
        "request_rate_rps": 12.0,
        "db_response_ms": 10.0,
    }
    f_cpu = build_intervention_transition_features(cpu_bound_pre, {"replicas": 2.0})
    m_cpu = compute_mechanistic_delta(f_cpu)
    assert m_cpu["db_contention_gated"] is False
    assert math.isclose(m_cpu["delta"]["cpu_quota_util_pct"], -40.0)
    assert m_cpu["delta"]["latency_p50_ms"] < -40.0  # 90ms worker * 0.5 = -45ms

    # 2. DB-bottlenecked case (DB share = 75% and/or pool 95%) -> gate activates & blocks hallucinated speedup
    db_bound_pre = dict(cpu_bound_pre, db_response_ms=75.0, db_conn_pool_util_pre=0.95)
    f_db = build_intervention_transition_features(db_bound_pre, {"replicas": 2.0})
    m_db = compute_mechanistic_delta(f_db)
    assert m_db["db_contention_gated"] is True
    assert abs(m_db["delta"]["latency_p50_ms"]) < 5.0  # attenuated by DB contention gate


def test_residual_defaults_to_zero_when_training_eligible_false() -> None:
    pre = {
        "replicas": 1.0,
        "cpu_limit": 0.5,
        "mem_limit_mb": 256.0,
        "cpu_quota_util_pct": 80.0,
        "mem_mb": 50.0,
        "latency_p50_ms": 60.0,
        "latency_p90_ms": 100.0,
        "request_rate_rps": 10.0,
        "db_response_ms": 12.0,
    }
    # Even if a learned residual model is supplied, training_eligible=False forces ZeroResidualEffectModel
    pred_blocked = HybridCounterfactualPredictor(
        chronos_pipe=_MockChronosY0Pipe(),
        residual_model=_DummyLearnedResidual(),
        training_eligible=False,
    )
    assert pred_blocked.residual_active is False
    assert isinstance(pred_blocked.residual_model, ZeroResidualEffectModel)

    hist = np.full((len(TARGETS), 4), 50.0, dtype="float32")
    past_cov = {
        "replicas": np.full(4, 1.0, dtype="float32"),
        "cpu_limit": np.full(4, 0.5, dtype="float32"),
        "mem_limit": np.full(4, 256.0, dtype="float32"),
        "fault_active": np.zeros(4, dtype="float32"),
    }
    res_blocked = pred_blocked.predict_counterfactual(
        pre_state=pre,
        action={"replicas": 2.0},
        target_history=hist,
        past_covariates=past_cov,
        prediction_length=8,
    )
    assert res_blocked["tau_residual"]["latency_p50_ms"] == 0.0

    # When training_eligible=True, pluggable residual is active and added to Y^(0) + Delta_Y_mech
    pred_active = HybridCounterfactualPredictor(
        chronos_pipe=_MockChronosY0Pipe(),
        residual_model=_DummyLearnedResidual(),
        training_eligible=True,
    )
    assert pred_active.residual_active is True
    res_active = pred_active.predict_counterfactual(
        pre_state=pre,
        action={"replicas": 2.0},
        target_history=hist,
        past_covariates=past_cov,
        prediction_length=8,
    )
    assert math.isclose(res_active["y1_predicted"]["cpu_quota_util_pct"], res_blocked["y1_predicted"]["cpu_quota_util_pct"] - 5.0)
