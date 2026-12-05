"""Offline unit and regression tests for Steps 1–10: Hybrid Counterfactual Residual Treatment-Effect Model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chronous.counterfactual_dataset import (
    InterventionPairObservation,
    audit_intervention_pair_coverage,
    build_counterfactual_intervention_pair_dataset,
    estimate_statistical_power_sample_size,
)
from chronous.counterfactual_effect import (
    HybridCounterfactualPredictor,
    ZeroResidualEffectModel,
    build_intervention_transition_features,
    compute_mechanistic_delta,
    evaluate_mechanistic_prediction_errors,
    predict_frozen_chronos_no_action_baseline,
    train_verified_residual_model,
    validate_and_calibrate_memory_mechanistic_estimate,
    verify_residual_checkpoint,
)
from chronous.counterfactual_targets import (
    compute_actual_intervention_effect,
    compute_residual_training_targets,
    verify_residual_target_calculation,
)
from chronous.counterfactual_validation import (
    check_pre_intervention_parallel_trends,
    validate_intervention_pair,
    validate_intervention_pair_dataset,
)
from chronous.evaluate_counterfactual_residual import (
    evaluate_counterfactual_residual_models,
    validate_grouped_pair_splits,
)
from chronous.schemas import PRED_LEN, QUANTILES, TARGETS


class _MockChronosY0Pipe:
    def predict(self, inputs, prediction_length=PRED_LEN):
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


def _make_valid_pair(
    pair_id: str,
    *,
    intervention_type: str = "replica_scaling",
    replicas_post: float = 2.0,
    cpu_post: float = 0.5,
    residual_offset: float = -6.0,
    include_error_rate: bool = False,
) -> dict[str, Any]:
    pre_state: dict[str, float | None] = {
        "replicas": 1.0,
        "cpu_limit": 0.5,
        "mem_limit_mb": 256.0,
        "cpu_quota_util_pct": 80.0,
        "mem_mb": 64.0,
        "latency_p50_ms": 60.0,
        "latency_p90_ms": 110.0,
        "error_rate_pct": 0.5 if include_error_rate else None,
        "request_rate_rps": 100.0,
        "db_response_ms": 6.0,
    }
    action = {"replicas": replicas_post, "cpu_limit": cpu_post, "mem_limit_mb": 256.0}
    feats = build_intervention_transition_features(pre_state, action)
    mech = compute_mechanistic_delta(feats)["delta"]

    ctrl_pre = dict(pre_state)
    ctrl_post = dict(pre_state)
    treat_post: dict[str, float | None] = {
        "cpu_quota_util_pct": float(pre_state["cpu_quota_util_pct"]) + float(mech["cpu_quota_util_pct"]) + residual_offset,
        "mem_mb": 78.0,
        "latency_p50_ms": float(pre_state["latency_p50_ms"]) + float(mech["latency_p50_ms"]) + residual_offset,
        "latency_p90_ms": float(pre_state["latency_p90_ms"]) + float(mech["latency_p90_ms"]) + residual_offset,
        "error_rate_pct": 0.4 if include_error_rate else None,
        "request_rate_rps": float(pre_state["request_rate_rps"]) + float(mech["request_rate_rps"]) + 2.0,
    }
    return {
        "pair_id": pair_id,
        "treatment_episode_id": f"{pair_id}_treat",
        "control_episode_id": f"{pair_id}_ctrl",
        "intervention_type": intervention_type,
        "pre_state": pre_state,
        "treatment_action": action,
        "treatment_post": treat_post,
        "control_pre": ctrl_pre,
        "control_post": ctrl_post,
        "sampling_interval": 3.0,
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
    assert math.isclose(feat.total_cpu_ratio, 4.0)
    assert math.isclose(feat.db_latency_share_pre, 0.6)
    assert feat.effect_scope == "combined_intervention"


def test_mechanistic_delta_cpu_bound_vs_db_contention_gate() -> None:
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
    assert m_cpu["delta"]["latency_p50_ms"] < -40.0
    assert m_cpu["effect_epistemic_status"]["cpu_quota_util_pct"] == "assumed"
    assert m_cpu["effect_epistemic_status"]["mem_mb"] == "unavailable"
    assert m_cpu["effect_epistemic_status"]["error_rate_pct"] == "unavailable"

    db_bound_pre = dict(cpu_bound_pre, db_response_ms=75.0, db_conn_pool_util_pre=0.95)
    f_db = build_intervention_transition_features(db_bound_pre, {"replicas": 2.0})
    m_db = compute_mechanistic_delta(f_db)
    assert m_db["db_contention_gated"] is True
    assert abs(m_db["delta"]["latency_p50_ms"]) < 5.0


def test_residual_defaults_to_zero_when_training_eligible_false_and_blocks_manual_override() -> None:
    """Retained test verifying ZeroResidualEffectModel fallback and blocking unverified manual overrides."""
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
    assert res_blocked["residual_active"] is False
    assert res_blocked["tau_residual"]["latency_p50_ms"] == 0.0

    # Step 1 & Step 9: A manually supplied residual model cannot bypass evidence validation
    # even if the caller passes training_eligible=True without a verified checkpoint artifact.
    pred_manual_bypass = HybridCounterfactualPredictor(
        chronos_pipe=_MockChronosY0Pipe(),
        residual_model=_DummyLearnedResidual(),
        training_eligible=True,
    )
    assert pred_manual_bypass.residual_active is False
    assert isinstance(pred_manual_bypass.residual_model, ZeroResidualEffectModel)
    assert pred_manual_bypass.residual_activation_status == "disabled_unverified_manual_residual_model"


def test_zero_valid_intervention_pairs_disables_residual(tmp_path: Path) -> None:
    """Test case 1: Zero valid intervention pairs -> Residual disabled."""
    ds = build_counterfactual_intervention_pair_dataset([])
    assert ds["training_eligible"] is False
    assert ds["valid_pair_count"] == 0

    with pytest.raises(ValueError, match="zero intervention pairs"):
        train_verified_residual_model([], output_dir=tmp_path / "empty_ckpt", training_eligible=True)

    predictor = HybridCounterfactualPredictor(residual_checkpoint_dir=tmp_path / "empty_ckpt", training_eligible=True)
    assert predictor.residual_active is False


def test_two_independent_pairs_in_category_disables_residual(tmp_path: Path) -> None:
    """Test case 2: Two independent pairs in a category -> Residual disabled."""
    pairs = [
        _make_valid_pair("pair_rep_1", intervention_type="replica_scaling"),
        _make_valid_pair("pair_rep_2", intervention_type="replica_scaling"),
    ]
    ds = build_counterfactual_intervention_pair_dataset(pairs, min_pairs_per_category=3)
    assert ds["training_eligible"] is False
    assert ds["coverage"]["per_category_status"]["replica_scaling"]["eligible"] is False
    assert ds["coverage"]["per_category_status"]["replica_scaling"]["shortfall"] == 1

    with pytest.raises(ValueError, match="Insufficient"):
        train_verified_residual_model(
            pairs,
            output_dir=tmp_path / "two_pairs_ckpt",
            training_eligible=True,
            min_episodes=2,
            min_pairs_per_category=3,
        )


def test_three_pairs_but_invalid_measurements_disables_residual(tmp_path: Path) -> None:
    """Test case 3: Three pairs but invalid measurements -> Residual disabled."""
    p1 = _make_valid_pair("pair_1")
    p2 = _make_valid_pair("pair_2")
    p3 = _make_valid_pair("pair_3")
    # Corrupt p3 with invalid/missing latency and negative memory
    p3["treatment_post"]["latency_p90_ms"] = float("nan")
    p3["pre_state"]["mem_mb"] = -10.0

    ds = build_counterfactual_intervention_pair_dataset([p1, p2, p3], min_pairs_per_category=3)
    assert ds["valid_pair_count"] == 2
    assert ds["rejected_pair_count"] == 1
    assert ds["training_eligible"] is False


def test_duplicate_pair_id_is_rejected(tmp_path: Path) -> None:
    """Test case 4: Duplicate pair_id -> Duplicate rejected."""
    p1 = _make_valid_pair("pair_dup")
    p2 = _make_valid_pair("pair_dup")
    p2["treatment_episode_id"] = "other_treat"
    p2["control_episode_id"] = "other_ctrl"

    val = validate_intervention_pair_dataset([p1, p2])
    assert val["dataset_passed"] is False
    assert any("duplicate_pair_id:pair_dup" in issue for issue in val["dataset_issues"])
    assert val["rejected_count"] == 1


def test_same_pair_in_train_and_test_fails_split_validation() -> None:
    """Test case 5: Same pair appears in train and test -> Split validation fails."""
    p1 = InterventionPairObservation.from_mapping(_make_valid_pair("pair_shared"))
    p2 = InterventionPairObservation.from_mapping(_make_valid_pair("pair_2"))
    p3 = InterventionPairObservation.from_mapping(_make_valid_pair("pair_3"))

    split_check = validate_grouped_pair_splits([p1, p2], [p3], [p1])
    assert split_check["passed"] is False
    assert any("pair_id_leakage_train_test:pair_shared" in issue for issue in split_check["issues"])


def test_synthetic_treatment_labels_rejected(tmp_path: Path) -> None:
    """Test case 6: Synthetic treatment labels -> Dataset rejected."""
    pairs = [_make_valid_pair(f"pair_{i}") for i in range(6)]
    pairs[2]["is_synthetic"] = True

    val = validate_intervention_pair_dataset(pairs)
    assert val["dataset_passed"] is False
    assert any("synthetic" in issue for issue in val["dataset_issues"])

    with pytest.raises(ValueError, match="synthetic"):
        train_verified_residual_model(pairs, output_dir=tmp_path / "synth_ckpt", training_eligible=True)


def test_missing_error_rate_measurement_not_converted_to_zero() -> None:
    """Test case 7: Missing error-rate measurement -> Not converted to zero."""
    pair = _make_valid_pair("pair_no_err", include_error_rate=False)
    assert pair["pre_state"]["error_rate_pct"] is None

    val = validate_intervention_pair(pair)
    assert val["passed"] is True
    assert val["pair"].pre_state["error_rate_pct"] is None

    eff = compute_actual_intervention_effect(val["pair"])
    assert eff["tau_actual"]["error_rate_pct"] is None
    assert eff["metric_status"]["error_rate_pct"] == "unavailable_missing_measurement"

    targets = compute_residual_training_targets(val["pair"])
    assert targets["tau_residual_target"]["error_rate_pct"] is None

    predictor = HybridCounterfactualPredictor()
    pred = predictor.predict_counterfactual(pre_state=pair["pre_state"], action=pair["treatment_action"])
    assert "error_rate_pct" not in pred["y0_baseline"]
    assert pred["y1_predicted"]["error_rate_pct"] is None
    assert pred["prediction_metric_status"]["error_rate_pct"] == "unavailable_missing_baseline"


def test_incorrect_latency_percentile_fails_schema_validation() -> None:
    """Test case 8: Incorrect latency percentile -> Schema validation fails."""
    bad_pair = _make_valid_pair("pair_p95")
    bad_pair["pre_state"]["latency_p95_ms"] = 140.0

    val = validate_intervention_pair(bad_pair)
    assert val["passed"] is False
    assert any("incorrect_latency_percentile" in issue for issue in val["issues"])

    with pytest.raises(ValueError, match="latency_p95"):
        HybridCounterfactualPredictor(chronos_targets=["cpu", "mem", "latency_p95", "error_rate", "rps"])

    with pytest.raises(ValueError, match="Incompatible latency percentile"):
        build_intervention_transition_features(bad_pair["pre_state"], bad_pair["treatment_action"])


def test_incorrect_residual_target_calculation_fails_verification() -> None:
    """Test case 9: Incorrect residual-target calculation -> Test fails."""
    # Illustrative CPU example from Step 5:
    # Measured actual effect = -30.0 pp, Mechanistic estimate = -24.0 pp -> Residual target = -6.0 pp
    tau_actual = {"cpu_quota_util_pct": -30.0, "latency_p90_ms": -45.0}
    mech_delta = {"cpu_quota_util_pct": -24.0, "latency_p90_ms": -40.0}
    valid_residual = {"cpu_quota_util_pct": -6.0, "latency_p90_ms": -5.0}

    ok_check = verify_residual_target_calculation(tau_actual, mech_delta, valid_residual)
    assert ok_check["verified"] is True

    # Corrupt residual target (-10.0 instead of -6.0)
    wrong_residual = {"cpu_quota_util_pct": -10.0, "latency_p90_ms": -5.0}
    bad_check = verify_residual_target_calculation(tau_actual, mech_delta, wrong_residual)
    assert bad_check["verified"] is False
    assert any("incorrect_residual_target_calculation:cpu_quota_util_pct" in i for i in bad_check["issues"])

    with pytest.raises(ValueError, match="incorrect_residual_target_calculation"):
        verify_residual_target_calculation(tau_actual, mech_delta, wrong_residual, raise_on_error=True)


def test_residual_model_improves_held_out_performance_and_activates_via_gate(tmp_path: Path) -> None:
    """Test case 10: Residual model improves held-out performance -> Eligible for review & activates."""
    pairs = [
        _make_valid_pair(
            f"pair_rep_{i}",
            intervention_type="replica_scaling",
            replicas_post=2.0 if i % 2 == 0 else 3.0,
            residual_offset=-6.0,
        )
        for i in range(8)
    ]
    ckpt_dir = tmp_path / "verified_residual_v1"
    result = train_verified_residual_model(
        pairs,
        output_dir=ckpt_dir,
        training_eligible=True,
        min_episodes=6,
        min_pairs_per_category=3,
    )
    assert result["evaluation_report"]["beats_mechanistic_only"] is True
    assert result["verification"]["eval_verified"] is True

    predictor = HybridCounterfactualPredictor(
        residual_checkpoint_dir=ckpt_dir,
        training_eligible=True,
    )
    assert predictor.residual_active is True
    assert predictor.residual_activation_status == "activated_verified_checkpoint"

    out = predictor.predict_counterfactual(
        pre_state=pairs[0]["pre_state"],
        action=pairs[0]["treatment_action"],
        prediction_length=6,
    )
    assert out["residual_active"] is True
    assert out["prediction_type"] == "learned_causal_residual"
    assert out["tau_residual"]["cpu_quota_util_pct"] < -3.0


def test_residual_model_worse_than_mechanistic_only_is_disabled(tmp_path: Path) -> None:
    """Test case 11: Residual model performs worse than mechanistic-only -> Residual disabled."""
    # Construct training pairs with a +15 residual offset and held-out pairs with 0.0 residual offset
    # by training a checkpoint and evaluating when mechanistic-only is already exact on held-out pairs
    pairs = [
        _make_valid_pair(
            f"pair_worse_{i}",
            intervention_type="replica_scaling",
            replicas_post=2.0,
            residual_offset=0.0,  # Mechanistic model already has 0.0 error!
        )
        for i in range(6)
    ]
    ckpt_dir = tmp_path / "worse_residual_ckpt"
    result = train_verified_residual_model(
        pairs,
        output_dir=ckpt_dir,
        training_eligible=True,
        min_episodes=6,
        min_pairs_per_category=3,
    )
    # When true residual is 0.0 everywhere, mechanistic_only_mae == 0.0 so hybrid cannot beat it (< 0.0 is False)
    assert result["evaluation_report"]["beats_mechanistic_only"] is False
    assert result["verification"]["eval_verified"] is False

    predictor = HybridCounterfactualPredictor(
        residual_checkpoint_dir=ckpt_dir,
        training_eligible=True,
    )
    assert predictor.residual_active is False
    assert isinstance(predictor.residual_model, ZeroResidualEffectModel)


def test_invalid_or_modified_checkpoint_metadata_is_rejected(tmp_path: Path) -> None:
    """Test case 12: Invalid or modified checkpoint metadata -> Artifact rejected."""
    pairs = [
        _make_valid_pair(f"pair_ok_{i}", replicas_post=2.0 if i % 2 == 0 else 3.0, residual_offset=-6.0)
        for i in range(8)
    ]
    ckpt_dir = tmp_path / "tampered_ckpt"
    train_verified_residual_model(
        pairs,
        output_dir=ckpt_dir,
        training_eligible=True,
        min_episodes=6,
        min_pairs_per_category=3,
    )
    assert verify_residual_checkpoint(ckpt_dir)["eval_verified"] is True

    # Tamper with residual_model.json weights so checkpoint_hash no longer matches metadata.json
    weights_path = ckpt_dir / "residual_model.json"
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    payload["bias"]["cpu_quota_util_pct"] = 999.0
    weights_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ver = verify_residual_checkpoint(ckpt_dir)
    assert ver["eval_verified"] is False
    assert "checkpoint_hash mismatch" in ver["issues"]

    predictor = HybridCounterfactualPredictor(residual_checkpoint_dir=ckpt_dir, training_eligible=True)
    assert predictor.residual_active is False
    assert isinstance(predictor.residual_model, ZeroResidualEffectModel)


def test_no_action_intervention_produces_zero_residual_effect(tmp_path: Path) -> None:
    """Test case 13: No-action intervention -> No artificial residual effect."""
    pairs = [
        _make_valid_pair(f"pair_noact_{i}", replicas_post=2.0 if i % 2 == 0 else 3.0, residual_offset=-6.0)
        for i in range(8)
    ]
    ckpt_dir = tmp_path / "active_ckpt_noact"
    train_verified_residual_model(
        pairs,
        output_dir=ckpt_dir,
        training_eligible=True,
        min_episodes=6,
        min_pairs_per_category=3,
    )
    predictor = HybridCounterfactualPredictor(residual_checkpoint_dir=ckpt_dir, training_eligible=True)
    assert predictor.residual_active is True

    pre = pairs[0]["pre_state"]
    no_action = {"replicas": 1.0, "cpu_limit": 0.5, "mem_limit_mb": 256.0}
    out = predictor.predict_counterfactual(pre_state=pre, action=no_action, prediction_length=4)
    assert out["effect_scope"] == "no_action"
    assert all(v == 0.0 for v in out["tau_residual"].values())
    assert all(v == 0.0 for v in out["delta_mech"].values())


def test_unsupported_target_measurement_marked_unavailable(tmp_path: Path) -> None:
    """Test case 14: Unsupported target measurement -> Prediction marked unavailable."""
    pairs = [
        _make_valid_pair(f"pair_unsup_{i}", replicas_post=2.0 if i % 2 == 0 else 3.0, residual_offset=-6.0)
        for i in range(8)
    ]
    ckpt_dir = tmp_path / "active_ckpt_unsup"
    train_verified_residual_model(
        pairs,
        output_dir=ckpt_dir,
        training_eligible=True,
        min_episodes=6,
        min_pairs_per_category=3,
    )
    predictor = HybridCounterfactualPredictor(residual_checkpoint_dir=ckpt_dir, training_eligible=True)
    out = predictor.predict_counterfactual(
        pre_state=pairs[0]["pre_state"],
        action=pairs[0]["treatment_action"],
        y0_baseline={
            "cpu_quota_util_pct": 80.0,
            "mem_mb": 64.0,
            "latency_p50_ms": 60.0,
            "latency_p90_ms": 110.0,
            "request_rate_rps": 100.0,
            "custom_gpu_temp_c": 72.0,  # Unsupported target measurement
        },
        prediction_length=4,
    )
    # 1. Custom unsupported metric is marked unavailable
    assert out["y1_predicted"]["custom_gpu_temp_c"] is None
    assert out["prediction_metric_status"]["custom_gpu_temp_c"] == "unavailable_unsupported_target_measurement"
    assert "custom_gpu_temp_c" in out["unavailable_metrics"]

    # 2. Uncalibrated mem_mb and unmeasured error_rate_pct are also marked unavailable
    assert out["prediction_metric_status"]["mem_mb"] == "unavailable_uncalibrated_effect"
    assert out["predicted_intervention_effect"]["mem_mb"] is None
    assert out["prediction_metric_status"]["error_rate_pct"] == "unavailable_missing_baseline"


def test_pre_intervention_trend_check_and_time_dependent_trajectory_and_mem_calibration() -> None:
    """Verify Step 4 parallel-trends check, Step 3 power calculation, and Step 8 trajectory & memory calibration."""
    # 1. Parallel-trends check rejects diverging pre-intervention trends
    trend_bad = check_pre_intervention_parallel_trends(
        {"latency_p90_ms": [100.0, 130.0, 160.0, 190.0]},
        {"latency_p90_ms": [100.0, 99.0, 100.0, 99.0]},
        max_slope_diff=10.0,
    )
    assert trend_bad["passed"] is False

    # 2. Statistical power sample size calculation documents floor vs power requirement
    power = estimate_statistical_power_sample_size(observed_effect_std=8.0, minimum_detectable_effect=10.0)
    assert power["initial_eligibility_floor"] == 3
    assert power["floor_establishes_generalization"] is False
    assert power["powered_pairs_per_category"] >= 10

    # 3. Empirical memory calibration replaces fixed 18 MB/replica assumption
    pairs = [_make_valid_pair(f"pair_memcal_{i}", replicas_post=2.0) for i in range(4)]
    cal = validate_and_calibrate_memory_mechanistic_estimate(pairs, legacy_assumed_mb_per_replica=18.0)
    assert cal["calibrated"] is True
    assert math.isclose(cal["calibrated_mb_per_replica"], 14.0, abs_tol=1e-4)  # 78 - 64 = +14 MB

    # 4. Time-dependent baseline trajectory is preserved step-by-step without averaging into a flat line
    predictor = HybridCounterfactualPredictor(mem_effect_fn=cal["mem_effect_fn"])
    varying_traj = {"latency_p90_ms": [100.0, 105.0, 115.0, 110.0]}
    out = predictor.predict_counterfactual(
        pre_state=pairs[0]["pre_state"],
        action={"replicas": 2.0},
        y0_trajectory_input=varying_traj,
        prediction_length=4,
    )
    assert out["effect_epistemic_status"]["mem_mb"] == "calibrated"
    y1_traj = out["y1_trajectory"]["latency_p90_ms"]
    assert len(y1_traj) == 4
    # Relative step differences in Y^(0) trajectory are preserved in Y^(1) trajectory
    assert math.isclose(y1_traj[1] - y1_traj[0], 5.0, abs_tol=1e-4)
    assert math.isclose(y1_traj[2] - y1_traj[1], 10.0, abs_tol=1e-4)

    # 5. Held-out mechanistic error evaluation
    mech_eval = evaluate_mechanistic_prediction_errors(pairs, mem_effect_fn=cal["mem_effect_fn"])
    assert mech_eval["per_metric_errors"]["mem_mb"]["epistemic_status"] == "calibrated"
    assert mech_eval["per_metric_errors"]["cpu_quota_util_pct"]["epistemic_status"] == "assumed"
