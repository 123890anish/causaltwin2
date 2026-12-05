"""Regression tests covering Steps 1–5 ML remediation fixes across CloudLSTM, Chronos-2, Counterfactual, NNR, and Logfire."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from causaltwin.cloudlstm.model import CloudLSTMConfig, CloudLSTMWithAttention
from causaltwin.cloudlstm.normalization import ReversibleInstanceNorm, TrainOnlyLog1pStandardScaler
from causaltwin.cloudlstm.train import (
    CloudLSTMTrainConfig,
    compute_per_feature_masked_loss,
    masked_huber_loss,
    save_cloudlstm_checkpoint,
)
from causaltwin.cloudlstm.validation import run_pipeline_numerical_audit
from chronous.counterfactual_effect import (
    CloudLSTMObservationalProvider,
    HybridCounterfactualPredictor,
    LinearRidgeResidualModel,
    build_intervention_transition_features,
    compute_mechanistic_delta,
    train_verified_residual_model,
    verify_residual_checkpoint,
)
from chronous.dataset import (
    _extract_metric_records_from_json,
    audit_dataset_quality_and_actions,
    build_validated_intervention_dataset,
    compute_dataset_hash,
    compute_provenance_hashes,
    validate_action_boundary_change,
    validate_chronos_dataset_provenance,
)
from chronous.evaluate import (
    action_sensitivity_check,
    estimate_required_intervention_pairs,
    evaluate_paired_intervention_effects,
    rank_interventions_for_decision_layer,
    run_chronos_ablation_experiments,
    verify_chronos_model_artifact,
)
from chronous.schemas import (
    ACTIONS,
    DatasetPurpose,
    InterventionEpisodeRecord,
    ModelingTask,
    PRED_LEN,
    QUANTILES,
    TARGETS,
    compute_window_durations,
    validate_canonical_target_schema,
)
from chronous.train import save_versioned_model
from chronous.windows import (
    build_chronos_inputs,
    validate_intervention_horizon_sufficiency,
    validate_window_configuration,
)
from NNR.checkpoint import (
    NNRCheckpointError,
    save_verified_nnr_artifact_bundle,
    verify_nnr_checkpoint,
)
from NNR.data_eligibility import TRAINING_BLOCKED_STATUS, inspect_intervention_datasets
from NNR.model import UtilityMLP
from NNR.schema import METRICS
from NNR.service import rank_interventions
from NNR.train import compute_measured_utility


# ---------------------------------------------------------------------------
# Step 1: CloudLSTM remediation tests
# ---------------------------------------------------------------------------


def test_cloudlstm_weight_hh_is_orthogonally_initialized() -> None:
    cfg = CloudLSTMConfig(input_dim=4, output_dim=4, hidden_size=16, num_layers=1)
    model = CloudLSTMWithAttention(cfg)
    hh_params = [p for name, p in model.named_parameters() if "weight_hh" in name]
    assert hh_params, "Expected recurrent weight_hh parameters"
    for weight in hh_params:
        # In an LSTM, weight_hh has shape (4*H, H); columns are orthonormal (W^T W == I)
        gram = weight.detach().T @ weight.detach()
        # Orthogonal init on (4*H, H) yields W^T W == I_H
        identity = torch.eye(gram.shape[0], dtype=gram.dtype)
        assert torch.allclose(gram, identity, atol=1e-4)


def test_cloudlstm_revin_std_floor_and_numerical_audit_report() -> None:
    rng = np.random.default_rng(11)
    x_raw = rng.uniform(5.0, 80.0, size=(4, 16, 4)).astype(np.float32)
    y_raw = rng.uniform(5.0, 80.0, size=(4, 6, 4)).astype(np.float32)
    # Force one completely constant channel to test RevIN std floor stability
    x_raw[0, :, 1] = 42.0
    x_mask = np.ones_like(x_raw, dtype=np.float32)
    y_mask = np.ones_like(y_raw, dtype=np.float32)

    scaler = TrainOnlyLog1pStandardScaler().fit(x_raw, x_mask)
    revin = ReversibleInstanceNorm(min_std=0.05, clip_normalized=20.0)
    x_scaled = scaler.transform(x_raw, x_mask)
    x_norm, mean, std = revin.normalize_context(x_scaled, x_mask)
    assert np.all(np.isfinite(x_norm))
    assert float(np.min(std)) >= 0.05 - 1e-6

    cfg = CloudLSTMConfig(
        input_dim=4,
        output_dim=4,
        hidden_size=16,
        num_layers=1,
        context_length=16,
        prediction_horizon=6,
    )
    model = CloudLSTMWithAttention(cfg)
    with torch.no_grad():
        pred_norm = model(torch.as_tensor(x_norm), x_mask=torch.as_tensor(x_mask)).numpy()
    pred_scaled = revin.denormalize_horizon(pred_norm, mean, std)
    pred_phys = scaler.inverse_transform(pred_scaled)

    audit = run_pipeline_numerical_audit(
        x_raw=x_raw,
        x_mask=x_mask,
        y_raw=y_raw,
        y_mask=y_mask,
        scaler=scaler,
        model_input=x_norm,
        model_output_scaled=pred_scaled,
        predictions_physical=pred_phys,
        feature_names=cfg.input_features,
        revin=revin,
        train_loss_per_feature={f: 0.25 for f in cfg.input_features},
        validation_loss_per_feature={f: 0.30 for f in cfg.input_features},
    )
    required_keys = (
        "raw_input_shape",
        "scaled_input_shape",
        "normalized_input_shape",
        "target_shape",
        "prediction_shape",
        "raw_min",
        "raw_max",
        "normalized_min",
        "normalized_max",
        "target_mean_per_feature",
        "prediction_mean_per_feature",
        "target_std_per_feature",
        "prediction_std_per_feature",
        "train_loss_per_feature",
        "validation_loss_per_feature",
    )
    for key in required_keys:
        assert key in audit, f"Missing numerical audit key: {key}"
    assert audit["all_finite"] is True
    assert audit["passed"] is True
    assert audit["inverse_scaling_max_error"] < 1e-3


def test_cloudlstm_huber_and_per_feature_masked_loss() -> None:
    pred = torch.tensor([[[1.0, 10.0, 2.0, 3.0]]], dtype=torch.float32)
    target = torch.tensor([[[1.0, 0.0, 2.0, 3.0]]], dtype=torch.float32)
    mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]], dtype=torch.float32)

    huber = masked_huber_loss(pred, target, mask, delta=1.0)
    assert torch.isfinite(huber)
    assert float(huber) > 0.0

    per_feat = compute_per_feature_masked_loss(
        pred,
        target,
        mask,
        feature_names=("cpu", "mem", "latency_p50", "latency_p90"),
        loss_type="huber",
        huber_delta=1.0,
    )
    assert per_feat["mem"] > per_feat["cpu"]
    assert per_feat["cpu"] == 0.0


def test_cloudlstm_observational_provider_discloses_unavailable_metrics(tmp_path: Path) -> None:
    cfg = CloudLSTMConfig(
        input_dim=4,
        output_dim=4,
        hidden_size=12,
        num_layers=1,
        context_length=8,
        prediction_horizon=4,
    )
    model = CloudLSTMWithAttention(cfg)
    x_dummy = np.ones((2, 8, 4), dtype=np.float32) * 20.0
    m_dummy = np.ones_like(x_dummy)
    scaler = TrainOnlyLog1pStandardScaler().fit(x_dummy, m_dummy)
    ckpt_dir = tmp_path / "cloudlstm_v_test"
    save_cloudlstm_checkpoint(
        ckpt_dir,
        model=model,
        scaler=scaler,
        train_config=CloudLSTMTrainConfig(context_length=8, prediction_horizon=4),
        dataset_provenance={"sources": ["test"], "data_hash": "abc"},
        split_manifest={"passed": True},
        training_history=[],
    )
    provider = CloudLSTMObservationalProvider(str(ckpt_dir))
    res = provider.predict_y0_with_trajectory(
        x_dummy[0],
        prediction_length=4,
        pre_state={"error_rate_pct": 1.25, "request_rate_rps": 300.0},
    )
    assert "error_rate_pct" in res["unavailable_metrics"]
    assert "request_rate_rps" in res["unavailable_metrics"]
    assert "error_rate_pct" not in res["y0_baseline"]
    assert res["metric_availability"]["error_rate_pct"] == "unavailable_not_forecasted_by_cloudlstm"
    assert len(res["y0_trajectory"]["cpu_quota_util_pct"]) == 4


# ---------------------------------------------------------------------------
# Step 2: Chronos-2 remediation tests (Problem 2 Changes 1–6)
# ---------------------------------------------------------------------------


def test_chronos_canonical_schema_rejects_p95_and_computes_window_durations() -> None:
    contract = validate_canonical_target_schema(TARGETS)
    assert contract["primary_latency_target"] == "latency_p90"
    assert contract["units"]["latency_p90"] == "ms"
    assert contract["units"]["rps"] == "req/s"

    with pytest.raises(ValueError, match="P95"):
        validate_canonical_target_schema(["cpu", "mem", "latency_p95", "error_rate", "rps"])

    dur_5s = compute_window_durations(ctx_len=192, pred_len=24, freq="5s")
    assert dur_5s["context_duration_minutes"] == 16.0
    assert dur_5s["prediction_duration_minutes"] == 2.0

    dur_60s = compute_window_durations(ctx_len=192, pred_len=24, freq="60s")
    assert dur_60s["context_duration_minutes"] == 192.0
    assert dur_60s["prediction_duration_minutes"] == 24.0


def test_chronos_loader_never_fabricates_actions_or_zero_fills_missing_and_audits_quality() -> None:
    payload = [
        {
            "timestamp": "2026-12-01T00:00:00Z",
            "cpu_usage": 45.0,
            "memory_usage": 256.0,
            "latency_p50_ms": 20.0,
            "latency_p90_ms": 48.0,
            "error_count": 3.0,
            "request_count": 150.0,
            "network_rx": 99999.0,  # Must NOT be mapped to rps
        },
        {
            "timestamp": "2026-12-01T00:00:05Z",
            "cpu_usage": 50.0,
            "memory_usage": 260.0,
            "latency_p50_ms": 22.0,
            # latency_p90_ms missing on row 2 -> must remain NaN, not copied from P50 or zero-filled
        },
    ]
    rows = _extract_metric_records_from_json(payload, source_id="ep_cw_1")
    assert len(rows) == 2
    assert math.isclose(rows[0]["error_rate"], 2.0, abs_tol=1e-6)  # 3 / 150 * 100 = 2.0%
    assert math.isnan(rows[0]["rps"])  # network_rx was not substituted for rps
    assert math.isnan(rows[0]["replicas"])
    assert math.isnan(rows[0]["cpu_limit"])
    assert math.isnan(rows[0]["mem_limit"])
    assert math.isnan(rows[0]["fault_active"])
    assert math.isnan(rows[1]["latency_p90"])
    assert math.isnan(rows[1]["error_rate"])

    df = pd.DataFrame(rows)
    df["rps"] = [120.0, 125.0]
    df["error_rate"] = [0.0, 0.0]  # Constant zero across all rows -> marked unavailable
    df["replicas"] = [2.0, 2.0]  # Constant action -> ineligible_no_observed_variation
    quality = audit_dataset_quality_and_actions(df)
    assert quality["actions_audit"]["replicas"]["training_eligibility"] == "ineligible_no_observed_variation"
    assert quality["actions_audit"]["cpu_limit"]["training_eligibility"] == "ineligible_unmeasured"
    assert quality["eligible_for_intervention_training"] is False
    assert quality["error_rate_available"] is False
    assert quality["targets_audit"]["error_rate"]["status"] == "unavailable_constant_zero"


def test_chronos_window_validation_and_intervention_horizon_sufficiency() -> None:
    # Stage 9C 4 pre-intervention / 8 post-intervention steps cannot satisfy a 192/24 model
    short_Stage9c = validate_intervention_horizon_sufficiency(
        pre_intervention_steps=4,
        post_intervention_steps=8,
        model_ctx_len=192,
        model_pred_len=24,
        freq="5s",
    )
    assert short_Stage9c["passed"] is False
    assert short_Stage9c["padding_prohibited"] is True
    assert any("pre_intervention_steps_insufficient" in issue for issue in short_Stage9c["issues"])

    matched = validate_intervention_horizon_sufficiency(
        pre_intervention_steps=16,
        post_intervention_steps=12,
        model_ctx_len=16,
        model_pred_len=12,
        freq="5s",
    )
    assert matched["passed"] is True

    # Build a 30-step series at 5s intervals; verify validate_window_configuration passes for 16+8
    base_ts = pd.Timestamp("2026-12-01T00:00:00Z")
    rows = []
    for i in range(30):
        rows.append(
            {
                "item_id": "ep1::svc",
                "episode_id": "ep1",
                "service": "svc",
                "timestamp": base_ts + pd.Timedelta(seconds=5 * i),
                "cpu": 40.0 + i * 0.2,
                "mem": 256.0,
                "latency_p50": 15.0,
                "latency_p90": 35.0,
                "error_rate": float("nan"),
                "rps": 100.0,
                "replicas": float("nan"),
                "cpu_limit": float("nan"),
                "mem_limit": float("nan"),
                "fault_active": float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    w_ok = validate_window_configuration(df, ctx_len=16, pred_len=8, freq="5s")
    assert w_ok["passed"] is True
    assert w_ok["window_durations"]["context_duration_seconds"] == 80.0

    # In OBSERVATIONAL_FORECASTING mode, unmeasured NaN action columns are omitted cleanly
    inputs = build_chronos_inputs(
        df,
        ctx_len=16,
        pred_len=8,
        freq="5s",
        windows_per_series=2,
        modeling_task=ModelingTask.OBSERVATIONAL_FORECASTING.value,
    )
    assert len(inputs) == 2
    assert inputs[0]["past_covariates"] == {}


def test_chronos_content_hash_changes_on_single_cell_edit_and_provenance_bundle(tmp_path: Path) -> None:
    df1 = pd.DataFrame(
        {
            "episode_id": ["ep_1", "ep_1"],
            "timestamp": ["2026-12-01T00:00:00Z", "2026-12-01T00:00:05Z"],
            "cpu": [50.0, 51.0],
        }
    )
    df2 = df1.copy()
    df2.loc[1, "cpu"] = 51.0001
    h1 = compute_dataset_hash(df1)
    h2 = compute_dataset_hash(df2)
    assert h1 != h2
    assert len(h1) == 64

    src_file = tmp_path / "source.csv"
    src_file.write_text("a,b\n1,2\n", encoding="utf-8")
    bundle = compute_provenance_hashes(
        source_files=[src_file],
        cleaned_df=df1,
        split_manifest={"passed": True, "splits": {"train": ["ep_1"]}},
        training_config={"epochs": 1},
    )
    for k in (
        "source_file_hashes",
        "cleaned_dataset_hash",
        "split_manifest_hash",
        "training_config_hash",
        "checkpoint_hash",
    ):
        assert k in bundle
    assert bundle["cleaned_dataset_hash"] == h1


def test_chronos_action_boundary_validation_and_dataset_purpose_isolation(tmp_path: Path) -> None:
    rec_invalid = InterventionEpisodeRecord(
        episode_id="ep_no_change",
        pair_id="pair_0",
        scenario_id="replica_scaling",
        service_id="worker",
        timestamp="2026-12-01T00:01:00Z",
        control_action={"replicas": 2.0, "cpu_limit": 1.0},
        treatment_action={"replicas": 2.0, "cpu_limit": 1.0},
        pre_intervention_telemetry={
            "cpu": [70.0, 71.0],
            "mem": [256.0, 256.0],
            "latency_p50": [50.0, 50.0],
            "latency_p90": [90.0, 90.0],
            "rps": [100.0, 100.0],
        },
        post_intervention_telemetry={
            "cpu": [70.0, 71.0],
            "mem": [256.0, 256.0],
            "latency_p50": [50.0, 50.0],
            "latency_p90": [90.0, 90.0],
            "rps": [100.0, 100.0],
        },
        sampling_interval=5.0,
        outcome_metrics={"delta_latency_p90": 0.0},
    )
    res_invalid = validate_action_boundary_change(rec_invalid)
    assert res_invalid["passed"] is False

    rec_valid = InterventionEpisodeRecord(
        episode_id="ep_real_scale",
        pair_id="pair_1",
        scenario_id="replica_scaling",
        service_id="worker",
        timestamp="2026-12-01T00:01:00Z",
        control_action={"replicas": 2.0, "cpu_limit": 1.0},
        treatment_action={"replicas": 4.0, "cpu_limit": 1.0},
        pre_intervention_telemetry={
            "cpu": [80.0, 82.0],
            "mem": [256.0, 256.0],
            "latency_p50": [60.0, 61.0],
            "latency_p90": [110.0, 112.0],
            "rps": [120.0, 121.0],
        },
        post_intervention_telemetry={
            "cpu": [42.0, 41.0],
            "mem": [256.0, 256.0],
            "latency_p50": [35.0, 34.0],
            "latency_p90": [65.0, 64.0],
            "rps": [120.0, 121.0],
        },
        sampling_interval=5.0,
        outcome_metrics={"delta_latency_p90": -46.5},
    )
    _df_int, ds_report = build_validated_intervention_dataset([rec_invalid, rec_valid])
    assert ds_report["dataset_purpose"] == DatasetPurpose.VALIDATED_INTERVENTION.value
    assert ds_report["accepted_episode_count"] == 1
    assert ds_report["rejected_episode_count"] == 1

    # Observational datasets must be blocked for intervention learning
    obs_root = tmp_path / "obs_ds"
    (obs_root / "processed").mkdir(parents=True)
    (obs_root / "processed" / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "training_eligible": True,
                "evidence_status": "observational_only",
                "dataset_purpose": DatasetPurpose.OBSERVATIONAL.value,
            }
        ),
        encoding="utf-8",
    )
    ok_int, reason_int, _ = validate_chronos_dataset_provenance(
        obs_root, for_training=True, for_intervention_learning=True
    )
    assert ok_int is False
    assert "intervention_learning_rejected" in reason_int


def test_chronos_paired_intervention_effect_validation_and_power_estimate() -> None:
    power = estimate_required_intervention_pairs(effect_size_cohens_d=0.8)
    assert power["minimum_pairs_per_category_floor"] == 3
    assert power["floor_establishes_statistical_significance"] is False
    assert power["recommended_pairs_per_category_for_80pct_power"] >= 10

    pairs = []
    for idx in range(6):
        cat = "replica_scaling" if idx < 3 else "cpu_limit_scaling"
        actual_lat_effect = -30.0 - idx * 2.0
        pairs.append(
            {
                "pair_id": f"pair_{idx}",
                "category": cat,
                "treatment_pre": {"cpu": [80.0, 80.0], "latency_p90": [120.0, 120.0], "rps": [100.0, 100.0]},
                "treatment_post": {
                    "cpu": [45.0, 45.0],
                    "latency_p90": [120.0 + actual_lat_effect, 120.0 + actual_lat_effect],
                    "rps": [105.0, 105.0],
                },
                "control_pre": {"cpu": [80.0, 80.0], "latency_p90": [120.0, 120.0], "rps": [100.0, 100.0]},
                "control_post": {"cpu": [80.0, 80.0], "latency_p90": [120.0, 120.0], "rps": [100.0, 100.0]},
                "predicted_treatment_post": {
                    "cpu": [46.0, 46.0],
                    "latency_p90": [120.0 + actual_lat_effect + 1.5, 120.0 + actual_lat_effect + 1.5],
                    "rps": [104.5, 104.5],
                },
                "predicted_control_post": {
                    "cpu": [80.0, 80.0],
                    "latency_p90": [120.0, 120.0],
                    "rps": [100.0, 100.0],
                },
                "predicted_effect_q10": {"cpu": -42.0, "latency_p90": actual_lat_effect - 8.0, "rps": 2.0},
                "predicted_effect_q90": {"cpu": -28.0, "latency_p90": actual_lat_effect + 8.0, "rps": 8.0},
            }
        )

    report = evaluate_paired_intervention_effects(
        pairs,
        targets=("cpu", "latency_p90", "rps"),
        min_pairs_per_category=3,
    )
    assert report["independent_pair_count"] == 6
    assert report["beats_zero_effect_baseline"] is True
    assert report["beats_persistence_forecast"] is True
    assert report["macro_direction_accuracy"] == 1.0
    assert report["macro_interval_coverage"] == 1.0
    assert report["generalization"]["meets_basic_category_floor"] is True
    assert report["intervention_verified"] is True

    # Overlapping train/val pair IDs must fail generalization & block intervention_verified
    leaked = evaluate_paired_intervention_effects(
        pairs,
        targets=("cpu", "latency_p90", "rps"),
        min_pairs_per_category=3,
        train_pair_ids=["pair_0"],
    )
    assert leaked["generalization"]["no_train_eval_leakage"] is False
    assert leaked["intervention_verified"] is False


def test_chronos_checkpoint_verification_separates_forecast_and_intervention_verified(tmp_path: Path) -> None:
    class _DummyPipe:
        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "config.json").write_text("{}", encoding="utf-8")

    # Protected v1 checkpoint cannot be overwritten
    with pytest.raises(ValueError, match="Refusing to overwrite protected"):
        save_versioned_model(
            _DummyPipe(),
            tmp_path / "causaltwin_chronos2_lora_v1",
            metrics={},
            data_hash="a" * 64,
        )

    out_dir = tmp_path / "causaltwin_chronos2_lora_v2_test"
    save_versioned_model(
        _DummyPipe(),
        out_dir,
        metrics={
            "episode_count": 12,
            "training_only_normalization_verified": True,
            "ablation_experiments": {
                "experiment_c_lora_finetuned": {"beats_naive_persistence": True}
            },
        },
        data_hash="b" * 64,
        freq="60s",
        modeling_task=ModelingTask.OBSERVATIONAL_FORECASTING.value,
        forecast_verified=True,
        intervention_verified=True,  # Must be forced False for observational_forecasting!
        extra_metadata={
            "dataset_provenance_verified": True,
            "training_eligible": True,
            "group_split_audit_passed": True,
        },
    )
    ver = verify_chronos_model_artifact(out_dir)
    assert ver["metadata"]["freq"] == "60s"
    assert ver["metadata"]["window_durations"]["context_duration_minutes"] == 192.0
    assert ver["forecast_verified"] is True
    assert ver["intervention_verified"] is False
    assert ver["deployment_status"] == "UNVERIFIED_EXPERIMENT_ARTIFACT"

    # Decision layer ranking blocks when require_verified_intervention_model=True and intervention_verified=False
    with pytest.raises(ValueError, match="intervention_verified=True"):
        rank_interventions_for_decision_layer(
            {"scale_up": np.ones((len(TARGETS), len(QUANTILES), PRED_LEN), dtype="float32")},
            {"scale_up": {"replicas": 4.0}},
            require_verified_intervention_model=True,
            intervention_verified=False,
        )


def test_chronos_ablation_runner_compares_experiments_abc() -> None:
    class _Pipe:
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def predict(self, inputs, prediction_length=PRED_LEN):
            out = []
            for inp in inputs:
                reps = float(np.mean(inp["future_covariates"]["replicas"]))
                arr = np.full((len(TARGETS), len(QUANTILES), prediction_length), 50.0 * self.scale, dtype="float32")
                arr[TARGETS.index("latency_p90"), :, :] = max(10.0, 90.0 - 5.0 * reps) * self.scale
                out.append(arr)
            return out

    hist = np.full((len(TARGETS), 12), 50.0, dtype="float32")
    truth = np.full((len(TARGETS), PRED_LEN), 50.0, dtype="float32")
    items = [
        {
            "target": hist,
            "past_covariates": {"replicas": np.full(12, 2.0, dtype="float32")},
            "future_covariates": {"replicas": np.full(PRED_LEN, 4.0, dtype="float32")},
        }
    ]
    train_stats = {t: {"std": 10.0, "iqr": 8.0} for t in TARGETS}
    ablation = run_chronos_ablation_experiments(
        pretrained_pipe=_Pipe(1.0),
        lora_pipe=_Pipe(0.98),
        items=items,
        truths=[truth],
        train_stats=train_stats,
        targets=TARGETS,
        candidate_actions={"no_action": {"replicas": 2.0}, "scale_up": {"replicas": 4.0}},
    )
    assert "experiment_a_pretrained_zero_shot" in ablation
    assert "experiment_b_pretrained_validated_schema" in ablation
    assert "experiment_c_lora_finetuned" in ablation
    assert "naive_persistence" in ablation
    assert "beats_naive_persistence" in ablation["experiment_c_lora_finetuned"]
    sens = action_sensitivity_check(_Pipe(1.0), items[0], {"no_action": {"replicas": 2.0}, "scale_up": {"replicas": 4.0}})
    assert sens["covariate_perturbation_check_only"] is True
    assert sens["establishes_causal_accuracy"] is False


# ---------------------------------------------------------------------------
# Step 3: Counterfactual Effect Predictor remediation tests
# ---------------------------------------------------------------------------


def test_counterfactual_uncalibrated_mem_and_error_and_horizon_trajectory() -> None:
    pre = {
        "replicas": 1.0,
        "cpu_limit": 0.5,
        "mem_limit_mb": 256.0,
        "cpu_quota_util_pct": 80.0,
        "mem_mb": 64.0,
        "latency_p50_ms": 60.0,
        "latency_p90_ms": 110.0,
        "error_rate_pct": 0.5,
        "request_rate_rps": 100.0,
        "db_response_ms": 6.0,
    }
    feats = build_intervention_transition_features(pre, {"replicas": 2.0})
    mech_uncal = compute_mechanistic_delta(feats)
    assert mech_uncal["delta"]["mem_mb"] is None
    assert mech_uncal["delta"]["error_rate_pct"] is None
    assert mech_uncal["effect_availability"]["mem_mb"] == "unverified_unavailable"
    assert mech_uncal["effect_availability"]["error_rate_pct"] == "unverified_unavailable"

    mech_cal = compute_mechanistic_delta(
        feats,
        mem_effect_fn=lambda f, _svc: (f.replicas_post - f.replicas_pre) * 24.0,
        error_effect_fn=lambda _f, _svc: -0.1,
    )
    assert mech_cal["delta"]["mem_mb"] == 24.0
    assert mech_cal["delta"]["error_rate_pct"] == -0.1
    assert mech_cal["effect_availability"]["mem_mb"] == "empirically_calibrated"
    assert mech_cal["effect_availability"]["error_rate_pct"] == "empirically_calibrated"

    predictor = HybridCounterfactualPredictor(training_eligible=False, eval_verified=False)
    out = predictor.predict_counterfactual(pre_state=pre, action={"replicas": 2.0}, prediction_length=6)
    assert out["prediction_type"] == "mechanistic_estimate"
    assert out["approved_for_recommendation"] is False
    assert len(out["y0_trajectory"]["latency_p90_ms"]) == 6
    assert len(out["y1_trajectory"]["latency_p90_ms"]) == 6


def test_guarded_residual_training_pipeline_and_checkpoint_verification(tmp_path: Path) -> None:
    pre = {
        "replicas": 1.0,
        "cpu_limit": 0.5,
        "mem_limit_mb": 256.0,
        "cpu_quota_util_pct": 80.0,
        "mem_mb": 64.0,
        "latency_p50_ms": 60.0,
        "latency_p90_ms": 110.0,
        "request_rate_rps": 100.0,
        "db_response_ms": 6.0,
    }
    pairs = []
    for i in range(8):
        act = {"replicas": 2.0 if i % 2 == 0 else 3.0}
        feats = build_intervention_transition_features(pre, act)
        mech = compute_mechanistic_delta(feats)["delta"]
        pairs.append(
            {
                "episode_id": f"ep_{i}",
                "pre_state": pre,
                "action": act,
                "observed_delta": {
                    "cpu_quota_util_pct": float(mech["cpu_quota_util_pct"]) - 3.0,
                    "latency_p50_ms": float(mech["latency_p50_ms"]) - 4.0,
                    "latency_p90_ms": float(mech["latency_p90_ms"]) - 5.0,
                    "request_rate_rps": float(mech["request_rate_rps"]) + 1.0,
                },
            }
        )

    # Blocked when training_eligible=False
    with pytest.raises(ValueError, match="training_eligible"):
        train_verified_residual_model(pairs, output_dir=tmp_path / "blocked", training_eligible=False)

    out_dir = tmp_path / "residual_v2"
    result = train_verified_residual_model(pairs, output_dir=out_dir, training_eligible=True, min_episodes=6)
    assert result["verification"]["eval_verified"] is True
    assert verify_residual_checkpoint(out_dir)["eval_verified"] is True

    # Overwrite refused
    with pytest.raises(FileExistsError):
        train_verified_residual_model(pairs, output_dir=out_dir, training_eligible=True, min_episodes=6)


# ---------------------------------------------------------------------------
# Step 4: NNR bundle builder, eligibility, and unverified blocking tests
# ---------------------------------------------------------------------------


def test_nnr_verified_bundle_builder_and_per_category_eligibility(tmp_path: Path) -> None:
    model = UtilityMLP()
    prov = {
        "training_eligible": True,
        "evidence_status": "verified_matched_pairs",
        "sources": ["validated_batch_v2"],
        "data_hash": "deadbeef" * 8,
    }
    split_manifest = {
        "passed": True,
        "splits": {"train": ["ep1", "ep2"], "val": ["ep3"], "test": ["ep4"]},
        "n_independent_groups": 4,
    }
    eval_report = {
        "status": "VERIFIED",
        "n_independent_episodes": 4,
        "metrics": {"ndcg_at_1": 0.9, "ndcg_at_3": 0.92, "pairwise_accuracy": 0.88},
    }

    out_dir = tmp_path / "causaltwin_nnr_v2"
    bundle = save_verified_nnr_artifact_bundle(
        model,
        out_dir,
        dataset_provenance=prov,
        split_manifest=split_manifest,
        evaluation_report=eval_report,
    )
    assert bundle["verification"].verified is True
    assert len(bundle["bundle_files"]) == 6
    for file_path in bundle["bundle_files"].values():
        assert Path(file_path).exists()
    assert verify_nnr_checkpoint(bundle["checkpoint_path"]).verified is True

    # Refuses overwrite
    with pytest.raises(NNRCheckpointError, match="overwrite"):
        save_verified_nnr_artifact_bundle(
            model,
            out_dir,
            dataset_provenance=prov,
            split_manifest=split_manifest,
            evaluation_report=eval_report,
        )

    # Refuses ineligible provenance
    with pytest.raises(NNRCheckpointError, match="training_eligible"):
        save_verified_nnr_artifact_bundle(
            model,
            tmp_path / "causaltwin_nnr_v3",
            dataset_provenance={**prov, "training_eligible": False},
            split_manifest=split_manifest,
            evaluation_report=eval_report,
        )

    # Per-category episode coverage gate
    ds_root = tmp_path / "interventions"
    manifest_dir = ds_root / "batch_v2" / "processed"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "training_eligible": True,
                "evidence_status": "verified_matched_pairs",
                "paired_effects_count": 6,
                "category_episode_counts": {"replica_scaling": 5, "rate_limiting": 1},
            }
        ),
        encoding="utf-8",
    )
    elig_blocked = inspect_intervention_datasets(ds_root, min_episodes_per_category=3)
    assert elig_blocked.status == TRAINING_BLOCKED_STATUS
    assert any("per intervention category" in r for r in elig_blocked.reasons)

    # Measured utility helper
    u = compute_measured_utility(delta_latency=0.3, delta_error=0.1, delta_queue=0.2, cost=1.0, resource_penalty=0.0)
    assert math.isclose(u, 0.4, abs_tol=1e-6)


def test_nnr_rank_interventions_blocks_unverified_approval() -> None:
    model = UtilityMLP()
    state = {"replicas": 2, "max_replicas": 4, "pool_size": 10, "max_pool": 20}
    limits = {"cpu_sat": 85.0, "mem_sat": 85.0, "latency_slo": 120.0, "error_slo": 2.0}
    ctx = {"quantile_levels": [0.1, 0.5, 0.9]}

    def _mock_forecast(_h, _pa, named):
        return {k: np.full((len(METRICS), 3, 6), 50.0, dtype="float32") for k in named}

    res = rank_interventions(
        "order-service",
        state,
        np.zeros((6, 12), dtype="float32"),
        {},
        limits,
        ctx,
        _mock_forecast,
        model,
        eval_verified=False,
    )
    assert res["eval_verified"] is False
    assert res["approved_for_recommendation"] is False


# ---------------------------------------------------------------------------
# Step 5: Logfire inference metadata tests
# ---------------------------------------------------------------------------


def test_logfire_record_model_inference_span_emits_required_fields() -> None:
    from config.logging import record_model_inference_span

    with patch("config.logging.configure_observability"), patch("config.logging.logfire.info") as mock_info:
        payload = record_model_inference_span(
            model_name="cloudlstm_v3",
            checkpoint_hash="abc123def456",
            feature_schema=["cpu", "mem", "latency_p50", "latency_p90"],
            input_shape=[1, 48, 4],
            device="cpu",
            dtype="float32",
            prediction_latency=0.0123,
            eval_verified=False,
            residual_active=False,
        )
    for required_field in (
        "model_name",
        "checkpoint_hash",
        "feature_schema",
        "input_shape",
        "device",
        "dtype",
        "prediction_latency",
        "eval_verified",
        "residual_active",
    ):
        assert required_field in payload
    assert payload["approved_for_recommendation"] is False
    mock_info.assert_called_once()


def test_external_datasynthis_tesla_lstm_checkpoint_rejected_and_cloudlstm_v2_diagnosed(tmp_path: Path) -> None:
    from causaltwin.cloudlstm.evaluate import (
        diagnose_cloudlstm_v2_vs_persistence,
        verify_cloudlstm_checkpoint,
    )
    from causaltwin.cloudlstm.train import (
        load_cloudlstm_checkpoint,
        validate_cloudlstm_checkpoint_compatibility,
    )

    ext_dir = tmp_path / "DataSynthis_ML_JobTask"
    ext_dir.mkdir(parents=True)
    (ext_dir / "pytorch_model.bin").write_bytes(b"fake_tesla_weights")
    (ext_dir / "config.json").write_text(
        json.dumps(
            {
                "input_dim": 10,
                "seq_length": 60,
                "output_dim": 1,
                "features": ["Open", "High", "Low", "Close", "Volume", "SMA", "EMA", "RSI", "MACD", "TSLA"],
            }
        ),
        encoding="utf-8",
    )

    compat = validate_cloudlstm_checkpoint_compatibility(ext_dir)
    assert compat["compatible"] is False
    assert any("DataSynthis_ML_JobTask" in msg or "stock-price" in msg for msg in compat["issues"])

    gate = verify_cloudlstm_checkpoint(ext_dir)
    assert gate["eval_verified"] is False
    with pytest.raises(ValueError, match="Incompatible LSTM checkpoint rejected"):
        load_cloudlstm_checkpoint(ext_dir)

    diag = diagnose_cloudlstm_v2_vs_persistence("models/causaltwin_cloudlstm_v2")
    assert diag["beats_naive_persistence"] is False
    assert set(diag["worse_metrics"]) == {"cpu", "mem", "latency_p50", "latency_p90"}
    assert diag["training_stability_summary"]["max_grad_norm"] > 40000.0
    assert any("revin_near_zero_std_gradient_explosion" in c for c in diag["isolated_root_causes"])
    assert any("log1p_inverse_tail_amplification" in c for c in diag["isolated_root_causes"])


def test_priority_diagnostics_and_cross_layer_integration_gate() -> None:
    from chronous.counterfactual_effect import audit_counterfactual_mechanistic_and_evidence_readiness
    from chronous.evaluate import diagnose_chronos_schema_and_conditioning
    from explanation.report_builder import build_report
    from explanation.schemas import (
        CausalEvidence,
        EvidenceBundle,
        ForecastEvidence,
        InterventionEvidence,
        OptimizationEvidence,
    )
    from NNR.verification import verify_cross_layer_model_readiness

    chronos_diag = diagnose_chronos_schema_and_conditioning(
        eval_context_len=4,
        eval_pred_len=24,
        dataset_columns=["cpu", "mem", "latency_p50", "latency_p95", "rps", "error_rate"],
        covariate_series={"replicas": [2.0, 2.0, 2.0], "cpu_limit": [1.0, 1.0, 1.0], "mem_limit": [512.0, 512.0, 512.0]},
    )
    assert chronos_diag["schema_aligned"] is False
    assert chronos_diag["approved_for_intervention_decisions"] is False
    assert any("latency_p95" in d for d in chronos_diag["schema_differences"])
    assert any("context window mismatch" in d for d in chronos_diag["schema_differences"])

    cf_audit = audit_counterfactual_mechanistic_and_evidence_readiness()
    assert cf_audit["mechanistic_assumptions_verified"] is True
    assert cf_audit["residual_active"] is False
    assert cf_audit["active_fallback"] == "ZeroResidualEffectModel"
    assert cf_audit["approved_for_recommendation"] is False

    readiness = verify_cross_layer_model_readiness()
    assert readiness["priority_5_external_lstm_checkpoint"]["blocked_from_use"] is True
    assert readiness["recommendation_layer_unlocked"] is False
    assert readiness["explanation_layer_fully_verified"] is False

    # Unverified ranker must prevent explanation report from claiming evidence_available
    bundle = EvidenceBundle(
        causal=CausalEvidence(
            root_cause_metric="cpu",
            affected_service="worker",
            causal_path=["api", "worker"],
            relationship="lag=1",
            p_value=0.001,
        ),
        intervention=InterventionEvidence(
            action="replica_scaling",
            outcome_metric="latency_p90",
            estimated_effect=-25.0,
            confidence_interval=(-35.0, -15.0),
            estimand="backdoor",
            refutations={"placebo": {"passed": True, "p_value": 0.5}},
        ),
        forecast=ForecastEvidence(
            metrics=["latency_p99"],
            quantile_levels=[0.1, 0.5, 0.9],
            baseline={"latency_p99": {"p50": [150.0, 150.0]}},
            intervention={"latency_p99": {"p50": [120.0, 120.0]}},
            horizon=2,
            model_version="chronos2_v2",
            eval_verified=True,
        ),
        optimization=OptimizationEvidence(
            selected_action="replica_scaling",
            action_type="replica_scaling",
            utility_score=0.8,
            status="SELECTED",
        ),
        audit={"ranker_eval_verified": False},
    )
    report = build_report(bundle, "dec_unverified_ranker")
    assert report["explanation_status"] == "partial_evidence"
    assert report["execution_status"] == "blocked_by_safety_controls"
    assert "Ranker model evaluation is not verified." in report["evidence_gaps"]

