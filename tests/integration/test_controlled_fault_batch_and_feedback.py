"""Integration tests for Docker preflight, verified manifest gating, controlled fault batch with teardown, and validation feedback."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from chronous.evaluate import verify_chronos_model_artifact
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from NNR.model import UtilityMLP
from NNR.schema import METRICS
from optimization.constraints import check_constraints
from optimization.history import verified_empty_history
from optimization.schemas import ActionHistory, CandidateAction, OperationalLimits
from validation.docker_runner import (
    DEFAULT_MIN_WASHOUT_SECONDS,
    DockerFaultSpec,
    load_isolated_episode_store,
    preflight_docker_testbed,
    run_controlled_fault_batch,
    validate_episode_isolation_from_forecasting,
)
from validation.feedback import (
    apply_validation_feedback,
    compute_paired_model_metrics,
    summarize_window_means,
)


def _write_verified_test_manifest(tmp_path: Path) -> Path:
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text(
        json.dumps({"passed": True, "dataset_hash": "test_hash_abc123"}),
        encoding="utf-8",
    )
    meta_path = tmp_path / "model_metadata.json"
    per_target = {
        m: {"mae": 0.1, "rmse": 0.15, "quantile_loss": 0.05}
        for m in ("cpu", "mem", "latency_p50", "latency_p90", "error_rate", "rps")
    }
    meta_path.write_text(
        json.dumps(
            {
                "training_eligible": True,
                "dataset_provenance_verified": True,
                "data_hash": "test_hash_abc123",
                "group_split_audit_passed": True,
                "split_manifest_path": str(split_manifest),
                "metrics": {
                    "training_only_normalization_verified": True,
                    "inverse_scaling_verified": True,
                    "episode_count": 3,
                    "row_count": 150,
                    "action_sensitivity_passed": True,
                    "target_stds": {
                        "cpu": 12.0,
                        "mem": 50.0,
                        "latency_p50": 25.0,
                        "latency_p90": 40.0,
                        "error_rate": 0.01,
                        "rps": 25.0,
                    },
                    "per_metric_normalized_eval": {
                        "model": {"macro_nmae_std": 0.25},
                        "naive_persistence": {"macro_nmae_std": 0.35},
                    },
                    "interventional_tests": {
                        "test_a_replica_scaleup": {"status": "PASS"},
                        "test_b_traffic_shedding": {"status": "PASS"},
                        "test_c_zero_action_baseline": {"status": "PASS"},
                    },
                    "zero_shot_no_covariates": {"overall": {"mae": 1.0}, "per_target": per_target},
                    "lora_with_covariates": {"overall": {"mae": 0.5}, "per_target": per_target},
                },
            }
        ),
        encoding="utf-8",
    )
    return meta_path


def test_docker_preflight_checks_daemon_and_intended_containers():
    res = preflight_docker_testbed(
        expected_containers=(
            "stage9-testbed-api-gateway-1",
            "stage9-testbed-worker-service-1",
            "stage9-testbed-prometheus-1",
            "stage9-testbed-postgres-db-1",
        )
    )
    assert res["reachable"] is True
    assert res["all_expected_running"] is True
    assert res["missing_expected"] == []


def test_verified_test_manifest_passes_and_gates_workflow_validation_stage(tmp_path: Path):
    manifest_path = _write_verified_test_manifest(tmp_path)
    gate = verify_chronos_model_artifact(str(manifest_path))
    assert gate["eval_verified"] is True

    wf = CausalTwinWorkflow(forecast_fn=lambda _h, _p, _c: {}, ranker_model=UtilityMLP())
    before = {"latency_p99": 200.0, "error_rate": 0.01, "queue_depth": 10.0, "cpu": 0.7, "mem": 0.5}
    after = {"latency_p99": 120.0, "error_rate": 0.005, "queue_depth": 5.0, "cpu": 0.5, "mem": 0.5}
    zeros = np.zeros((len(METRICS), 12), dtype="float32")

    with patch("data_pipeline.workflow.run_docker_fault_experiment", return_value={"mode": "dry_run"}) as mock_docker:
        # Unverified -> blocked even if execute_docker_live=True
        wf.run_validation_stage(
            cfg=WorkflowConfig(
                incident_id="inc-unverified",
                service="stage9-testbed-worker-service-1",
                query="latency",
                eval_verified=False,
                execute_docker_live=True,
            ),
            selected_forecast_median=zeros,
            observed_actual=zeros,
            before_means=before,
            after_means=after,
        )
        assert mock_docker.call_args.kwargs["execute_live"] is False

        # Verified + execute_docker_live=True -> live allowed when server_verification().verified is True
        from types import SimpleNamespace

        with patch.object(
            WorkflowConfig,
            "server_verification",
            return_value=SimpleNamespace(verified=gate["eval_verified"]),
        ):
            wf.run_validation_stage(
                cfg=WorkflowConfig(
                    incident_id="inc-verified",
                    service="stage9-testbed-worker-service-1",
                    query="latency",
                    eval_verified=gate["eval_verified"],
                    execute_docker_live=True,
                ),
                selected_forecast_median=zeros,
                observed_actual=zeros,
                before_means=before,
                after_means=after,
            )
            assert mock_docker.call_args.kwargs["execute_live"] is True


def test_controlled_fault_batch_runs_teardown_and_captures_three_windows(tmp_path: Path):
    manifest_path = _write_verified_test_manifest(tmp_path)
    gate = verify_chronos_model_artifact(str(manifest_path))
    assert gate["eval_verified"] is True

    specs = [
        DockerFaultSpec(
            service="worker-service",
            fault_type="cpu_pressure",
            duration_seconds=5,
            container_name="stage9-testbed-worker-service-1",
        ),
        DockerFaultSpec(
            service="worker-service",
            fault_type="latency_spike",
            duration_seconds=5,
            intensity=0.25,
            container_name="stage9-testbed-worker-service-1",
        ),
        DockerFaultSpec(
            service="worker-service",
            fault_type="container_restart",
            duration_seconds=5,
            container_name="stage9-testbed-worker-service-1",
        ),
    ]

    recorded_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def _fake_run(cmd, **_kwargs):
        recorded_cmds.append(cmd)
        return _FakeProc()

    def _capture(spec: DockerFaultSpec, phase: str) -> dict:
        return {
            "phase": phase,
            "service": spec.service,
            "fault_type": spec.fault_type,
            "latency_p99": 220.0 if phase == "fault_window" else 110.0,
            "error_rate": 0.015 if phase == "fault_window" else 0.004,
            "queue_depth": 18.0 if phase == "fault_window" else 6.0,
        }

    with patch("validation.docker_runner.shutil.which", return_value="docker"), patch(
        "validation.docker_runner.subprocess.run", side_effect=_fake_run
    ):
        batch = run_controlled_fault_batch(
            specs,
            execute_live=True,
            eval_verified=gate["eval_verified"],
            capture_telemetry_fn=_capture,
            min_washout_seconds=0.0,
        )

    assert batch["batch_executed_live"] is True
    assert batch["case_count"] == 3
    for case in batch["cases"]:
        assert case["pre_fault"]["phase"] == "pre_fault"
        assert case["fault_window"]["phase"] == "fault_window"
        assert case["post_intervention"]["phase"] == "post_intervention"
        assert case["execution"]["executed"] is True

    # Verify cleanup commands ran for cpu_pressure and latency_spike
    assert ["docker", "exec", "stage9-testbed-worker-service-1", "pkill", "-f", "stress-ng"] in recorded_cmds
    assert ["docker", "exec", "stage9-testbed-worker-service-1", "tc", "qdisc", "del", "dev", "eth0", "root"] in recorded_cmds


def test_controlled_fault_batch_records_validation_feedback_and_constraints():
    limits = OperationalLimits(
        service="worker-service",
        min_replicas=1,
        max_replicas=6,
        max_cpu=0.85,
        max_memory=0.85,
        max_hourly_cost=50.0,
        max_p99_latency_ms=150.0,
        max_error_rate=0.05,
        min_cpu_headroom=0.10,
        min_memory_headroom=0.10,
        cooldown_seconds=60,
        max_replica_change=2,
        allowed_actions=frozenset({"replica_scaling"}),
    )
    candidate = CandidateAction(
        action_id="replica_scaling:3",
        action_type="replica_scaling",
        utility_score=1.2,
        replicas_after=3,
        replica_change=1,
        hourly_cost=15.0,
        cpu_path=[0.45] * 12,
        memory_path=[0.40] * 12,
        p99_latency_path=[115.0] * 12,
        error_rate_path=[0.005] * 12,
        forecast_model_version="chronos2_lora_v1",
    )
    constraint_res = check_constraints(candidate, limits, verified_empty_history())
    assert constraint_res["feasible"] is True

    before = {"latency_p99": 220.0, "error_rate": 0.015, "queue_depth": 18.0, "cpu": 0.78, "mem": 0.52}
    after = {"latency_p99": 115.0, "error_rate": 0.004, "queue_depth": 6.0, "cpu": 0.45, "mem": 0.40}
    pred = np.full((len(METRICS), 12), 110.0, dtype="float32")
    actual = np.full((len(METRICS), 12), 115.0, dtype="float32")

    fb = apply_validation_feedback(
        predicted_median=pred,
        observed_actual=actual,
        before_means=before,
        after_means=after,
        intervention_cost=15.0,
    )
    assert fb["before_means"] == before
    assert fb["after_means"] == after
    assert fb["forecast_calibration_error"]["realized_mae"] == 5.0
    assert fb["forecast_calibration_error"]["realized_rmse"] == 5.0
    assert isinstance(fb["realized_utility"], float)


def test_washout_cooldown_steady_state_gate_and_episode_isolation(tmp_path: Path):
    specs = [
        DockerFaultSpec(service="worker-service", fault_type="cpu_pressure", container_name="stage9-testbed-worker-service-1"),
        DockerFaultSpec(service="worker-service", fault_type="latency_spike", container_name="stage9-testbed-worker-service-1"),
        DockerFaultSpec(service="worker-service", fault_type="container_restart", container_name="stage9-testbed-worker-service-1"),
    ]
    sleeps: list[float] = []
    steady_calls: list[str] = []

    def _steady_check(spec: DockerFaultSpec) -> bool:
        steady_calls.append(spec.fault_type)
        # Fail-closed on the third case
        return spec.fault_type != "container_restart"

    class _FakeProc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    store_path = tmp_path / "isolated_episodes.jsonl"
    with patch("validation.docker_runner.shutil.which", return_value="docker"), patch(
        "validation.docker_runner.subprocess.run", return_value=_FakeProc()
    ):
        batch = run_controlled_fault_batch(
            specs,
            execute_live=True,
            eval_verified=True,
            min_washout_seconds=DEFAULT_MIN_WASHOUT_SECONDS,
            sleep_fn=sleeps.append,
            steady_state_check_fn=_steady_check,
            episode_store_path=store_path,
            capture_telemetry_fn=lambda _s, phase: None if phase == "fault_window" else {"cpu": 0.4, "mem": 0.5, "latency_p99": 100.0, "error_rate": 0.002, "queue_depth": 4.0},
        )

    assert sleeps == [600.0, 600.0]
    assert steady_calls == ["latency_spike", "container_restart"]
    assert batch["cases"][2]["skipped_unsteady"] is True
    assert store_path.exists()

    iso_ok = validate_episode_isolation_from_forecasting(
        batch["isolated_records"],
        observational_episode_ids={"obs_boutique_001", "obs_boutique_002"},
    )
    assert iso_ok["isolated"] is True

    iso_leak = validate_episode_isolation_from_forecasting(
        batch["isolated_records"],
        observational_episode_ids={batch["isolated_records"][0]["episode_id"]},
    )
    assert iso_leak["isolated"] is False


def test_missingness_preservation_counterfactual_decomposition_and_sufficiency_gate():
    import math
    import warnings
    import pytest

    # Dropped scrapes (NaN) and all-NaN slices must not zero-fill or emit RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        means, counts = summarize_window_means(
            {
                "latency_p99": [100.0, float("nan"), 120.0],
                "error_rate": [0.01, float("nan"), float("nan")],
                "queue_depth": [5.0, 7.0, 9.0],
                "cpu": [float("nan"), float("nan"), float("nan")],
            }
        )
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert math.isclose(means["latency_p99"], 110.0)
    assert counts["latency_p99"] == 2
    assert counts["error_rate"] == 1
    assert counts["queue_depth"] == 3
    assert counts["cpu"] == 0 and math.isnan(means["cpu"])

    pred = np.array([[100.0, 100.0, 100.0]], dtype=float)
    obs = np.array([[105.0, float("nan"), 115.0]], dtype=float)

    # Non-zero tau_hat_residual must fail closed when training_allowed is False
    with pytest.raises(ValueError, match="tau_hat_residual must be 0.0"):
        apply_validation_feedback(
            predicted_median=pred,
            observed_actual=obs,
            before_means={"latency_p99": 200.0, "error_rate": 0.02, "queue_depth": 15.0},
            after_means=means,
            intervention_cost=10.0,
            y1_hat={"latency_p99": 110.0},
            y0_hat={"latency_p99": 190.0},
            delta_y_mech={"latency_p99": -75.0},
            tau_hat_residual={"latency_p99": -5.0},
        )

    # Mismatched additive identifiability must fail closed
    with pytest.raises(ValueError, match="identifiability"):
        apply_validation_feedback(
            predicted_median=pred,
            observed_actual=obs,
            before_means={"latency_p99": 200.0, "error_rate": 0.02, "queue_depth": 15.0},
            after_means=means,
            intervention_cost=10.0,
            y1_hat={"latency_p99": 130.0},
            y0_hat={"latency_p99": 190.0},
            delta_y_mech={"latency_p99": -75.0},
            tau_hat_residual={"latency_p99": 0.0},
        )

    valid_after_means = {k: v for k, v in means.items() if k != "cpu"}
    fb = apply_validation_feedback(
        predicted_median=pred,
        observed_actual=obs,
        before_means={"latency_p99": 200.0, "error_rate": 0.02, "queue_depth": 15.0},
        after_means=valid_after_means,
        intervention_cost=10.0,
        before_observed_counts={"latency_p99": 3, "error_rate": 3, "queue_depth": 3},
        after_observed_counts=counts,
        y1_hat={"latency_p99": 115.0},
        y0_hat={"latency_p99": 190.0},
        delta_y_mech={"latency_p99": -75.0},
        tau_hat_residual={"latency_p99": 0.0},
    )
    assert fb["forecast_calibration_error"]["realized_mae"] == 10.0
    assert fb["before_observed_counts"]["latency_p99"] == 3
    assert fb["after_observed_counts"]["latency_p99"] == 2
    assert fb["counterfactual_decomposition"]["y1_hat"] == {"latency_p99": 115.0}
    assert fb["counterfactual_decomposition"]["y0_hat"] == {"latency_p99": 190.0}
    assert fb["counterfactual_decomposition"]["delta_y_mech"] == {"latency_p99": -75.0}
    assert fb["counterfactual_decomposition"]["tau_hat_residual"] == {"latency_p99": 0.0}
    assert fb["ready_for_nnr_finetuning"] is False


def test_interval_isolation_jsonl_nan_roundtrip_and_mask_parity(tmp_path: Path):
    import math
    import pytest

    store_path = tmp_path / "strict_episodes.jsonl"
    ticks = iter([1000.0, 1005.0, 1015.0])
    with patch("validation.docker_runner.shutil.which", return_value="docker"):
        batch = run_controlled_fault_batch(
            [DockerFaultSpec(service="worker-service", fault_type="container_restart")],
            execute_live=False,
            eval_verified=False,
            episode_store_path=store_path,
            now_fn=lambda: next(ticks),
            capture_telemetry_fn=lambda _s, phase: None if phase == "fault_window" else {"cpu": 0.4, "mem": 0.5, "latency_p99": 100.0, "error_rate": 0.002, "queue_depth": 4.0},
        )

    raw_text = store_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    loaded = load_isolated_episode_store(store_path)
    assert len(loaded) == 3
    assert math.isnan(loaded[1]["cpu"]) and loaded[1]["obs_mask"]["cpu"] == 0

    # Time-interval overlap check catches observational slice within washout_padding_s even with disjoint IDs
    iso_overlap = validate_episode_isolation_from_forecasting(
        batch["isolated_records"],
        observational_episode_ids={"obs_other_id"},
        observational_windows=[{"service": "worker-service", "window_start_s": 1200.0, "window_end_s": 1500.0}],
        washout_padding_s=600.0,
    )
    assert iso_overlap["isolated"] is False
    assert len(iso_overlap["interval_overlaps"]) == 3

    iso_far = validate_episode_isolation_from_forecasting(
        batch["isolated_records"],
        observational_episode_ids={"obs_other_id"},
        observational_windows=[{"service": "worker-service", "window_start_s": 2000.0, "window_end_s": 2500.0}],
        washout_padding_s=600.0,
    )
    assert iso_far["isolated"] is True

    # Mask parity across models
    obs = np.array([[10.0, 20.0, 30.0]], dtype=float)
    preds = {
        "chronos2": np.array([[10.0, 22.0, 30.0]], dtype=float),
        "cloud_lstm": np.array([[12.0, float("nan"), 30.0]], dtype=float),
    }
    paired = compute_paired_model_metrics(obs, preds)
    # Both evaluated strictly on indices 0 and 2 (intersection of finite masks)
    assert paired["chronos2"]["realized_mae"] == 0.0
    assert paired["cloud_lstm"]["realized_mae"] == 1.0

    with pytest.raises(ValueError, match="Unexpected non-finite prediction"):
        compute_paired_model_metrics(obs, preds, active_mask=np.array([[True, True, True]]))
