"""Offline tests for Chronos-2 leakage prevention, normalized eval, verification gates, and Tests A/B/C."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chronous.dataset import (
    audit_group_split,
    compute_training_normalization_stats,
    split_by_episode,
    validate_chronos_dataset_provenance,
)
from chronous.evaluate import (
    compute_per_metric_normalized_errors,
    evaluate_pipeline_normalized,
    verify_chronos_model_artifact,
)
from chronous.interventional_tests import (
    run_test_a_replica_scaleup,
    run_test_b_traffic_shedding,
    run_test_c_zero_action_baseline,
)
from chronous.schemas import CTX_LEN, PRED_LEN, QUANTILES, TARGETS
from validation.stage9c_runner import PILOT_TRAINING_RESTRICTION, build_stage9c_dataset


def _make_df(n_episodes: int = 6, *, with_family: bool = False) -> pd.DataFrame:
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rows = []
    rng = np.random.default_rng(7)
    for ep in range(n_episodes):
        fam = f"fam_{ep // 2}" if with_family else None
        for i in range(40):
            row = {
                "episode_id": f"ep_{ep}",
                "timestamp": (start + timedelta(seconds=5 * i)).isoformat(),
                "service": "svc-a",
                "item_id": f"ep_{ep}_svc-a",
                "cpu": float(30.0 + ep * 5.0 + rng.normal(0, 1)),
                "mem": float(100.0 + ep * 10.0 + rng.normal(0, 1)),
                "latency_p50": float(28.0 + ep * 3.0 + rng.normal(0, 1)),
                "latency_p90": float(40.0 + ep * 4.0 + rng.normal(0, 1)),
                "error_rate": 0.0,
                "rps": float(200.0 + rng.normal(0, 5)),
                "replicas": 2.0,
                "cpu_limit": 1.0,
                "mem_limit": 512.0,
                "fault_active": 1.0 if i >= 20 else 0.0,
            }
            if fam is not None:
                row["scenario_family"] = fam
            rows.append(row)
    return pd.DataFrame(rows)


def test_01_incident_level_split_isolation() -> None:
    df = _make_df(n_episodes=6)
    tr, va, te, _ = split_by_episode(df, seed=42)
    audit = audit_group_split(tr, va, te)
    assert audit["passed"] is True
    assert set(tr["episode_id"]).isdisjoint(set(va["episode_id"]))
    assert set(tr["episode_id"]).isdisjoint(set(te["episode_id"]))
    assert set(va["episode_id"]).isdisjoint(set(te["episode_id"]))

    # Fewer than 3 episodes must fail closed
    small = _make_df(n_episodes=2)
    with pytest.raises(ValueError, match="At least 3 independent"):
        split_by_episode(small, seed=42)


def test_02_detect_train_test_episode_overlap() -> None:
    df = _make_df(n_episodes=4)
    tr = df[df["episode_id"].isin(["ep_0", "ep_1", "ep_2"])]
    va = df[df["episode_id"].isin(["ep_2"])]
    te = df[df["episode_id"].isin(["ep_3", "ep_0"])]
    audit = audit_group_split(tr, va, te)
    assert audit["passed"] is False
    assert any("episode_overlap_train_test" in i for i in audit["issues"])
    assert any("episode_overlap_train_val" in i for i in audit["issues"])


def test_03_detect_scenario_family_leakage() -> None:
    df = _make_df(n_episodes=6, with_family=True)
    # Split by episode_id allows same scenario_family across splits; audit_group_split detects it
    tr = df[df["episode_id"].isin(["ep_0", "ep_2"])]
    va = df[df["episode_id"].isin(["ep_1", "ep_3"])]
    te = df[df["episode_id"].isin(["ep_4", "ep_5"])]
    audit = audit_group_split(tr, va, te, check_scenario_family=True)
    assert audit["passed"] is False
    assert any("scenario_family_overlap_train_val" in i for i in audit["issues"])

    # Grouping by scenario_family isolates families cleanly
    tr2, va2, te2, _ = split_by_episode(df, seed=42, group_col="scenario_family")
    audit2 = audit_group_split(tr2, va2, te2, group_col="scenario_family", check_scenario_family=True)
    assert audit2["passed"] is True


def test_04_training_only_normalization_statistics() -> None:
    df = _make_df(n_episodes=6)
    tr = df[df["episode_id"].isin(["ep_0", "ep_1"])].copy()
    te = df[df["episode_id"].isin(["ep_4", "ep_5"])].copy()
    # Extreme shift in test split must NOT affect training stats
    te["cpu"] = te["cpu"] + 1000.0
    stats_tr = compute_training_normalization_stats(tr, targets=TARGETS)
    assert stats_tr["cpu"]["mean"] < 100.0
    assert stats_tr["cpu"]["n"] == len(tr)


def test_05_nmae_and_smape_calculations() -> None:
    train_stats = {
        "cpu": {"std": 10.0, "iqr": 8.0},
        "mem": {"std": 20.0, "iqr": 16.0},
        "latency_p50": {"std": 4.0, "iqr": 3.0},
        "latency_p90": {"std": 5.0, "iqr": 4.0},
        "error_rate": {"std": 2.0, "iqr": 1.0},
        "rps": {"std": 50.0, "iqr": 40.0},
    }
    y_true = np.full((1, len(TARGETS), 4), 100.0, dtype=float)
    y_pred = np.full((1, len(TARGETS), 4), 110.0, dtype=float)
    res = compute_per_metric_normalized_errors(y_true, y_pred, train_stats, targets=TARGETS)
    assert math.isclose(res["per_target"]["cpu"]["mae"], 10.0, abs_tol=1e-6)
    assert math.isclose(res["per_target"]["cpu"]["nmae_std"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["per_target"]["cpu"]["nmae_iqr"], 1.25, abs_tol=1e-6)
    # sMAPE(100, 110) = 200 * 10 / 210 = 9.52381
    assert math.isclose(res["per_target"]["cpu"]["smape"], 200.0 * 10.0 / 210.0, abs_tol=1e-4)
    assert res["macro_nmae_std"] is not None


def test_06_constant_and_near_zero_metric_handling() -> None:
    train_stats = {
        "cpu": {"std": 10.0, "iqr": 8.0},
        "mem": {"std": 0.0, "iqr": 0.0},  # constant
        "latency_p50": {"std": 4.0, "iqr": 3.0},
        "latency_p90": {"std": 5.0, "iqr": 4.0},
        "error_rate": {"std": 0.0, "iqr": 0.0},  # constant & near-zero
        "rps": {"std": 50.0, "iqr": 40.0},
    }
    y_true = np.zeros((1, len(TARGETS), 4), dtype=float)
    y_pred = np.zeros((1, len(TARGETS), 4), dtype=float)
    y_true[:, 0, :] = 40.0
    y_pred[:, 0, :] = 50.0
    res = compute_per_metric_normalized_errors(y_true, y_pred, train_stats, targets=TARGETS)
    assert res["per_target"]["error_rate"]["nmae_std"] is None
    assert res["per_target"]["error_rate"]["smape"] == 0.0
    assert "error_rate" in res["constant_or_near_constant_metrics"]
    assert "mem" in res["constant_or_near_constant_metrics"]


def test_07_and_08_checkpoint_rejected_without_evidence_and_no_manual_bypass(tmp_path: Path) -> None:
    meta_path = tmp_path / "model_metadata.json"
    # Even if manual eval_verified / validation_passed flags are injected, gate must reject missing evidence
    meta_path.write_text(
        json.dumps(
            {
                "data_hash": "abc123",
                "eval_verified": True,
                "validation_passed": True,
                "metrics": {
                    "episode_count": 5,
                    "row_count": 500,
                    "inverse_scaling_verified": True,
                    "action_sensitivity_passed": True,
                    "target_stds": {"cpu": 5.0},
                    "zero_shot_no_covariates": {"overall": {"mae": 10.0}},
                    "lora_with_covariates": {"overall": {"mae": 5.0}, "per_target": {"cpu": {"mae": 5.0}}},
                },
            }
        ),
        encoding="utf-8",
    )
    res = verify_chronos_model_artifact(str(meta_path))
    assert res["eval_verified"] is False
    assert any("group_split_audit_passed" in i for i in res["issues"])
    assert any("interventional_tests" in i for i in res["issues"])


def _make_intervention_episode(
    ep_id: str,
    *,
    pre_rep: float = 2.0,
    post_rep: float = 4.0,
    pre_rps: float = 200.0,
    post_rps: float = 200.0,
    pre_lat: float = 80.0,
    post_lat: float = 45.0,
    pre_cpu: float = 80.0,
    post_cpu: float = 80.0,
) -> dict:
    hist = np.zeros((len(TARGETS), 12), dtype="float32")
    hist[TARGETS.index("cpu"), :] = pre_cpu
    hist[TARGETS.index("mem"), :] = 100.0
    hist[TARGETS.index("latency_p50"), :] = pre_lat * 0.7
    hist[TARGETS.index("latency_p90"), :] = pre_lat
    hist[TARGETS.index("error_rate"), :] = 0.0
    hist[TARGETS.index("rps"), :] = pre_rps

    truth = np.zeros((len(TARGETS), PRED_LEN), dtype="float32")
    truth[TARGETS.index("cpu"), :] = post_cpu
    truth[TARGETS.index("mem"), :] = 100.0
    truth[TARGETS.index("latency_p50"), :] = post_lat * 0.7
    truth[TARGETS.index("latency_p90"), :] = post_lat
    truth[TARGETS.index("error_rate"), :] = 0.0
    truth[TARGETS.index("rps"), :] = post_rps

    return {
        "episode_id": ep_id,
        "is_post_action": True,
        "input": {
            "target": hist,
            "past_covariates": {"replicas": np.full(12, pre_rep, dtype="float32")},
            "future_covariates": {"replicas": np.full(PRED_LEN, post_rep, dtype="float32")},
        },
        "truth": truth,
    }


class _DirectionalMockPipe:
    def predict(self, inputs, prediction_length=PRED_LEN):
        out = []
        p50_idx = TARGETS.index("latency_p50")
        p90_idx = TARGETS.index("latency_p90")
        rps_idx = TARGETS.index("rps")
        for inp in inputs:
            hist = inp["target"]
            pre_lat = float(np.mean(hist[p90_idx]))
            pre_rps = float(np.mean(hist[rps_idx]))
            post_rep = float(np.mean(inp["future_covariates"]["replicas"]))
            pre_rep = float(np.mean(inp["past_covariates"]["replicas"]))
            arr = np.zeros((len(TARGETS), len(QUANTILES), prediction_length), dtype="float32")
            # Respond to replica scale-up with lower latency
            lat_pred = pre_lat * (pre_rep / max(post_rep, 1.0)) if post_rep > pre_rep else pre_lat * 0.75
            arr[TARGETS.index("cpu"), :, :] = float(np.mean(hist[TARGETS.index("cpu")]))
            arr[TARGETS.index("mem"), :, :] = 100.0
            arr[p50_idx, :, :] = lat_pred * 0.7
            arr[p90_idx, :, :] = lat_pred
            arr[rps_idx, :, :] = pre_rps * 0.7 if post_rep == pre_rep else pre_rps
            out.append(arr)
        return out


def test_09_replica_scaling_directional_test() -> None:
    pipe = _DirectionalMockPipe()
    eps = [_make_intervention_episode(f"heldout_rep_{i}") for i in range(3)]
    res = run_test_a_replica_scaleup(pipe, eps, excluded_train_val_episodes={"train_ep_1"})
    assert res["status"] == "PASS"
    assert res["n_episodes"] == 3
    assert res["latency_directional_consistency"] == 1.0
    assert res["measured_delta_latency"]["mean"] < 0
    assert res["predicted_delta_latency"]["mean"] < 0


def test_10_traffic_shedding_directional_test() -> None:
    pipe = _DirectionalMockPipe()
    eps = [
        _make_intervention_episode(
            f"heldout_shed_{i}",
            pre_rep=2.0,
            post_rep=2.0,
            pre_rps=200.0,
            post_rps=140.0,
            pre_lat=80.0,
            post_lat=55.0,
        )
        for i in range(3)
    ]
    res = run_test_b_traffic_shedding(pipe, eps, excluded_train_val_episodes={"train_ep_1"})
    assert res["status"] == "PASS"
    assert res["queue_depth_status"] == "NOT_INSTRUMENTED"
    assert res["rps_directional_consistency"] == 1.0


def test_11_and_12_post_intervention_only_and_fair_comparison() -> None:
    pipe = _DirectionalMockPipe()
    steady_window = _make_intervention_episode("heldout_steady")
    steady_window["is_post_action"] = False

    post_windows = [
        _make_intervention_episode(f"heldout_post_{i}", post_lat=40.0)
        for i in range(3)
    ] + [steady_window]

    train_stats = {t: {"std": 10.0, "iqr": 8.0} for t in TARGETS}
    res = run_test_c_zero_action_baseline(
        finetuned_pipe=pipe,
        pretrained_pipe=pipe,
        post_action_windows=post_windows,
        train_stats=train_stats,
        excluded_train_val_episodes={"train_ep_1"},
    )
    # Steady-state window must be excluded: only 3 post-action windows evaluated
    assert res["n_windows"] == 3
    assert res["n_episodes"] == 3
    assert res["status"] == "PASS"
    assert res["naive_persistence"]["n_windows"] == 3


def test_13_insufficient_independent_episodes_prevents_pass() -> None:
    pipe = _DirectionalMockPipe()
    eps = [_make_intervention_episode("only_1"), _make_intervention_episode("only_2")]
    res = run_test_a_replica_scaleup(pipe, eps, min_episodes=3)
    assert res["status"] == "FAIL"
    assert "insufficient_independent_episodes" in res["reason"]


def test_14_reject_ineligible_stage9c_exploratory_data(tmp_path: Path) -> None:
    pilot_root = tmp_path / "stage9c_pilot_v1"
    build_stage9c_dataset(
        [],
        output_root=pilot_root,
        evidence_status="exploratory_pilot",
        training_eligible=False,
        training_restriction=PILOT_TRAINING_RESTRICTION,
    )
    ok, reason, _ = validate_chronos_dataset_provenance(pilot_root, for_training=True)
    assert ok is False
    assert "training_rejected" in reason
