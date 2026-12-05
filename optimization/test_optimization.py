"""Safety and wiring tests for the constrained optimization layer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from NNR.model import UtilityMLP
from NNR.schema import FEATURE_NAMES, METRICS
from NNR.service import rank_interventions
from optimization.adapter import to_candidate_action
from optimization.config import load_limits
from optimization.constraints import check_constraints
from optimization.history import history_with_actions, verified_empty_history
from optimization.optimizer import optimize_interventions
from optimization.schemas import ActionHistory, CandidateAction

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "payment-service.yaml"


def _valid_action(**overrides) -> CandidateAction:
    base = dict(
        action_id="scale_replicas:payment-service:1",
        action_type="scale_replicas",
        utility_score=0.8,
        replicas_after=4,
        replica_change=2,
        hourly_cost=40.0,
        cpu_path=[0.4, 0.5, 0.55],
        memory_path=[0.45, 0.5, 0.55],
        p99_latency_path=[120.0, 140.0, 150.0],
        error_rate_path=[0.002, 0.003, 0.002],
        forecast_model_version="chronos2_v1",
        utility_basis="calibrated_measured",
    )
    base.update(overrides)
    return CandidateAction(**base)


def test_missing_forecast_fails_closed() -> None:
    lim = load_limits(CONFIG_PATH)
    res = check_constraints(_valid_action(cpu_path=None), lim, verified_empty_history())
    assert res["feasible"] is False
    assert any(v.startswith("MISSING_DATA:CPU") for v in res["violations"])


def test_nan_in_path_rejected() -> None:
    lim = load_limits(CONFIG_PATH)
    res = check_constraints(
        _valid_action(p99_latency_path=[100.0, float("nan"), 110.0]),
        lim,
        verified_empty_history(),
    )
    assert res["feasible"] is False
    assert any("LATENCY" in v for v in res["violations"])


def test_mid_horizon_spike_rejected() -> None:
    lim = load_limits(CONFIG_PATH)
    # OK at t=0 (120ms), spikes to 350ms (> 300ms SLO) mid-horizon
    path = [120.0] * 17 + [350.0] + [130.0] * 6
    res = check_constraints(_valid_action(p99_latency_path=path), lim, verified_empty_history())
    assert res["feasible"] is False
    assert "LATENCY_SLO_VIOLATION" in res["violations"]


def test_cooldown_blocks_then_releases() -> None:
    lim = load_limits(CONFIG_PATH)
    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    hist = history_with_actions(
        [
            {
                "action_id": "scale_replicas:payment-service:1",
                "action_type": "scale_replicas",
                "executed_at": t0,
                "service": "payment-service",
                "idempotency_key": "cooldown-test",
            }
        ],
        service="payment-service",
    )

    blocked = check_constraints(
        _valid_action(), lim, hist, now=t0 + timedelta(seconds=120)
    )
    assert blocked["feasible"] is False
    assert "COOLDOWN_ACTIVE" in blocked["violations"]

    released = check_constraints(
        _valid_action(), lim, hist, now=t0 + timedelta(seconds=301)
    )
    assert released["feasible"] is True


def test_destination_capacity_blocks_shift() -> None:
    lim = load_limits(CONFIG_PATH)
    act = _valid_action(
        action_id="traffic_shift:payment-service:1",
        action_type="traffic_shift",
        replica_change=0,
        replicas_after=2,
        dest_cpu_path=[0.5, 0.85, 0.6],  # exceeds max_cpu=0.80
        dest_memory_path=[0.4, 0.5, 0.5],
    )
    res = check_constraints(act, lim, verified_empty_history())
    assert res["feasible"] is False
    assert "DESTINATION_CAPACITY_EXCEEDED" in res["violations"]


def test_highest_score_infeasible_never_selected() -> None:
    lim = load_limits(CONFIG_PATH)
    bad_high = _valid_action(
        action_id="high_score_unsafe",
        utility_score=0.99,
        cpu_path=[0.90, 0.92, 0.91],  # breaches max_cpu=0.80
    )
    safe_lower = _valid_action(
        action_id="safe_lower",
        utility_score=0.60,
    )
    decision = optimize_interventions([bad_high, safe_lower], lim, verified_empty_history())
    assert decision["status"] == "SELECTED"
    assert decision["selected_action"] == "safe_lower"
    assert decision["rejected_actions"][0]["action_id"] == "high_score_unsafe"


def test_all_infeasible_returns_no_action() -> None:
    lim = load_limits(CONFIG_PATH)
    bad = _valid_action(hourly_cost=999.0)  # over budget=100
    decision = optimize_interventions([bad], lim, verified_empty_history())
    assert decision["status"] == "NO_FEASIBLE_ACTION"
    assert decision["selected_action"] is None


def test_percent_vs_fraction_units() -> None:
    lim = load_limits(CONFIG_PATH)
    assert lim.max_cpu == 0.80
    assert lim.max_memory == 0.85
    assert lim.min_cpu_headroom == 0.20
    assert lim.min_memory_headroom == 0.15

    # Passing 80.0 (percent) without normalization must fail CPU_LIMIT_EXCEEDED
    res_pct = check_constraints(_valid_action(cpu_path=[80.0, 80.0]), lim, verified_empty_history())
    assert res_pct["feasible"] is False
    assert "CPU_LIMIT_EXCEEDED" in res_pct["violations"]


def test_end_to_end_nnr_to_optimizer_wiring() -> None:
    lim = load_limits(CONFIG_PATH)

    def _mock_forecast(_h, _pa, cands: dict):
        out = {}
        for name, params in cands.items():
            arr = np.zeros((len(METRICS), 3, 12), dtype="float32")
            reps = float(params.get("replicas", 2))
            cpu = max(0.25, 0.70 - 0.08 * (reps - 2.0))
            mem = 0.50
            lat = max(50.0, 220.0 - 25.0 * (reps - 2.0))
            err = 0.005
            rps = 200.0
            qd = 15.0
            for idx, v in enumerate([cpu, mem, lat, err, rps, qd]):
                arr[idx, 0, :] = v * 0.9
                arr[idx, 1, :] = v
                arr[idx, 2, :] = v * 1.05
            out[name] = arr
        return out

    state = {
        "replicas": 2,
        "max_replicas": 6,
        "pool_size": 10,
        "max_pool": 40,
        "cost_per_replica": 5.0,
        "cost_per_dropped_request_frac": 10.0,
        "cost_per_param_change": 1.0,
    }
    limits_nnr = {"cpu_sat": 0.80, "mem_sat": 0.85, "latency_slo": 300.0, "error_slo": 0.01}
    ctx = {"quantile_levels": [0.1, 0.5, 0.9]}

    scored = rank_interventions(
        "payment-service",
        state,
        np.zeros((6, 192), dtype="float32"),
        {},
        limits_nnr,
        ctx,
        _mock_forecast,
        UtilityMLP(),
    )
    actions = [
        to_candidate_action(
            item["intervention"],
            scored["raw_forecasts"][item["forecast_key"]],
            ctx["quantile_levels"],
            item["score"],
            current_replicas=2,
            cost_per_replica_hour=5.0,
            base_cost=20.0,
            model_version="chronos2_v1",
        )
        for item in scored["ranked"]
    ]
    for action in actions:
        action.utility_basis = "calibrated_measured"
    decision = optimize_interventions(actions, lim, verified_empty_history())
    assert decision["status"] == "SELECTED"
    assert decision["execution_status"] == "pending_human_approval"
    assert decision["auto_execute"] is False
