"""Layer 4 (Decision Layer) pytest suite covering optimization, safety, and explanation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)
from optimization.config import load_limits
from optimization.constraints import check_constraints
from optimization.history import verified_empty_history
from optimization.optimizer import optimize_interventions
from optimization.schemas import ActionHistory, CandidateAction
from validation.docker_runner import DockerFaultSpec, run_docker_fault_experiment

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "optimization" / "configs" / "payment-service.yaml"


def _cand(**overrides) -> CandidateAction:
    base = dict(
        action_id="scale_replicas:payment-service:base",
        action_type="scale_replicas",
        utility_score=0.5,
        replicas_after=4,
        replica_change=2,
        hourly_cost=40.0,
        cpu_path=[0.4, 0.5],
        memory_path=[0.4, 0.5],
        p99_latency_path=[120.0, 140.0],
        error_rate_path=[0.002, 0.003],
        forecast_model_version="chronos2_v1",
        utility_basis="calibrated_measured",
    )
    base.update(overrides)
    return CandidateAction(**base)


@pytest.mark.parametrize(
    "overrides,expected_violation",
    [
        ({"replicas_after": 1, "replica_change": -1}, "BELOW_MIN_REPLICAS"),
        ({"replicas_after": 10, "replica_change": 2}, "REPLICA_LIMIT_EXCEEDED"),
        ({"replicas_after": 6, "replica_change": 4}, "REPLICA_STEP_LIMIT_EXCEEDED"),
        ({"memory_path": [0.5, 0.90]}, "MEMORY_LIMIT_EXCEEDED"),
        ({"error_rate_path": [0.002, 0.05]}, "ERROR_RATE_SLO_VIOLATION"),
        ({"action_type": "arbitrary_restart"}, "ACTION_NOT_ALLOWED"),
        ({"utility_score": float("nan")}, "MISSING_DATA:UTILITY"),
        ({"utility_score": float("inf")}, "MISSING_DATA:UTILITY"),
    ],
)
def test_hard_constraints_and_fail_closed_safety(overrides: dict, expected_violation: str) -> None:
    lim = load_limits(CONFIG_PATH)
    res = check_constraints(_cand(**overrides), lim, verified_empty_history())
    assert res["feasible"] is False
    assert any(expected_violation in v for v in res["violations"])


def test_equal_utility_tie_breaking_and_idempotency() -> None:
    lim = load_limits(CONFIG_PATH)
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    expensive = _cand(action_id="exp", utility_score=0.75, hourly_cost=60.0, replica_change=2)
    cheaper = _cand(action_id="cheap", utility_score=0.75, hourly_cost=30.0, replica_change=1)

    d1 = optimize_interventions([expensive, cheaper], lim, verified_empty_history(), now=now)
    d2 = optimize_interventions([expensive, cheaper], lim, verified_empty_history(), now=now)
    assert d1 == d2
    assert d1["selected_action"] == "cheap"
    assert d1["execution_status"] == "pending_human_approval"
    assert d1["auto_execute"] is False


def test_positive_score_does_not_authorize_auto_exec_when_evidence_incomplete() -> None:
    bundle = EvidenceBundle(
        causal=CausalEvidence("cpu", "payment-service", ["api-gateway", "payment-service"], "lag=1", p_value=0.001),
        intervention=InterventionEvidence("scale_replicas", "latency_p99", -20.0, (-30.0, -10.0), "backdoor", {"placebo": {"passed": True}}),
        forecast=ForecastEvidence(
            metrics=["latency_p99"],
            quantile_levels=[0.1, 0.5, 0.9],
            baseline={"latency_p99": {"p10": [180.0], "p50": [200.0], "p90": [220.0]}},
            intervention={"latency_p99": {"p10": [140.0], "p50": [160.0], "p90": [180.0]}},
            horizon=1,
            eval_verified=False,  # unverified forecast!
        ),
        optimization=OptimizationEvidence("scale_replicas:1", "scale_replicas", 0.95, "SELECTED", ["cpu_limit"]),
    )
    rep = build_report(bundle)
    assert rep["explanation_status"] == "partial_evidence"
    assert rep["execution_status"] == "blocked_by_safety_controls"


def test_docker_dry_run_never_mutates_containers() -> None:
    res = run_docker_fault_experiment(
        DockerFaultSpec(service="payment-service", fault_type="cpu_pressure"),
        execute_live=False,
    )
    assert res["executed"] is False
    assert res["mode"] == "dry_run"
