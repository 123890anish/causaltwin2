"""Tests for incident classification, negative-utility gating, and decision reporting."""

from __future__ import annotations

from pathlib import Path

from chat.views import _classify_incident_from_prompt
from chronous.evaluate import validate_forecast_evaluation
from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)
from optimization.config import load_limits
from optimization.history import verified_empty_history
from optimization.optimizer import optimize_interventions
from optimization.schemas import ActionHistory, CandidateAction
from validation.docker_runner import DockerFaultSpec, run_docker_fault_experiment

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "optimization" / "configs" / "payment-service.yaml"


def _feasible_cand(action_id: str, utility: float) -> CandidateAction:
    return CandidateAction(
        action_id=action_id,
        action_type="scale_replicas",
        utility_score=utility,
        replicas_after=4,
        replica_change=2,
        hourly_cost=40.0,
        cpu_path=[0.4, 0.5],
        memory_path=[0.4, 0.5],
        p99_latency_path=[120.0, 140.0],
        error_rate_path=[0.002, 0.003],
        forecast_model_version="chronos2_v1",
    )


def test_negative_utility_never_recommended_and_returns_no_beneficial_action() -> None:
    lim = load_limits(CONFIG_PATH)
    c1 = _feasible_cand("scale_replicas:payment-service:a", -0.83)
    c2 = _feasible_cand("scale_replicas:payment-service:b", -1.20)

    decision = optimize_interventions([c1, c2], lim, verified_empty_history())
    assert decision["status"] == "no_beneficial_action"
    assert decision["selected_action"] is None
    assert decision["beneficial_recommendation"] is None
    assert decision["highest_ranked_candidate"] == c1.action_id
    assert decision["highest_ranked_diagnostic"]["label"] == "Best-ranked candidate, not recommended"
    assert decision["execution_status"] == "blocked_by_safety_controls"

    # Human report must match: no beneficial action, selected_decision.action is None
    opt_ev = OptimizationEvidence(
        selected_action=decision["selected_action"],
        action_type=decision["action_type"],
        utility_score=decision["utility_score"],
        status=decision["status"],
        constraints_checked=decision["constraints_checked"],
        highest_ranked_diagnostic=decision["highest_ranked_diagnostic"],
        feasible_candidates=decision["feasible_candidates"],
        beneficial_candidates=decision["beneficial_candidates"],
    )
    rep = build_report(EvidenceBundle(None, None, None, opt_ev))
    hv = rep["human_view"]
    assert hv["beneficial_action_exists"] is False
    assert hv["selected_decision"]["action"] is None
    assert hv["execution_status"] == "No beneficial action found"
    assert hv["diagnostic_details"]["highest_ranked_diagnostic"]["label"] == "Best-ranked candidate, not recommended"


def test_aws_deployment_incident_not_classified_as_runtime_traffic_anomaly() -> None:
    res = _classify_incident_from_prompt(
        "I have a problem in AWS deployment through the Bean pipeline."
    )
    assert res["is_deployment_issue"] is True
    assert res["subtype"] == "elastic_beanstalk_deployment_failure"
    assert res["incident_classification"] == "deployment_issue_unverified"
    for item in (
        "pipeline execution status",
        "failed deployment stage",
        "build logs",
        "Elastic Beanstalk events",
        "application logs",
        "health-check results",
    ):
        assert item in res["missing_evidence"]


def test_forecast_validation_blocks_automated_execution_when_incomplete() -> None:
    fv = validate_forecast_evaluation(
        has_episode_split=False,
        target_stds={"cpu": 10.0, "latency_p95": 0.0},
        inverse_scaling_verified=False,
        has_baseline_comparison=True,
        per_target_metrics={"cpu": {"mae": 0.1}},
        eval_sample_count=4,
    )
    assert fv["eval_verified"] is False
    assert fv["status"] == "forecast_evaluation_unverified"
    assert any("zero/constant target variance" in i for i in fv["issues"])

    rep = build_report(
        EvidenceBundle(
            causal=CausalEvidence("cpu", "payment-service", ["payment-service"], "lag=1", p_value=0.01),
            intervention=InterventionEvidence("scale_replicas", "latency_p99", -10.0, (-20.0, -2.0), "backdoor", {"placebo": {"passed": True}}),
            forecast=ForecastEvidence(
                metrics=["latency_p99"],
                quantile_levels=[0.1, 0.5, 0.9],
                baseline={"latency_p99": {"p10": [180.0], "p50": [200.0], "p90": [220.0]}},
                intervention={"latency_p99": {"p10": [140.0], "p50": [160.0], "p90": [180.0]}},
                horizon=1,
                eval_verified=fv["eval_verified"],
            ),
            optimization=OptimizationEvidence("scale_replicas:1", "scale_replicas", 0.5, "SELECTED", ["cpu_limit"]),
        )
    )
    assert rep["execution_status"] == "blocked_by_safety_controls"
    assert rep["human_view"]["beneficial_action_exists"] is False
    assert rep["human_view"]["selected_decision"]["action"] is None
    assert rep["human_view"]["safety_validation"]["forecast_status"] == "forecast_evaluation_unverified"


def test_failed_refutation_and_ci_including_zero_disclosed() -> None:
    rep = build_report(
        EvidenceBundle(
            causal=CausalEvidence("cpu", "payment-service", ["api-gateway", "payment-service"], "lag=1", p_value=0.02),
            intervention=InterventionEvidence(
                "scale_replicas",
                "latency_p99",
                -5.0,
                (-15.0, +5.0),  # CI includes zero -> inconclusive
                "backdoor",
                {"placebo_treatment": {"passed": False, "p_value": 0.01}},
            ),
            forecast=ForecastEvidence(
                metrics=["latency_p99"],
                quantile_levels=[0.1, 0.5, 0.9],
                baseline={"latency_p99": {"p10": [180.0], "p50": [200.0], "p90": [220.0]}},
                intervention={"latency_p99": {"p10": [140.0], "p50": [160.0], "p90": [180.0]}},
                horizon=1,
                eval_verified=True,
            ),
            optimization=OptimizationEvidence("scale_replicas:1", "scale_replicas", 0.6, "SELECTED", ["cpu_limit"]),
        )
    )
    causal_summary = rep["human_view"]["layer_explanations"]["causal_analysis"]["summary"].lower()
    assert "includes zero" in causal_summary
    assert "inconclusive" in causal_summary
    assert "failed or disagreed" in causal_summary
    assert rep["execution_status"] == "blocked_by_safety_controls"


def test_dry_run_makes_no_live_infrastructure_changes() -> None:
    res = run_docker_fault_experiment(
        DockerFaultSpec(service="aws-deployment-service", fault_type="container_restart"),
        execute_live=False,
    )
    assert res["executed"] is False
    assert res["mode"] == "dry_run"
