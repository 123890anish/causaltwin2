"""Comprehensive tests for human-understandable explanations and dual-view consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causal_engine.registry import get_scenario_definition
from causal_engine.schemas import ScenarioCategory
from causal_engine.tests import generate_scenario_telemetry
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)
from NNR.schema import METRICS


def _forecast_fn(_h, _pa, cands: dict):
    out = {}
    for name, params in cands.items():
        arr = np.zeros((len(METRICS), 3, 8), dtype="float32")
        reps = float(params.get("replicas", 2))
        for idx, v in enumerate([0.45, 0.50, max(50.0, 200.0 - 20.0 * (reps - 2)), 0.004, 200.0, 10.0]):
            arr[idx, 0, :] = v * 0.9
            arr[idx, 1, :] = v
            arr[idx, 2, :] = v * 1.05
        out[name] = arr
    return out


def test_empty_evidence_reported_honestly() -> None:
    rep = build_report(EvidenceBundle(None, None, None, None))
    hv = rep["human_view"]
    assert hv["execution_status"] == "Insufficient evidence"
    assert hv["executed"] is False
    assert "not sufficient" in hv["incident_summary"].lower()
    assert "no reliable causal driver" in hv["layer_explanations"]["causal_analysis"]["summary"].lower()
    assert "no counterfactual forecast" in hv["predicted_outcomes"].lower()
    assert "no action was executed" in hv["post_execution_results"].lower()


def test_failed_refutation_and_unverified_forecast_clearly_communicated() -> None:
    bundle = EvidenceBundle(
        causal=CausalEvidence("cpu", "payment-service", ["api-gateway", "payment-service"], "lag=1", p_value=0.002),
        intervention=InterventionEvidence(
            "scale_replicas",
            "latency_p99",
            -25.0,
            (-40.0, -10.0),
            "backdoor",
            {"placebo_treatment": {"passed": False, "p_value": 0.01}},
        ),
        forecast=ForecastEvidence(
            metrics=["latency_p99"],
            quantile_levels=[0.1, 0.5, 0.9],
            baseline={"latency_p99": {"p10": [180.0], "p50": [200.0], "p90": [220.0]}},
            intervention={"latency_p99": {"p10": [140.0], "p50": [160.0], "p90": [180.0]}},
            horizon=1,
            eval_verified=False,
        ),
        optimization=OptimizationEvidence(
            selected_action="scale_replicas:payment-service:1",
            action_type="scale_replicas",
            utility_score=0.72,
            status="SELECTED",
            constraints_checked=["cpu_limit", "latency_slo"],
            rejected=[{"action_id": "rate_limit:1", "violations": ["BUDGET_LIMIT_EXCEEDED"]}],
        ),
    )
    rep = build_report(bundle)
    hv = rep["human_view"]
    tv = rep["technical_view"]

    assert hv["execution_status"] == "Investigation required"
    assert "failed or disagreed" in hv["layer_explanations"]["causal_analysis"]["summary"].lower()
    assert "uncertain" in hv["predicted_outcomes"].lower()
    assert hv["rejected_alternatives"][0]["reasons"] == ["hourly cost exceeds the budget"]
    assert hv["beneficial_action_exists"] is False
    assert hv["selected_decision"]["action"] is None
    assert hv["executed"] is False
    assert tv["explanation_status"] == rep["explanation_status"]


def test_negative_utility_described_correctly() -> None:
    bundle = EvidenceBundle(
        causal=CausalEvidence("cpu", "payment-service", ["payment-service"], "lag=1", p_value=0.01),
        intervention=InterventionEvidence("scale_replicas", "latency_p99", 5.0, (-1.0, 11.0), "backdoor", {"placebo": {"passed": True}}),
        forecast=ForecastEvidence(
            metrics=["latency_p99"],
            quantile_levels=[0.1, 0.5, 0.9],
            baseline={"latency_p99": {"p10": [90.0], "p50": [100.0], "p90": [110.0]}},
            intervention={"latency_p99": {"p10": [100.0], "p50": [110.0], "p90": [120.0]}},
            horizon=1,
            eval_verified=True,
        ),
        optimization=OptimizationEvidence(
            selected_action="scale_replicas:payment-service:1",
            action_type="scale_replicas",
            utility_score=-0.45,
            status="SELECTED",
            constraints_checked=["cpu_limit"],
        ),
    )
    rep = build_report(bundle)
    hv = rep["human_view"]
    assert "negative expected utility" in hv["predicted_outcomes"].lower()


def test_post_execution_distinguished_from_predictions() -> None:
    bundle = EvidenceBundle(
        causal=CausalEvidence("cpu", "payment-service", ["api-gateway", "payment-service"], "lag=1", p_value=0.001),
        intervention=InterventionEvidence("scale_replicas", "latency_p99", -30.0, (-45.0, -15.0), "backdoor", {"placebo": {"passed": True}}),
        forecast=ForecastEvidence(
            metrics=["latency_p99"],
            quantile_levels=[0.1, 0.5, 0.9],
            baseline={"latency_p99": {"p10": [180.0], "p50": [200.0], "p90": [220.0]}},
            intervention={"latency_p99": {"p10": [130.0], "p50": [150.0], "p90": [170.0]}},
            horizon=1,
            eval_verified=True,
        ),
        optimization=OptimizationEvidence("scale_replicas:1", "scale_replicas", 0.85, "SELECTED", ["cpu_limit"]),
        audit={
            "post_execution": {
                "executed": True,
                "status": "execution_successful",
                "summary": "Measured p99 latency dropped from 200ms to 152ms.",
            }
        },
    )
    rep = build_report(bundle)
    hv = rep["human_view"]
    assert hv["executed"] is True
    assert hv["execution_status"] == "Execution successful"
    assert "Observed post-execution outcome" in hv["post_execution_results"]
    assert "probabilistic model forecast" in hv["predicted_outcomes"]


@pytest.mark.parametrize("category", list(ScenarioCategory))
def test_all_five_scenarios_produce_human_understandable_reports(
    category: ScenarioCategory,
    sample_runbook_docs,
) -> None:
    s_def = get_scenario_definition(category)
    rows, _ = generate_scenario_telemetry(category, n_obs=100, seed=42)
    df = pd.DataFrame(rows)

    wf = CausalTwinWorkflow(
        forecast_fn=_forecast_fn, allow_unverified_ranker_for_tests=True
    )
    res = wf.run(
        cfg=WorkflowConfig(
            incident_id=f"hum-{category.value.lower()}",
            service="payment-service",
            query=f"{category.value} incident",
            eval_verified=False,
        ),
        corpus_docs=sample_runbook_docs,
        telemetry_df=df,
        variable_names=list(s_def.variables),
        variable_to_service=s_def.variable_to_service,
        service_dependencies=list(s_def.default_service_dependencies),
        treatment=s_def.default_treatment,
        outcome=s_def.default_outcome,
        common_causes=list(s_def.default_confounders),
        state={
            "replicas": 2,
            "max_replicas": 6,
            "pool_size": 10,
            "max_pool": 40,
            "cost_per_replica": 5.0,
            "cost_per_dropped_request_frac": 10.0,
            "cost_per_param_change": 1.0,
            "base_cost": 20.0,
        },
        history=np.zeros((6, 192), dtype="float32"),
        past_actions={},
        observed_actual=np.full((6, 8), 50.0, dtype="float32"),
        before_means={"latency_p99": 200.0, "error_rate": 0.006, "queue_depth": 18.0, "cpu": 0.65, "mem": 0.50},
        after_means={"latency_p99": 150.0, "error_rate": 0.004, "queue_depth": 10.0, "cpu": 0.45, "mem": 0.50},
    )

    hv = res["layer3_4_explanation"]["human_view"]
    assert hv["executive_summary"]
    assert hv["executed"] is False
    assert set(hv["layer_explanations"].keys()) == {
        "understanding",
        "causal_analysis",
        "intervention_prediction",
        "decision",
    }
    # Because eval_verified=False, no beneficial recommendation is generated
    assert hv["beneficial_action_exists"] is False
    assert hv["selected_decision"]["action"] is None
