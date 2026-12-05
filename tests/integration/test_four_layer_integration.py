"""End-to-end integration tests across all 4 CausalTwin layers and all 5 scenarios."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causal_engine.registry import get_scenario_definition
from causal_engine.schemas import ScenarioCategory
from causal_engine.tests import generate_scenario_telemetry
from data_pipeline.workflow import (
    CausalTwinWorkflow,
    WorkflowConfig,
    build_causal_to_forecast_contract,
)
from NNR.schema import METRICS


def _scenario_forecast_fn(_history, _past_actions, candidates: dict):
    horizon = 12
    out = {}
    for name, params in candidates.items():
        arr = np.zeros((len(METRICS), 3, horizon), dtype="float32")
        reps = float(params.get("replicas", 2))
        rate_lim = float(params.get("rate_limit_frac", 1.0))

        cpu = 0.88 if rate_lim < 0.7 else max(0.25, 0.65 - 0.08 * (reps - 2.0))
        mem = 0.50
        lat = max(55.0, 220.0 - 25.0 * (reps - 2.0))
        err = max(0.001, 0.006 - 0.001 * (reps - 2.0))
        rps = 200.0 * rate_lim
        qd = max(2.0, 18.0 - 3.0 * (reps - 2.0))

        for idx, val in enumerate([cpu, mem, lat, err, rps, qd]):
            arr[idx, 0, :] = val * 0.9
            arr[idx, 1, :] = val
            arr[idx, 2, :] = val * 1.05
        out[name] = arr
    return out


def test_pairwise_handoff_understanding_to_causal_to_forecast_contract(sample_runbook_docs) -> None:
    wf = CausalTwinWorkflow(
        forecast_fn=_scenario_forecast_fn, allow_unverified_ranker_for_tests=True
    )
    u_out = wf.run_understanding_stage(
        query="payment-service latency spike",
        corpus_docs=sample_runbook_docs,
    )
    assert len(u_out["retrieved_chunks"]) > 0

    contract = build_causal_to_forecast_contract(
        target_metric="latency_p99",
        ancestors_by_variable={"latency_p99": ["cpu", "replicas"]},
        candidate_covariates=["replicas", "rate_limit_frac", "error_rate"],
        all_targets=METRICS,
    )
    assert "error_rate" in contract["blocked_leakage_covariates"]
    assert "replicas" in contract["allowed_conditioning_covariates"]


@pytest.mark.parametrize("category", list(ScenarioCategory))
def test_five_scenarios_end_to_end_four_layers(
    category: ScenarioCategory,
    sample_runbook_docs,
) -> None:
    s_def = get_scenario_definition(category)
    rows, _ = generate_scenario_telemetry(category, n_obs=120, seed=42)
    df = pd.DataFrame(rows)

    wf = CausalTwinWorkflow(
        forecast_fn=_scenario_forecast_fn, allow_unverified_ranker_for_tests=True
    )
    cfg = WorkflowConfig(
        incident_id=f"int-{category.value.lower()}",
        service="payment-service",
        query=f"Diagnose {category.value} incident",
        eval_verified=False,  # unverified forecast must propagate to partial_evidence
    )
    res = wf.run(
        cfg=cfg,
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
        observed_actual=np.full((6, 12), 50.0, dtype="float32"),
        before_means={"latency_p99": 220.0, "error_rate": 0.006, "queue_depth": 18.0, "cpu": 0.65, "mem": 0.50},
        after_means={"latency_p99": 150.0, "error_rate": 0.004, "queue_depth": 10.0, "cpu": 0.49, "mem": 0.50},
    )

    assert res["incident_id"] == cfg.incident_id
    exp = res["layer3_4_explanation"]
    dec = res["layer3_4_decision"]

    # Because eval_verified=False, explanation blocks recommendation & automated execution
    assert exp["human_view"]["beneficial_action_exists"] is False
    assert exp["human_view"]["selected_decision"]["action"] is None
    assert exp["explanation_status"] in {"partial_evidence", "insufficient_evidence"}
    assert exp["execution_status"] == "blocked_by_safety_controls"
    assert "Forecast model evaluation is not verified." in exp["evidence_gaps"]
