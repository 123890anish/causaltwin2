"""End-to-end tests for the 5-stage CausalTwinWorkflow, Causal-to-Forecast Contract, and Feasibility-before-Ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.workflow import (
    CausalTwinWorkflow,
    WorkflowConfig,
    build_causal_to_forecast_contract,
)
from NNR.schema import METRICS
from optimization.history import InMemoryActionHistoryBackend
from validation.experiments import evaluate_controlled_experiment


def _mock_forecast(_history, _past_actions, candidates: dict):
    horizon = 12
    out = {}
    for name, params in candidates.items():
        arr = np.zeros((len(METRICS), 3, horizon), dtype="float32")
        reps = float(params.get("replicas", 2))
        rate_lim = float(params.get("rate_limit_frac", 1.0))

        # Make rate_limit_frac=0.6 saturate CPU (>0.80) so feasibility-before-ranking catches it
        cpu = 0.88 if rate_lim < 0.7 else max(0.30, 0.65 - 0.08 * (reps - 2.0))
        mem = 0.50
        lat = max(60.0, 240.0 - 30.0 * (reps - 2.0))
        err = 0.004
        rps = 220.0 * rate_lim
        qd = max(2.0, 20.0 - 3.0 * (reps - 2.0))

        for idx, v in enumerate([cpu, mem, lat, err, rps, qd]):
            arr[idx, 0, :] = v * 0.9
            arr[idx, 1, :] = v
            arr[idx, 2, :] = v * 1.05
        out[name] = arr
    return out


def test_causal_to_forecast_contract_blocks_downstream_leakage() -> None:
    contract = build_causal_to_forecast_contract(
        target_metric="latency_p99",
        ancestors_by_variable={"latency_p99": ["cpu", "replicas"]},
        candidate_covariates=["replicas", "rate_limit_frac", "error_rate", "queue_depth"],
        all_targets=METRICS,
    )
    assert "replicas" in contract["allowed_conditioning_covariates"]
    assert "rate_limit_frac" in contract["allowed_conditioning_covariates"]
    assert "error_rate" in contract["blocked_leakage_covariates"]
    assert "queue_depth" in contract["blocked_leakage_covariates"]


def test_full_five_stage_workflow_end_to_end() -> None:
    rng = np.random.default_rng(42)
    n = 120
    req = rng.normal(100.0, 10.0, n)
    replicas = rng.integers(2, 5, n).astype(float)
    cpu = np.zeros(n)
    lat = np.zeros(n)
    for t in range(1, n):
        cpu[t] = 0.6 * req[t - 1] - 4.0 * replicas[t - 1] + rng.normal(0, 1.0)
        lat[t] = 1.5 * cpu[t - 1] - 12.0 * replicas[t - 1] + 0.4 * req[t - 1] + rng.normal(0, 1.5)

    df = pd.DataFrame({"req": req, "replicas": replicas, "cpu": cpu, "latency_p99": lat})

    wf = CausalTwinWorkflow(
        forecast_fn=_mock_forecast,
        allow_unverified_ranker_for_tests=True,
        history_backend=InMemoryActionHistoryBackend(
            genuinely_new_services=("payment-service",)
        ),
    )
    cfg = WorkflowConfig(
        incident_id="inc-wf-001",
        service="payment-service",
        query="High p99 latency on payment-service after traffic surge",
        eval_verified=True,
    )
    res = wf.run(
        cfg=cfg,
        corpus_docs=[
            ("runbook_payment", "If payment-service p99 latency spikes under CPU load, scale replicas."),
            ("incident_hist", "Previous payment-service saturation resolved by scaling replicas."),
        ],
        telemetry_df=df,
        variable_names=["req", "replicas", "cpu", "latency_p99"],
        variable_to_service={
            "req": "api-gateway",
            "replicas": "payment-service",
            "cpu": "payment-service",
            "latency_p99": "payment-service",
        },
        service_dependencies=[("api-gateway", "payment-service")],
        treatment="replicas",
        outcome="latency_p99",
        common_causes=["req"],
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
        before_means={"latency_p99": 240.0, "error_rate": 0.01, "queue_depth": 20.0, "cpu": 0.70, "mem": 0.50},
        after_means={"latency_p99": 150.0, "error_rate": 0.004, "queue_depth": 10.0, "cpu": 0.50, "mem": 0.50},
    )

    # Layer 1
    assert len(res["layer1_understanding"]["retrieved_chunks"]) > 0
    # Layer 2
    assert "replicas" in res["layer2_causal_contract"]["allowed_conditioning_covariates"]
    # Layer 3 & 4: feasibility-before-ranking caught CPU-saturating action before scoring
    assert res["pre_filtered_count"] >= 1
    assert res["feasible_scored_count"] >= 1
    # Raw NNR scores are relative; without calibrated measured utility the
    # optimizer correctly fails closed rather than recommending an action.
    assert res["layer3_4_decision"]["status"] in {"SELECTED", "no_beneficial_action"}
    assert res["layer3_4_explanation"]["execution_status"] in {
        "pending_human_approval",
        "blocked_by_safety_controls",
    }
    assert res["layer3_4_decision"].get("auto_execute", False) is False
    # Layer 5
    assert res["layer5_validation"]["docker_experiment"]["mode"] == "dry_run"
    assert res["layer5_validation"]["feedback"]["ready_for_chronos_retraining"] is True

    # Controlled experiment helper
    exp = evaluate_controlled_experiment(
        {"latency_p99": [240.0, 235.0]},
        {"latency_p99": [150.0, 145.0]},
    )
    assert exp["is_experimental_data"] is True
    assert exp["metric_lifts"]["latency_p99"]["absolute_lift"] < 0
