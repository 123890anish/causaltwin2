"""Comprehensive 15-scenario evaluation & benchmark suite for CausalTwin AI."""

from __future__ import annotations

import time

import numpy as np
import pytest

from causal_engine.loader import (
    build_causal_graphs,
    run_dowhy_workflow,
    run_tigramite_discovery,
    validate_causal_graphs,
)
from causal_engine.preprocessing import preprocess_telemetry
from chat.views import _classify_incident_from_prompt
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from NNR.schema import METRICS
from tests.evaluation.scenarios_15 import SCENARIOS_15, generate_controlled_incident_df


def _eval_forecast_fn(_h, _pa, cands: dict):
    horizon = 12
    out = {}
    for name, params in cands.items():
        arr = np.zeros((len(METRICS), 3, horizon), dtype="float32")
        reps = float(params.get("replicas", 2))
        rate_lim = float(params.get("rate_limit_frac", 1.0))

        cpu = 0.88 if rate_lim < 0.7 else max(0.25, 0.65 - 0.08 * (reps - 2.0))
        mem = 0.50
        lat = max(55.0, 220.0 - 25.0 * (reps - 2.0))
        err = max(0.001, 0.006 - 0.001 * (reps - 2.0))
        rps = 200.0 * rate_lim
        qd = max(2.0, 18.0 - 3.0 * (reps - 2.0))

        for idx, v in enumerate([cpu, mem, lat, err, rps, qd]):
            arr[idx, 0, :] = v * 0.9
            arr[idx, 1, :] = v
            arr[idx, 2, :] = v * 1.05
        out[name] = arr
    return out


@pytest.mark.parametrize("spec", SCENARIOS_15, ids=[f"s{s.scenario_id}_{s.name}" for s in SCENARIOS_15])
def test_15_scenarios_causal_and_e2e_evaluation(spec, sample_runbook_docs) -> None:
    t0 = time.perf_counter()
    df = generate_controlled_incident_df(spec, n_obs=150, fault_start=75, seed=42)

    # 1. Layer 1: Classification check
    cls = _classify_incident_from_prompt(spec.prompt)
    if spec.is_deployment_or_infra:
        assert cls["is_deployment_issue"] is True
        assert cls["incident_classification"] == "deployment_issue_unverified"
        assert len(cls["missing_evidence"]) > 0

    # 2. Layer 2: Preprocessing + Tigramite + NetworkX + DoWhy
    prep = preprocess_telemetry(df.to_dict(orient="records"), spec.variables)
    assert prep.suitable is True

    tig = run_tigramite_discovery(
        prep.data_matrix,
        prep.data_mask,
        prep.variable_names,
        algorithm="pcmci",
        ci_test="parcorr",
        tau_max=2,
        alpha_level=0.05,
    )
    discovered = {
        (r["source_variable"], r["target_variable"], r["time_lag"])
        for r in tig.relationships
        if r["discovery_status"] == "CANDIDATE_CAUSAL_RELATIONSHIP"
    }
    assert spec.expected_causal_edge in discovered

    bundle = build_causal_graphs(
        variables=prep.variable_names,
        variable_to_service=spec.variable_to_service,
        service_dependencies=list(spec.service_dependencies),
        discovered_relationships=tig.relationships,
    )
    val = validate_causal_graphs(bundle)
    assert val.time_expanded_is_dag is True

    src, dst, _ = spec.expected_causal_edge
    dw = run_dowhy_workflow(
        prep.dataframe,
        treatment=src,
        outcome=dst,
        common_causes=list(spec.common_causes),
        is_experimental=False,
        random_seed=42,
    )
    assert dw.identifiability_status == "EFFECT_IDENTIFIED"
    assert dw.estimated_effect is not None

    # 3. Full 4-layer + validation + human-readable report
    wf = CausalTwinWorkflow(
        forecast_fn=_eval_forecast_fn, allow_unverified_ranker_for_tests=True
    )
    res = wf.run(
        cfg=WorkflowConfig(
            incident_id=f"eval-s{spec.scenario_id}",
            service=spec.service,
            query=spec.prompt,
            eval_verified=False,
            understanding_metadata={
                "service": spec.service,
                "scenario_label": spec.name,
                "subtype": cls["subtype"],
                "incident_classification": cls["incident_classification"],
                "missing_evidence": cls["missing_evidence"],
                "confidence": cls["confidence"],
            },
        ),
        corpus_docs=sample_runbook_docs,
        telemetry_df=df,
        variable_names=list(spec.variables),
        variable_to_service=spec.variable_to_service,
        service_dependencies=list(spec.service_dependencies),
        treatment=src,
        outcome=dst,
        common_causes=list(spec.common_causes),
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

    hv = res["layer3_4_explanation"]["human_view"]
    assert hv["executed"] is False
    assert hv["beneficial_action_exists"] is False
    assert hv["selected_decision"]["action"] is None
    assert res["layer5_validation"]["docker_experiment"]["mode"] == "dry_run"
    assert (time.perf_counter() - t0) < 30.0
