"""Comprehensive tests for all 5 cloud scenarios, 10 causal edge cases, and 8 APIs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from causal_engine.loader import (
    build_causal_graphs,
    run_dowhy_workflow,
    run_tigramite_discovery,
    serialize_graph_bundle,
    validate_causal_graphs,
)
from causal_engine.preprocessing import preprocess_telemetry
from causal_engine.schemas import (
    AnalysisRequestInput,
    EvidenceStatus,
    ScenarioCategory,
    TelemetrySubmitInput,
)
from causal_engine.service import run_causal_analysis, submit_telemetry_dataset

User = get_user_model()


def generate_scenario_telemetry(
    category: ScenarioCategory,
    *,
    n_obs: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Deterministic test-fixture generator with genuine lagged causal equations."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    timestamps = [(start + timedelta(seconds=10 * i)).isoformat() for i in range(n_obs)]

    if category == ScenarioCategory.MICROSERVICE_LATENCY:
        req = rng.normal(100.0, 12.0, n_obs)
        cpu = np.zeros(n_obs)
        db = rng.normal(15.0, 3.0, n_obs)
        net = rng.normal(4.0, 0.8, n_obs)
        lat = np.zeros(n_obs)
        for t in range(1, n_obs):
            cpu[t] = 0.7 * req[t - 1] + rng.normal(0, 2.0)
            lat[t] = 1.2 * cpu[t - 1] + 0.5 * req[t - 1] + 0.8 * db[t - 1] + 0.6 * net[t - 1] + rng.normal(0, 1.5)
        rows = [
            {
                "timestamp": timestamps[t],
                "api_latency_ms": float(lat[t]),
                "cpu_usage_pct": float(cpu[t]),
                "request_rate_rps": float(req[t]),
                "db_query_time_ms": float(db[t]),
                "network_latency_ms": float(net[t]),
            }
            for t in range(n_obs)
        ]
        return rows, {"expected_edges": [("cpu_usage_pct", "api_latency_ms", 1), ("db_query_time_ms", "api_latency_ms", 1)]}

    if category == ScenarioCategory.CASCADING_FAILURES:
        ds_lat = rng.normal(40.0, 10.0, n_obs)
        retries = rng.normal(5.0, 1.5, n_obs)
        timeouts = np.zeros(n_obs)
        cb = np.zeros(n_obs)
        avail = np.zeros(n_obs)
        for t in range(1, n_obs):
            timeouts[t] = 0.6 * ds_lat[t - 1] + 0.4 * retries[t - 1] + rng.normal(0, 1.2)
            cb[t] = 0.5 * timeouts[t - 1] + rng.normal(0, 0.5)
            avail[t] = 100.0 - 0.8 * timeouts[t - 1] - 0.4 * ds_lat[t - 1] + rng.normal(0, 1.0)
        rows = [
            {
                "timestamp": timestamps[t],
                "service_availability_pct": float(avail[t]),
                "request_timeout_count": float(timeouts[t]),
                "retry_count": float(retries[t]),
                "circuit_breaker_state": float(cb[t]),
                "downstream_service_latency_ms": float(ds_lat[t]),
            }
            for t in range(n_obs)
        ]
        return rows, {"expected_edges": [("downstream_service_latency_ms", "request_timeout_count", 1)]}

    if category == ScenarioCategory.CPU_MEMORY_BOTTLENECKS:
        conc = rng.normal(50.0, 8.0, n_obs)
        cpu = np.zeros(n_obs)
        mem = np.zeros(n_obs)
        restarts = np.zeros(n_obs)
        proc = np.zeros(n_obs)
        for t in range(1, n_obs):
            cpu[t] = 0.8 * conc[t - 1] + rng.normal(0, 1.5)
            mem[t] = 0.5 * conc[t - 1] + rng.normal(0, 1.5)
            restarts[t] = 0.2 * mem[t - 1] + rng.normal(0, 0.4)
            proc[t] = 1.1 * conc[t - 1] + 0.7 * cpu[t - 1] + rng.normal(0, 1.5)
        rows = [
            {
                "timestamp": timestamps[t],
                "cpu_utilization_pct": float(cpu[t]),
                "memory_utilization_pct": float(mem[t]),
                "container_restarts": float(restarts[t]),
                "request_concurrency": float(conc[t]),
                "processing_latency_ms": float(proc[t]),
            }
            for t in range(n_obs)
        ]
        return rows, {"expected_edges": [("request_concurrency", "cpu_utilization_pct", 1)]}

    if category == ScenarioCategory.DATABASE_OVERLOAD:
        db_rate = rng.normal(200.0, 25.0, n_obs)
        conn_util = np.zeros(n_obs)
        q_time = np.zeros(n_obs)
        wait_time = np.zeros(n_obs)
        svc_lat = np.zeros(n_obs)
        for t in range(1, n_obs):
            conn_util[t] = 0.35 * db_rate[t - 1] + rng.normal(0, 2.0)
            q_time[t] = 0.5 * conn_util[t - 1] + rng.normal(0, 1.5)
            wait_time[t] = 0.9 * conn_util[t - 1] + rng.normal(0, 1.2)
            svc_lat[t] = 1.0 * wait_time[t - 1] + 0.6 * q_time[t - 1] + rng.normal(0, 1.5)
        rows = [
            {
                "timestamp": timestamps[t],
                "db_connection_utilization_pct": float(conn_util[t]),
                "query_execution_time_ms": float(q_time[t]),
                "db_request_rate_rps": float(db_rate[t]),
                "connection_waiting_time_ms": float(wait_time[t]),
                "service_latency_ms": float(svc_lat[t]),
            }
            for t in range(n_obs)
        ]
        return rows, {"expected_edges": [("db_connection_utilization_pct", "connection_waiting_time_ms", 1)]}

    # DEPLOYMENT_FAILURES
    res_usage = rng.normal(45.0, 6.0, n_obs)
    deploy_ver = rng.integers(0, 2, n_obs).astype(float)
    startup = np.zeros(n_obs)
    hc_fail = np.zeros(n_obs)
    err_rate = np.zeros(n_obs)
    for t in range(1, n_obs):
        startup[t] = 10.0 + 4.0 * deploy_ver[t - 1] + 0.2 * res_usage[t - 1] + rng.normal(0, 0.8)
        hc_fail[t] = 2.5 * deploy_ver[t - 1] + rng.normal(0, 0.5)
        err_rate[t] = 3.0 * deploy_ver[t - 1] + 0.5 * hc_fail[t - 1] + rng.normal(0, 0.6)
    rows = [
        {
            "timestamp": timestamps[t],
            "deployment_version": float(deploy_ver[t]),
            "startup_duration_s": float(startup[t]),
            "health_check_failures": float(hc_fail[t]),
            "error_rate_pct": float(err_rate[t]),
            "resource_usage_pct": float(res_usage[t]),
        }
        for t in range(n_obs)
    ]
    return rows, {"expected_edges": [("deployment_version", "error_rate_pct", 1)]}


class CausalAnalysisLayerTests(APITestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(
            username="causal_tester",
            email="causal@example.com",
            password="StrongPassword123!",
        )
        login_res = self.client.post(
            reverse("auth-login"),
            {"username": "causal_tester", "password": "StrongPassword123!"},
            format="json",
        )
        self.access = login_res.data["access"]

    def test_1_known_lagged_causal_relationships_across_all_five_scenarios(self) -> None:
        for category in ScenarioCategory:
            rows, truth = generate_scenario_telemetry(category, n_obs=200, seed=42)
            ds = submit_telemetry_dataset(
                TelemetrySubmitInput(
                    incident_id=f"inc-{category.value.lower()}",
                    scenario_category=category,
                    records=rows,
                ),
                user=self.user,
            )
            report = run_causal_analysis(
                AnalysisRequestInput(
                    incident_id=ds.incident_id,
                    dataset_id=ds.id,
                    algorithm="pcmci",
                    ci_test="parcorr",
                    tau_max=2,
                    alpha_level=0.05,
                    random_seed=42,
                ),
                user=self.user,
            )
            discovered_triples = {
                (r.source_variable, r.target_variable, r.time_lag)
                for r in report.discovered_relationships
                if r.discovery_status == "CANDIDATE_CAUSAL_RELATIONSHIP"
            }
            for expected in truth["expected_edges"]:
                self.assertIn(
                    expected,
                    discovered_triples,
                    msg=f"Missing expected edge {expected} for {category}",
                )

    def test_2_correlated_but_non_causal_variables_distinguished(self) -> None:
        rng = np.random.default_rng(7)
        n = 220
        z = rng.normal(0, 1, n)
        x = np.zeros(n)
        y = np.zeros(n)
        for t in range(1, n):
            x[t] = 1.5 * z[t - 1] + rng.normal(0, 0.3)
            y[t] = 1.5 * z[t - 1] + rng.normal(0, 0.3)
        mat = np.column_stack([z, x, y])
        mask = np.zeros_like(mat, dtype=int)
        res = run_tigramite_discovery(
            mat, mask, ["z", "x", "y"], algorithm="pcmci", ci_test="parcorr", tau_max=2
        )
        direct_xy = [
            r for r in res.relationships
            if {r["source_variable"], r["target_variable"]} == {"x", "y"}
            and r["discovery_status"] == "CANDIDATE_CAUSAL_RELATIONSHIP"
        ]
        self.assertEqual(len(direct_xy), 0)

    def test_3_confounding_and_effect_estimation_accuracy(self) -> None:
        rng = np.random.default_rng(42)
        n = 400
        conf = rng.normal(10.0, 2.0, n)
        treat = 0.8 * conf + rng.normal(0, 1.0, n)
        # True ATE of treat -> outcome is 2.5
        outcome = 2.5 * treat + 1.5 * conf + rng.normal(0, 0.5, n)
        df = pd.DataFrame({"conf": conf, "treat": treat, "outcome": outcome})

        dowhy_res = run_dowhy_workflow(
            df,
            treatment="treat",
            outcome="outcome",
            common_causes=["conf"],
            is_experimental=False,
            random_seed=42,
        )
        self.assertEqual(dowhy_res.identifiability_status, "EFFECT_IDENTIFIED")
        self.assertEqual(dowhy_res.final_evidence_status, EvidenceStatus.EFFECT_ESTIMATED.value)
        self.assertIsNotNone(dowhy_res.estimated_effect)
        self.assertAlmostEqual(dowhy_res.estimated_effect, 2.5, delta=0.25)
        self.assertEqual(len(dowhy_res.refutation_results), 3)

    def test_4_indirect_causal_chain_and_ancestors(self) -> None:
        rng = np.random.default_rng(11)
        n = 240
        a = rng.normal(0, 1, n)
        b = np.zeros(n)
        c = np.zeros(n)
        for t in range(1, n):
            b[t] = 1.2 * a[t - 1] + rng.normal(0, 0.3)
            c[t] = 1.2 * b[t - 1] + rng.normal(0, 0.3)
        mat = np.column_stack([a, b, c])
        res = run_tigramite_discovery(
            mat, np.zeros_like(mat, dtype=int), ["a", "b", "c"], algorithm="pcmci", ci_test="parcorr", tau_max=2
        )
        bundle = build_causal_graphs(
            variables=["a", "b", "c"],
            variable_to_service={"a": "s1", "b": "s2", "c": "s3"},
            service_dependencies=[("s1", "s2"), ("s2", "s3")],
            discovered_relationships=res.relationships,
        )
        val = validate_causal_graphs(bundle)
        self.assertIn("a", val.ancestors_by_variable.get("c", []))

    def test_5_and_6_missing_telemetry_masking_and_constant_variables(self) -> None:
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        rng = np.random.default_rng(3)
        rows = []
        for i in range(60):
            rows.append(
                {
                    "timestamp": (start + timedelta(seconds=10 * i)).isoformat(),
                    "v1": None if i in (5, 10) else float(rng.normal(10, 2)),
                    "v2": float(rng.normal(20, 3)),
                    "const_metric": 42.0,
                }
            )
        prep = preprocess_telemetry(rows, ["v1", "v2", "const_metric"])
        self.assertTrue(prep.suitable)
        self.assertEqual(prep.preprocessing_summary["missing_cells_masked"], 2)
        self.assertIn("const_metric", prep.preprocessing_summary["constant_variables_excluded"])
        self.assertNotIn("const_metric", prep.variable_names)

    def test_7_insufficient_observations_returns_insufficient_data(self) -> None:
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        rows = [
            {"timestamp": (start + timedelta(seconds=i)).isoformat(), "api_latency_ms": float(i), "cpu_usage_pct": float(i * 2)}
            for i in range(10)
        ]
        ds = submit_telemetry_dataset(
            TelemetrySubmitInput(
                incident_id="inc-short",
                scenario_category=ScenarioCategory.MICROSERVICE_LATENCY,
                records=rows,
            ),
            user=self.user,
        )
        report = run_causal_analysis(
            AnalysisRequestInput(incident_id="inc-short", dataset_id=ds.id),
            user=self.user,
        )
        self.assertEqual(report.overall_evidence_status, EvidenceStatus.INSUFFICIENT_DATA)
        self.assertGreater(len(report.limitations), 0)

    def test_8_unidentifiable_causal_effect(self) -> None:
        rng = np.random.default_rng(5)
        df = pd.DataFrame({"x": rng.normal(0, 1, 60), "y": rng.normal(0, 1, 60)})
        # Graph with unmeasured confounder U -> x, U -> y, and x -> y
        g = nx.DiGraph([("U", "x"), ("U", "y"), ("x", "y")])
        with pytest.warns(UserWarning, match="assumed unobserved"):
            res = run_dowhy_workflow(
                df,
                treatment="x",
                outcome="y",
                common_causes=[],
                causal_graph=g,
            )
        self.assertEqual(res.identifiability_status, "NOT_IDENTIFIABLE")
        self.assertIsNone(res.estimated_effect)

    def test_9_controlled_intervention_vs_observational(self) -> None:
        rng = np.random.default_rng(9)
        df = pd.DataFrame({
            "t": rng.integers(0, 2, 120).astype(float),
            "c": rng.normal(0, 1, 120),
        })
        df["y"] = 3.0 * df["t"] + 0.5 * df["c"] + rng.normal(0, 0.3, 120)

        exp_res = run_dowhy_workflow(df, treatment="t", outcome="y", common_causes=["c"], is_experimental=True)
        obs_res = run_dowhy_workflow(df, treatment="t", outcome="y", common_causes=["c"], is_experimental=False)
        self.assertEqual(exp_res.final_evidence_status, EvidenceStatus.EXPERIMENTALLY_SUPPORTED.value)
        self.assertEqual(obs_res.final_evidence_status, EvidenceStatus.EFFECT_ESTIMATED.value)

    def test_10_graph_serialization_and_cycle_handling(self) -> None:
        rels = [
            {
                "source_variable": "a",
                "target_variable": "b",
                "time_lag": 1,
                "edge_type": "directed",
                "test_statistic": 0.5,
                "p_value": 0.001,
                "adjusted_p_value": 0.002,
                "selected_method": "pcmci",
                "ci_test_used": "ParCorr",
                "supporting_observations": 100,
                "discovery_status": "CANDIDATE_CAUSAL_RELATIONSHIP",
            },
            {
                "source_variable": "b",
                "target_variable": "a",
                "time_lag": 1,
                "edge_type": "directed",
                "test_statistic": 0.4,
                "p_value": 0.004,
                "adjusted_p_value": 0.004,
                "selected_method": "pcmci",
                "ci_test_used": "ParCorr",
                "supporting_observations": 100,
                "discovery_status": "CANDIDATE_CAUSAL_RELATIONSHIP",
            },
        ]
        bundle = build_causal_graphs(
            variables=["a", "b"],
            variable_to_service={"a": "svc-a", "b": "svc-b"},
            service_dependencies=[("svc-a", "svc-b")],
            discovered_relationships=rels,
        )
        val = validate_causal_graphs(bundle)
        self.assertFalse(val.summary_is_dag)
        self.assertTrue(val.time_expanded_is_dag)
        serialized = serialize_graph_bundle(bundle, val, version=1)
        self.assertIn("content_hash", serialized)
        self.assertIn("time_series_causal_graph", serialized)

    def test_api_all_eight_endpoints(self) -> None:
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.access}")
        rows, _ = generate_scenario_telemetry(ScenarioCategory.MICROSERVICE_LATENCY, n_obs=120, seed=42)

        # 1. Submit telemetry
        sub = self.client.post(
            reverse("causal-telemetry-submit"),
            {
                "incident_id": "inc-api-1",
                "scenario_category": "MICROSERVICE_LATENCY",
                "records": rows,
            },
            format="json",
        )
        self.assertEqual(sub.status_code, status.HTTP_201_CREATED)

        # 2. Start analysis
        ana = self.client.post(
            reverse("causal-analysis-start"),
            {"incident_id": "inc-api-1", "algorithm": "pcmci", "ci_test": "parcorr"},
            format="json",
        )
        self.assertEqual(ana.status_code, status.HTTP_201_CREATED)
        analysis_id = ana.data["analysis_id"]

        # 3. Get graph
        g_res = self.client.get(reverse("causal-analysis-graph", kwargs={"analysis_id": analysis_id}))
        self.assertEqual(g_res.status_code, status.HTTP_200_OK)

        # 4. Get variable relationships
        v_res = self.client.get(
            reverse("causal-variable-relationships", kwargs={"analysis_id": analysis_id, "variable_name": "api_latency_ms"})
        )
        self.assertEqual(v_res.status_code, status.HTTP_200_OK)

        # 5. Evaluate effect
        e_res = self.client.post(
            reverse("causal-effect-evaluate"),
            {
                "incident_id": "inc-api-1",
                "analysis_id": int(analysis_id),
                "treatment": "cpu_usage_pct",
                "outcome": "api_latency_ms",
                "common_causes": ["request_rate_rps"],
            },
            format="json",
        )
        self.assertEqual(e_res.status_code, status.HTTP_201_CREATED)

        # 6. Get effects
        eff_list = self.client.get(reverse("causal-analysis-effects", kwargs={"analysis_id": analysis_id}))
        self.assertEqual(eff_list.status_code, status.HTTP_200_OK)

        # 7. Get refutations
        ref_list = self.client.get(reverse("causal-analysis-refutations", kwargs={"analysis_id": analysis_id}))
        self.assertEqual(ref_list.status_code, status.HTTP_200_OK)

        # 8. Get complete report
        rep = self.client.get(reverse("causal-analysis-report", kwargs={"analysis_id": analysis_id}))
        self.assertEqual(rep.status_code, status.HTTP_200_OK)
        self.assertEqual(rep.data["incident_id"], "inc-api-1")
