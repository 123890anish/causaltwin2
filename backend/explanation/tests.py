"""Security regression tests for trust-flag stripping, BOLA/IDOR isolation, and execution gating."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from causal_engine.models import CausalAnalysisRun, CausalGraphSnapshot, TelemetryDataset
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from explanation.models import ExplanationRecord
from forecasting.models import ForecastRecord
from NNR.models import RankingRecord
from NNR.schema import METRICS

User = get_user_model()


class BackendSecurityRegressionTests(APITestCase):
    def setUp(self) -> None:
        self.user_a = User.objects.create_user(
            username="sec_user_a",
            email="a@example.com",
            password="StrongPassword123!",
        )
        self.user_b = User.objects.create_user(
            username="sec_user_b",
            email="b@example.com",
            password="StrongPassword123!",
        )

        self.dataset_a = TelemetryDataset.objects.create(
            user=self.user_a,
            incident_id="inc-sec-a",
            scenario_category="MICROSERVICE_LATENCY",
            records_json=[{"timestamp": "2026-01-01T00:00:00Z", "cpu": 0.5}],
        )
        self.analysis_a = CausalAnalysisRun.objects.create(
            user=self.user_a,
            dataset=self.dataset_a,
            incident_id="inc-sec-a",
            scenario_category="MICROSERVICE_LATENCY",
            algorithm_used="pcmci",
            ci_test_used="parcorr",
            variables_analyzed=["cpu"],
            overall_evidence_status="EFFECT_ESTIMATED",
        )
        CausalGraphSnapshot.objects.create(
            analysis=self.analysis_a,
            version=1,
            content_hash="abc123",
            graph_json={"nodes": ["cpu"], "edges": []},
        )
        self.forecast_a = ForecastRecord.objects.create(
            user=self.user_a,
            service="payment-service",
            model_version="amazon/chronos-2",
            candidates_json={"scale_up:0": {"replicas": 4}},
            forecasts_json={"scale_up:0": {"median": [[0.4] * 12]}},
        )
        self.ranking_a = RankingRecord.objects.create(
            user=self.user_a,
            forecast_record=self.forecast_a,
            service="payment-service",
            model_version="nnr_mlp_v1",
            candidates_json=[{"type": "scale_replicas", "params": {"replicas": 4}}],
            features_json=[[0.1]],
            scores_json=[1.5],
            selected_action="scale_replicas",
        )

    def test_client_cannot_forge_eval_verified(self) -> None:
        self.client.force_authenticate(user=self.user_a)

        # Client-supplied eval_verified must be rejected by strict input schema
        forged_resp = self.client.post(
            reverse("explanation-generate"),
            {
                "decision_id": "dec-forged-1",
                "ranking_id": self.ranking_a.id,
                "analysis_id": self.analysis_a.id,
                "eval_verified": True,
            },
            format="json",
        )
        self.assertEqual(forged_resp.status_code, status.HTTP_400_BAD_REQUEST)

        # Valid request computes eval_verified strictly server-side
        with patch(
            "explanation.views.verify_chronos_model_artifact",
            return_value={"eval_verified": False, "status": "forecast_evaluation_unverified", "issues": ["unverified"]},
        ):
            resp = self.client.post(
                reverse("explanation-generate"),
                {
                    "decision_id": "dec-server-1",
                    "ranking_id": self.ranking_a.id,
                    "analysis_id": self.analysis_a.id,
                },
                format="json",
            )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        self.assertFalse(resp.data["audit_metadata"]["forecast_eval_verified"])
        self.assertEqual(resp.data["execution_status"], "blocked_by_safety_controls")

    def test_user_cannot_access_other_users_explanation_or_evidence(self) -> None:
        ExplanationRecord.objects.create(
            user=self.user_a,
            decision_id="dec-private-a",
            status="partial_evidence",
            report={"decision_id": "dec-private-a", "execution_status": "blocked_by_safety_controls"},
        )

        self.client.force_authenticate(user=self.user_b)

        detail_resp = self.client.get(reverse("explanation-detail", kwargs={"decision_id": "dec-private-a"}))
        self.assertEqual(detail_resp.status_code, status.HTTP_404_NOT_FOUND)

        reuse_resp = self.client.post(
            reverse("explanation-generate"),
            {"decision_id": "dec-private-a"},
            format="json",
        )
        self.assertEqual(reuse_resp.status_code, status.HTTP_404_NOT_FOUND)

        cross_ref_resp = self.client.post(
            reverse("explanation-generate"),
            {"decision_id": "dec-b-1", "analysis_id": self.analysis_a.id},
            format="json",
        )
        self.assertEqual(cross_ref_resp.status_code, status.HTTP_404_NOT_FOUND)

    def test_user_cannot_access_other_users_causal_forecast_or_ranking_records(self) -> None:
        self.client.force_authenticate(user=self.user_b)

        for url_name, kwargs in [
            ("causal-analysis-graph", {"analysis_id": self.analysis_a.id}),
            ("causal-variable-relationships", {"analysis_id": self.analysis_a.id, "variable_name": "cpu"}),
            ("causal-analysis-effects", {"analysis_id": self.analysis_a.id}),
            ("causal-analysis-refutations", {"analysis_id": self.analysis_a.id}),
            ("causal-analysis-report", {"analysis_id": self.analysis_a.id}),
        ]:
            resp = self.client.get(reverse(url_name, kwargs=kwargs))
            self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND, msg=url_name)

        eval_resp = self.client.post(
            reverse("causal-effect-evaluate"),
            {
                "incident_id": "inc-sec-a",
                "analysis_id": self.analysis_a.id,
                "treatment": "cpu",
                "outcome": "cpu",
            },
            format="json",
        )
        self.assertEqual(eval_resp.status_code, status.HTTP_404_NOT_FOUND)

        fb_resp = self.client.post(
            reverse("forecast-feedback"),
            {
                "record_id": self.forecast_a.id,
                "selected_action": "scale_up:0",
                "actual_metrics": [[0.4] * 12],
            },
            format="json",
        )
        self.assertEqual(fb_resp.status_code, status.HTTP_404_NOT_FOUND)

        f_list_resp = self.client.get(reverse("forecast-records"))
        self.assertEqual(f_list_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(f_list_resp.data["records"], [])

        r_fb_resp = self.client.post(
            reverse("ranking-feedback"),
            {
                "ranking_id": self.ranking_a.id,
                "selected_action": "scale_replicas",
                "iv_cost": 5.0,
                "before": {"latency_p99": 200.0},
                "after": {"latency_p99": 120.0},
            },
            format="json",
        )
        self.assertEqual(r_fb_resp.status_code, status.HTTP_404_NOT_FOUND)

        r_list_resp = self.client.get(reverse("ranking-records"))
        self.assertEqual(r_list_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(r_list_resp.data["records"], [])

    def test_workflow_validation_stage_gates_live_docker_on_eval_verified(self) -> None:
        wf = CausalTwinWorkflow(
            forecast_fn=lambda _h, _p, _c: {},
            allow_unverified_ranker_for_tests=True,
        )
        cfg = WorkflowConfig(
            incident_id="inc-gate",
            service="payment-service",
            query="high latency",
            eval_verified=False,
            execute_docker_live=True,
        )
        with patch("data_pipeline.workflow.run_docker_fault_experiment", return_value={"mode": "dry_run"}) as mock_docker:
            wf.run_validation_stage(
                cfg=cfg,
                selected_forecast_median=np.zeros((len(METRICS), 12), dtype="float32"),
                observed_actual=np.zeros((len(METRICS), 12), dtype="float32"),
                before_means={"latency_p99": 200.0, "error_rate": 0.01, "queue_depth": 10.0, "cpu": 0.7, "mem": 0.5},
                after_means={"latency_p99": 120.0, "error_rate": 0.005, "queue_depth": 5.0, "cpu": 0.5, "mem": 0.5},
            )
            mock_docker.assert_called_once()
            self.assertFalse(mock_docker.call_args.kwargs["execute_live"])
