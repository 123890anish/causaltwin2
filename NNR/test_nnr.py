"""Tests for NNR candidate generation, constraints, pairwise training, and Django API."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch
from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from NNR.candidates import generate_candidates
from NNR.features import extract_features
from NNR.model import UtilityMLP
from NNR.schema import FEATURE_NAMES, METRICS, TrajectoryBundle
from NNR.service import rank_interventions
from NNR.train import evaluate_ranking, realized_utility, train_ranker_for_tests

User = get_user_model()


def _mock_forecast_fn(_history, _past_actions, candidates: dict):
    horizon = 24
    out = {}
    for name, params in candidates.items():
        arr = np.zeros((len(METRICS), 3, horizon), dtype="float32")
        # Baseline: high latency (110), moderate cpu (60)
        reps = float(params.get("replicas", 2))
        rate_lim = float(params.get("rate_limit_frac", 1.0))
        pool = float(params.get("pool_size", 10))
        shift = float(params.get("traffic_shift_frac", 0.0))

        lat = 110.0 - 15.0 * (reps - 2.0) - 20.0 * (1.0 - rate_lim) - 0.5 * (pool - 10.0) - 30.0 * shift
        cpu = 60.0 - 8.0 * (reps - 2.0) + (30.0 if rate_lim < 0.7 else 0.0)  # force saturation when rate_lim=0.6
        mem = 50.0
        err = 1.0 - 0.2 * (reps - 2.0)
        rps = 200.0 * rate_lim
        qd = 25.0 - 4.0 * (reps - 2.0)

        for idx, val in enumerate([cpu, mem, max(10.0, lat), max(0.1, err), rps, max(1.0, qd)]):
            arr[idx, 0, :] = val * 0.9
            arr[idx, 1, :] = val
            arr[idx, 2, :] = val * 1.15
        out[name] = arr
    return out


def test_pairwise_training_and_constraints() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # Build 12 synthetic scenarios where higher latency_delta & lower cost -> higher utility
    groups = []
    for _ in range(12):
        X = rng.normal(0.0, 1.0, size=(6, len(FEATURE_NAMES))).astype("float32")
        # True utility: +2*latency_delta + 1*error_rate_delta - 0.5*intervention_cost
        y = 2.0 * X[:, 0] + 1.0 * X[:, 1] - 0.5 * X[:, 6]
        groups.append((torch.tensor(X), torch.tensor(y, dtype=torch.float32)))

    model = UtilityMLP()
    train_ranker_for_tests(model, groups[:9], epochs=80, lr=5e-3)
    eval_metrics = evaluate_ranking(model, groups[9:], k=3)
    assert eval_metrics["ndcg_at_3"] >= 0.85
    assert eval_metrics["top1_accuracy"] >= 0.6

    # Hard safety constraint rejects over-budget or high-saturation candidates
    state = {
        "replicas": 2,
        "max_replicas": 6,
        "pool_size": 10,
        "max_pool": 40,
        "cost_per_replica": 2.0,
        "cost_per_dropped_request_frac": 10.0,
        "cost_per_shift": 3.0,
        "cost_per_param_change": 0.5,
    }
    limits = {"cpu_sat": 85.0, "mem_sat": 85.0, "latency_slo": 120.0, "error_slo": 2.0}
    ctx = {"quantile_levels": [0.1, 0.5, 0.9], "max_saturation_risk": 0.5, "budget": 6.0}

    res = rank_interventions(
        "order-service",
        state,
        np.zeros((6, 192), dtype="float32"),
        {},
        limits,
        ctx,
        _mock_forecast_fn,
        model,
        target_service="order-service-b",
    )
    assert len(res["ranked"]) > 0
    assert "raw_forecasts" in res

    # Realized utility helper
    u = realized_utility(
        {"latency_p99": 120.0, "error_rate": 2.0, "queue_depth": 30.0, "cpu": 0.7, "mem": 0.5},
        {"latency_p99": 70.0, "error_rate": 1.0, "queue_depth": 15.0, "cpu": 0.6, "mem": 0.5},
        iv_cost=2.0,
        w={"lat": 1.0, "err": 1.0, "q": 0.5, "cost": 0.1, "side": 2.0},
    )
    assert u > 0.5


class RankingAPITests(APITestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(
            username="rank_user",
            email="rank@example.com",
            password="StrongPassword123!",
        )
        login_res = self.client.post(
            reverse("auth-login"),
            {"username": "rank_user", "password": "StrongPassword123!"},
            format="json",
        )
        self.access = login_res.data["access"]

    @patch("NNR.api.get_ranker_model", return_value=UtilityMLP())
    @patch("NNR.api.forecast_interventions", side_effect=_mock_forecast_fn)
    def test_ranking_endpoint_and_feedback(self, _mock_fi, _mock_model) -> None:
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.access}")

        rank_res = self.client.post(
            reverse("ranking-rank"),
            {
                "service": "order-service",
                "state": {
                    "replicas": 2,
                    "max_replicas": 6,
                    "pool_size": 10,
                    "max_pool": 40,
                    "cost_per_replica": 2.0,
                    "cost_per_dropped_request_frac": 10.0,
                    "cost_per_param_change": 0.5,
                    "cpu_pressure": 0.60,
                    "mem_pressure": 0.50,
                    "latency_p99": 110.0,
                    "error_rate": 1.0,
                    "queue_depth": 25.0,
                    "healthy": True,
                },
            },
            format="json",
        )
        self.assertEqual(rank_res.status_code, status.HTTP_201_CREATED)
        ranking_id = rank_res.data["ranking_id"]
        self.assertGreater(len(rank_res.data["ranked"]), 0)

        fb_res = self.client.post(
            reverse("ranking-feedback"),
            {
                "ranking_id": ranking_id,
                "selected_action": "replica_scaling",
                "iv_cost": 2.0,
                "before": {"latency_p99": 120.0, "error_rate": 2.0, "queue_depth": 30.0, "cpu": 0.7, "mem": 0.5},
                "after": {"latency_p99": 75.0, "error_rate": 1.0, "queue_depth": 15.0, "cpu": 0.6, "mem": 0.5},
            },
            format="json",
        )
        self.assertEqual(fb_res.status_code, status.HTTP_200_OK)
        self.assertGreater(fb_res.data["realized_utility_score"], 0.5)

        rec_res = self.client.get(reverse("ranking-records"))
        self.assertEqual(rec_res.status_code, status.HTTP_200_OK)
        self.assertEqual(len(rec_res.data["records"]), 1)
