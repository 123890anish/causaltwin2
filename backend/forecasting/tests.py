"""Tests for Django forecasting endpoints and ForecastRecord closed-loop persistence."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from chronous.schemas import PRED_LEN, QUANTILES, TARGETS

User = get_user_model()


class _MockPipe:
    def predict(self, inputs, prediction_length=PRED_LEN):
        out = []
        for item in inputs:
            reps = float(np.mean(item["future_covariates"]["replicas"]))
            arr = np.full((len(TARGETS), len(QUANTILES), prediction_length), 40.0, dtype="float32")
            lat_val = max(15.0, 100.0 - 10.0 * reps)
            arr[TARGETS.index("latency_p50"), 1, :] = lat_val * 0.7
            arr[TARGETS.index("latency_p90"), 1, :] = lat_val
            out.append(arr)
        return out


class ForecastingEndpointsTests(APITestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(
            username="forecast_user",
            email="forecast@example.com",
            password="StrongPassword123!",
        )
        login_res = self.client.post(
            reverse("auth-login"),
            {"username": "forecast_user", "password": "StrongPassword123!"},
            format="json",
        )
        self.access = login_res.data["access"]

    @patch("forecasting.service.get_pipe", return_value=_MockPipe())
    def test_predict_feedback_and_records_flow(self, _mock_get_pipe) -> None:
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.access}")

        pred_res = self.client.post(
            reverse("forecast-predict"),
            {
                "service": "order-service",
                "candidates": {
                    "no_action": {"replicas": 2.0, "cpu_limit": 1.0},
                    "scale_up": {"replicas": 4.0, "cpu_limit": 1.0},
                },
                "prediction_length": 12,
            },
            format="json",
        )
        self.assertEqual(pred_res.status_code, status.HTTP_201_CREATED)
        record_id = pred_res.data["record_id"]
        self.assertEqual(pred_res.data["ranked_interventions"][0]["action_name"], "scale_up")

        # Submit closed-loop actual metrics
        actual = np.full((len(TARGETS), 12), 42.0).tolist()
        fb_res = self.client.post(
            reverse("forecast-feedback"),
            {
                "record_id": record_id,
                "selected_action": "scale_up",
                "actual_metrics": actual,
            },
            format="json",
        )
        self.assertEqual(fb_res.status_code, status.HTTP_200_OK)
        self.assertIn("realized_mae", fb_res.data["realized_error"])

        list_res = self.client.get(reverse("forecast-records"))
        self.assertEqual(list_res.status_code, status.HTTP_200_OK)
        self.assertEqual(len(list_res.data["records"]), 1)
