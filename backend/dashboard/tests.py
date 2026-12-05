"""Tests for dashboard telemetry endpoints, pipeline refresh, and chat stub."""

from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from data_pipeline.cache import get_telemetry_cache

User = get_user_model()


class DashboardAndChatTests(APITestCase):
    def setUp(self) -> None:
        get_telemetry_cache().clear()
        self.user = User.objects.create_user(
            username="dash_user",
            email="dash@example.com",
            password="StrongPassword123!",
        )
        login_res = self.client.post(
            reverse("auth-login"),
            {"username": "dash_user", "password": "StrongPassword123!"},
            format="json",
        )
        self.access = login_res.data["access"]

    def test_dashboard_requires_authentication(self) -> None:
        res = self.client.get(reverse("dashboard-summary"))
        self.assertEqual(res.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_summary_metrics_and_pipeline_refresh(self) -> None:
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.access}")

        # First summary call populates cache (cache_hit=False)
        summary_res = self.client.get(reverse("dashboard-summary"))
        self.assertEqual(summary_res.status_code, status.HTTP_200_OK)
        self.assertIn("health_score", summary_res.data["summary"])
        self.assertFalse(summary_res.data["pipeline"]["cache_hit"])

        # Metrics call uses cache (cache_hit=True) and respects limit
        metrics_res = self.client.get(reverse("dashboard-metrics"), {"limit": 24})
        self.assertEqual(metrics_res.status_code, status.HTTP_200_OK)
        self.assertEqual(metrics_res.data["count"], 24)
        self.assertTrue(metrics_res.data["pipeline"]["cache_hit"])

        # Invalid query parameter rejected by Pydantic
        bad_metrics = self.client.get(reverse("dashboard-metrics"), {"limit": 99999})
        self.assertEqual(bad_metrics.status_code, status.HTTP_400_BAD_REQUEST)

        # Force refresh runs pipeline again (cache_hit=False)
        refresh_res = self.client.post(
            reverse("dashboard-pipeline-refresh"),
            {"force": True},
            format="json",
        )
        self.assertEqual(refresh_res.status_code, status.HTTP_200_OK)
        self.assertFalse(refresh_res.data["pipeline"]["cache_hit"])
        self.assertIn("ingest_ms", refresh_res.data["pipeline"]["step_timings_ms"])

    def test_chat_stub_endpoints(self) -> None:
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.access}")

        health_res = self.client.get(reverse("chat-health"))
        self.assertEqual(health_res.status_code, status.HTTP_200_OK)
        self.assertEqual(health_res.data["status"], "ready")
        self.assertTrue(health_res.data["ready"])

        query_res = self.client.post(
            reverse("chat-query-stub"),
            {"prompt": "Why is payment-service p99 latency spiking?"},
            format="json",
        )
        self.assertEqual(query_res.status_code, status.HTTP_200_OK)
        self.assertEqual(query_res.data["status"], "ok")
        self.assertIn("pipeline_result", query_res.data)
        self.assertIn("layer3_4_explanation", query_res.data["pipeline_result"])
        session_id = query_res.data["session"]["id"]

        # Session and messages are persisted
        sessions_res = self.client.get(reverse("chat-sessions"))
        self.assertEqual(sessions_res.status_code, status.HTTP_200_OK)
        self.assertEqual(len(sessions_res.data["sessions"]), 1)

        detail_res = self.client.get(
            reverse("chat-session-detail", kwargs={"session_id": session_id})
        )
        self.assertEqual(detail_res.status_code, status.HTTP_200_OK)
        self.assertEqual(len(detail_res.data["messages"]), 2)
