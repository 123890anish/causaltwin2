"""Tests for the evidence-gated explanation engine and Django API."""

from __future__ import annotations

from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)

User = get_user_model()


def _sample_causal() -> CausalEvidence:
    return CausalEvidence(
        root_cause_metric="cpu_usage",
        affected_service="payment-service",
        causal_path=["api-gateway", "payment-service", "postgres-db"],
        relationship="lagged positive, lag=2",
        p_value=0.002,
        lag=2,
        graph_version="v1",
    )


def _sample_intervention(
    action: str = "scale_replicas",
    effect: float = -45.0,
    ref_passed: bool = True,
) -> InterventionEvidence:
    return InterventionEvidence(
        action=action,
        outcome_metric="latency_p99",
        estimated_effect=effect,
        confidence_interval=(-60.0, -30.0),
        estimand="backdoor",
        refutations={"placebo_treatment": {"passed": ref_passed, "p_value": 0.42}},
        dowhy_version="0.14",
    )


def _sample_forecast(
    eval_verified: bool = True,
    lat_delta: float = -50.0,
) -> ForecastEvidence:
    base_lat = [200.0, 210.0, 205.0]
    int_lat = [v + lat_delta for v in base_lat]
    return ForecastEvidence(
        metrics=["latency_p99"],
        quantile_levels=[0.1, 0.5, 0.9],
        baseline={"latency_p99": {"p10": [180.0] * 3, "p50": base_lat, "p90": [230.0] * 3}},
        intervention={"latency_p99": {"p10": [130.0] * 3, "p50": int_lat, "p90": [180.0] * 3}},
        horizon=3,
        model_version="chronos2_v1",
        eval_verified=eval_verified,
    )


def _sample_opt(
    status_val: str = "SELECTED",
    selected: str | None = "scale_replicas:payment-service:123",
    rejected: list | None = None,
) -> OptimizationEvidence:
    return OptimizationEvidence(
        selected_action=selected,
        action_type="scale_replicas" if selected else None,
        utility_score=0.85 if selected else None,
        status=status_val,
        constraints_checked=["cpu_limit", "latency_slo"],
        rejected=rejected or [],
        limits_version="v1",
    )


def test_missing_dowhy_gives_insufficient_not_crash() -> None:
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=None,
        forecast=_sample_forecast(),
        optimization=_sample_opt(),
    )
    rep = build_report(b)
    assert rep["explanation_status"] == "insufficient_evidence"
    assert "No DoWhy effect estimate" in " ".join(rep["evidence_gaps"])


def test_no_optimizer_output_is_insufficient() -> None:
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(),
        forecast=_sample_forecast(),
        optimization=None,
    )
    rep = build_report(b)
    assert rep["explanation_status"] == "insufficient_evidence"
    assert rep["selected_action"] is None


def test_unverified_forecast_never_yields_evidence_available() -> None:
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(),
        forecast=_sample_forecast(eval_verified=False),
        optimization=_sample_opt(),
    )
    rep = build_report(b)
    assert rep["explanation_status"] == "partial_evidence"
    assert "Forecast model evaluation is not verified." in rep["evidence_gaps"]


def test_failed_refutation_surfaces_in_findings_and_downgrades_status() -> None:
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(ref_passed=False),
        forecast=_sample_forecast(eval_verified=True),
        optimization=_sample_opt(),
    )
    rep = build_report(b)
    assert rep["explanation_status"] == "partial_evidence"
    ref_finding = next(f for f in rep["consistency_findings"] if f["check"] == "refutations_passed")
    assert ref_finding["ok"] is False


def test_sign_disagreement_dowhy_vs_forecast_flagged() -> None:
    # DoWhy says latency decreases (-45), forecast says latency increases (+50)
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(effect=-45.0),
        forecast=_sample_forecast(eval_verified=True, lat_delta=+50.0),
        optimization=_sample_opt(),
    )
    rep = build_report(b)
    assert rep["explanation_status"] == "partial_evidence"
    dir_finding = next(f for f in rep["consistency_findings"] if f["check"] == "dowhy_vs_forecast_direction")
    assert dir_finding["ok"] is False


def test_rejected_reason_uses_registered_text_only() -> None:
    opt = _sample_opt(
        rejected=[{"action_id": "rate_limit:1", "violations": ["BUDGET_LIMIT_EXCEEDED"]}]
    )
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(),
        forecast=_sample_forecast(),
        optimization=opt,
    )
    rep = build_report(b)
    reasons = rep["sections"]["decision"]["rejected"][0]["reasons"]
    assert reasons == ["hourly cost exceeds the budget"]


def test_unknown_violation_code_is_labelled_not_invented() -> None:
    opt = _sample_opt(
        rejected=[{"action_id": "custom:1", "violations": ["THROUGHPUT_LIMIT_CUSTOM"]}]
    )
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(),
        forecast=_sample_forecast(),
        optimization=opt,
    )
    rep = build_report(b)
    reasons = rep["sections"]["decision"]["rejected"][0]["reasons"]
    assert reasons == ["constraint THROUGHPUT_LIMIT_CUSTOM (no description registered)"]


def test_no_feasible_action_report_has_no_selected_action() -> None:
    opt = _sample_opt(status_val="NO_FEASIBLE_ACTION", selected=None)
    b = EvidenceBundle(
        causal=_sample_causal(),
        intervention=_sample_intervention(),
        forecast=_sample_forecast(),
        optimization=opt,
    )
    rep = build_report(b)
    assert rep["selected_action"] is None
    assert "No candidate passed" in rep["sections"]["decision"]["statement"]


class ExplanationAPITests(APITestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(
            username="explain_user",
            email="explain@example.com",
            password="StrongPassword123!",
        )
        login_res = self.client.post(
            reverse("auth-login"),
            {"username": "explain_user", "password": "StrongPassword123!"},
            format="json",
        )
        self.access = login_res.data["access"]

    def test_generate_and_retrieve_immutable_explanation(self) -> None:
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.access}")
        res = self.client.post(
            reverse("explanation-generate"),
            {"decision_id": "dec_test_001"},
            format="json",
        )
        self.assertEqual(res.status_code, status.HTTP_201_CREATED)
        self.assertEqual(res.data["explanation_status"], "insufficient_evidence")
        self.assertEqual(res.data["execution_status"], "blocked_by_safety_controls")

        # Retrieving again returns stored immutable report
        get_res = self.client.get(
            reverse("explanation-detail", kwargs={"decision_id": "dec_test_001"})
        )
        self.assertEqual(get_res.status_code, status.HTTP_200_OK)
        self.assertEqual(get_res.data["decision_id"], "dec_test_001")
