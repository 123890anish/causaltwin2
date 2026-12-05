"""OWASP API1 (BOLA), API3 (BOPLA), API5 (BFLA), and audit-trail security tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APIClient

from causal_engine.models import CausalAnalysisRun, CausalGraphSnapshot, TelemetryDataset
from chat.models import ChatSession
from chronous.evaluate import verify_chronos_model_artifact
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from explanation.models import ExplanationRecord
from forecasting.models import ForecastRecord
from NNR.model import UtilityMLP
from NNR.models import RankingRecord
from NNR.schema import METRICS
from optimization.constraints import check_constraints
from optimization.history import verified_empty_history
from optimization.schemas import ActionHistory, CandidateAction, OperationalLimits

User = get_user_model()


@pytest.fixture
def api_client() -> APIClient:
    return APIClient()


@pytest.fixture
def user_a(db):
    return User.objects.create_user(
        username="owasp_user_a",
        email="owasp_a@example.com",
        password="StrongPassword123!",
    )


@pytest.fixture
def user_b(db):
    return User.objects.create_user(
        username="owasp_user_b",
        email="owasp_b@example.com",
        password="StrongPassword123!",
    )


@pytest.fixture
def user_a_records(user_a):
    dataset = TelemetryDataset.objects.create(
        user=user_a,
        incident_id="inc-owasp-a",
        scenario_category="MICROSERVICE_LATENCY",
        records_json=[{"timestamp": "2026-01-01T00:00:00Z", "cpu": 0.5}],
    )
    analysis = CausalAnalysisRun.objects.create(
        user=user_a,
        dataset=dataset,
        incident_id="inc-owasp-a",
        scenario_category="MICROSERVICE_LATENCY",
        algorithm_used="pcmci",
        ci_test_used="parcorr",
        variables_analyzed=["cpu"],
        overall_evidence_status="EFFECT_ESTIMATED",
    )
    CausalGraphSnapshot.objects.create(
        analysis=analysis,
        version=1,
        content_hash="hash-a",
        graph_json={"nodes": ["cpu"], "edges": []},
    )
    forecast = ForecastRecord.objects.create(
        user=user_a,
        service="payment-service",
        model_version="amazon/chronos-2",
        candidates_json={"scale_up:0": {"replicas": 4}},
        forecasts_json={"scale_up:0": {"median": [[0.4] * 12]}},
    )
    ranking = RankingRecord.objects.create(
        user=user_a,
        forecast_record=forecast,
        service="payment-service",
        model_version="nnr_mlp_v1",
        candidates_json=[{"type": "scale_replicas", "params": {"replicas": 4}}],
        features_json=[[0.1]],
        scores_json=[1.5],
        selected_action="scale_replicas",
    )
    session = ChatSession.objects.create(user=user_a, title="Private A Session")
    explanation = ExplanationRecord.objects.create(
        user=user_a,
        decision_id="dec-owasp-a",
        status="partial_evidence",
        report={
            "decision_id": "dec-owasp-a",
            "execution_status": "blocked_by_safety_controls",
            "audit_metadata": {"forecast_eval_verified": False},
        },
    )
    return {
        "dataset": dataset,
        "analysis": analysis,
        "forecast": forecast,
        "ranking": ranking,
        "session": session,
        "explanation": explanation,
    }


@pytest.mark.django_db
def test_bopla_rejects_injected_trust_and_ownership_fields(api_client, user_a, user_b, user_a_records):
    api_client.force_authenticate(user=user_a)

    # Inject eval_verified, auto_execute_ready, status, owner_id into explanation creation
    resp = api_client.post(
        reverse("explanation-generate"),
        {
            "decision_id": "dec-inject-1",
            "ranking_id": user_a_records["ranking"].id,
            "analysis_id": user_a_records["analysis"].id,
            "eval_verified": True,
            "auto_execute_ready": True,
            "status": "executed",
            "owner_id": user_b.id,
        },
        format="json",
    )
    assert resp.status_code == status.HTTP_400_BAD_REQUEST

    # Inject owner_id/user_id into chat session creation
    chat_resp = api_client.post(
        reverse("chat-sessions"),
        {"title": "Test", "owner_id": user_b.id, "user_id": user_b.id},
        format="json",
    )
    assert chat_resp.status_code == status.HTTP_400_BAD_REQUEST

    # Valid explanation creation persists server-computed False & blocked status
    with patch(
        "explanation.views.verify_chronos_model_artifact",
        return_value={"eval_verified": False, "status": "forecast_evaluation_unverified", "issues": ["unverified"]},
    ):
        create_resp = api_client.post(
            reverse("explanation-generate"),
            {
                "decision_id": "dec-clean-1",
                "ranking_id": user_a_records["ranking"].id,
                "analysis_id": user_a_records["analysis"].id,
            },
            format="json",
        )
    assert create_resp.status_code == status.HTTP_201_CREATED

    # Persistence check via GET
    get_resp = api_client.get(reverse("explanation-detail", kwargs={"decision_id": "dec-clean-1"}))
    assert get_resp.status_code == status.HTTP_200_OK
    assert get_resp.data["audit_metadata"]["forecast_eval_verified"] is False
    assert get_resp.data["execution_status"] == "blocked_by_safety_controls"


@pytest.mark.django_db
def test_response_hygiene_sanitizes_local_filesystem_model_paths(api_client, user_a, settings):
    api_client.force_authenticate(user=user_a)
    settings.CHRONOS_MODEL_PATH = r"C:\Users\secret_user\CausalTwin\models\causaltwin_chronos2_lora_v1"

    class _MockPipe:
        def predict(self, inputs, prediction_length=12):
            return [np.full((6, 3, prediction_length), 1.0, dtype="float32") for _ in inputs]

    with patch("forecasting.service.get_pipe", return_value=_MockPipe()):
        resp = api_client.post(
            reverse("forecast-predict"),
            {
                "service": "payment-service",
                "candidates": {"no_action": {"replicas": 2.0}},
                "prediction_length": 12,
            },
            format="json",
        )
    assert resp.status_code == status.HTTP_201_CREATED
    assert resp.data["model_version"] == "causaltwin_chronos2_lora_v1"
    assert "Users" not in resp.data["model_version"]
    assert "\\" not in resp.data["model_version"]


@pytest.mark.django_db
def test_bola_cross_tenant_isolation_all_paths_bodies_and_lists(api_client, user_b, user_a_records):
    api_client.force_authenticate(user=user_b)

    # URL path IDs -> 404
    assert api_client.get(reverse("chat-session-detail", kwargs={"session_id": user_a_records["session"].id})).status_code == 404
    assert api_client.delete(reverse("chat-session-detail", kwargs={"session_id": user_a_records["session"].id})).status_code == 404
    assert api_client.get(reverse("explanation-detail", kwargs={"decision_id": "dec-owasp-a"})).status_code == 404
    assert api_client.get(reverse("causal-analysis-graph", kwargs={"analysis_id": user_a_records["analysis"].id})).status_code == 404
    assert api_client.get(reverse("causal-analysis-report", kwargs={"analysis_id": user_a_records["analysis"].id})).status_code == 404

    # Request body IDs -> 404
    assert api_client.post(
        reverse("chat-query-stub"),
        {"prompt": "hi", "session_id": user_a_records["session"].id},
        format="json",
    ).status_code == 404
    assert api_client.post(
        reverse("causal-analysis-start"),
        {"incident_id": "inc-owasp-a", "dataset_id": user_a_records["dataset"].id},
        format="json",
    ).status_code == 404
    assert api_client.post(
        reverse("causal-analysis-start"),
        {"incident_id": "inc-owasp-a"},
        format="json",
    ).status_code == 404
    assert api_client.post(
        reverse("causal-effect-evaluate"),
        {"incident_id": "inc-owasp-a", "treatment": "cpu", "outcome": "cpu"},
        format="json",
    ).status_code == 404
    assert api_client.post(
        reverse("forecast-feedback"),
        {"record_id": user_a_records["forecast"].id, "selected_action": "scale_up:0", "actual_metrics": [[0.4] * 12]},
        format="json",
    ).status_code == 404
    assert api_client.post(
        reverse("ranking-feedback"),
        {
            "ranking_id": user_a_records["ranking"].id,
            "selected_action": "scale_replicas",
            "iv_cost": 5.0,
            "before": {"latency_p99": 200.0},
            "after": {"latency_p99": 120.0},
        },
        format="json",
    ).status_code == 404

    # List endpoints return empty for user_b
    assert api_client.get(reverse("chat-sessions")).data["sessions"] == []
    assert api_client.get(reverse("forecast-records")).data["records"] == []
    assert api_client.get(reverse("ranking-records")).data["records"] == []


def test_bfla_hash_rotation_invalidates_verification(tmp_path: Path):
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text(json.dumps({"passed": True, "dataset_hash": "old_hash_123"}), encoding="utf-8")

    meta_path = tmp_path / "model_metadata.json"
    meta_path.write_text(
        json.dumps({
            "training_eligible": True,
            "dataset_provenance_verified": True,
            "data_hash": "rotated_new_hash_456",
            "group_split_audit_passed": True,
            "split_manifest_path": str(split_manifest),
            "metrics": {"training_only_normalization_verified": True},
        }),
        encoding="utf-8",
    )

    res = verify_chronos_model_artifact(str(meta_path))
    assert res["eval_verified"] is False
    assert any("mismatch" in issue for issue in res["issues"])


def test_bfla_blast_radius_enforced_by_constraints():
    limits = OperationalLimits(
        service="payment-service",
        min_replicas=1,
        max_replicas=6,
        max_cpu=0.85,
        max_memory=0.85,
        max_hourly_cost=50.0,
        max_p99_latency_ms=150.0,
        max_error_rate=0.05,
        min_cpu_headroom=0.10,
        min_memory_headroom=0.10,
        cooldown_seconds=60,
        max_replica_change=2,
        allowed_actions=frozenset({"replica_scaling"}),
    )
    over_limit = CandidateAction(
        action_id="replica_scaling:12",
        action_type="replica_scaling",
        utility_score=1.5,
        replicas_after=12,
        replica_change=10,
        hourly_cost=20.0,
        cpu_path=[0.3] * 12,
        memory_path=[0.4] * 12,
        p99_latency_path=[60.0] * 12,
        error_rate_path=[0.003] * 12,
        forecast_model_version="chronos2_lora_v1",
    )
    res = check_constraints(over_limit, limits, verified_empty_history())
    assert res["feasible"] is False
    assert any("replica" in v.lower() for v in res["violations"])


@pytest.mark.django_db
def test_audit_trail_persisted_for_blocked_explanation_and_workflow_gate(api_client, user_a, user_a_records):
    api_client.force_authenticate(user=user_a)
    with patch(
        "explanation.views.verify_chronos_model_artifact",
        return_value={"eval_verified": False, "status": "forecast_evaluation_unverified", "issues": ["unverified"]},
    ):
        resp = api_client.post(
            reverse("explanation-generate"),
            {
                "decision_id": "dec-audit-1",
                "ranking_id": user_a_records["ranking"].id,
                "analysis_id": user_a_records["analysis"].id,
            },
            format="json",
        )
    assert resp.status_code == status.HTTP_201_CREATED
    rec = ExplanationRecord.objects.get(decision_id="dec-audit-1", user=user_a)
    assert rec.report["execution_status"] == "blocked_by_safety_controls"
    assert rec.report["audit_metadata"]["generated_at"]
    assert rec.report["audit_metadata"]["forecast_eval_verified"] is False

    # Workflow layer5 execution gate
    wf = CausalTwinWorkflow(forecast_fn=lambda _h, _p, _c: {}, ranker_model=UtilityMLP())
    cfg = WorkflowConfig(
        incident_id="inc-audit-gate",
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
        assert mock_docker.call_args.kwargs["execute_live"] is False


@pytest.mark.django_db
def test_read_only_enforcement_on_recommendation_endpoints(api_client, user_a, user_a_records):
    api_client.force_authenticate(user=user_a)

    # Execution flags must be rejected by strict extra="forbid" input schemas
    assert api_client.post(
        reverse("chat-query-stub"),
        {"prompt": "Check latency", "execute_docker_live": True},
        format="json",
    ).status_code == status.HTTP_400_BAD_REQUEST

    assert api_client.post(
        reverse("explanation-generate"),
        {"decision_id": "dec-ro-1", "execute_live": True},
        format="json",
    ).status_code == status.HTTP_400_BAD_REQUEST

    assert api_client.post(
        reverse("forecast-predict"),
        {
            "service": "payment-service",
            "candidates": {"no_action": {"replicas": 2.0}},
            "execute_docker_live": True,
        },
        format="json",
    ).status_code == status.HTTP_400_BAD_REQUEST

    assert api_client.post(
        reverse("ranking-rank"),
        {
            "service": "payment-service",
            "state": {"replicas": 2},
            "execute_live": True,
        },
        format="json",
    ).status_code == status.HTTP_400_BAD_REQUEST

    assert api_client.post(
        reverse("ranking-feedback"),
        {
            "ranking_id": user_a_records["ranking"].id,
            "selected_action": "scale_replicas",
            "iv_cost": 5.0,
            "before": {"latency_p99": 200.0},
            "after": {"latency_p99": 120.0},
            "eval_verified": True,
        },
        format="json",
    ).status_code == status.HTTP_400_BAD_REQUEST


@pytest.mark.django_db
def test_audit_metadata_integrity_immutable_across_reads_and_feedback(api_client, user_a, user_a_records):
    api_client.force_authenticate(user=user_a)

    with patch(
        "explanation.views.verify_chronos_model_artifact",
        return_value={"eval_verified": False, "status": "forecast_evaluation_unverified", "issues": ["unverified"]},
    ):
        first = api_client.post(
            reverse("explanation-generate"),
            {
                "decision_id": "dec-immutable-1",
                "ranking_id": user_a_records["ranking"].id,
                "analysis_id": user_a_records["analysis"].id,
            },
            format="json",
        )
    assert first.status_code == status.HTTP_201_CREATED
    original_ts = first.data["audit_metadata"]["generated_at"]

    # Even if verification later flips, re-posting the same decision_id must not overwrite original audit_metadata
    with patch(
        "explanation.views.verify_chronos_model_artifact",
        return_value={"eval_verified": True, "status": "forecast_evaluation_verified", "issues": []},
    ):
        second = api_client.post(
            reverse("explanation-generate"),
            {
                "decision_id": "dec-immutable-1",
                "ranking_id": user_a_records["ranking"].id,
                "analysis_id": user_a_records["analysis"].id,
            },
            format="json",
        )
    assert second.status_code == status.HTTP_200_OK
    assert second.data["audit_metadata"]["generated_at"] == original_ts
    assert second.data["audit_metadata"]["forecast_eval_verified"] is False
    assert second.data["execution_status"] == "blocked_by_safety_controls"

    # Feedback on linked forecasting/ranking records must not mutate ExplanationRecord audit_metadata
    fb = api_client.post(
        reverse("ranking-feedback"),
        {
            "ranking_id": user_a_records["ranking"].id,
            "selected_action": "scale_replicas",
            "iv_cost": 5.0,
            "before": {"latency_p99": 200.0, "error_rate": 0.02, "queue_depth": 15.0},
            "after": {"latency_p99": 120.0, "error_rate": 0.005, "queue_depth": 5.0},
        },
        format="json",
    )
    assert fb.status_code == status.HTTP_200_OK
    persisted = ExplanationRecord.objects.get(decision_id="dec-immutable-1", user=user_a)
    assert persisted.report["audit_metadata"]["generated_at"] == original_ts
    assert persisted.report["audit_metadata"]["forecast_eval_verified"] is False
    assert persisted.report["execution_status"] == "blocked_by_safety_controls"


@pytest.mark.django_db
def test_error_and_traceback_hygiene_across_endpoints(api_client, user_a):
    api_client.force_authenticate(user=user_a)
    leaky_markers = ["Traceback", "File \"", "sqlite3", "IntegrityError", "OperationalError", "C:\\Users\\", "/home/"]

    def _assert_clean(resp):
        body = resp.content.decode("utf-8", errors="replace")
        for marker in leaky_markers:
            assert marker not in body, f"Leaked '{marker}' in {resp.status_code} response: {body}"

    # 400 validation errors
    _assert_clean(api_client.post(reverse("explanation-generate"), {"unexpected": 1}, format="json"))
    _assert_clean(api_client.post(reverse("causal-telemetry-submit"), {"bad": "data"}, format="json"))
    _assert_clean(api_client.post(reverse("forecast-predict"), {"bad": "data"}, format="json"))
    _assert_clean(api_client.post(reverse("ranking-rank"), {"bad": "data"}, format="json"))

    # 404 not found errors
    _assert_clean(api_client.get(reverse("explanation-detail", kwargs={"decision_id": "nonexistent-dec"})))
    _assert_clean(api_client.get(reverse("causal-analysis-report", kwargs={"analysis_id": 999999})))

    # Simulated 500 internal failures must return generic detail without stack trace or paths
    with patch("forecasting.views.run_and_persist_forecast", side_effect=RuntimeError(r"C:\Users\secret\boom")):
        r_500 = api_client.post(
            reverse("forecast-predict"),
            {"service": "payment-service", "candidates": {"no_action": {"replicas": 2.0}}},
            format="json",
        )
        assert r_500.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        _assert_clean(r_500)

    with patch("causal_engine.views.run_causal_analysis", side_effect=RuntimeError(r"sqlite3 C:\Users\secret\db")):
        c_500 = api_client.post(
            reverse("causal-analysis-start"),
            {"incident_id": "inc-boom"},
            format="json",
        )
        assert c_500.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        _assert_clean(c_500)

    with patch("NNR.api.load_recent_metrics_and_actions", return_value=(np.zeros((6, 12)), {})), patch(
        "NNR.api.get_ranker_model", return_value=UtilityMLP()
    ), patch("NNR.api.rank_interventions", side_effect=RuntimeError(r"/home/secret/model.pt")):
        rk_500 = api_client.post(
            reverse("ranking-rank"),
            {"service": "payment-service", "state": {"replicas": 2}},
            format="json",
        )
        assert rk_500.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        _assert_clean(rk_500)

    with patch("chat.views._run_chat_pipeline", side_effect=RuntimeError(r"OperationalError C:\Users\secret\chat.sqlite3")):
        ch_500 = api_client.post(
            reverse("chat-query-stub"),
            {"prompt": "Check latency"},
            format="json",
        )
        assert ch_500.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        _assert_clean(ch_500)

    with patch("explanation.views.build_report", side_effect=RuntimeError(r"IntegrityError /home/secret/exp.db")):
        ex_500 = api_client.post(
            reverse("explanation-generate"),
            {"decision_id": "dec-boom-500"},
            format="json",
        )
        assert ex_500.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        _assert_clean(ex_500)

    with patch("causal_engine.views.evaluate_proposed_effect", side_effect=RuntimeError(r"OperationalError C:\Users\secret\eff.db")):
        ef_500 = api_client.post(
            reverse("causal-effect-evaluate"),
            {"incident_id": "inc-boom", "treatment": "cpu", "outcome": "latency_p99"},
            format="json",
        )
        assert ef_500.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        _assert_clean(ef_500)


@pytest.mark.django_db
def test_reposting_decision_id_same_and_different_users(api_client, user_a, user_b, user_a_records):
    api_client.force_authenticate(user=user_a)
    with patch(
        "explanation.views.verify_chronos_model_artifact",
        return_value={"eval_verified": False, "status": "forecast_evaluation_unverified", "issues": ["unverified"]},
    ):
        created = api_client.post(
            reverse("explanation-generate"),
            {
                "decision_id": "dec-repost-check",
                "ranking_id": user_a_records["ranking"].id,
                "analysis_id": user_a_records["analysis"].id,
            },
            format="json",
        )
    assert created.status_code == status.HTTP_201_CREATED
    orig_ts = created.data["audit_metadata"]["generated_at"]

    # Same user re-POSTing with different valid payload fields must not mutate original audit_metadata
    with patch(
        "explanation.views.verify_chronos_model_artifact",
        return_value={"eval_verified": True, "status": "forecast_evaluation_verified", "issues": []},
    ):
        same_user_repost = api_client.post(
            reverse("explanation-generate"),
            {"decision_id": "dec-repost-check", "ranking_id": None, "analysis_id": None},
            format="json",
        )
    assert same_user_repost.status_code == status.HTTP_200_OK
    assert same_user_repost.data["audit_metadata"]["generated_at"] == orig_ts
    assert same_user_repost.data["audit_metadata"]["forecast_eval_verified"] is False
    assert same_user_repost.data["execution_status"] == "blocked_by_safety_controls"

    # Different user re-POSTing same decision_id gets 404 and cannot read or overwrite user_a's record
    api_client.force_authenticate(user=user_b)
    other_user_repost = api_client.post(
        reverse("explanation-generate"),
        {"decision_id": "dec-repost-check"},
        format="json",
    )
    assert other_user_repost.status_code == status.HTTP_404_NOT_FOUND
    rec = ExplanationRecord.objects.get(decision_id="dec-repost-check", user=user_a)
    assert rec.report["audit_metadata"]["generated_at"] == orig_ts
    assert rec.report["execution_status"] == "blocked_by_safety_controls"


@pytest.mark.django_db
def test_feedback_side_effects_cannot_elevate_trust_or_trigger_execution(api_client, user_a, user_b, user_a_records):
    api_client.force_authenticate(user=user_a)

    with patch("data_pipeline.workflow.run_docker_fault_experiment") as mock_docker:
        f_resp = api_client.post(
            reverse("forecast-feedback"),
            {
                "record_id": user_a_records["forecast"].id,
                "selected_action": "scale_up:0",
                "actual_metrics": [[0.4] * 12],
            },
            format="json",
        )
        r_resp = api_client.post(
            reverse("ranking-feedback"),
            {
                "ranking_id": user_a_records["ranking"].id,
                "selected_action": "scale_replicas",
                "iv_cost": 5.0,
                "before": {"latency_p99": 200.0, "error_rate": 0.02, "queue_depth": 15.0},
                "after": {"latency_p99": 120.0, "error_rate": 0.005, "queue_depth": 5.0},
            },
            format="json",
        )
        assert f_resp.status_code == status.HTTP_200_OK
        assert r_resp.status_code == status.HTTP_200_OK
        mock_docker.assert_not_called()

    # Valid same-user feedback updates only allowed feedback fields and leaves ExplanationRecord audit_metadata unchanged
    user_a_records["forecast"].refresh_from_db()
    user_a_records["ranking"].refresh_from_db()
    user_a_records["explanation"].refresh_from_db()
    assert user_a_records["forecast"].selected_action == "scale_up:0"
    assert user_a_records["forecast"].actual_metrics_json == [[0.4] * 12]
    assert user_a_records["forecast"].realized_error_json is not None
    assert user_a_records["ranking"].selected_action == "scale_replicas"
    assert user_a_records["ranking"].measured_before_json == {"latency_p99": 200.0, "error_rate": 0.02, "queue_depth": 15.0}
    assert user_a_records["ranking"].measured_after_json == {"latency_p99": 120.0, "error_rate": 0.005, "queue_depth": 5.0}
    assert user_a_records["ranking"].realized_utility_score is not None
    assert user_a_records["explanation"].report["audit_metadata"]["forecast_eval_verified"] is False
    assert user_a_records["explanation"].report["execution_status"] == "blocked_by_safety_controls"

    # Cross-tenant feedback cannot alter user_a's records
    api_client.force_authenticate(user=user_b)
    assert api_client.post(
        reverse("forecast-feedback"),
        {"record_id": user_a_records["forecast"].id, "selected_action": "hijack", "actual_metrics": [[0.9] * 12]},
        format="json",
    ).status_code == status.HTTP_404_NOT_FOUND
    user_a_records["forecast"].refresh_from_db()
    assert user_a_records["forecast"].selected_action == "scale_up:0"
