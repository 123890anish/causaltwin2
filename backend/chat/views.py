"""Chat views wired to the 5-Layer CausalTwinWorkflow with persistent sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from django.shortcuts import get_object_or_404
from pydantic import ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from chat.models import ChatMessage, ChatSession
from chat.schemas import (
    ChatMessageOut,
    ChatQueryInput,
    ChatSessionCreateInput,
    ChatSessionOut,
)
from config.logging import traced_span
from data_pipeline.workflow import CausalTwinWorkflow, WorkflowConfig
from NNR.checkpoint import NNRCheckpointError
from NNR.schema import METRICS
from NNR.verification import resolve_server_verification


def _validation_error(exc: PydanticValidationError) -> Response:
    return Response(
        {
            "detail": "Validation failed.",
            "errors": exc.errors(include_url=False, include_context=False),
        },
        status=status.HTTP_400_BAD_REQUEST,
    )


def _fast_counterfactual_forecaster(
    _history: np.ndarray,
    _past_actions: dict[str, np.ndarray],
    candidates: dict[str, dict[str, float]],
) -> dict[str, np.ndarray]:
    """Lightweight action-conditioned forecaster for interactive chat requests."""
    horizon = 12
    out: dict[str, np.ndarray] = {}
    for name, params in candidates.items():
        arr = np.zeros((len(METRICS), 3, horizon), dtype="float32")
        reps = float(params.get("replicas", 2))
        rate_lim = float(params.get("rate_limit_frac", 1.0))
        pool = float(params.get("pool_size", 10))

        cpu = 0.86 if rate_lim < 0.7 else max(0.28, 0.65 - 0.08 * (reps - 2.0))
        mem = 0.50
        lat = max(55.0, 240.0 - 30.0 * (reps - 2.0) - 1.5 * (pool - 10.0))
        err = max(0.001, 0.006 - 0.001 * (reps - 2.0))
        rps = 220.0 * rate_lim
        qd = max(2.0, 20.0 - 3.0 * (reps - 2.0))

        for idx, val in enumerate([cpu, mem, lat, err, rps, qd]):
            arr[idx, 0, :] = val * 0.9
            arr[idx, 1, :] = val
            arr[idx, 2, :] = val * 1.05
        out[name] = arr
    return out


from chat.cloud_ontology import _DEPLOYMENT_MISSING_EVIDENCE, classify_cloud_incident
from chronous.evaluate import verify_chronos_model_artifact
from data_pipeline.telemetry_connector import resolve_chat_telemetry


def _classify_incident_from_prompt(
    prompt: str,
    deployment_evidence: dict | None = None,
) -> dict:
    """Classify incident using the provider-independent cloud infrastructure ontology."""
    return classify_cloud_incident(prompt, deployment_evidence=deployment_evidence)


def _infer_scenario_context(prompt: str) -> dict:
    """Backward-compatible wrapper for scenario classification."""
    return _classify_incident_from_prompt(prompt)


def _run_chat_pipeline(
    prompt: str,
    session_id: int,
    *,
    telemetry: list[dict] | None = None,
    prometheus_url: str | None = None,
    use_chronos: bool = False,
    allow_unverified_ranker_for_tests: bool = False,
) -> tuple[str, dict]:
    """Execute the 5-Layer CausalTwinWorkflow with real-telemetry & Chronos verification gates."""
    ctx = _classify_incident_from_prompt(prompt)
    outcome_col = ctx["outcome"]
    causal_vars = ctx["causal_variables"]

    tel = resolve_chat_telemetry(
        domain=ctx["infrastructure_domain"],
        outcome_col=outcome_col,
        required_columns=causal_vars,
        telemetry_records=telemetry,
        prometheus_url=prometheus_url,
        promql_queries=ctx.get("promql_queries"),
    )
    df = tel.df
    chronos_eval = verify_chronos_model_artifact()
    verification = resolve_server_verification(
        chronos_verifier=verify_chronos_model_artifact
    )
    # Request parameters never set this flag: it is derived from server-side
    # checkpoint identity, provenance and evaluation evidence only.
    eval_verified = bool(
        tel.is_real_telemetry and verification.forecast_eval_verified
    )

    missing_ev = list(ctx["missing_evidence"])
    if not tel.is_real_telemetry:
        missing_ev.append("live_prometheus_or_broker_telemetry")
    if not chronos_eval["eval_verified"]:
        missing_ev.extend(chronos_eval["issues"])
    missing_ev.extend(verification.issues)

    forecast_fn = _fast_counterfactual_forecaster
    if use_chronos and tel.is_real_telemetry:
        from forecasting.service import forecast_interventions

        forecast_fn = forecast_interventions

    try:
        wf = CausalTwinWorkflow(
            forecast_fn=forecast_fn,
            allow_unverified_ranker_for_tests=allow_unverified_ranker_for_tests,
        )
    except NNRCheckpointError as exc:
        # Fail closed: an unverified/missing NNR checkpoint must never produce
        # remediation rankings. The rest of the analysis remains available.
        blocked = {
            "explanation_status": "insufficient_evidence",
            "execution_status": "blocked_by_safety_controls",
            "status": "NO_VALID_RECOMMENDATION",
            "reason": str(exc),
            "human_view": {
                "executive_summary": "NNR checkpoint is unverified; no remediation recommendation was produced.",
                "predicted_outcomes": "N/A",
                "post_execution_results": "No action executed.",
                "recommended_next_steps": [
                    "Provide a verified NNR checkpoint with provenance and evaluation evidence."
                ],
            },
        }
        return (
            blocked["human_view"]["executive_summary"],
            {
                "layer3_4_explanation": blocked,
                "layer3_4_decision": {"status": "NO_VALID_RECOMMENDATION"},
            },
        )
    cfg = WorkflowConfig(
        incident_id=f"chat-{session_id}",
        service=ctx["service"],
        query=prompt,
        eval_verified=eval_verified,
        verification=verification,
        understanding_metadata={
            "service": ctx["service"],
            "scenario_label": ctx["scenario_label"],
            "subtype": ctx["subtype"],
            "incident_classification": ctx["incident_classification"],
            "infrastructure_domain": ctx["infrastructure_domain"],
            "telemetry_source": tel.source,
            "is_real_telemetry": tel.is_real_telemetry,
            "chronos_eval_status": chronos_eval["status"],
            "missing_evidence": missing_ev,
            "confidence": ctx["confidence"] if tel.is_real_telemetry else "low",
        },
    )
    res = wf.run(
        cfg=cfg,
        corpus_docs=ctx["corpus"],
        telemetry_df=df,
        variable_names=causal_vars,
        variable_to_service=ctx["variable_to_service"],
        service_dependencies=ctx["service_dependencies"],
        treatment=ctx["treatment"],
        outcome=outcome_col,
        common_causes=ctx["common_causes"],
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
        before_means={"latency_p99": 240.0, "error_rate": 0.006, "queue_depth": 20.0, "cpu": 0.65, "mem": 0.50},
        after_means={"latency_p99": 150.0, "error_rate": 0.004, "queue_depth": 10.0, "cpu": 0.49, "mem": 0.50},
    )

    exp = res["layer3_4_explanation"]
    hv = exp.get("human_view", {})
    next_steps = hv.get("recommended_next_steps") or []

    lines = [
        hv.get("executive_summary", f"Status: {exp['explanation_status']}"),
        "",
        f"Predicted Outcomes: {hv.get('predicted_outcomes', 'N/A')}",
        f"Post-Execution: {hv.get('post_execution_results', 'No action executed.')}",
    ]
    if next_steps:
        lines.append("Next Steps: " + " ".join(next_steps))
    return "\n".join(lines), res


class ChatHealthView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("chat.health", user_id=request.user.id):
            return Response(
                {
                    "status": "ready",
                    "ready": True,
                    "storage": "enabled",
                    "pipeline": "5-layer-workflow",
                    "message": "CausalTwin 5-Layer Pipeline active.",
                },
                status=status.HTTP_200_OK,
            )


class ChatSessionListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("chat.sessions.list", user_id=request.user.id):
            sessions = ChatSession.objects.filter(user=request.user)
            return Response(
                {
                    "sessions": [
                        ChatSessionOut.model_validate(s).model_dump(mode="json")
                        for s in sessions
                    ]
                },
                status=status.HTTP_200_OK,
            )

    def post(self, request: Request) -> Response:
        with traced_span("chat.sessions.create", user_id=request.user.id):
            try:
                payload = ChatSessionCreateInput.model_validate(request.data or {})
            except PydanticValidationError as exc:
                return _validation_error(exc)

            session = ChatSession.objects.create(
                user=request.user,
                title=payload.title,
            )
            return Response(
                ChatSessionOut.model_validate(session).model_dump(mode="json"),
                status=status.HTTP_201_CREATED,
            )


class ChatSessionDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request, session_id: int) -> Response:
        with traced_span("chat.sessions.detail", user_id=request.user.id, session_id=session_id):
            session = get_object_or_404(ChatSession, id=session_id, user=request.user)
            messages = session.messages.all()
            return Response(
                {
                    "session": ChatSessionOut.model_validate(session).model_dump(mode="json"),
                    "messages": [
                        ChatMessageOut.model_validate(m).model_dump(mode="json")
                        for m in messages
                    ],
                },
                status=status.HTTP_200_OK,
            )

    def delete(self, request: Request, session_id: int) -> Response:
        with traced_span("chat.sessions.delete", user_id=request.user.id, session_id=session_id):
            session = get_object_or_404(ChatSession, id=session_id, user=request.user)
            session.delete()
            return Response(status=status.HTTP_204_NO_CONTENT)


class ChatQueryStubView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("chat.query", user_id=request.user.id):
            try:
                payload = ChatQueryInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error(exc)

            if payload.session_id is not None:
                session = get_object_or_404(
                    ChatSession, id=payload.session_id, user=request.user
                )
            else:
                title = payload.prompt[:52].strip()
                if len(payload.prompt) > 52:
                    title += "…"
                session = ChatSession.objects.create(
                    user=request.user,
                    title=title or "New Chat",
                )

            if session.title == "New Chat" and not session.messages.exists():
                title = payload.prompt[:52].strip()
                session.title = f"{title}…" if len(payload.prompt) > 52 else title
                session.save(update_fields=["title", "updated_at"])

            user_msg = ChatMessage.objects.create(
                session=session,
                role=ChatMessage.ROLE_USER,
                content=payload.prompt,
            )

            try:
                answer_text, pipeline_result = _run_chat_pipeline(
                    payload.prompt,
                    session.id,
                    telemetry=payload.telemetry,
                    prometheus_url=payload.prometheus_url,
                    use_chronos=payload.use_chronos,
                )
            except Exception:
                return Response(
                    {"detail": "Chat pipeline failed due to an internal processing error."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            assistant_msg = ChatMessage.objects.create(
                session=session,
                role=ChatMessage.ROLE_ASSISTANT,
                content=answer_text,
            )
            session.save(update_fields=["updated_at"])

            return Response(
                {
                    "status": "ok",
                    "session": ChatSessionOut.model_validate(session).model_dump(mode="json"),
                    "user_message": ChatMessageOut.model_validate(user_msg).model_dump(mode="json"),
                    "assistant_message": ChatMessageOut.model_validate(assistant_msg).model_dump(
                        mode="json"
                    ),
                    "pipeline_result": pipeline_result,
                },
                status=status.HTTP_200_OK,
            )
