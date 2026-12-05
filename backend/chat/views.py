"""Chat views wired to the 5-Layer CausalTwinWorkflow with persistent sessions."""

from __future__ import annotations

from django.shortcuts import get_object_or_404
from pydantic import ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from chat.cloud_ontology import _DEPLOYMENT_MISSING_EVIDENCE, classify_cloud_incident
from chat.models import ChatMessage, ChatSession
from chat.schemas import (
    ChatMessageOut,
    ChatQueryInput,
    ChatSessionCreateInput,
    ChatSessionOut,
)
from config.logging import traced_span
from data_pipeline.telemetry_connector import resolve_chat_telemetry


def _validation_error(exc: PydanticValidationError) -> Response:
    return Response(
        {
            "detail": "Validation failed.",
            "errors": exc.errors(include_url=False, include_context=False),
        },
        status=status.HTTP_400_BAD_REQUEST,
    )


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
    max_candidates: int = 4,
    shortlist_top_k: int = 2,
) -> tuple[str, dict]:
    """Execute the Qwen3 + deterministic MCDA workflow using validated real telemetry."""
    _ = (use_chronos, allow_unverified_ranker_for_tests)
    return _run_qwen_mcda_chat_pipeline(
        prompt,
        session_id,
        telemetry=telemetry,
        prometheus_url=prometheus_url,
        max_candidates=max_candidates,
        shortlist_top_k=shortlist_top_k,
    )


class ChatHealthView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("chat.health", user_id=request.user.id):
            return Response(
                {
                    "status": "ready",
                    "ready": True,
                    "storage": "enabled",
                    "pipeline": "qwen3-mcda-5-layer-workflow",
                    "message": "CausalTwin Qwen3 + MCDA 5-Layer Pipeline active.",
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
                answer_text, pipeline_result = _run_qwen_mcda_chat_pipeline(
                    payload.prompt,
                    session.id,
                    test_case_id=payload.test_case_id,
                    service_override=payload.service,
                    telemetry=payload.telemetry,
                    prometheus_url=payload.prometheus_url,
                    mcda_weights=payload.mcda_weights,
                    execute_testbed=payload.execute_testbed,
                    max_candidates=payload.max_candidates,
                    shortlist_top_k=payload.shortlist_top_k,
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


def _run_qwen_mcda_chat_pipeline(
    prompt: str,
    session_id: int,
    *,
    test_case_id: str | None = None,
    service_override: str | None = None,
    telemetry: list[dict] | None = None,
    prometheus_url: str | None = None,
    mcda_weights: dict[str, float] | None = None,
    execute_testbed: bool = False,
    max_candidates: int = 4,
    shortlist_top_k: int = 2,
) -> tuple[str, dict]:
    """Execute the Qwen3 + Candidate Validation + Preliminary Shortlisting + MCDA Decision pipeline."""
    from data_pipeline.workflow import run_qwen3_mcda_decision_workflow

    ctx = _classify_incident_from_prompt(prompt)
    service = service_override or ctx["service"]
    tc_id = test_case_id or f"tc-session-{session_id}"

    tel = resolve_chat_telemetry(
        domain=ctx["infrastructure_domain"],
        outcome_col=ctx["outcome"],
        required_columns=ctx["causal_variables"],
        telemetry_records=telemetry,
        prometheus_url=prometheus_url,
        promql_queries=ctx.get("promql_queries"),
        allow_synthetic_fixture=False,
    )

    res = run_qwen3_mcda_decision_workflow(
        test_case_id=tc_id,
        service=service,
        query=prompt,
        telemetry_df=tel.df,
        is_real_telemetry=tel.is_real_telemetry,
        telemetry_source=tel.source,
        corpus_docs=list(ctx["corpus"]),
        domain_context=ctx,
        mcda_weights=mcda_weights,
        execute_docker_live=execute_testbed,
        max_candidates=max_candidates,
        shortlist_top_k=shortlist_top_k,
    )
    hv = res["layer3_4_explanation"]["human_view"]
    lines = [
        hv.get("executive_summary", f"Status: {res['final_status']}"),
        "",
        f"Predicted Outcomes: {hv.get('predicted_outcomes', 'N/A')}",
        f"Post-Execution: {hv.get('post_execution_results', 'No action executed.')}",
    ]
    next_steps = hv.get("recommended_next_steps") or []
    if next_steps:
        lines.append("Next Steps: " + " ".join(next_steps))
    return "\n".join(lines), res


class TestCaseEvaluateView(APIView):
    """Dedicated DRF endpoint for Qwen3 + Candidate Validation + MCDA test-case evaluation."""

    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("chat.evaluate_test_case", user_id=request.user.id):
            try:
                payload = ChatQueryInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error(exc)

            try:
                summary_text, result = _run_qwen_mcda_chat_pipeline(
                    payload.prompt,
                    payload.session_id or 1,
                    test_case_id=payload.test_case_id,
                    service_override=payload.service,
                    telemetry=payload.telemetry,
                    prometheus_url=payload.prometheus_url,
                    mcda_weights=payload.mcda_weights,
                    execute_testbed=payload.execute_testbed,
                    max_candidates=payload.max_candidates,
                    shortlist_top_k=payload.shortlist_top_k,
                )
            except ValueError as exc:
                return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
            except Exception:
                return Response(
                    {"detail": "Test-case evaluation failed due to an internal error."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            return Response(
                {
                    "status": result["final_status"],
                    "summary_text": summary_text,
                    "pipeline_result": result,
                },
                status=status.HTTP_200_OK,
            )

