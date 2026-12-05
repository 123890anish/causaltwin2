"""Dashboard API views backed by cached/chunked data_pipeline and Logfire spans."""

from __future__ import annotations

from pydantic import ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from config.logging import traced_span
from dashboard.schemas import MetricsQueryInput, RefreshPipelineInput
from data_pipeline.runner import get_or_run_pipeline


class SummaryView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("dashboard.summary", user_id=request.user.id):
            snapshot = get_or_run_pipeline(user_id=request.user.id)
            return Response(
                {
                    "summary": snapshot.summary.model_dump(mode="json"),
                    "pipeline": snapshot.pipeline.model_dump(mode="json"),
                },
                status=status.HTTP_200_OK,
            )


class MetricsView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("dashboard.metrics", user_id=request.user.id):
            raw_params = {
                key: value
                for key, value in request.query_params.items()
                if key in {"limit", "status"}
            }
            try:
                query = MetricsQueryInput.model_validate(raw_params)
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Invalid query parameters.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            snapshot = get_or_run_pipeline(user_id=request.user.id)
            points = snapshot.series
            if query.status != "all":
                points = [pt for pt in points if pt.status == query.status]
            points = points[-query.limit :]

            return Response(
                {
                    "count": len(points),
                    "series": [pt.model_dump(mode="json") for pt in points],
                    "pipeline": snapshot.pipeline.model_dump(mode="json"),
                },
                status=status.HTTP_200_OK,
            )


class PipelineRefreshView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("dashboard.pipeline_refresh", user_id=request.user.id):
            try:
                payload = RefreshPipelineInput.model_validate(request.data or {})
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Invalid request body.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            snapshot = get_or_run_pipeline(
                force_refresh=payload.force,
                user_id=request.user.id,
            )
            return Response(
                {
                    "summary": snapshot.summary.model_dump(mode="json"),
                    "pipeline": snapshot.pipeline.model_dump(mode="json"),
                },
                status=status.HTTP_200_OK,
            )
