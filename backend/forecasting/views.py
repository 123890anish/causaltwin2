"""DRF views for Chronos-2 counterfactual forecasting and closed-loop feedback."""

from __future__ import annotations

from django.shortcuts import get_object_or_404
from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from chronous.schemas import ForecastRequestInput
from config.logging import traced_span
from forecasting.models import ForecastRecord
from forecasting.service import record_closed_loop_feedback, run_and_persist_forecast


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: int = Field(ge=1)
    selected_action: str = Field(min_length=1, max_length=64)
    actual_metrics: list[list[float]] = Field(min_length=1)


class ForecastPredictView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("forecasting.predict", user_id=request.user.id):
            try:
                payload = ForecastRequestInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Validation failed.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            try:
                rec = run_and_persist_forecast(
                    service=payload.service,
                    candidates=payload.candidates,
                    pred_len=payload.prediction_length,
                    user=request.user,
                )
            except Exception:
                return Response(
                    {"detail": "Forecast inference failed."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            return Response(
                {
                    "record_id": rec.id,
                    "service": rec.service,
                    "model_version": rec.model_version,
                    "forecasts": rec.forecasts_json,
                    "ranked_interventions": rec.ranked_interventions_json,
                },
                status=status.HTTP_201_CREATED,
            )


class ForecastFeedbackView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("forecasting.feedback", user_id=request.user.id):
            try:
                payload = FeedbackInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Validation failed.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            rec = get_object_or_404(ForecastRecord, id=payload.record_id, user=request.user)
            try:
                updated = record_closed_loop_feedback(
                    rec,
                    selected_action=payload.selected_action,
                    actual_metrics=payload.actual_metrics,
                )
            except ValueError as exc:
                return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

            return Response(
                {
                    "record_id": updated.id,
                    "selected_action": updated.selected_action,
                    "realized_error": updated.realized_error_json,
                },
                status=status.HTTP_200_OK,
            )


class ForecastRecordListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("forecasting.records", user_id=request.user.id):
            records = ForecastRecord.objects.filter(user=request.user)[:20]
            return Response(
                {
                    "records": [
                        {
                            "record_id": r.id,
                            "service": r.service,
                            "model_version": r.model_version,
                            "selected_action": r.selected_action,
                            "realized_error": r.realized_error_json,
                            "created_at": r.created_at.isoformat(),
                        }
                        for r in records
                    ]
                },
                status=status.HTTP_200_OK,
            )
