"""DRF views for constrained intervention ranking and closed-loop feedback."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from django.conf import settings
from django.shortcuts import get_object_or_404
from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from chronous.schemas import QUANTILES
from config.logging import traced_span
from forecasting.models import ForecastRecord
from forecasting.service import forecast_interventions, load_recent_metrics_and_actions
from types import SimpleNamespace

from NNR.checkpoint import NNRCheckpointError
from NNR.model import UtilityMLP
from NNR.models import RankingRecord
from NNR.safety import (
    NO_VALID_RECOMMENDATION,
    filter_feasible_actions,
)
from NNR.service import adapt_chronos_forecasts_to_metrics, rank_interventions
from NNR.train import load_nnr_checkpoint, realized_utility

_RANKER_MODEL: UtilityMLP | None = None


def get_ranker_model() -> UtilityMLP:
    global _RANKER_MODEL
    if _RANKER_MODEL is None:
        _RANKER_MODEL = load_nnr_checkpoint()
    return _RANKER_MODEL


def _make_feasibility_fn(state: dict[str, Any], limits: dict[str, float]):
    """Build the hard feasibility pre-filter used before NNR scoring."""

    telemetry = {
        "cpu": state.get("cpu_pressure"),
        "mem": state.get("mem_pressure"),
        "latency_p99": state.get("latency_p99"),
        "error_rate": state.get("error_rate"),
        "queue_depth": state.get("queue_depth"),
        "healthy": state.get("healthy", True),
    }
    nnr_limits = {
        "max_replicas": limits.get("max_replicas", state.get("max_replicas", 10)),
        "min_replicas": limits.get("min_replicas", 1),
        "max_cpu": limits.get("cpu_sat", 85.0),
        "max_memory": limits.get("mem_sat", 85.0),
        "latency_slo": limits.get("latency_slo", 250.0),
        "error_slo": limits.get("error_slo", 5.0),
        "max_cost": limits.get("budget", 1e9),
    }
    # Convert absent optional signals to neutral placeholders so feasibility
    # is still checked (the ranker never fabricates a utility for a rejected
    # action). Telemetry declared required must be present in ``state``.
    for key in ("cpu", "mem", "latency_p99", "error_rate", "queue_depth"):
        if telemetry[key] is not None:
            nnr_limits[key] = float(telemetry[key])

    def check(cands):
        records = []
        for c in cands:
            records.append(
                {
                    "action_id": c.action_id,
                    "intervention": c.type.value,
                    "params": c.params,
                    "replicas_after": c.params.get("replicas"),
                    "cpu": c.params.get("cpu_after"),
                    "mem": c.params.get("mem_after"),
                    "latency_p99": c.params.get("latency_p99_after"),
                    "error_rate": c.params.get("error_rate_after"),
                    "cost": c.cost,
                    "applicable": True,
                    "combined_capability_verified": False,
                }
            )
        result = filter_feasible_actions(
            records, limits=nnr_limits, telemetry=telemetry
        )
        return SimpleNamespace(
            feasible_action_ids={r["action_id"] for r in result.feasible},
            rejected=result.rejected,
            issues=result.issues,
        )

    return check


class RankRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1, max_length=64)
    target_service: str | None = None
    state: dict[str, Any]
    limits: dict[str, float] = Field(
        default_factory=lambda: {
            "cpu_sat": 85.0,
            "mem_sat": 85.0,
            "latency_slo": 100.0,
            "error_slo": 2.0,
        }
    )
    ctx: dict[str, Any] = Field(
        default_factory=lambda: {
            "quantile_levels": list(QUANTILES),
            "max_saturation_risk": 0.5,
            "budget": 20.0,
        }
    )


class RankFeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranking_id: int = Field(ge=1)
    selected_action: str = Field(min_length=1, max_length=64)
    iv_cost: float = Field(ge=0.0)
    before: dict[str, float]
    after: dict[str, float]
    weights: dict[str, float] = Field(
        default_factory=lambda: {"lat": 1.0, "err": 1.0, "q": 0.5, "cost": 0.1, "side": 2.0}
    )


class RankInterventionsView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("ranking.rank_interventions", user_id=request.user.id):
            try:
                payload = RankRequestInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Validation failed.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            history, past_actions = load_recent_metrics_and_actions(payload.service)
            ctx = dict(payload.ctx)
            ctx.setdefault("quantile_levels", list(QUANTILES))

            captured_raw: dict[str, Any] = {}

            def _forecast_seam(h, pa, cands):
                raw = forecast_interventions(h, pa, cands)
                captured_raw.update(raw)
                return adapt_chronos_forecasts_to_metrics(raw)

            try:
                model = get_ranker_model()
            except NNRCheckpointError as exc:
                return Response(
                    {
                        "detail": "NNR checkpoint unverified; no rankings produced.",
                        "status": "checkpoint_unverified",
                        "reason": str(exc),
                    },
                    status=status.HTTP_503_SERVICE_UNAVAILABLE,
                )

            try:
                result = rank_interventions(
                    service=payload.service,
                    state=payload.state,
                    history=history,
                    past_actions=past_actions,
                    limits=payload.limits,
                    ctx=ctx,
                    forecast_fn=_forecast_seam,
                    model=model,
                    target_service=payload.target_service,
                    feasibility_fn=_make_feasibility_fn(payload.state, payload.limits),
                    eval_verified=bool(getattr(model, "eval_verified", True)),
                    checkpoint_hash=getattr(model, "checkpoint_hash_sha256", None),
                )
            except Exception:
                return Response(
                    {"detail": "Intervention ranking failed."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            if result.get("status") == NO_VALID_RECOMMENDATION:
                return Response(
                    {
                        "status": NO_VALID_RECOMMENDATION,
                        "ranked": [],
                        "rejected": result.get("rejected", []),
                        "human_approval_required": True,
                        "auto_execute": False,
                    },
                    status=status.HTTP_200_OK,
                )

            from pathlib import Path
            from NNR.model import ARCHITECTURE_VERSION

            raw_model_path = str(getattr(settings, "CHRONOS_MODEL_PATH", "amazon/chronos-2"))
            model_version = Path(raw_model_path).name if ("\\" in raw_model_path or raw_model_path.startswith("/")) else raw_model_path
            forecast_rec = ForecastRecord.objects.create(
                user=request.user,
                service=payload.service,
                model_version=model_version,
                candidates_json={
                    f"{r['intervention'].type.value}:{i}": r["intervention"].params
                    for i, r in enumerate(result["ranked"])
                },
                forecasts_json={
                    k: {"median": v[:, v.shape[1] // 2, :].tolist()}
                    for k, v in captured_raw.items()
                },
            )

            ranked_serialized = [
                {
                    "intervention": {
                        **asdict(r["intervention"]),
                        "type": r["intervention"].type.value,
                    },
                    "score": r["score"],
                    "features": r["features"],
                }
                for r in result["ranked"]
            ]
            rejected_serialized = [
                {
                    "intervention": {
                        **asdict(iv),
                        "type": iv.type.value,
                    },
                    "reason": reason,
                }
                for iv, reason in result.get("rejected", [])
            ]

            ranking_rec = RankingRecord.objects.create(
                user=request.user,
                forecast_record=forecast_rec,
                service=payload.service,
                model_version=ARCHITECTURE_VERSION,
                candidates_json=[r["intervention"] for r in ranked_serialized],
                features_json=[r["features"] for r in ranked_serialized],
                scores_json=[r["score"] for r in ranked_serialized],
                rejected_json=rejected_serialized,
            )

            return Response(
                {
                    "ranking_id": ranking_rec.id,
                    "forecast_record_id": forecast_rec.id,
                    "service": payload.service,
                    "ranked": ranked_serialized,
                    "rejected": rejected_serialized,
                    "human_approval_required": True,
                    "auto_execute": False,
                    "execution_status": "pending_human_approval",
                },
                status=status.HTTP_201_CREATED,
            )


class RankingFeedbackView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("ranking.feedback", user_id=request.user.id):
            try:
                payload = RankFeedbackInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Validation failed.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            rec = get_object_or_404(RankingRecord, id=payload.ranking_id, user=request.user)
            util = realized_utility(
                payload.before, payload.after, payload.iv_cost, payload.weights
            )
            rec.selected_action = payload.selected_action
            rec.measured_before_json = payload.before
            rec.measured_after_json = payload.after
            rec.realized_utility_score = round(util, 6)
            rec.save(
                update_fields=[
                    "selected_action",
                    "measured_before_json",
                    "measured_after_json",
                    "realized_utility_score",
                ]
            )
            return Response(
                {
                    "ranking_id": rec.id,
                    "selected_action": rec.selected_action,
                    "realized_utility_score": rec.realized_utility_score,
                },
                status=status.HTTP_200_OK,
            )


class RankingRecordListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("ranking.records", user_id=request.user.id):
            recs = RankingRecord.objects.filter(user=request.user)[:20]
            return Response(
                {
                    "records": [
                        {
                            "ranking_id": r.id,
                            "forecast_record_id": r.forecast_record_id,
                            "service": r.service,
                            "selected_action": r.selected_action,
                            "realized_utility_score": r.realized_utility_score,
                            "created_at": r.created_at.isoformat(),
                        }
                        for r in recs
                    ]
                },
                status=status.HTTP_200_OK,
            )
