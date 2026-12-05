"""DRF views and stored-evidence loader for the explanation engine."""

from __future__ import annotations

from django.shortcuts import get_object_or_404
from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from causal_engine.models import CausalAnalysisRun
from chronous.evaluate import verify_chronos_model_artifact
from config.logging import traced_span
from explanation.models import ExplanationRecord
from NNR.verification import ServerVerification, resolve_server_verification
from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)
from ranking.models import RankingRecord


class ExplanationRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(min_length=1, max_length=64)
    ranking_id: int | None = Field(default=None, ge=1)
    analysis_id: int | None = Field(default=None, ge=1)


def load_evidence_bundle(
    decision_id: str,
    *,
    user: object | None = None,
    ranking_id: int | None = None,
    analysis_id: int | None = None,
    verification: ServerVerification | None = None,
) -> EvidenceBundle:
    """Load stored decision-time evidence; verification is always server-derived.

    There is deliberately no ``eval_verified`` parameter: a boolean from a
    caller can never set forecast verification state.
    """

    verification = verification or resolve_server_verification()
    causal_ev: CausalEvidence | None = None
    intervention_ev: InterventionEvidence | None = None
    forecast_ev: ForecastEvidence | None = None
    opt_ev: OptimizationEvidence | None = None

    if analysis_id is not None:
        analysis_qs = CausalAnalysisRun.objects.filter(id=analysis_id)
        if user is not None:
            analysis_qs = analysis_qs.filter(user=user)
        analysis = analysis_qs.first()
        if analysis is not None:
            top_rel = analysis.relationships.first()
            if top_rel is not None:
                causal_ev = CausalEvidence(
                    root_cause_metric=top_rel.source_variable,
                    affected_service=top_rel.target_variable,
                    causal_path=[top_rel.source_variable, top_rel.target_variable],
                    relationship=f"lag={top_rel.time_lag}, stat={top_rel.test_statistic:.3f}",
                    p_value=top_rel.p_value,
                    lag=top_rel.time_lag,
                    graph_version="v1",
                    method=top_rel.selected_method,
                )
            est = analysis.effect_estimates.first()
            if est is not None:
                ref_map = {
                    r.get("refuter_name", f"ref_{idx}"): {
                        "passed": bool(r.get("passed")),
                        "p_value": r.get("p_value"),
                    }
                    for idx, r in enumerate(est.refutation_results or [])
                }
                ci = (
                    (float(est.confidence_interval[0]), float(est.confidence_interval[1]))
                    if est.confidence_interval and len(est.confidence_interval) >= 2
                    else None
                )
                intervention_ev = InterventionEvidence(
                    action=est.treatment,
                    outcome_metric=est.outcome,
                    estimated_effect=est.estimated_effect,
                    confidence_interval=ci,
                    estimand=est.identified_estimand or "",
                    refutations=ref_map,
                    dowhy_version="0.14",
                )

    if ranking_id is not None:
        ranking_qs = RankingRecord.objects.select_related("forecast_record").filter(id=ranking_id)
        if user is not None:
            ranking_qs = ranking_qs.filter(user=user)
        r_rec = ranking_qs.first()
        if r_rec is not None:
            cands = r_rec.candidates_json or []
            scores = r_rec.scores_json or []
            top_cand = cands[0] if cands else None
            opt_ev = OptimizationEvidence(
                selected_action=r_rec.selected_action or (top_cand.get("type") if top_cand else None),
                action_type=top_cand.get("type") if top_cand else None,
                utility_score=float(scores[0]) if scores else None,
                status="SELECTED" if cands else "NO_FEASIBLE_ACTION",
                rejected=r_rec.rejected_json or [],
            )
            f_rec = r_rec.forecast_record
            if f_rec is not None and f_rec.forecasts_json:
                first_key = next(iter(f_rec.forecasts_json))
                raw_med = f_rec.forecasts_json[first_key].get("median", [])
                horizon = len(raw_med[0]) if raw_med and isinstance(raw_med[0], list) else 24
                forecast_ev = ForecastEvidence(
                    metrics=["cpu", "mem", "latency_p99", "error_rate", "rps"],
                    quantile_levels=[0.1, 0.5, 0.9],
                    baseline={},
                    intervention={},
                    horizon=horizon,
                    model_version=f_rec.model_version,
                    eval_verified=verification.forecast_eval_verified,
                )

    return EvidenceBundle(
        causal=causal_ev,
        intervention=intervention_ev,
        forecast=forecast_ev,
        optimization=opt_ev,
        audit={
            "decision_id": decision_id,
            "server_verification_status": verification.status,
            "server_verification_issues": list(verification.issues),
            "ranker_eval_verified": verification.ranker_verified,
            "forecast_eval_verified": verification.forecast_eval_verified,
        },
    )


class GenerateExplanationView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("explanation.generate", user_id=request.user.id):
            try:
                payload = ExplanationRequestInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return Response(
                    {
                        "detail": "Validation failed.",
                        "errors": exc.errors(include_url=False, include_context=False),
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            existing = ExplanationRecord.objects.filter(decision_id=payload.decision_id).first()
            if existing is not None:
                if existing.user_id != request.user.id:
                    return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)
                return Response(existing.report, status=status.HTTP_200_OK)

            if payload.analysis_id is not None:
                get_object_or_404(CausalAnalysisRun, id=payload.analysis_id, user=request.user)
            if payload.ranking_id is not None:
                get_object_or_404(RankingRecord, id=payload.ranking_id, user=request.user)

            try:
                verification = resolve_server_verification(
                    chronos_verifier=verify_chronos_model_artifact
                )
                bundle = load_evidence_bundle(
                    payload.decision_id,
                    user=request.user,
                    ranking_id=payload.ranking_id,
                    analysis_id=payload.analysis_id,
                    verification=verification,
                )
                report = build_report(bundle, payload.decision_id)
                ExplanationRecord.objects.create(
                    user=request.user,
                    decision_id=payload.decision_id,
                    status=report["explanation_status"],
                    report=report,
                )
            except Exception:
                return Response(
                    {"detail": "Explanation generation failed due to an internal processing error."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            return Response(report, status=status.HTTP_201_CREATED)


class ExplanationDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request, decision_id: str) -> Response:
        with traced_span("explanation.detail", user_id=request.user.id):
            rec = get_object_or_404(ExplanationRecord, decision_id=decision_id, user=request.user)
            return Response(rec.report, status=status.HTTP_200_OK)
