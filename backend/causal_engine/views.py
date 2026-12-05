"""DRF API views for the Causal Analysis Layer (8 required endpoints)."""

from __future__ import annotations

from django.db.models import Q
from django.shortcuts import get_object_or_404
from pydantic import ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from causal_engine.models import CausalAnalysisRun, DiscoveredRelationship
from causal_engine.schemas import (
    AnalysisRequestInput,
    EffectEvaluationInput,
    TelemetrySubmitInput,
)
from causal_engine.service import (
    build_report_from_run,
    evaluate_proposed_effect,
    run_causal_analysis,
    submit_telemetry_dataset,
)
from config.logging import traced_span


def _validation_error(exc: PydanticValidationError) -> Response:
    return Response(
        {
            "detail": "Validation failed.",
            "errors": exc.errors(include_url=False, include_context=False),
        },
        status=status.HTTP_400_BAD_REQUEST,
    )


class TelemetrySubmitView(APIView):
    """1. Submit telemetry for causal discovery."""

    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("causal.telemetry.submit", user_id=request.user.id):
            try:
                payload = TelemetrySubmitInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error(exc)

            dataset = submit_telemetry_dataset(payload, user=request.user)
            return Response(
                {
                    "dataset_id": dataset.id,
                    "incident_id": dataset.incident_id,
                    "scenario_category": dataset.scenario_category,
                    "record_count": len(dataset.records_json),
                    "is_experimental_data": dataset.is_experimental_data,
                },
                status=status.HTTP_201_CREATED,
            )


class AnalysisStartView(APIView):
    """2. Start a causal analysis for an incident."""

    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("causal.analysis.start", user_id=request.user.id):
            try:
                payload = AnalysisRequestInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error(exc)

            try:
                report = run_causal_analysis(payload, user=request.user)
            except ValueError as exc:
                return Response({"detail": str(exc)}, status=status.HTTP_404_NOT_FOUND)
            except Exception:
                return Response(
                    {"detail": "Causal analysis failed due to an internal processing error."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            return Response(report.model_dump(mode="json"), status=status.HTTP_201_CREATED)


class AnalysisGraphView(APIView):
    """3. Retrieve a discovered causal graph."""

    permission_classes = [IsAuthenticated]

    def get(self, request: Request, analysis_id: int) -> Response:
        with traced_span("causal.analysis.graph", user_id=request.user.id, analysis_id=analysis_id):
            analysis = get_object_or_404(CausalAnalysisRun, id=analysis_id, user=request.user)
            snapshot = getattr(analysis, "graph_snapshot", None)
            if snapshot is None:
                return Response({"detail": "Graph snapshot not found."}, status=status.HTTP_404_NOT_FOUND)
            return Response(
                {
                    "analysis_id": analysis.id,
                    "incident_id": analysis.incident_id,
                    "version": snapshot.version,
                    "content_hash": snapshot.content_hash,
                    "graph_representation": snapshot.graph_json,
                },
                status=status.HTTP_200_OK,
            )


class VariableRelationshipsView(APIView):
    """4. Retrieve relationships involving a selected variable."""

    permission_classes = [IsAuthenticated]

    def get(self, request: Request, analysis_id: int, variable_name: str) -> Response:
        with traced_span(
            "causal.analysis.variable_relationships",
            user_id=request.user.id,
            analysis_id=analysis_id,
        ):
            analysis = get_object_or_404(CausalAnalysisRun, id=analysis_id, user=request.user)
            rels = DiscoveredRelationship.objects.filter(analysis=analysis).filter(
                Q(source_variable=variable_name) | Q(target_variable=variable_name)
            )
            return Response(
                {
                    "analysis_id": analysis.id,
                    "variable": variable_name,
                    "count": rels.count(),
                    "relationships": [
                        {
                            "source_variable": r.source_variable,
                            "target_variable": r.target_variable,
                            "time_lag": r.time_lag,
                            "edge_type": r.edge_type,
                            "test_statistic": r.test_statistic,
                            "p_value": r.p_value,
                            "adjusted_p_value": r.adjusted_p_value,
                            "selected_method": r.selected_method,
                            "ci_test_used": r.ci_test_used,
                            "supporting_observations": r.supporting_observations,
                            "discovery_status": r.discovery_status,
                        }
                        for r in rels
                    ],
                },
                status=status.HTTP_200_OK,
            )


class EffectEvaluateView(APIView):
    """5. Evaluate a proposed treatment and outcome."""

    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        with traced_span("causal.effect.evaluate", user_id=request.user.id):
            try:
                payload = EffectEvaluationInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error(exc)

            try:
                est = evaluate_proposed_effect(payload, user=request.user)
            except ValueError as exc:
                return Response({"detail": str(exc)}, status=status.HTTP_404_NOT_FOUND)
            except Exception:
                return Response(
                    {"detail": "Causal effect evaluation failed."},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            return Response(
                {
                    "estimate_id": est.id,
                    "analysis_id": est.analysis_id,
                    "treatment": est.treatment,
                    "outcome": est.outcome,
                    "identifiability_status": est.identifiability_status,
                    "identified_estimand": est.identified_estimand,
                    "estimation_method": est.estimation_method,
                    "estimated_effect": est.estimated_effect,
                    "confidence_interval": est.confidence_interval,
                    "standard_error": est.standard_error,
                    "refutation_results": est.refutation_results,
                    "causal_assumptions": est.causal_assumptions,
                    "evidence_status": est.evidence_status,
                },
                status=status.HTTP_201_CREATED,
            )


class AnalysisEffectsView(APIView):
    """6. Retrieve causal effect estimates."""

    permission_classes = [IsAuthenticated]

    def get(self, request: Request, analysis_id: int) -> Response:
        with traced_span("causal.analysis.effects", user_id=request.user.id, analysis_id=analysis_id):
            analysis = get_object_or_404(CausalAnalysisRun, id=analysis_id, user=request.user)
            estimates = analysis.effect_estimates.all()
            return Response(
                {
                    "analysis_id": analysis.id,
                    "estimates": [
                        {
                            "estimate_id": e.id,
                            "treatment": e.treatment,
                            "outcome": e.outcome,
                            "identifiability_status": e.identifiability_status,
                            "estimation_method": e.estimation_method,
                            "estimated_effect": e.estimated_effect,
                            "confidence_interval": e.confidence_interval,
                            "standard_error": e.standard_error,
                            "evidence_status": e.evidence_status,
                        }
                        for e in estimates
                    ],
                },
                status=status.HTTP_200_OK,
            )


class AnalysisRefutationsView(APIView):
    """7. Retrieve refutation results."""

    permission_classes = [IsAuthenticated]

    def get(self, request: Request, analysis_id: int) -> Response:
        with traced_span("causal.analysis.refutations", user_id=request.user.id, analysis_id=analysis_id):
            analysis = get_object_or_404(CausalAnalysisRun, id=analysis_id, user=request.user)
            estimates = analysis.effect_estimates.all()
            return Response(
                {
                    "analysis_id": analysis.id,
                    "refutations_by_estimate": [
                        {
                            "estimate_id": e.id,
                            "treatment": e.treatment,
                            "outcome": e.outcome,
                            "refutation_results": e.refutation_results,
                        }
                        for e in estimates
                    ],
                },
                status=status.HTTP_200_OK,
            )


class AnalysisReportView(APIView):
    """8. Retrieve the complete causal analysis report."""

    permission_classes = [IsAuthenticated]

    def get(self, request: Request, analysis_id: int) -> Response:
        with traced_span("causal.analysis.report", user_id=request.user.id, analysis_id=analysis_id):
            analysis = get_object_or_404(CausalAnalysisRun, id=analysis_id, user=request.user)
            report = build_report_from_run(analysis)
            return Response(report.model_dump(mode="json"), status=status.HTTP_200_OK)
