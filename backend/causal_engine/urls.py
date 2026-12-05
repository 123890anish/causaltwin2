from django.urls import path

from causal_engine.views import (
    AnalysisEffectsView,
    AnalysisGraphView,
    AnalysisRefutationsView,
    AnalysisReportView,
    AnalysisStartView,
    EffectEvaluateView,
    TelemetrySubmitView,
    VariableRelationshipsView,
)

urlpatterns = [
    path("telemetry/", TelemetrySubmitView.as_view(), name="causal-telemetry-submit"),
    path("analyses/", AnalysisStartView.as_view(), name="causal-analysis-start"),
    path("analyses/<int:analysis_id>/graph/", AnalysisGraphView.as_view(), name="causal-analysis-graph"),
    path(
        "analyses/<int:analysis_id>/variables/<str:variable_name>/relationships/",
        VariableRelationshipsView.as_view(),
        name="causal-variable-relationships",
    ),
    path("effects/evaluate/", EffectEvaluateView.as_view(), name="causal-effect-evaluate"),
    path("analyses/<int:analysis_id>/effects/", AnalysisEffectsView.as_view(), name="causal-analysis-effects"),
    path("analyses/<int:analysis_id>/refutations/", AnalysisRefutationsView.as_view(), name="causal-analysis-refutations"),
    path("analyses/<int:analysis_id>/report/", AnalysisReportView.as_view(), name="causal-analysis-report"),
]
