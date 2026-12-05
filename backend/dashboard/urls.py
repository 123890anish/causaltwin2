from django.urls import path

from dashboard.views import MetricsView, PipelineRefreshView, SummaryView

urlpatterns = [
    path("summary/", SummaryView.as_view(), name="dashboard-summary"),
    path("metrics/", MetricsView.as_view(), name="dashboard-metrics"),
    path("pipeline/refresh/", PipelineRefreshView.as_view(), name="dashboard-pipeline-refresh"),
]
