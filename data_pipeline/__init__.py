"""Fast chunked/cached sample telemetry pipeline for CausalTwin."""

try:
    from data_pipeline.runner import get_or_run_pipeline, run_pipeline
    from data_pipeline.schemas import (
        DashboardSnapshot,
        DashboardSummary,
        PipelineStatus,
        TelemetryPoint,
    )
except ImportError:  # pragma: no cover
    get_or_run_pipeline = None  # type: ignore[assignment]
    run_pipeline = None  # type: ignore[assignment]
    DashboardSnapshot = None  # type: ignore[assignment,misc]
    DashboardSummary = None  # type: ignore[assignment,misc]
    PipelineStatus = None  # type: ignore[assignment,misc]
    TelemetryPoint = None  # type: ignore[assignment,misc]

__all__ = [
    "DashboardSnapshot",
    "DashboardSummary",
    "PipelineStatus",
    "TelemetryPoint",
    "get_or_run_pipeline",
    "run_pipeline",
]
