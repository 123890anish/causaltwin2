"""Pydantic schemas for telemetry ingestion, preprocessing, and caching."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RawTelemetryRecord(BaseModel):
    """Single raw telemetry sample yielded during chunked ingestion."""

    timestamp: datetime
    twin_load_pct: float = Field(ge=0.0, le=100.0)
    latency_ms: float = Field(ge=0.0)
    causal_drift_score: float = Field(ge=0.0, le=1.0)
    throughput_rps: float = Field(ge=0.0)
    node_id: str = Field(min_length=1, max_length=64)


class TelemetryPoint(BaseModel):
    """Preprocessed time-series point served to the dashboard."""

    timestamp: datetime
    twin_load_pct: float
    latency_ms: float
    causal_drift_score: float
    throughput_rps: float
    status: Literal["healthy", "warning", "degraded"]


class DashboardSummary(BaseModel):
    """Aggregated KPI summary cards for the dashboard."""

    health_score: float = Field(ge=0.0, le=100.0)
    avg_load_pct: float
    p95_latency_ms: float
    avg_causal_drift: float
    avg_throughput_rps: float
    anomaly_count: int = Field(ge=0)
    active_nodes: int = Field(ge=0)
    overall_status: Literal["healthy", "warning", "degraded"]


class PipelineStatus(BaseModel):
    """Execution metadata and step timings for the data pipeline."""

    run_id: str
    status: Literal["ready", "stale"]
    last_run_at: datetime
    cache_hit: bool
    total_points: int
    chunk_size: int
    total_ms: float
    step_timings_ms: dict[str, float]


class DashboardSnapshot(BaseModel):
    """Cached bundle containing KPI summary, time-series points, and pipeline status."""

    summary: DashboardSummary
    series: list[TelemetryPoint]
    pipeline: PipelineStatus
