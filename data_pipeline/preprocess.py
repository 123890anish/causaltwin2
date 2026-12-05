"""Chunked preprocessing and KPI aggregation for dashboard telemetry."""

from __future__ import annotations

from typing import Iterable, Literal

from data_pipeline.schemas import (
    DashboardSummary,
    RawTelemetryRecord,
    TelemetryPoint,
)


def _classify_status(load_pct: float, latency_ms: float, drift: float) -> Literal[
    "healthy", "warning", "degraded"
]:
    if latency_ms >= 65.0 or drift >= 0.25 or load_pct >= 90.0:
        return "degraded"
    if latency_ms >= 42.0 or drift >= 0.16 or load_pct >= 75.0:
        return "warning"
    return "healthy"


def preprocess_chunks(
    chunks: Iterable[list[RawTelemetryRecord]],
) -> tuple[DashboardSummary, list[TelemetryPoint]]:
    """Transform raw telemetry chunks into validated time-series points and KPIs."""
    series: list[TelemetryPoint] = []
    nodes_seen: set[str] = set()
    latencies: list[float] = []
    total_load = 0.0
    total_drift = 0.0
    total_throughput = 0.0
    anomaly_count = 0

    for chunk in chunks:
        for record in chunk:
            status = _classify_status(
                record.twin_load_pct,
                record.latency_ms,
                record.causal_drift_score,
            )
            if status != "healthy":
                anomaly_count += 1

            nodes_seen.add(record.node_id)
            latencies.append(record.latency_ms)
            total_load += record.twin_load_pct
            total_drift += record.causal_drift_score
            total_throughput += record.throughput_rps

            series.append(
                TelemetryPoint(
                    timestamp=record.timestamp,
                    twin_load_pct=record.twin_load_pct,
                    latency_ms=record.latency_ms,
                    causal_drift_score=record.causal_drift_score,
                    throughput_rps=record.throughput_rps,
                    status=status,
                )
            )

    count = len(series)
    if count == 0:
        empty_summary = DashboardSummary(
            health_score=100.0,
            avg_load_pct=0.0,
            p95_latency_ms=0.0,
            avg_causal_drift=0.0,
            avg_throughput_rps=0.0,
            anomaly_count=0,
            active_nodes=0,
            overall_status="healthy",
        )
        return empty_summary, series

    latencies.sort()
    p95_index = min(count - 1, int(0.95 * count))
    p95_latency = latencies[p95_index]
    avg_load = total_load / count
    avg_drift = total_drift / count
    avg_throughput = total_throughput / count

    anomaly_ratio = anomaly_count / count
    health_score = max(0.0, min(100.0, round(100.0 - (anomaly_ratio * 120.0) - (avg_drift * 40.0), 1)))

    if health_score >= 82.0:
        overall_status: Literal["healthy", "warning", "degraded"] = "healthy"
    elif health_score >= 65.0:
        overall_status = "warning"
    else:
        overall_status = "degraded"

    summary = DashboardSummary(
        health_score=health_score,
        avg_load_pct=round(avg_load, 2),
        p95_latency_ms=round(p95_latency, 2),
        avg_causal_drift=round(avg_drift, 4),
        avg_throughput_rps=round(avg_throughput, 1),
        anomaly_count=anomaly_count,
        active_nodes=len(nodes_seen),
        overall_status=overall_status,
    )
    return summary, series
