"""Prometheus and message-broker telemetry connector for CausalTwin."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config.logging import sanitize_url, traced_span


@dataclass(frozen=True)
class TelemetryLoadResult:
    df: pd.DataFrame
    is_real_telemetry: bool
    source: str  # "prometheus_live" | "broker_payload" | "synthetic_fallback"
    missing_metrics: list[str] = field(default_factory=list)


def fetch_prometheus_range(
    *,
    prometheus_url: str,
    queries: dict[str, str],
    start_ts: float,
    end_ts: float,
    step_seconds: int = 15,
    timeout_seconds: float = 5.0,
) -> pd.DataFrame:
    """Query Prometheus /api/v1/query_range for each metric and align by timestamp."""
    base = prometheus_url.rstrip("/")
    safe_base = sanitize_url(base)
    series_by_metric: dict[str, pd.Series] = {}

    with traced_span(
        "http.prometheus.query_range",
        prometheus_base_url=safe_base,
        metric_count=len(queries),
        step_seconds=step_seconds,
    ):
        for metric_name, promql in queries.items():
            params = urllib.parse.urlencode(
                {
                    "query": promql,
                    "start": f"{start_ts:.0f}",
                    "end": f"{end_ts:.0f}",
                    "step": f"{step_seconds}s",
                }
            )
            url = f"{base}/api/v1/query_range?{params}"
            with traced_span(
                "http.client.request",
                http_method="GET",
                http_url=sanitize_url(url),
                metric_name=metric_name,
            ) as span:
                with urllib.request.urlopen(url, timeout=timeout_seconds) as resp:
                    status_code = getattr(resp, "status", 200)
                    setter = getattr(span, "set_attribute", None)
                    if callable(setter):
                        setter("http.status_code", int(status_code))
                    payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("status") != "success":
                raise RuntimeError(f"Prometheus query failed for {metric_name}: {payload}")
            results = payload.get("data", {}).get("result", [])
            if not results:
                continue
            values = results[0].get("values", [])
            idx = [float(ts) for ts, _ in values]
            vals = [float(v) for _, v in values]
            series_by_metric[metric_name] = pd.Series(vals, index=idx, dtype=float)

    if not series_by_metric:
        return pd.DataFrame()
    df = pd.DataFrame(series_by_metric).sort_index().ffill().bfill().reset_index(drop=True)
    return df


def load_broker_telemetry(
    records: list[dict[str, Any]],
    required_columns: list[str],
) -> TelemetryLoadResult:
    """Validate and convert structured Prometheus/Kafka/RabbitMQ telemetry records."""
    if not records:
        return TelemetryLoadResult(
            df=pd.DataFrame(),
            is_real_telemetry=False,
            source="empty_payload",
            missing_metrics=list(required_columns),
        )
    df = pd.DataFrame(records)
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        return TelemetryLoadResult(
            df=df,
            is_real_telemetry=False,
            source="broker_payload_incomplete",
            missing_metrics=missing,
        )
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required_columns).reset_index(drop=True)
    return TelemetryLoadResult(
        df=df,
        is_real_telemetry=len(df) >= 30,
        source="broker_payload",
        missing_metrics=[],
    )


def resolve_chat_telemetry(
    *,
    domain: str,
    outcome_col: str,
    required_columns: list[str],
    telemetry_records: list[dict[str, Any]] | None = None,
    prometheus_url: str | None = None,
    promql_queries: dict[str, str] | None = None,
) -> TelemetryLoadResult:
    """Load real telemetry from payload or Prometheus; fall back explicitly to synthetic if unavailable."""
    if telemetry_records:
        loaded = load_broker_telemetry(telemetry_records, required_columns)
        if loaded.is_real_telemetry:
            return loaded

    prom_url = prometheus_url or os.getenv("PROMETHEUS_URL", "").strip()
    if prom_url and promql_queries:
        import time

        end_ts = time.time()
        start_ts = end_ts - 1800.0
        try:
            df_prom = fetch_prometheus_range(
                prometheus_url=prom_url,
                queries=promql_queries,
                start_ts=start_ts,
                end_ts=end_ts,
            )
            missing = [c for c in required_columns if c not in df_prom.columns]
            if not missing and len(df_prom) >= 30:
                return TelemetryLoadResult(
                    df=df_prom,
                    is_real_telemetry=True,
                    source="prometheus_live",
                    missing_metrics=[],
                )
        except Exception:
            pass

    # Explicit synthetic fallback when no live Prometheus/broker telemetry is connected
    rng = np.random.default_rng(42)
    n = 120
    if domain == "queues":
        producer_rate = rng.normal(120.0, 15.0, n)
        consumer_count = rng.integers(2, 6, n).astype(float)
        downstream_latency = rng.normal(35.0, 5.0, n)
        consumer_throughput = np.zeros(n)
        queue_depth = np.zeros(n)
        for t in range(1, n):
            consumer_throughput[t] = (
                28.0 * consumer_count[t - 1]
                - 0.8 * downstream_latency[t - 1]
                + rng.normal(0, 2.0)
            )
            queue_depth[t] = max(
                0.0,
                0.65 * queue_depth[t - 1]
                + 0.9 * producer_rate[t - 1]
                - 0.85 * consumer_throughput[t - 1]
                + rng.normal(0, 1.5),
            )
        df_syn = pd.DataFrame(
            {
                "producer_rate": producer_rate,
                "consumer_count": consumer_count,
                "consumer_throughput": consumer_throughput,
                "downstream_latency": downstream_latency,
                "queue_depth": queue_depth,
            }
        )
    else:
        req = rng.normal(100.0, 10.0, n)
        replicas = rng.integers(2, 5, n).astype(float)
        cpu = np.zeros(n)
        outcome_series = np.zeros(n)
        for t in range(1, n):
            cpu[t] = 0.6 * req[t - 1] - 4.0 * replicas[t - 1] + rng.normal(0, 1.0)
            outcome_series[t] = (
                1.5 * cpu[t - 1] - 12.0 * replicas[t - 1] + 0.4 * req[t - 1] + rng.normal(0, 1.0)
            )
        df_syn = pd.DataFrame(
            {"req": req, "replicas": replicas, "cpu": cpu, outcome_col: outcome_series}
        )

    return TelemetryLoadResult(
        df=df_syn,
        is_real_telemetry=False,
        source="synthetic_fallback",
        missing_metrics=list(required_columns),
    )
