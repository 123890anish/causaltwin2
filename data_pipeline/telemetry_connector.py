from __future__ import annotations

import json
import math
import os
import random
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

from config.logging import sanitize_url, traced_span

ALLOWED_TELEMETRY_UNITS: dict[str, set[str]] = {
    "latency_p99": {"ms", "milliseconds"},
    "latency_p95": {"ms", "milliseconds"},
    "downstream_latency": {"ms", "milliseconds"},
    "cpu": {"ratio", "fraction", "percent", "%", "cores"},
    "cpu_utilization": {"ratio", "fraction", "percent", "%", "cores"},
    "mem": {"ratio", "fraction", "percent", "%", "mb", "mib", "bytes"},
    "memory_usage": {"ratio", "fraction", "percent", "%", "mb", "mib", "bytes"},
    "error_rate": {"ratio", "fraction", "percent", "%"},
    "rps": {"req/s", "rps", "requests_per_second"},
    "req": {"req/s", "rps", "requests_per_second"},
    "throughput": {"req/s", "rps", "requests_per_second", "msg/s"},
    "producer_rate": {"msg/s", "req/s", "rps"},
    "consumer_throughput": {"msg/s", "req/s", "rps"},
    "queue_depth": {"messages", "items", "count"},
    "replicas": {"count", "pods", "instances"},
    "consumer_count": {"count", "pods", "instances"},
}


class _MinimalSeries:
    """Lightweight numeric series fallback when pandas is unavailable."""

    def __init__(self, values: list[float | None]) -> None:
        self._values = list(values)

    def dropna(self) -> "_MinimalSeries":
        cleaned = [
            float(v)
            for v in self._values
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        ]
        return _MinimalSeries(cleaned)

    @property
    def empty(self) -> bool:
        return len(self._values) == 0

    def mean(self) -> float:
        valid = self.dropna()._values
        if not valid:
            return float("nan")
        return sum(float(v) for v in valid if v is not None) / len(valid)

    def __len__(self) -> int:
        return len(self._values)


class _MinimalDataFrame:
    """Lightweight tabular telemetry container when pandas is unavailable."""

    def __init__(self, records: list[dict[str, Any]] | dict[str, list[Any]] | None = None) -> None:
        self._rows: list[dict[str, Any]] = []
        self._columns: list[str] = []
        if isinstance(records, list):
            self._rows = [dict(r) for r in records]
            seen: dict[str, bool] = {}
            for row in self._rows:
                for k in row.keys():
                    if k not in seen:
                        seen[k] = True
            self._columns = list(seen.keys())
        elif isinstance(records, dict):
            self._columns = list(records.keys())
            length = max((len(v) for v in records.values()), default=0)
            for idx in range(length):
                row: dict[str, Any] = {}
                for col, vals in records.items():
                    row[col] = vals[idx] if idx < len(vals) else None
                self._rows.append(row)

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def empty(self) -> bool:
        return len(self._rows) == 0

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, col: str) -> _MinimalSeries:
        return _MinimalSeries([r.get(col) for r in self._rows])

    def to_records(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows]


def _make_dataframe(records: list[dict[str, Any]] | dict[str, list[Any]] | None = None) -> Any:
    if pd is not None:
        return pd.DataFrame(records if records is not None else [])
    return _MinimalDataFrame(records)


@dataclass(frozen=True)
class TelemetryValidationReport:
    is_valid: bool
    valid_row_count: int
    missing_metrics: list[str] = field(default_factory=list)
    invalid_units: dict[str, str] = field(default_factory=dict)
    invalid_timestamps: int = 0
    preserved_missing_counts: dict[str, int] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TelemetryLoadResult:
    df: Any
    is_real_telemetry: bool
    source: str  # "prometheus_live" | "broker_payload" | "insufficient_telemetry_data" | "test_fixture_only"
    missing_metrics: list[str] = field(default_factory=list)
    validation_report: TelemetryValidationReport | None = None


def _coerce_optional_float(val: Any) -> float | None:
    """Coerce scalar to float while preserving None/NaN as missing (never zero-filling)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped or stripped.lower() in {"nan", "null", "none", "na", "n/a"}:
            return None
        try:
            fval = float(stripped)
            return None if (math.isnan(fval) or math.isinf(fval)) else fval
        except ValueError:
            return None
    return None


def validate_telemetry_records(
    records: list[dict[str, Any]],
    required_columns: list[str],
    *,
    expected_units: dict[str, str] | None = None,
    require_timestamps: bool = False,
) -> tuple[list[dict[str, Any]], TelemetryValidationReport]:
    """Validate telemetry metric names, units, and timestamps while preserving missing values as missing."""
    if not records:
        return [], TelemetryValidationReport(
            is_valid=False,
            valid_row_count=0,
            missing_metrics=list(required_columns),
            issues=["EMPTY_TELEMETRY_RECORDS"],
        )

    all_keys: set[str] = set()
    for row in records:
        if isinstance(row, dict):
            all_keys.update(row.keys())

    missing_cols = [col for col in required_columns if col not in all_keys]
    issues: list[str] = []
    if missing_cols:
        issues.append(f"MISSING_REQUIRED_COLUMNS:{','.join(missing_cols)}")

    invalid_units: dict[str, str] = {}
    unit_map: dict[str, str] = dict(expected_units or {})
    first_units = records[0].get("units") if isinstance(records[0], dict) else None
    if isinstance(first_units, dict):
        for k, v in first_units.items():
            if isinstance(v, str):
                unit_map.setdefault(k, v)

    for metric_name, unit_val in unit_map.items():
        allowed = ALLOWED_TELEMETRY_UNITS.get(metric_name)
        norm_unit = str(unit_val).strip().lower()
        if allowed is not None and norm_unit not in allowed:
            invalid_units[metric_name] = str(unit_val)
    if invalid_units:
        issues.append(
            "INVALID_TELEMETRY_UNITS:"
            + ",".join(f"{k}={v}" for k, v in sorted(invalid_units.items()))
        )

    cleaned_rows: list[dict[str, Any]] = []
    preserved_missing_counts: dict[str, int] = {c: 0 for c in required_columns}
    invalid_timestamps = 0
    prev_ts: float | None = None

    for row in records:
        if not isinstance(row, dict):
            continue
        ts_raw = row.get("timestamp", row.get("ts"))
        if ts_raw is not None or require_timestamps:
            ts_val = _coerce_optional_float(ts_raw)
            if ts_val is None or ts_val <= 0.0:
                invalid_timestamps += 1
                continue
            if prev_ts is not None and ts_val < prev_ts:
                invalid_timestamps += 1
                continue
            prev_ts = ts_val

        normalized_row: dict[str, Any] = {}
        if ts_raw is not None:
            normalized_row["timestamp"] = _coerce_optional_float(ts_raw)

        for key, value in row.items():
            if key in {"timestamp", "ts", "units"}:
                continue
            coerced = _coerce_optional_float(value)
            # Preserve missing values explicitly as None/NaN rather than zero-filling
            normalized_row[key] = coerced

        for col in required_columns:
            if col not in normalized_row or normalized_row[col] is None:
                normalized_row[col] = None
                preserved_missing_counts[col] = preserved_missing_counts.get(col, 0) + 1

        cleaned_rows.append(normalized_row)

    if invalid_timestamps > 0:
        issues.append(f"INVALID_OR_NON_MONOTONIC_TIMESTAMPS:{invalid_timestamps}")

    # Verify that each required column has at least one non-missing observation
    completely_missing = [
        col
        for col in required_columns
        if col not in missing_cols
        and preserved_missing_counts.get(col, 0) >= len(cleaned_rows)
    ]
    if completely_missing:
        for col in completely_missing:
            if col not in missing_cols:
                missing_cols.append(col)
        issues.append(f"ALL_VALUES_MISSING_FOR_COLUMNS:{','.join(completely_missing)}")

    is_valid = (
        len(cleaned_rows) > 0
        and not missing_cols
        and not invalid_units
        and invalid_timestamps == 0
    )
    report = TelemetryValidationReport(
        is_valid=is_valid,
        valid_row_count=len(cleaned_rows),
        missing_metrics=missing_cols,
        invalid_units=invalid_units,
        invalid_timestamps=invalid_timestamps,
        preserved_missing_counts=preserved_missing_counts,
        issues=issues,
    )
    return cleaned_rows, report


def fetch_prometheus_range(
    *,
    prometheus_url: str,
    queries: dict[str, str],
    start_ts: float,
    end_ts: float,
    step_seconds: int = 15,
    timeout_seconds: float = 5.0,
) -> Any:
    """Query Prometheus /api/v1/query_range for each metric and align by timestamp without fabricating missing series."""
    base = prometheus_url.rstrip("/")
    safe_base = sanitize_url(base)
    by_timestamp: dict[float, dict[str, float | None]] = {}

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
            for ts_raw, val_raw in values:
                ts_val = _coerce_optional_float(ts_raw)
                if ts_val is None:
                    continue
                bucket = by_timestamp.setdefault(ts_val, {"timestamp": ts_val})
                bucket[metric_name] = _coerce_optional_float(val_raw)

    if not by_timestamp:
        return _make_dataframe([])
    ordered_rows = [by_timestamp[ts] for ts in sorted(by_timestamp.keys())]
    return _make_dataframe(ordered_rows)


def load_broker_telemetry(
    records: list[dict[str, Any]],
    required_columns: list[str],
    *,
    expected_units: dict[str, str] | None = None,
    require_timestamps: bool = False,
    min_real_rows: int = 30,
) -> TelemetryLoadResult:
    """Validate and convert structured Prometheus/Kafka/RabbitMQ telemetry records without zero-filling missing data."""
    if not records:
        empty_report = TelemetryValidationReport(
            is_valid=False,
            valid_row_count=0,
            missing_metrics=list(required_columns),
            issues=["EMPTY_TELEMETRY_RECORDS"],
        )
        return TelemetryLoadResult(
            df=_make_dataframe([]),
            is_real_telemetry=False,
            source="empty_payload",
            missing_metrics=list(required_columns),
            validation_report=empty_report,
        )

    cleaned_rows, report = validate_telemetry_records(
        records,
        required_columns,
        expected_units=expected_units,
        require_timestamps=require_timestamps,
    )
    df = _make_dataframe(cleaned_rows)
    if not report.is_valid:
        return TelemetryLoadResult(
            df=df,
            is_real_telemetry=False,
            source="broker_payload_invalid" if report.invalid_units or report.invalid_timestamps else "broker_payload_incomplete",
            missing_metrics=list(report.missing_metrics),
            validation_report=report,
        )

    return TelemetryLoadResult(
        df=df,
        is_real_telemetry=len(cleaned_rows) >= min_real_rows,
        source="broker_payload",
        missing_metrics=[],
        validation_report=report,
    )


def build_test_fixture_telemetry(
    *,
    domain: str,
    outcome_col: str,
    n: int = 60,
    seed: int = 42,
) -> Any:
    """Explicit test-only telemetry fixture builder (never used automatically in production)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    base_ts = 1730000000.0
    if domain == "queues":
        q_depth = 18.0
        for t in range(n):
            prod = 120.0 + rng.gauss(0.0, 12.0)
            cons = float(rng.randint(2, 5))
            down_lat = 35.0 + rng.gauss(0.0, 4.0)
            tput = 28.0 * cons - 0.8 * down_lat + rng.gauss(0.0, 2.0)
            q_depth = max(0.0, 0.65 * q_depth + 0.9 * prod - 0.85 * tput + rng.gauss(0.0, 1.5))
            rows.append(
                {
                    "timestamp": base_ts + t * 15.0,
                    "producer_rate": round(prod, 3),
                    "consumer_count": cons,
                    "consumer_throughput": round(tput, 3),
                    "downstream_latency": round(down_lat, 3),
                    "queue_depth": round(q_depth, 3),
                }
            )
    else:
        for t in range(n):
            req = 100.0 + rng.gauss(0.0, 10.0)
            replicas = float(rng.randint(2, 4))
            cpu = max(0.1, 0.6 * (req / 100.0) - 0.08 * (replicas - 2.0) + rng.gauss(0.0, 0.03))
            outcome_val = max(
                25.0,
                180.0 * cpu - 15.0 * (replicas - 2.0) + 0.45 * req + rng.gauss(0.0, 4.0),
            )
            rows.append(
                {
                    "timestamp": base_ts + t * 15.0,
                    "req": round(req, 3),
                    "replicas": replicas,
                    "cpu": round(cpu, 4),
                    outcome_col: round(outcome_val, 3),
                }
            )
    return _make_dataframe(rows)


def resolve_chat_telemetry(
    *,
    domain: str,
    outcome_col: str,
    required_columns: list[str],
    telemetry_records: list[dict[str, Any]] | None = None,
    prometheus_url: str | None = None,
    promql_queries: dict[str, str] | None = None,
    expected_units: dict[str, str] | None = None,
    allow_synthetic_fixture: bool = False,
) -> TelemetryLoadResult:
    """Load real telemetry from payload or Prometheus; return explicit insufficient_telemetry_data in production when absent."""
    last_validation: TelemetryValidationReport | None = None
    if telemetry_records:
        loaded = load_broker_telemetry(
            telemetry_records,
            required_columns,
            expected_units=expected_units,
        )
        if loaded.is_real_telemetry:
            return loaded
        last_validation = loaded.validation_report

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

    if allow_synthetic_fixture:
        df_fixture = build_test_fixture_telemetry(domain=domain, outcome_col=outcome_col)
        return TelemetryLoadResult(
            df=df_fixture,
            is_real_telemetry=False,
            source="test_fixture_only",
            missing_metrics=list(required_columns),
            validation_report=last_validation,
        )

    return TelemetryLoadResult(
        df=_make_dataframe([]),
        is_real_telemetry=False,
        source="insufficient_telemetry_data",
        missing_metrics=list(last_validation.missing_metrics if last_validation else required_columns),
        validation_report=last_validation,
    )
