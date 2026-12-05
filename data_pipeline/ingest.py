"""Chunked sample telemetry ingestion (no heavy ML dependencies)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Iterator

from data_pipeline.schemas import RawTelemetryRecord


def iter_telemetry_chunks(
    *,
    total_points: int = 360,
    chunk_size: int = 128,
    seed_offset: int = 0,
) -> Iterator[list[RawTelemetryRecord]]:
    """Yield synthetic digital-twin telemetry in fixed-size chunks.

    Designed for fast startup and responsive dashboard rendering before
    the LSTM-RNN + SCM + Transformer inference pipeline is attached.
    """
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = now - timedelta(minutes=total_points)
    nodes = ("twin-node-a", "twin-node-b", "twin-node-c", "twin-node-d")

    chunk: list[RawTelemetryRecord] = []
    for idx in range(total_points):
        phase = (idx + seed_offset) * 0.14
        load = 48.0 + 18.0 * math.sin(phase) + 6.0 * math.cos(phase * 0.5)
        load = max(5.0, min(97.0, round(load, 2)))

        spike = 42.0 if idx % 47 == 0 else 0.0
        latency = 24.0 + 9.5 * abs(math.cos(phase * 0.7)) + spike
        latency = round(latency, 2)

        drift = 0.08 + 0.07 * abs(math.sin(phase * 0.35)) + (0.19 if spike > 0 else 0.0)
        drift = min(0.95, round(drift, 4))

        throughput = round(420.0 + 95.0 * math.cos(phase * 0.4) - (spike * 1.5), 1)

        chunk.append(
            RawTelemetryRecord(
                timestamp=start + timedelta(minutes=idx),
                twin_load_pct=load,
                latency_ms=latency,
                causal_drift_score=drift,
                throughput_rps=max(50.0, throughput),
                node_id=nodes[idx % len(nodes)],
            )
        )
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []

    if chunk:
        yield chunk
