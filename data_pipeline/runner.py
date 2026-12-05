"""Orchestrator for chunked ingestion, preprocessing, caching, and Logfire tracing."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from config.logging import record_pipeline_step, traced_span
from config.settings import get_settings
from data_pipeline.cache import get_telemetry_cache
from data_pipeline.ingest import iter_telemetry_chunks
from data_pipeline.preprocess import preprocess_chunks
from data_pipeline.schemas import DashboardSnapshot, PipelineStatus

_RUN_COUNTER = 0


def run_pipeline(*, user_id: int | None = None) -> DashboardSnapshot:
    """Execute ingest -> preprocess -> cache and record Logfire step timings."""
    global _RUN_COUNTER
    _RUN_COUNTER += 1

    settings = get_settings()
    cache = get_telemetry_cache()
    run_id = uuid.uuid4().hex[:12]
    t_start = time.perf_counter()

    with traced_span(
        "data_pipeline.run",
        run_id=run_id,
        user_id=user_id,
        chunk_size=settings.pipeline_chunk_size,
        sample_points=settings.pipeline_sample_points,
    ):
        t0 = time.perf_counter()
        with traced_span("data_pipeline.ingest", run_id=run_id):
            chunks = list(
                iter_telemetry_chunks(
                    total_points=settings.pipeline_sample_points,
                    chunk_size=settings.pipeline_chunk_size,
                    seed_offset=_RUN_COUNTER,
                )
            )
        ingest_ms = (time.perf_counter() - t0) * 1000.0
        record_pipeline_step(
            "ingest",
            ingest_ms,
            run_id=run_id,
            chunk_count=len(chunks),
        )

        t1 = time.perf_counter()
        with traced_span("data_pipeline.preprocess", run_id=run_id):
            summary, series = preprocess_chunks(chunks)
        preprocess_ms = (time.perf_counter() - t1) * 1000.0
        record_pipeline_step(
            "preprocess",
            preprocess_ms,
            run_id=run_id,
            points_processed=len(series),
        )

        t2 = time.perf_counter()
        total_ms = (time.perf_counter() - t_start) * 1000.0
        pipeline_status = PipelineStatus(
            run_id=run_id,
            status="ready",
            last_run_at=datetime.now(timezone.utc),
            cache_hit=False,
            total_points=len(series),
            chunk_size=settings.pipeline_chunk_size,
            total_ms=round(total_ms, 2),
            step_timings_ms={
                "ingest_ms": round(ingest_ms, 2),
                "preprocess_ms": round(preprocess_ms, 2),
                "cache_ms": 0.0,
            },
        )
        snapshot = DashboardSnapshot(
            summary=summary,
            series=series,
            pipeline=pipeline_status,
        )
        with traced_span("data_pipeline.cache_write", run_id=run_id):
            cache.set(snapshot, ttl_seconds=settings.pipeline_cache_ttl_seconds)
        cache_ms = (time.perf_counter() - t2) * 1000.0
        snapshot.pipeline.step_timings_ms["cache_ms"] = round(cache_ms, 2)
        snapshot.pipeline.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        record_pipeline_step(
            "cache",
            cache_ms,
            run_id=run_id,
            ttl_seconds=settings.pipeline_cache_ttl_seconds,
        )

    return snapshot


def get_or_run_pipeline(
    *,
    force_refresh: bool = False,
    user_id: int | None = None,
) -> DashboardSnapshot:
    """Return cached telemetry snapshot or execute the pipeline if cold/forced."""
    cache = get_telemetry_cache()
    if not force_refresh:
        cached = cache.get()
        if cached is not None:
            with traced_span(
                "data_pipeline.cache_hit",
                run_id=cached.pipeline.run_id,
                user_id=user_id,
            ):
                return cached.model_copy(
                    update={
                        "pipeline": cached.pipeline.model_copy(
                            update={"cache_hit": True}
                        )
                    }
                )

    return run_pipeline(user_id=user_id)
