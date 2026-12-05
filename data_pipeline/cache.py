"""Thread-safe in-memory TTL cache for preprocessed dashboard snapshots."""

from __future__ import annotations

import threading
import time

from data_pipeline.schemas import DashboardSnapshot


class TelemetryCache:
    """Simple thread-safe TTL cache avoiding database/ML overhead on reads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: DashboardSnapshot | None = None
        self._expires_at: float = 0.0

    def get(self) -> DashboardSnapshot | None:
        with self._lock:
            if self._snapshot is None or time.monotonic() >= self._expires_at:
                return None
            return self._snapshot

    def set(self, snapshot: DashboardSnapshot, ttl_seconds: int) -> None:
        with self._lock:
            self._snapshot = snapshot
            self._expires_at = time.monotonic() + ttl_seconds

    def clear(self) -> None:
        with self._lock:
            self._snapshot = None
            self._expires_at = 0.0


_DEFAULT_CACHE = TelemetryCache()


def get_telemetry_cache() -> TelemetryCache:
    """Return the process-wide telemetry cache instance."""
    return _DEFAULT_CACHE
