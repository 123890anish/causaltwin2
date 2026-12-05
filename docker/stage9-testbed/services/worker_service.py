"""Lightweight Stage 9 Worker Service exposing /health, /process, and /metrics."""

from __future__ import annotations

import json
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psycopg2
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

PROC_COUNT = Counter("worker_requests_total", "Total processed requests", ["status"])
PROC_LATENCY = Histogram("worker_request_duration_seconds", "Worker latency")
DB_LATENCY = Histogram("worker_db_query_duration_seconds", "DB query latency")


def _check_db() -> float:
    t0 = time.perf_counter()
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "postgres-db"),
        port=int(os.getenv("DB_PORT", "5432")),
        dbname=os.getenv("DB_NAME", "causaltwin_testbed"),
        user=os.getenv("DB_USER", "causaltwin"),
        password=os.getenv("DB_PASSWORD", "causaltwin_stage9_local"),
        connect_timeout=3,
    )
    with conn.cursor() as cur:
        cur.execute("SELECT 1;")
    conn.close()
    dt = time.perf_counter() - t0
    DB_LATENCY.observe(dt)
    return dt


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/metrics":
            data = generate_latest()
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path.startswith("/process"):
            t0 = time.perf_counter()
            try:
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                alloc_mb = min(max(int(params.get("alloc_mb", ["0"])[0]), 0), 32)
                buf = bytearray(alloc_mb * 1024 * 1024) if alloc_mb > 0 else None
                if buf is not None:
                    for off in range(0, len(buf), 4096):
                        buf[off] = 1
                db_s = _check_db()
                # Controlled CPU work (default ~8ms spin) so CPU/replica interventions are measurable
                cpu_ms = float(os.getenv("WORK_CPU_MS", "8"))
                spin_end = time.perf_counter() + (cpu_ms / 1000.0)
                x = 0
                while time.perf_counter() < spin_end:
                    x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
                delay_ms = float(os.getenv("INJECT_DELAY_MS", "0"))
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000.0)
                PROC_COUNT.labels(status="200").inc()
                PROC_LATENCY.observe(time.perf_counter() - t0)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "db_ms": round(db_s * 1000.0, 3), "acc": x}).encode("utf-8"))
            except Exception as exc:
                PROC_COUNT.labels(status="500").inc()
                PROC_LATENCY.observe(time.perf_counter() - t0)
                self.send_response(500)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8081"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
