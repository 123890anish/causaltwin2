"""Lightweight Stage 9 API Gateway exposing /health, /work, and /metrics."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQ_COUNT = Counter("gateway_requests_total", "Total requests", ["status"])
REQ_LATENCY = Histogram("gateway_request_duration_seconds", "Request latency")
WORKER_URL = os.getenv("WORKER_URL", "http://worker-service:8081")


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
        if self.path.startswith("/work"):
            t0 = time.perf_counter()
            qs = self.path[len("/work"):]
            try:
                with urllib.request.urlopen(f"{WORKER_URL}/process{qs}", timeout=5) as resp:
                    body = resp.read()
                REQ_COUNT.labels(status="200").inc()
                REQ_LATENCY.observe(time.perf_counter() - t0)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                REQ_COUNT.labels(status="500").inc()
                REQ_LATENCY.observe(time.perf_counter() - t0)
                self.send_response(502)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
