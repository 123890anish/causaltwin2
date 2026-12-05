"""Stage 9: Controlled Docker Intervention Experiment Runner & Validator."""

from __future__ import annotations

import inspect
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COMPOSE_FILE = "docker/stage9-testbed/docker-compose.yml"
GATEWAY_URL = "http://127.0.0.1:8090/work"
PROM_URL = "http://127.0.0.1:9090"
DEFAULT_DOCKER_TIMEOUT_S = 30.0

ALLOWLISTED_INTERVENTIONS = frozenset(
    {"replica_scaling", "cpu_limit_adjustment", "memory_limit_adjustment", "no_action_control"}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _prom_instant(query: str, *, timeout_s: float = 3.0) -> float | None:
    try:
        url = f"{PROM_URL}/api/v1/query?{urllib.parse.urlencode({'query': query})}"
        with urllib.request.urlopen(url, timeout=max(0.05, min(3.0, timeout_s))) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = data.get("data", {}).get("result", [])
        if not res:
            return None
        val = float(res[0]["value"][1])
        return None if (np.isnan(val) or np.isinf(val)) else val
    except Exception:
        return None


def _get_worker_container_ids(timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S) -> list[str]:
    try:
        proc = subprocess.run(
            ["docker", "compose", "-f", COMPOSE_FILE, "ps", "-q", "worker-service"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except subprocess.TimeoutExpired:
        return []


def check_containers_healthy(
    container_ids: list[str],
    timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> tuple[bool, str]:
    """Verify every worker container is running and healthy (when healthcheck exists)."""
    if not container_ids:
        return False, "no_worker_containers"
    try:
        proc = subprocess.run(
            [
                "docker", "inspect", "--format",
                "{{.Id}}|{{.State.Running}}|{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}",
                *container_ids,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "docker_health_inspect_timeout"
    if proc.returncode != 0:
        return False, f"docker_health_inspect_failed:{proc.stderr.strip()}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if "|" in ln]
    if len(lines) != len(container_ids):
        return False, f"health_inspect_count_mismatch:{len(lines)}/{len(container_ids)}"
    for ln in lines:
        cid_full, running_s, health_s = ln.split("|", 2)
        if running_s.strip().lower() != "true":
            return False, f"container_not_running:{cid_full[:12]}"
        if health_s.strip().lower() not in {"healthy", "none"}:
            return False, f"container_unhealthy:{cid_full[:12]}={health_s.strip()}"
    return True, "all_healthy"


_WIN_PIPE_COUNTER_SCRIPT = (
    "import json, sys\n"
    "cid = sys.argv[1]\n"
    "req = f'GET /containers/{cid}/stats?stream=false HTTP/1.1\\r\\nHost: localhost\\r\\nConnection: close\\r\\n\\r\\n'.encode()\n"
    "with open(r'\\\\.\\pipe\\dockerDesktopLinuxEngine', 'r+b', buffering=0) as pipe:\n"
    "    pipe.write(req)\n"
    "    raw = pipe.read()\n"
    "body = raw.split(b'\\r\\n\\r\\n', 1)[1]\n"
    "if not body.lstrip().startswith(b'{'):\n"
    "    body = body.split(b'\\r\\n', 1)[1].rsplit(b'\\r\\n0\\r\\n', 1)[0]\n"
    "data = json.loads(body)\n"
    "cs = data['cpu_stats']\n"
    "print(json.dumps({\n"
    "    'total_usage': float(cs['cpu_usage']['total_usage']),\n"
    "    'system_cpu_usage': float(cs['system_cpu_usage']),\n"
    "    'online_cpus': float(cs.get('online_cpus') or len(cs['cpu_usage'].get('percpu_usage') or []) or 1),\n"
    "}))\n"
)


def _read_container_cpu_counters(
    cid: str,
    timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> dict[str, float] | None:
    """Read cumulative Docker CPU counters with genuinely bounded I/O."""
    bounded_timeout = max(0.05, float(timeout_s))
    try:
        if os.name == "nt":
            # Windows named-pipe I/O has no native read timeout; isolate in a killable child process.
            proc = subprocess.run(
                [sys.executable, "-c", _WIN_PIPE_COUNTER_SCRIPT, cid],
                capture_output=True,
                text=True,
                timeout=bounded_timeout,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            return json.loads(proc.stdout.strip())

        import socket

        req = f"GET /containers/{cid}/stats?stream=false HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(bounded_timeout)
            sock.connect("/var/run/docker.sock")
            sock.sendall(req)
            chunks: list[bytes] = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)

        body = raw.split(b"\r\n\r\n", 1)[1]
        if not body.lstrip().startswith(b"{"):
            body = body.split(b"\r\n", 1)[1].rsplit(b"\r\n0\r\n", 1)[0]
        data = json.loads(body)
        cpu_stats = data["cpu_stats"]
        return {
            "total_usage": float(cpu_stats["cpu_usage"]["total_usage"]),
            "system_cpu_usage": float(cpu_stats["system_cpu_usage"]),
            "online_cpus": float(cpu_stats.get("online_cpus") or len(cpu_stats["cpu_usage"].get("percpu_usage") or []) or 1),
        }
    except (subprocess.TimeoutExpired, Exception):
        return None


def compute_interval_cpu_pct(
    prev_counter: dict[str, float] | None,
    curr_counter: dict[str, float] | None,
) -> float | None:
    """Compute host-core CPU% from two cumulative Docker counter snapshots."""
    if not prev_counter or not curr_counter:
        return None
    try:
        cpu_delta = float(curr_counter["total_usage"]) - float(prev_counter["total_usage"])
        sys_delta = float(curr_counter["system_cpu_usage"]) - float(prev_counter["system_cpu_usage"])
        online_cpus = float(curr_counter["online_cpus"])
    except (KeyError, TypeError, ValueError):
        return None
    if cpu_delta < 0.0 or sys_delta <= 0.0 or online_cpus <= 0.0:
        return None
    val = (cpu_delta / sys_delta) * online_cpus * 100.0
    if np.isnan(val) or np.isinf(val):
        return None
    return round(float(val), 3)


def _collect_docker_stats(
    container_ids: list[str],
    timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> dict[str, Any]:
    if not container_ids:
        return {
            "cpu_pct": 0.0,
            "total_cpu_pct": 0.0,
            "cpu_quota_util_pct": 0.0,
            "mem_mb": 0.0,
            "restarts": 0,
            "cpu_limit": 0.0,
            "mem_limit_mb": 0.0,
            "limit_mismatch": False,
            "per_replica_limits_json": "[]",
            "stats_error": "",
        }

    def _timeout_dict(err_msg: str) -> dict[str, Any]:
        return {
            "cpu_pct": float("nan"),
            "total_cpu_pct": float("nan"),
            "cpu_quota_util_pct": float("nan"),
            "mem_mb": float("nan"),
            "restarts": -1,
            "cpu_limit": float("nan"),
            "mem_limit_mb": float("nan"),
            "limit_mismatch": True,
            "per_replica_limits_json": "[]",
            "stats_error": err_msg,
        }

    try:
        proc = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", *container_ids],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _timeout_dict("docker_stats_timeout")
    if getattr(proc, "returncode", 0) != 0:
        return _timeout_dict(f"docker_stats_failed:{getattr(proc, 'stderr', '').strip()}")

    cpus: list[float] = []
    mems: list[float] = []
    for line in proc.stdout.splitlines():
        if "|" not in line:
            continue
        cpu_s, mem_s = line.split("|", 1)
        try:
            cpus.append(float(cpu_s.strip().rstrip("%")))
        except ValueError:
            pass
        used_part = mem_s.split("/")[0].strip()
        try:
            if used_part.endswith("GiB"):
                mems.append(float(used_part[:-3]) * 1024.0)
            elif used_part.endswith("MiB"):
                mems.append(float(used_part[:-3]))
            elif used_part.endswith("KiB"):
                mems.append(float(used_part[:-3]) / 1024.0)
        except ValueError:
            pass

    # Inspect all worker replicas for restarts & configured limits
    try:
        insp = subprocess.run(
            ["docker", "inspect", "--format", "{{.Id}}|{{.RestartCount}}|{{.HostConfig.NanoCpus}}|{{.HostConfig.Memory}}", *container_ids],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _timeout_dict("docker_inspect_timeout")
    if getattr(insp, "returncode", 0) != 0:
        return _timeout_dict(f"docker_inspect_failed:{getattr(insp, 'stderr', '').strip()}")

    restarts_list: list[int] = []
    cpu_lims: list[float] = []
    mem_lims: list[float] = []
    per_replica_limits: list[dict[str, Any]] = []
    for line in insp.stdout.splitlines():
        if "|" not in line:
            continue
        cid_full, r_s, nc_s, ml_s = line.strip().split("|", 3)
        r_val = int(r_s or 0)
        c_val = round(int(nc_s or 0) / 1e9, 3) if int(nc_s or 0) > 0 else 0.5
        m_val = round(int(ml_s or 0) / (1024.0 * 1024.0), 1) if int(ml_s or 0) > 0 else 256.0
        restarts_list.append(r_val)
        cpu_lims.append(c_val)
        mem_lims.append(m_val)
        per_replica_limits.append(
            {"container_id": cid_full[:12], "cpu_limit": c_val, "mem_limit_mb": m_val, "restarts": r_val}
        )
    restarts = sum(restarts_list)
    cpu_lim = round(float(np.mean(cpu_lims)), 3) if cpu_lims else 0.5
    mem_lim_mb = round(float(np.mean(mem_lims)), 1) if mem_lims else 256.0
    limit_mismatch = (len(set(cpu_lims)) > 1) or (len(set(mem_lims)) > 1)

    mean_cpu_pct = float(np.mean(cpus)) if cpus else 0.0
    total_cpu_pct = float(np.sum(cpus)) if cpus else 0.0
    cpu_quota_util_pct = mean_cpu_pct / max(cpu_lim, 1e-6)
    return {
        "cpu_pct": round(mean_cpu_pct, 3),
        "total_cpu_pct": round(total_cpu_pct, 3),
        "cpu_quota_util_pct": round(cpu_quota_util_pct, 3),
        "mem_mb": round(float(np.sum(mems)) if mems else 0.0, 3),
        "restarts": restarts,
        "cpu_limit": cpu_lim,
        "mem_limit_mb": mem_lim_mb,
        "limit_mismatch": limit_mismatch,
        "per_replica_limits_json": json.dumps(per_replica_limits),
        "stats_error": "",
    }


def _burst_requests(concurrency: int, duration_s: float = 1.0, query: str = "") -> dict[str, float]:
    latencies_ms: list[float] = []
    db_ms_list: list[float] = []
    errors = 0
    total = 0
    burst_start_t = time.perf_counter()
    end_t = burst_start_t + duration_s
    target_url = f"{GATEWAY_URL}{query}"

    def _one() -> tuple[float, float | None, bool]:
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(target_url, timeout=4) as r:
                body = json.loads(r.read().decode("utf-8"))
                dt = (time.perf_counter() - t0) * 1000.0
                return dt, float(body.get("db_ms", 0.0)), (r.status != 200)
        except Exception:
            return (time.perf_counter() - t0) * 1000.0, None, True

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while time.perf_counter() < end_t:
            futs = [pool.submit(_one) for _ in range(concurrency)]
            for f in futs:
                lat, db_ms, is_err = f.result()
                latencies_ms.append(lat)
                if db_ms is not None:
                    db_ms_list.append(db_ms)
                total += 1
                if is_err:
                    errors += 1

    actual_elapsed_s = max(time.perf_counter() - burst_start_t, 1e-3)
    successful_requests = total - errors
    arr = np.asarray(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "rps": round(successful_requests / actual_elapsed_s, 3),
        "burst_elapsed_s": round(actual_elapsed_s, 3),
        "successful_requests": float(successful_requests),
        "error_rate_pct": round((100.0 * errors / max(total, 1)), 3),
        "db_ms": round(float(np.mean(db_ms_list)) if db_ms_list else 0.0, 3),
        "worker_proc_ms": round(float(np.percentile(arr, 50)), 3),
    }


class ContinuousWorkloadGenerator:
    """Background continuous HTTP workload generator decoupled from telemetry polling."""

    def __init__(
        self,
        concurrency: int,
        query: str = "",
        request_timeout_s: float = 4.0,
        think_time_s: float = 0.0,
    ) -> None:
        self.concurrency = max(1, int(concurrency))
        self.target_url = f"{GATEWAY_URL}{query}"
        self.request_timeout_s = request_timeout_s
        self.think_time_s = max(0.0, float(think_time_s))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._records: deque[tuple[float, float, float, float | None, bool]] = deque()
        self._threads: list[threading.Thread] = []
        self._cpu_start: float = 0.0
        self._wall_start: float = 0.0

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(self.target_url, timeout=self.request_timeout_s) as r:
                    body = json.loads(r.read().decode("utf-8"))
                    t1 = time.perf_counter()
                    dt_ms = (t1 - t0) * 1000.0
                    db_ms = float(body.get("db_ms", 0.0))
                    is_err = r.status != 200
            except Exception:
                t1 = time.perf_counter()
                dt_ms = (t1 - t0) * 1000.0
                db_ms = None
                is_err = True
            with self._lock:
                self._records.append((t0, t1, dt_ms, db_ms, is_err))
            if self.think_time_s > 0.0:
                self._stop_event.wait(self.think_time_s)

    def start(self) -> "ContinuousWorkloadGenerator":
        if self._threads:
            return self
        self._stop_event.clear()
        self._cpu_start = time.process_time()
        self._wall_start = time.perf_counter()
        self._threads = [
            threading.Thread(target=self._worker, name=f"stage9-load-{i}", daemon=True)
            for i in range(self.concurrency)
        ]
        for t in self._threads:
            t.start()
        return self

    def stop(self, timeout_s: float = 6.0) -> None:
        self._stop_event.set()
        deadline = time.perf_counter() + timeout_s
        for t in self._threads:
            rem = max(0.05, deadline - time.perf_counter())
            t.join(timeout=rem)
        self._threads = [t for t in self._threads if t.is_alive()]

    def is_running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def get_overhead(self) -> dict[str, float]:
        wall_s = max(time.perf_counter() - self._wall_start, 1e-3)
        cpu_s = max(time.process_time() - self._cpu_start, 0.0)
        rss_mb = 0.0
        try:
            import psutil

            rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            pass
        return {
            "gen_cpu_pct": round(100.0 * cpu_s / wall_s, 3),
            "gen_rss_mb": round(rss_mb, 3),
            "gen_wall_s": round(wall_s, 3),
        }

    def drain_window(self, since_t: float, until_t: float) -> dict[str, float]:
        """Extract non-overlapping completed requests in (since_t, until_t]."""
        latencies_ms: list[float] = []
        db_ms_list: list[float] = []
        errors = 0
        total = 0
        with self._lock:
            while self._records and self._records[0][1] <= since_t:
                self._records.popleft()
            remaining: deque[tuple[float, float, float, float | None, bool]] = deque()
            for rec in self._records:
                if rec[1] <= until_t:
                    total += 1
                    latencies_ms.append(rec[2])
                    if rec[3] is not None:
                        db_ms_list.append(rec[3])
                    if rec[4]:
                        errors += 1
                else:
                    remaining.append(rec)
            self._records = remaining

        elapsed_s = max(until_t - since_t, 1e-3)
        successful = total - errors
        arr = np.asarray(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p90_ms": round(float(np.percentile(arr, 90)), 3),
            "rps": round(successful / elapsed_s, 3),
            "burst_elapsed_s": round(elapsed_s, 3),
            "successful_requests": float(successful),
            "total_requests": float(total),
            "error_rate_pct": round((100.0 * errors / max(total, 1)), 3),
            "db_ms": round(float(np.mean(db_ms_list)) if db_ms_list else 0.0, 3),
            "worker_proc_ms": round(float(np.percentile(arr, 50)), 3),
        }

    def __enter__(self) -> "ContinuousWorkloadGenerator":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()


def _call_with_timeout_kw(fn: Any, *args: Any, timeout_s: float) -> Any:
    """Pass timeout_s if the target callable accepts it (preserving compatibility with 1-arg mocks)."""
    try:
        params = inspect.signature(fn).parameters
        if "timeout_s" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return fn(*args, timeout_s=timeout_s)
    except (TypeError, ValueError):
        pass
    return fn(*args)


def _mono_now() -> float:
    return float(getattr(time, "monotonic", time.perf_counter)())


def _collect_counters_concurrent(
    cids: list[str],
    *,
    timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> dict[str, dict[str, float] | None]:
    """Read cumulative CPU counters concurrently once per unique container ID under a shared deadline."""
    unique_cids = list(dict.fromkeys(cids))
    if not unique_cids:
        return {}
    deadline = _mono_now() + max(0.05, float(timeout_s))
    if len(unique_cids) == 1:
        cid = unique_cids[0]
        return {cid: _call_with_timeout_kw(_read_container_cpu_counters, cid, timeout_s=max(0.05, deadline - _mono_now()))}
    out: dict[str, dict[str, float] | None] = {}
    pool = ThreadPoolExecutor(max_workers=min(8, len(unique_cids)))
    try:
        futs = {
            cid: pool.submit(_call_with_timeout_kw, _read_container_cpu_counters, cid, timeout_s=max(0.05, deadline - _mono_now()))
            for cid in unique_cids
        }
        for cid, fut in futs.items():
            rem = max(0.01, deadline - _mono_now())
            try:
                out[cid] = fut.result(timeout=rem)
            except Exception:
                out[cid] = None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return out


def collect_telemetry_window(
    *,
    duration_seconds: int,
    concurrency: int,
    phase: str,
    query: str = "",
    workload_gen: ContinuousWorkloadGenerator | None = None,
    step_interval_s: float = 1.0,
    docker_timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> pd.DataFrame:
    """Collect aligned real telemetry; when workload_gen is supplied, traffic never pauses."""
    rows: list[dict[str, Any]] = []
    init_cids = list(dict.fromkeys(_call_with_timeout_kw(_get_worker_container_ids, timeout_s=docker_timeout_s)))
    prev_counters: dict[str, dict[str, float] | None] = _collect_counters_concurrent(init_cids, timeout_s=docker_timeout_s)
    win_start_t = time.perf_counter()
    for step in range(duration_seconds):
        ts = _utc_now()
        errors_list: list[str] = []
        missing_count = 0

        if workload_gen is not None:
            time.sleep(max(0.05, step_interval_s))
            deadline = _mono_now() + max(0.05, float(docker_timeout_s))
            cids = list(dict.fromkeys(_call_with_timeout_kw(_get_worker_container_ids, timeout_s=max(0.05, deadline - _mono_now()))))
            pool = ThreadPoolExecutor(max_workers=min(10, max(2, len(cids) + 2)))
            try:
                rem_submit = max(0.05, deadline - _mono_now())
                fut_stats = pool.submit(_call_with_timeout_kw, _collect_docker_stats, cids, timeout_s=rem_submit)
                fut_prom = pool.submit(_call_with_timeout_kw, _prom_instant, 'sum(rate(worker_requests_total[15s]))', timeout_s=rem_submit)
                fut_counters = {
                    cid: pool.submit(_call_with_timeout_kw, _read_container_cpu_counters, cid, timeout_s=rem_submit)
                    for cid in cids
                }
                try:
                    dstats = fut_stats.result(timeout=max(0.01, deadline - _mono_now()))
                except Exception as exc:
                    dstats = {
                        "cpu_pct": float("nan"),
                        "total_cpu_pct": float("nan"),
                        "cpu_quota_util_pct": float("nan"),
                        "mem_mb": float("nan"),
                        "restarts": -1,
                        "cpu_limit": float("nan"),
                        "mem_limit_mb": float("nan"),
                        "limit_mismatch": True,
                        "per_replica_limits_json": "[]",
                        "stats_error": f"docker_collection_timeout:{type(exc).__name__}",
                    }
                try:
                    prom_rate = fut_prom.result(timeout=max(0.01, deadline - _mono_now()))
                except Exception:
                    prom_rate = None
                curr_counters: dict[str, dict[str, float] | None] = {}
                for cid, fut in fut_counters.items():
                    try:
                        curr_counters[cid] = fut.result(timeout=max(0.01, deadline - _mono_now()))
                    except Exception:
                        curr_counters[cid] = None
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            win_end_t = time.perf_counter()
            http_stats = workload_gen.drain_window(win_start_t, win_end_t)
            win_start_t = win_end_t
            if http_stats.get("total_requests", 0.0) == 0.0:
                missing_count += 1
                errors_list.append("no_completed_http_requests")
        else:
            cids = list(dict.fromkeys(_call_with_timeout_kw(_get_worker_container_ids, timeout_s=docker_timeout_s)))
            http_stats = _burst_requests(concurrency=concurrency, duration_s=1.0, query=query)
            dstats = _call_with_timeout_kw(_collect_docker_stats, cids, timeout_s=docker_timeout_s)
            prom_rate = _call_with_timeout_kw(_prom_instant, 'sum(rate(worker_requests_total[15s]))', timeout_s=docker_timeout_s)
            curr_counters = _collect_counters_concurrent(cids, timeout_s=docker_timeout_s)

        interval_cpus = [
            v for cid in cids
            if (v := compute_interval_cpu_pct(prev_counters.get(cid), curr_counters.get(cid))) is not None
        ]
        prev_counters = curr_counters
        if interval_cpus:
            cpu_pct_interval = round(float(np.mean(interval_cpus)), 3)
            total_cpu_pct_interval = round(float(np.sum(interval_cpus)), 3)
            cpu_quota_util_interval_pct = round(cpu_pct_interval / max(float(dstats["cpu_limit"]), 1e-6), 3)
        else:
            cpu_pct_interval = np.nan
            total_cpu_pct_interval = np.nan
            cpu_quota_util_interval_pct = np.nan
            if cids:
                missing_count += 1
                errors_list.append("missing_interval_cpu_delta")

        if dstats.get("stats_error"):
            missing_count += 1
            errors_list.append(str(dstats["stats_error"]))
        if not cids:
            missing_count += 1
            errors_list.append("missing_worker_containers")
        if prom_rate is None:
            missing_count += 1
            errors_list.append("missing_prometheus_sample")

        rows.append(
            {
                "timestamp": ts,
                "step_idx": step,
                "phase": phase,
                "replica_count": len(cids),
                "cpu_pct": dstats["cpu_pct"],
                "total_cpu_pct": dstats["total_cpu_pct"],
                "cpu_quota_util_pct": dstats["cpu_quota_util_pct"],
                "cpu_pct_interval": cpu_pct_interval,
                "total_cpu_pct_interval": total_cpu_pct_interval,
                "cpu_quota_util_interval_pct": cpu_quota_util_interval_pct,
                "mem_mb": dstats["mem_mb"],
                "latency_p50_ms": http_stats["p50_ms"],
                "latency_p90_ms": http_stats["p90_ms"],
                "request_rate_rps": http_stats["rps"],
                "burst_elapsed_s": http_stats["burst_elapsed_s"],
                "successful_requests": http_stats["successful_requests"],
                "prom_worker_rps": round(prom_rate, 3) if prom_rate is not None else np.nan,
                "error_rate_pct": http_stats["error_rate_pct"],
                "restart_count": dstats["restarts"],
                "worker_proc_ms": http_stats["worker_proc_ms"],
                "db_response_ms": http_stats["db_ms"],
                "cpu_limit": dstats["cpu_limit"],
                "mem_limit_mb": dstats["mem_limit_mb"],
                "limit_mismatch": dstats["limit_mismatch"],
                "per_replica_limits_json": dstats["per_replica_limits_json"],
                "missing_samples": missing_count,
                "collection_errors": ";".join(errors_list),
            }
        )
    return pd.DataFrame(rows)


WARMUP_STABILITY_THRESHOLDS: dict[str, float] = {
    "p50_slope_max_ms_per_step": 25.0,
    "p90_slope_max_ms_per_step": 40.0,
    "cpu_quota_slope_max_pp_per_step": 5.0,
    "rps_slope_max_per_step": 1.0,
    "p50_rel_diff_max": 0.15,
    "p90_rel_diff_max": 0.20,
    "cpu_quota_diff_max_pp": 10.0,
    "rps_rel_diff_max": 0.15,
}


def _linear_slope(values: pd.Series) -> float:
    arr = values.to_numpy(dtype=float)
    if len(arr) < 2:
        return 0.0
    x = np.arange(len(arr), dtype=float)
    return float(np.polyfit(x, arr, 1)[0])


def check_window_stability(
    win1: pd.DataFrame,
    win2: pd.DataFrame,
    thresholds: dict[str, float] = WARMUP_STABILITY_THRESHOLDS,
    cpu_col: str = "cpu_quota_util_pct",
) -> tuple[bool, list[str], dict[str, float]]:
    """Verify consecutive telemetry windows satisfy drift & step-change stability thresholds."""
    reasons: list[str] = []
    if win1.empty or win2.empty:
        return False, ["empty_telemetry_window"], {}

    p50_s = _linear_slope(win2["latency_p50_ms"])
    p90_s = _linear_slope(win2["latency_p90_ms"])
    cpu_s = _linear_slope(win2[cpu_col])
    rps_s = _linear_slope(win2["request_rate_rps"])

    m1_p50 = float(win1["latency_p50_ms"].mean())
    m2_p50 = float(win2["latency_p50_ms"].mean())
    p50_rel = abs(m2_p50 - m1_p50) / max(m1_p50, 1.0)

    m1_p90 = float(win1["latency_p90_ms"].mean())
    m2_p90 = float(win2["latency_p90_ms"].mean())
    p90_rel = abs(m2_p90 - m1_p90) / max(m1_p90, 1.0)

    m1_cpu = float(win1[cpu_col].mean())
    m2_cpu = float(win2[cpu_col].mean())
    cpu_diff = abs(m2_cpu - m1_cpu)

    m1_rps = float(win1["request_rate_rps"].mean())
    m2_rps = float(win2["request_rate_rps"].mean())
    rps_rel = abs(m2_rps - m1_rps) / max(m1_rps, 0.1)

    if abs(p50_s) > thresholds["p50_slope_max_ms_per_step"]:
        reasons.append(f"p50_slope={p50_s:+.2f}>{thresholds['p50_slope_max_ms_per_step']}")
    if abs(p90_s) > thresholds["p90_slope_max_ms_per_step"]:
        reasons.append(f"p90_slope={p90_s:+.2f}>{thresholds['p90_slope_max_ms_per_step']}")
    if abs(cpu_s) > thresholds["cpu_quota_slope_max_pp_per_step"]:
        reasons.append(f"cpu_quota_slope={cpu_s:+.2f}>{thresholds['cpu_quota_slope_max_pp_per_step']}")
    if abs(rps_s) > thresholds["rps_slope_max_per_step"]:
        reasons.append(f"rps_slope={rps_s:+.2f}>{thresholds['rps_slope_max_per_step']}")
    if p50_rel > thresholds["p50_rel_diff_max"]:
        reasons.append(f"p50_rel_diff={p50_rel:.3f}>{thresholds['p50_rel_diff_max']}")
    if p90_rel > thresholds["p90_rel_diff_max"]:
        reasons.append(f"p90_rel_diff={p90_rel:.3f}>{thresholds['p90_rel_diff_max']}")
    if cpu_diff > thresholds["cpu_quota_diff_max_pp"]:
        reasons.append(f"cpu_quota_diff={cpu_diff:.2f}>{thresholds['cpu_quota_diff_max_pp']}")
    if rps_rel > thresholds["rps_rel_diff_max"]:
        reasons.append(f"rps_rel_diff={rps_rel:.3f}>{thresholds['rps_rel_diff_max']}")

    metrics = {
        "p50_slope_ms": round(p50_s, 3),
        "p90_slope_ms": round(p90_s, 3),
        "cpu_quota_slope_pp": round(cpu_s, 3),
        "rps_slope": round(rps_s, 3),
        "p50_rel_diff": round(p50_rel, 4),
        "p90_rel_diff": round(p90_rel, 4),
        "cpu_quota_diff_pp": round(cpu_diff, 3),
        "rps_rel_diff": round(rps_rel, 4),
    }
    return (len(reasons) == 0), reasons, metrics


def run_warmup_stability_gate(
    *,
    concurrency: int,
    initial_warmup_s: int = 15,
    window_steps: int = 4,
    max_warmup_s: int = 150,
    query: str = "",
    thresholds: dict[str, float] = WARMUP_STABILITY_THRESHOLDS,
    workload_gen: ContinuousWorkloadGenerator | None = None,
    step_interval_s: float = 1.0,
    cpu_col: str = "cpu_quota_util_pct",
    think_time_s: float = 0.0,
) -> tuple[bool, pd.DataFrame, dict[str, Any]]:
    """Run continuous warm-up then require consecutive stable telemetry windows before timeout."""
    owns_gen = workload_gen is None
    gen = workload_gen or ContinuousWorkloadGenerator(concurrency=concurrency, query=query, think_time_s=think_time_s)
    if owns_gen:
        gen.start()
    try:
        t_start = time.perf_counter()
        if initial_warmup_s > 0:
            time.sleep(float(initial_warmup_s))
            # Clear pre-steady-state requests accumulated during initial warm-up
            gen.drain_window(0.0, time.perf_counter())
        win1 = collect_telemetry_window(
            duration_seconds=window_steps,
            concurrency=concurrency,
            phase="warmup_check_1",
            query=query,
            workload_gen=gen,
            step_interval_s=step_interval_s,
        )
        attempts = 0
        attempt_history: list[dict[str, Any]] = []
        while True:
            attempts += 1
            win2 = collect_telemetry_window(
                duration_seconds=window_steps,
                concurrency=concurrency,
                phase="pre_intervention",
                query=query,
                workload_gen=gen,
                step_interval_s=step_interval_s,
            )
            stable, reasons, metrics = check_window_stability(win1, win2, thresholds=thresholds, cpu_col=cpu_col)
            elapsed_s = round(time.perf_counter() - t_start, 2)
            attempt_history.append(
                {
                    "attempt": attempts,
                    "elapsed_s": elapsed_s,
                    "stable": bool(stable),
                    "reasons": list(reasons),
                }
            )
            if stable:
                return True, win2, {
                    "status": "stable",
                    "attempts": attempts,
                    "warmup_elapsed_s": elapsed_s,
                    "initial_warmup_s": initial_warmup_s,
                    "max_warmup_s": max_warmup_s,
                    "reasons": [],
                    "attempt_history": attempt_history,
                    "metrics": metrics,
                    "overhead": gen.get_overhead(),
                }
            if elapsed_s >= max_warmup_s:
                return False, win2, {
                    "status": "invalid_warmup_timeout",
                    "attempts": attempts,
                    "warmup_elapsed_s": elapsed_s,
                    "initial_warmup_s": initial_warmup_s,
                    "max_warmup_s": max_warmup_s,
                    "reasons": reasons,
                    "attempt_history": attempt_history,
                    "metrics": metrics,
                    "overhead": gen.get_overhead(),
                }
            win1 = win2
    finally:
        if owns_gen:
            gen.stop()


def reset_testbed(timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S) -> tuple[bool, str]:
    """Reset worker-service to 1 healthy replica with default 0.5 CPU / 256M limits and verify."""
    try:
        proc1 = subprocess.run(
            ["docker", "compose", "-f", COMPOSE_FILE, "up", "-d", "--no-recreate", "--scale", "worker-service=1"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc1.returncode != 0:
            return False, f"reset_compose_failed:{proc1.stderr.strip()}"
        cids = _get_worker_container_ids(timeout_s=timeout_s)
        if len(cids) != 1:
            return False, f"reset_replica_mismatch:expected=1,actual={len(cids)}"
        proc2 = subprocess.run(
            ["docker", "update", "--cpus=0.5", "--memory=256m", "--memory-swap=256m", *cids],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc2.returncode != 0:
            return False, f"reset_update_failed:{proc2.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return False, "reset_timeout"

    time.sleep(2.0)
    dstats = _collect_docker_stats(cids)
    if dstats.get("stats_error"):
        return False, f"reset_stats_failed:{dstats['stats_error']}"
    if (
        dstats.get("limit_mismatch", False)
        or abs(float(dstats.get("cpu_limit", 0.0)) - 0.5) >= 0.05
        or abs(float(dstats.get("mem_limit_mb", 0.0)) - 256.0) >= 5.0
    ):
        return False, f"reset_limit_verification_failed:cpu={dstats.get('cpu_limit')},mem={dstats.get('mem_limit_mb')}"
    h_ok, h_msg = check_containers_healthy(cids, timeout_s=timeout_s)
    if not h_ok:
        return False, f"reset_unhealthy:{h_msg}"
    return True, "reset_verified"


def apply_intervention(intervention_type: str, params: dict[str, Any]) -> tuple[bool, str]:
    """Execute allowlisted Docker intervention and verify actual state change."""
    if intervention_type not in ALLOWLISTED_INTERVENTIONS:
        return False, f"disallowed_intervention:{intervention_type}"
    if intervention_type == "no_action_control":
        return True, "control_no_action"

    if intervention_type == "replica_scaling":
        target_r = int(params["target_replicas"])
        proc = subprocess.run(
            ["docker", "compose", "-f", COMPOSE_FILE, "up", "-d", "--no-recreate", "--scale", f"worker-service={target_r}"],
            capture_output=True,
            text=True,
            check=False,
        )
        time.sleep(3.0)
        scaled_cids = _get_worker_container_ids()
        if scaled_cids and ("init_cpus" in params or "init_mem" in params):
            upd_cmd = ["docker", "update"]
            if "init_cpus" in params:
                upd_cmd.append(f"--cpus={params['init_cpus']}")
            if "init_mem" in params:
                upd_cmd.extend([f"--memory={params['init_mem']}m", f"--memory-swap={params['init_mem']}m"])
            upd_cmd.extend(scaled_cids)
            subprocess.run(upd_cmd, capture_output=True, check=False)
        actual_r = len(scaled_cids)
        ok = (proc.returncode == 0) and (actual_r == target_r)
        return ok, f"scaled_replicas={actual_r}_expected={target_r}"

    if intervention_type == "cpu_limit_adjustment":
        cids = _get_worker_container_ids()
        target_cpu = float(params["target_cpus"])
        proc = subprocess.run(
            ["docker", "update", f"--cpus={target_cpu}", *cids],
            capture_output=True,
            text=True,
            check=False,
        )
        dstats = _collect_docker_stats(cids, timeout_s=DEFAULT_DOCKER_TIMEOUT_S)
        if dstats.get("stats_error"):
            return False, f"stats_error:{dstats['stats_error']}"
        ok = (proc.returncode == 0) and (abs(dstats["cpu_limit"] - target_cpu) < 0.05)
        return ok, f"cpu_limit={dstats['cpu_limit']}_expected={target_cpu}"

    if intervention_type == "memory_limit_adjustment":
        cids = _get_worker_container_ids()
        target_mem = int(params["target_mem_mb"])
        proc = subprocess.run(
            ["docker", "update", f"--memory={target_mem}m", f"--memory-swap={target_mem}m", *cids],
            capture_output=True,
            text=True,
            check=False,
        )
        dstats = _collect_docker_stats(cids, timeout_s=DEFAULT_DOCKER_TIMEOUT_S)
        if dstats.get("stats_error"):
            return False, f"stats_error:{dstats['stats_error']}"
        ok = (proc.returncode == 0) and (abs(dstats["mem_limit_mb"] - target_mem) < 2.0)
        return ok, f"mem_limit_mb={dstats['mem_limit_mb']}_expected={target_mem}"

    return False, "unknown_intervention"


def run_baseline_phase(raw_dir: Path, rep_dir: Path) -> list[dict[str, Any]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for run_idx in range(1, 4):
        reset_testbed()
        exp_id = f"baseline_run_{run_idx:02d}"
        t_start = _utc_now()
        df = collect_telemetry_window(duration_seconds=10, concurrency=6, phase="baseline")
        t_end = _utc_now()
        csv_path = raw_dir / f"{exp_id}.csv"
        df.to_csv(csv_path, index=False)
        summaries.append(
            {
                "experiment_id": exp_id,
                "start_time": t_start,
                "end_time": t_end,
                "rows": len(df),
                "cpu_pct_mean": round(float(df["cpu_pct"].mean()), 2),
                "mem_mb_mean": round(float(df["mem_mb"].mean()), 2),
                "p50_ms_mean": round(float(df["latency_p50_ms"].mean()), 2),
                "p90_ms_mean": round(float(df["latency_p90_ms"].mean()), 2),
                "rps_mean": round(float(df["request_rate_rps"].mean()), 2),
                "error_rate_pct": round(float(df["error_rate_pct"].mean()), 3),
                "restart_count_max": int(df["restart_count"].max()),
                "raw_file": str(csv_path.as_posix()),
            }
        )
    return summaries


def run_controlled_experiments(
    *,
    raw_exp_dir: Path,
    proc_dir: Path,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    raw_exp_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 3 intervention types * 2 paired trials (treatment + matched control) = 12 experiments
    specs = [
        ("replica_scaling", 16, {"init_cpus": 0.5, "init_mem": 256, "target_replicas": 2}),
        ("replica_scaling", 14, {"init_cpus": 0.5, "init_mem": 256, "target_replicas": 2}),
        ("cpu_limit_adjustment", 12, {"init_cpus": 0.25, "init_mem": 256, "target_cpus": 0.75}),
        ("cpu_limit_adjustment", 10, {"init_cpus": 0.25, "init_mem": 256, "target_cpus": 0.75}),
        ("memory_limit_adjustment", 10, {"init_cpus": 0.5, "init_mem": 128, "target_mem_mb": 256}),
        ("memory_limit_adjustment", 8, {"init_cpus": 0.5, "init_mem": 128, "target_mem_mb": 256}),
    ]
    rng.shuffle(specs)

    outcomes: list[dict[str, Any]] = []
    exp_counter = 0
    for trial_idx, (iv_type, conc, cfg) in enumerate(specs, 1):
        arms = ["treatment", "control"]
        rng.shuffle(arms)
        for arm in arms:
            exp_counter += 1
            exp_id = f"exp_{exp_counter:03d}_{iv_type}_{arm}"
            reset_testbed()
            # Apply initial condition if constrained CPU or memory
            cids = _get_worker_container_ids()
            if cids:
                subprocess.run(
                    [
                        "docker", "update",
                        f"--cpus={cfg['init_cpus']}",
                        f"--memory={cfg['init_mem']}m",
                        f"--memory-swap={cfg['init_mem']}m",
                        *cids,
                    ],
                    capture_output=True,
                    check=False,
                )
            time.sleep(1.0)
            req_query = "?alloc_mb=6" if iv_type == "memory_limit_adjustment" else ""
            with ContinuousWorkloadGenerator(concurrency=conc, query=req_query) as wg:
                warmup_ok, pre_df, warmup_meta = run_warmup_stability_gate(
                    concurrency=conc,
                    initial_warmup_s=8,
                    window_steps=4,
                    max_warmup_s=24,
                    query=req_query,
                    workload_gen=wg,
                )
                init_stats = _collect_docker_stats(cids)
                if not warmup_ok:
                    reset_testbed()
                    outcomes.append(
                        {
                            "experiment_id": exp_id,
                            "scenario_id": f"trial_{trial_idx:02d}_{iv_type}",
                            "service_name": "worker-service",
                            "workload_concurrency": conc,
                            "initial_cpus": init_stats["cpu_limit"],
                            "initial_mem_mb": init_stats["mem_limit_mb"],
                            "initial_replicas": 1,
                            "control_or_treatment": arm,
                            "intervention_type": iv_type if arm == "treatment" else "no_action_control",
                            "intervention_parameters": json.dumps(cfg if arm == "treatment" else {}),
                            "intervention_start_time": _utc_now(),
                            "intervention_end_time": _utc_now(),
                            "intervention_execution_status": f"warmup_failed:{','.join(warmup_meta['reasons'])}",
                            "action_verified": False,
                            "experiment_validity": "invalid_warmup_timeout",
                            "raw_telemetry_path": "",
                        }
                    )
                    continue
                iv_start = _utc_now()
                if arm == "treatment":
                    ok, status_msg = apply_intervention(iv_type, cfg)
                else:
                    ok, status_msg = apply_intervention("no_action_control", {})
                iv_end = _utc_now()

                # Discard requests completed during the intervention transition itself
                wg.drain_window(0.0, time.perf_counter())
                post_df = collect_telemetry_window(
                    duration_seconds=8,
                    concurrency=conc,
                    phase="post_intervention",
                    query=req_query,
                    workload_gen=wg,
                )
            raw_df = pd.concat([pre_df, post_df], ignore_index=True)
            raw_df["experiment_id"] = exp_id
            raw_path = raw_exp_dir / f"{exp_id}.csv"
            raw_df.to_csv(raw_path, index=False)

            # Compute changes (post - pre)
            pre_p50 = float(pre_df["latency_p50_ms"].mean())
            post_p50 = float(post_df["latency_p50_ms"].mean())
            pre_p90 = float(pre_df["latency_p90_ms"].mean())
            post_p90 = float(post_df["latency_p90_ms"].mean())
            pre_cpu = float(pre_df["cpu_pct"].mean())
            post_cpu = float(post_df["cpu_pct"].mean())
            pre_total_cpu = float(pre_df["total_cpu_pct"].mean())
            post_total_cpu = float(post_df["total_cpu_pct"].mean())
            pre_cpu_quota = float(pre_df["cpu_quota_util_pct"].mean())
            post_cpu_quota = float(post_df["cpu_quota_util_pct"].mean())
            pre_mem = float(pre_df["mem_mb"].mean())
            post_mem = float(post_df["mem_mb"].mean())
            pre_err = float(pre_df["error_rate_pct"].mean())
            post_err = float(post_df["error_rate_pct"].mean())
            pre_rps = float(pre_df["request_rate_rps"].mean())
            post_rps = float(post_df["request_rate_rps"].mean())

            # Recovery time: first post step where p90 <= pre_p90 * 0.95 (if improved), else None
            rec_steps = [
                int(r["step_idx"]) + 1
                for _, r in post_df.iterrows()
                if float(r["latency_p90_ms"]) <= pre_p90 * 0.95
            ]
            recovery_s = float(rec_steps[0]) if rec_steps else float(len(post_df))
            res_cost = float(post_df["replica_count"].iloc[-1]) * float(post_df["cpu_limit"].iloc[-1])

            # Reset after run
            reset_testbed()

            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": f"trial_{trial_idx:02d}_{iv_type}",
                    "service_name": "worker-service",
                    "workload_concurrency": conc,
                    "initial_cpus": init_stats["cpu_limit"],
                    "initial_mem_mb": init_stats["mem_limit_mb"],
                    "initial_replicas": 1,
                    "control_or_treatment": arm,
                    "intervention_type": iv_type if arm == "treatment" else "no_action_control",
                    "intervention_parameters": json.dumps(cfg if arm == "treatment" else {}),
                    "intervention_start_time": iv_start,
                    "intervention_end_time": iv_end,
                    "intervention_execution_status": status_msg,
                    "action_verified": bool(ok),
                    "pre_p50_ms": round(pre_p50, 3),
                    "post_p50_ms": round(post_p50, 3),
                    "delta_p50_ms": round(post_p50 - pre_p50, 3),
                    "pre_p90_ms": round(pre_p90, 3),
                    "post_p90_ms": round(post_p90, 3),
                    "delta_p90_ms": round(post_p90 - pre_p90, 3),
                    "pre_cpu_pct": round(pre_cpu, 3),
                    "post_cpu_pct": round(post_cpu, 3),
                    "delta_cpu_pct": round(post_cpu - pre_cpu, 3),
                    "pre_total_cpu_pct": round(pre_total_cpu, 3),
                    "post_total_cpu_pct": round(post_total_cpu, 3),
                    "delta_total_cpu_pct": round(post_total_cpu - pre_total_cpu, 3),
                    "pre_cpu_quota_util_pct": round(pre_cpu_quota, 3),
                    "post_cpu_quota_util_pct": round(post_cpu_quota, 3),
                    "delta_cpu_quota_util_pct": round(post_cpu_quota - pre_cpu_quota, 3),
                    "pre_mem_mb": round(pre_mem, 3),
                    "post_mem_mb": round(post_mem, 3),
                    "delta_mem_mb": round(post_mem - pre_mem, 3),
                    "pre_error_pct": round(pre_err, 3),
                    "post_error_pct": round(post_err, 3),
                    "delta_error_pct": round(post_err - pre_err, 3),
                    "pre_rps": round(pre_rps, 3),
                    "post_rps": round(post_rps, 3),
                    "delta_rps": round(post_rps - pre_rps, 3),
                    "recovery_time_s": recovery_s,
                    "resource_cost": round(res_cost, 3),
                    "side_effects": "increased_memory_footprint" if (post_mem - pre_mem) > 20.0 else "none_observed",
                    "experiment_validity": "valid" if ok else "invalid_action_failed",
                    "raw_telemetry_path": str(raw_path.as_posix()),
                }
            )

    out_df = pd.DataFrame(outcomes)
    out_df.to_csv(proc_dir / "intervention_outcomes.csv", index=False)
    out_df.to_parquet(proc_dir / "intervention_outcomes.parquet", index=False)
    return out_df, outcomes
