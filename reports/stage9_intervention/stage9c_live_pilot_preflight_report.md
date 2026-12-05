# CausalTwin AI — Stage 9C Live Pilot Preflight Report (Post-Recovery)

**Date:** 2026-12-04  
**Pilot ID:** `stage9c_pilot_v1`  
**Mode:** Read-only preflight verification (live pilot NOT executed)  
**Final Decision:** **PREFLIGHT PASSED — AWAITING EXECUTION AUTHORIZATION**

---

## 1. Docker Environment & Testbed Verification

| Check | Result | Evidence |
|---|---|---|
| Docker Engine accessible (`desktop-linux`) | **PASS** | `docker context show` = `desktop-linux`, `docker info` exit code `0`. |
| All 4 Stage 9 services healthy | **PASS** | `api-gateway` (`ad55d544aa2e`, `healthy`), `postgres-db` (`b7ed8074b6ab`, `healthy`), `prometheus` (`f3b525b85454`, `running`), `worker-service` (`ef9d578b52ec`, `healthy`); `check_containers_healthy()` = `(True, "all_healthy")`. |
| Single worker replica | **PASS** | `1` replica (`ef9d578b52ec51366d381257d63c95d03a5efbd3ed9970c5bee454f2c6dbf2f5`). |
| Worker CPU & memory limits | **PASS** | `cpu_limit: 0.5`, `mem_limit_mb: 256.0`, `limit_mismatch: false`. |
| No unexpected restarts or OOM events | **PASS** | `ooms: 0`, `restarts: 0`. |

---

## 2. Endpoint Verification

| Check | Result | Evidence |
|---|---|---|
| `http://127.0.0.1:8090/work` | **PASS** | Returned `HTTP 200`. |
| `http://127.0.0.1:9090/api/v1/targets` | **PASS** | `api-gateway: up`, `worker-service: up`. |

---

## 3. Readiness, Host Memory, Plan & Output Safety

| Check | Required | Observed | Result |
|---|---|---|---|
| Stage 9B readiness gate | `stage9b_GO_verified` | `(True, "stage9b_GO_verified")` | **PASS** |
| Host available memory | `>= 1024.0 MB` | `16592.14 MB` (`host_mem_ok=True`) | **PASS** |
| Planned runs | `17` | `17` (`build_stage9c_pilot_plan()`) | **PASS** |
| Treatment categories | All 4 | `combined_cpu_replica`, `cpu_limit_adjustment`, `memory_limit_adjustment`, `replica_scaling` | **PASS** |
| Concurrency / think time / step interval | `1` / `0.04` / `3.0` | `1` / `0.04` / `3.0` | **PASS** |
| CPU telemetry column / Docker timeout | `cpu_quota_util_interval_pct` / `30.0` | `cpu_quota_util_interval_pct` / `30.0` | **PASS** |
| Output safety (`data/interventions/stage9c_pilot_v1/`) | Safe & non-existent | `pilot_dir_exists=False`; `assert_output_root_safe()` passed | **PASS** |
| Cleanup, rollback & telemetry safeguards | Enabled | Verified in `validation/stage9c_runner.py` (halts on readiness/host-memory/reset/rollback failures; invalidates timeouts, OOMs, restarts, unhealthy services, limit mismatches, and NaN/corrupt telemetry) | **PASS** |

---

## Conclusion

**PREFLIGHT PASSED — AWAITING EXECUTION AUTHORIZATION**
