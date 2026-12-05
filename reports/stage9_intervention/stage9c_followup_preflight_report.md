# CausalTwin AI — Stage 9C Follow-Up Live Preflight Report (Post-Recovery)

**Date:** 2026-12-04  
**Campaign:** `stage9c_followup_v1`  
**Mode:** Read-only preflight verification  
**Final Decision:** **FOLLOW-UP PREFLIGHT PASSED — AWAITING EXECUTION AUTHORIZATION**

---

## 1. Docker Environment & Endpoints

| Check | Status | Evidence |
|---|---|---|
| Active Docker context = `desktop-linux` | **PASS** | `docker context show` = `desktop-linux`. |
| Docker Engine accessible | **PASS** | `docker info` exit code `0`. |
| All 4 Compose services healthy | **PASS** | `api-gateway` (`ad55d544aa2e`, `healthy`), `postgres-db` (`b7ed8074b6ab`, `healthy`), `prometheus` (`f3b525b85454`, `running`), `worker-service` (`ef9d578b52ec`, `healthy`); `check_containers_healthy()` = `(True, "all_healthy")`. |
| Single worker replica | **PASS** | `1` replica (`ef9d578b52ec51366d381257d63c95d03a5efbd3ed9970c5bee454f2c6dbf2f5`). |
| Worker CPU = `0.5`, Memory = `256 MB` | **PASS** | `cpu_limit: 0.5`, `mem_limit_mb: 256.0`, `limit_mismatch: false`. |
| `ooms = 0`, `restarts = 0` | **PASS** | `inspect_oom_and_restarts()` returned `(0, 0)`. |
| `http://127.0.0.1:8090/work` returns HTTP 200 | **PASS** | Returned `HTTP 200`. |
| `http://127.0.0.1:9090/api/v1/targets` UP | **PASS** | `api-gateway: up`, `worker-service: up`. |

---

## 2. Readiness & Host Resources

| Check | Status | Evidence |
|---|---|---|
| Stage 9B readiness gate | **PASS** | `(True, "stage9b_GO_verified")`. |
| Host available memory >= 1024 MB | **PASS** | `16859.87 MB` (`host_mem_ok=True`). |
| Host-memory check fails closed on errors | **PASS** | Verified in `validation/stage9c_runner.py` and offline regression suite (`90 passed`). |

---

## 3. Follow-Up Plan (`build_stage9c_followup_plan()`)

| Check | Status | Evidence |
|---|---|---|
| Exactly 11 runs (1 baseline + 2 CPU + 2 combined + 1 replica pairs) | **PASS** | `plan_total_runs=11`, `plan_unique_exp_ids=11`, `plan_unique_pair_ids=6`, treatments=`['baseline_observation', 'combined_cpu_replica', 'cpu_limit_adjustment', 'no_action_control', 'replica_scaling']`. |
| Randomized ordering, matched workloads, `combined_intervention` labeling | **PASS** | Verified in `build_stage9c_followup_plan()` and `run_stage9c_campaign()`. |
| No memory calibration in 11-run plan; `pilot_mode` & `followup_mode` mutually exclusive | **PASS** | `memory_limit_adjustment` excluded; mutual exclusivity enforced in `run_stage9c_campaign()`. |

---

## 4. Safety Configuration

| Check | Status | Evidence |
|---|---|---|
| `initial_warmup_s=15`, `max_warmup_s=150`, unchanged thresholds | **PASS** | Verified via `inspect.signature(run_warmup_stability_gate)` (`15`, `150`). |
| Shared monotonic deadline, bounded Docker I/O (`30.0s`), actual timestamps, interval CPU, rollback/cleanup safeguards | **PASS** | Verified in `validation/stage9_runner.py` & `validation/stage9c_runner.py` (`90 passed` offline suite). |

---

## 5. Data Preservation & Output Protection

| Check | Status | Evidence |
|---|---|---|
| Output root `data/interventions/stage9c_followup_v1/` non-existent & safe | **PASS** | `followup_dir_exists=False`; `assert_output_root_safe(FOLLOWUP_V1_OUTPUT_ROOT)` passed. |
| Original `stage9c_pilot_v1/` manifest SHA-256 hashes match | **PASS** | All 4 hashes verified `True`. |
| Historical Stage 9 / 9B datasets untouched | **PASS** | All 4 protected directories present and untouched. |

---

## 6. Memory Calibration

| Check | Status | Evidence |
|---|---|---|
| Separate calibration plan `12 -> 18 -> 24 -> 28 MB` (not executed) | **PASS** | `build_memory_calibration_plan()` returns `[12, 18, 24, 28]`; unexecuted. |

---

## Conclusion

**FOLLOW-UP PREFLIGHT PASSED — AWAITING EXECUTION AUTHORIZATION**
