# CausalTwin AI — Stage 9C Follow-Up Safety Audit

**Date:** 2026-12-04  
**Mode:** Independent read-only safety audit  
**Final Recommendation:** **NOT READY**

---

## 1. Warm-Up Timing Safety

| Requirement | Status | Reference & Evidence |
|---|---|---|
| Initial warm-up = 15s, max budget = 150s | **PASS** | `validation/stage9_runner.py:run_warmup_stability_gate()` (`initial_warmup_s=15`, `max_warmup_s=150`); `validation/stage9c_runner.py:run_stage9c_campaign()`. |
| Existing stability thresholds unchanged | **PASS** | `WARMUP_STABILITY_THRESHOLDS` unmodified. |
| Retry timing accounts for collection overhead & cumulative timeout | **PASS** | `elapsed_s = round(time.perf_counter() - t_start, 2)` checked against `max_warmup_s` after each attempt; `test_01` & `test_03` pass. |
| Maximum timeout never produces false PASS | **PASS** | `if elapsed_s >= max_warmup_s: return False, win2, ...`. |
| Failed attempts preserve diagnostics | **PASS** | `attempt_history`, `reasons`, `metrics`, `warmup_elapsed_s`, and `overhead` returned. |

---

## 2. Concurrent Telemetry Safety

| Requirement | Status | Reference & Evidence |
|---|---|---|
| Container IDs deduplicated | **PASS** | `list(dict.fromkeys(...))` in `collect_telemetry_window()` and `_collect_counters_concurrent()`; verified by `test_04_and_05`. |
| Independent polling executes concurrently | **PASS** | `_collect_docker_stats`, `_prom_instant`, and `_read_container_cpu_counters` submitted to `ThreadPoolExecutor`. |
| Actual timestamps, interval CPU & aggregate/per-replica metrics preserved | **PASS** | Verified in `test_06_and_07_timestamps_preserved_and_interval_cpu_two_replicas`. |
| Missing containers & timeouts fail closed (no zero fabrication) | **PASS** | Timeout/missing sets `NaN`, `stats_error`, `missing_samples`, `collection_errors`; verified by `test_08_and_09`. |
| **ThreadPoolExecutor shutdown behavior on timed-out Future** | **FAIL** | **Critical blocking bug:** `_collect_counters_concurrent()` (`stage9_runner.py:461`) and `collect_telemetry_window()` (`stage9_runner.py:493`) use `with ThreadPoolExecutor(...) as pool:`, which calls `pool.shutdown(wait=True)` on `__exit__`. On Windows, `_read_container_cpu_counters()` (`stage9_runner.py:104-106`) calls `pipe.read()` on `\\.\pipe\dockerDesktopLinuxEngine` with **no pipe timeout**. If `pipe.read()` or `_prom_instant` hangs past `fut.result(timeout=30.0)`, `TimeoutError` is caught, but `pool.__exit__()` will **block indefinitely** waiting for the hung thread. Furthermore, sequential `fut.result(timeout=30.0)` inside `for cid, fut in fut_counters.items()` does not share a single step deadline. |
| Race conditions during scaling (`cids` snapshot) | **PASS** | `cids` is snapshotted once per step after `apply_stage9c_intervention()` completes; `prev_counters` keys missing a newly scaled container safely yield `None` on step 0 without fabricating `0.0`. |

---

## 3. Follow-Up Campaign Safety

| Requirement | Status | Reference & Evidence |
|---|---|---|
| `build_stage9c_followup_specs()` & `build_stage9c_followup_plan()` generate 11 runs (1 baseline + 2 CPU + 2 combined + 1 replica), unique IDs, randomized order, isolated `data/interventions/stage9c_followup_v1/` | **PASS** | Verified in `stage9c_runner.py` and `test_followup_plan_and_memory_calibration_safeguards`. |
| **`run_stage9c_campaign()` follow-up mode wiring** | **FAIL** | `run_stage9c_campaign()` (`stage9c_runner.py:772-778, 1042`) only branches on `pilot_mode: bool = False`. Running `run_stage9c_campaign(build_stage9c_followup_specs(), output_root=FOLLOWUP_V1_OUTPUT_ROOT, pilot_mode=False)` would omit `baseline_followup_01` and incorrectly mark `evidence_status="validated_campaign"`, `training_eligible=True`. A `followup_mode: bool = False` branch (or explicit plan support) is required before execution. |

---

## 4. Memory Calibration Safety

| Requirement | Status | Reference & Evidence |
|---|---|---|
| Sequence `12, 18, 24, 28 MB`, max worker limit `32 MB`, transient vs RSS distinction, stop thresholds (`max_mem_mb=86.0`, `error_pct=0`, `ooms=0`, `restarts=0`), not auto-executed | **PASS** | `build_memory_calibration_plan()` (`stage9c_runner.py`) & `worker_service.py:56-60`. |

---

## 5. Rollback and Recovery

| Requirement | Status | Reference & Evidence |
|---|---|---|
| Failed telemetry invalidates run; failed intervention skips post-window; OOM/restarts inspected before reset; cleanup in `finally:`; rollback failure halts campaign; no auto-resume; existing datasets protected (`assert_output_root_safe()`) | **PASS** | Verified in `stage9c_runner.py:853-968` and `test_stage9c_intervention_pipeline.py` (`test_10_campaign_terminates_on_unrecoverable_reset_failure`, `test_historical_and_existing_outputs_protected_from_overwrite`). |

---

## 6. Offline Regression Tests

**Command:**  
`.\.venv\Scripts\python.exe -m pytest tests/evaluation/test_stage9c_followup_corrections.py tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py tests/evaluation/test_stage10_validation.py tests/evaluation/test_chronos2_verification_gate.py -v`

- **Result:** **`87 passed in 21.65s`** (`0 failed`, `0 skipped`).
- **Audit Gap in Tests:** `test_08_and_09` mocked `_collect_docker_stats` to raise `TimeoutError` immediately rather than testing a slow/hung future (`time.sleep` > timeout) inside `ThreadPoolExecutor` to verify non-blocking `shutdown(wait=False, cancel_futures=True)`.

---

## Required Fixes Before Follow-Up Preflight

1. **Non-blocking `ThreadPoolExecutor` shutdown + shared step deadline + bounded pipe read** in `validation/stage9_runner.py`:
   - Replace `with ThreadPoolExecutor(...) as pool:` in `_collect_counters_concurrent()` and `collect_telemetry_window()` with `pool = ThreadPoolExecutor(...)` + `try / finally: pool.shutdown(wait=False, cancel_futures=True)` and a shared `deadline = time.monotonic() + timeout_s`.
   - Ensure `_read_container_cpu_counters()` on Windows cannot hang indefinitely on `pipe.read()` (or add a test verifying a hung future returns within `timeout_s + 0.5s`).
2. **Add `followup_mode: bool = False` to `run_stage9c_campaign()`** in `validation/stage9c_runner.py` so `followup_mode=True` executes `build_stage9c_followup_plan()` and enforces `evidence_status="exploratory_pilot"`, `training_eligible=False`, `training_restriction=PILOT_TRAINING_RESTRICTION`.

**FINAL RECOMMENDATION: NOT READY**
