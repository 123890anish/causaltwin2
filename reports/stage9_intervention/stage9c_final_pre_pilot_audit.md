# Stage 9C — Final Pre-Pilot Read-Only Safety Audit

**Audit Date:** `2026-12-03T23:42:30+05:30`  
**Scope Inspected:** [stage9c_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9c_runner.py), [stage9_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9_runner.py), [test_stage9c_intervention_pipeline.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9c_intervention_pipeline.py), [test_stage9_intervention_dataset.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9_intervention_dataset.py).

---

## 1. Docker Timeout Coverage — **PASS**
- **All Stage 9C `subprocess.run` calls bounded:**
  - `stage9c_runner.py`: `inspect_oom_and_restarts` (`line 297`), `apply_stage9c_intervention` (`lines 343, 354, 383, 397`), and `run_stage9c_campaign` initial `docker update` (`line 625`) all specify `timeout=timeout_s` / `timeout=docker_timeout_s` (`30.0 s` default) and catch `subprocess.TimeoutExpired`.
  - `stage9_runner.py` helpers used by Stage 9C: `_get_worker_container_ids` (`line 52`), `check_containers_healthy` (`line 72`), `_collect_docker_stats` (`lines 190, 225`), and `reset_testbed` (`lines 702, 714`) all specify `timeout=timeout_s` and handle `TimeoutExpired` and non-zero return codes.
  - *(Legacy Stage 9A-only `apply_intervention` at `stage9_runner.py:751–789` and `run_controlled_experiments` at `868` are not invoked by Stage 9C.)*
- **Evidence:** `test_collect_docker_stats_handles_stats_and_inspect_timeouts`, `test_apply_intervention_docker_timeout_handled`, `test_reset_testbed_command_failure_and_timeout`.

---

## 2. Invalid Telemetry Rejection — **PASS**
- **Full path traced:** `_collect_docker_stats` (`stage9_runner.py:157–272`) returns `NaN` metrics and `stats_error` on timeout/failure (never `0.0`); `collect_telemetry_window` (`stage9_runner.py:504–510`) records `stats_error` into `collection_errors` and `missing_samples`; `validate_raw_telemetry` (`stage9c_runner.py:415–431`) rejects `NaN`/`Inf`/duplicate/non-monotonic timestamps (`format="ISO8601"`); `run_stage9c_campaign` (`stage9c_runner.py:807–816`) sets `experiment_validity = "invalid_telemetry"` preserving `raw_reasons + err_notes`; `build_stage9c_dataset` (`stage9c_runner.py:471–473`) excludes invalid rows from `intervention_outcomes.parquet`/`.csv` and `paired_effects.parquet`.
- **Evidence:** `test_telemetry_timeout_invalidates_campaign_and_triggers_cleanup`, `test_raw_telemetry_rejects_duplicates_and_nans`, `test_paired_did_calculation_and_invalid_exclusion`.

---

## 3. Cleanup and Rollback — **PASS**
- Every campaign exit path (`normal`, `docker stats`/`inspect` timeout, `init_update` failure, `warmup_timeout`, `intervention_failed`, `unhealthy_service`, `oom_event`, `unexpected_restart`, and `finally:` cleanup) executes `reset_testbed(timeout_s=docker_timeout_s)` (`stage9c_runner.py:605, 646, 667, 710`) and `ContinuousWorkloadGenerator.__exit__` (`stop(timeout_s=6.0)`).
- Any failed `reset_testbed()` (`returncode != 0`, `TimeoutExpired`, replica/limit mismatch, `stats_error`, or unhealthy container) records `invalid_reset_failed` / `invalid_rollback_failed` and executes `break`, halting the campaign (`stage9c_runner.py:618, 729, 751, 829`).
- **Evidence:** `test_campaign_stops_on_reset_or_rollback_failure_and_inspects_before_reset`, `test_reset_testbed_post_reset_verification_failure`, `test_continuous_workload_cleanup_on_exception`.

---

## 4. Intervention and Resource Safeguards — **PASS**
- **Limits & rollback:** `validate_experiment_config` enforces bounded `replicas` `[1,8]`, `cpus` `[0.1,4.0]`, `mem_mb` `[64,2048]`, `alloc_mb` `[1,32]`, `concurrency` `[1,64]`; `reset_testbed()` restores `(1 replica, 0.5 CPU, 256 MB)` and verifies `check_containers_healthy`.
- **Stage 9B `r2` settings:** `VALIDATED_STAGE9B_THINK_TIME_S = 0.04`, `VALIDATED_STAGE9B_STEP_INTERVAL_S = 3.0`, `VALIDATED_STAGE9B_CPU_COL = "cpu_quota_util_interval_pct"` validated pre-workload (`stage9c_runner.py:559–566`).
- **Host memory & isolation:** `check_host_memory_safety` (`stage9c_runner.py:276–286`) fails closed `(False, -1.0)` on exceptions/`NaN`/`Inf`/negative readings; matched pairs share `concurrency`/`query` with randomized order and `{}` control params.

---

## 5. Regression Test Review — **PASS**
- **Command:** `uv run --no-sync pytest tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py -v`
- **Result:** **`52 passed, 0 failed, 0 skipped`** (`task-2156`).
- **Assertion quality:** Tests assert campaign termination (`total_experiments == 1`), pre-reset inspection ordering (`events.index("oom:c1,c2") < events.index("reset_2")`), zero post-intervention workload on failed intervention (`post_called is False`), `NaN` propagation + `invalid_telemetry` exclusion on `docker stats`/`inspect` timeouts, and exact Stage 9B setting forwarding.
- **Remaining untested live behavior:** Real multi-container Docker scaling (`combined_cpu_replica`) and live `?alloc_mb=6` memory-pressure execution are verified only via offline mocks until pilot authorization is granted.

---

## 6. Final Conclusion: **`READY FOR PILOT AUTHORIZATION REVIEW`**
All Stage 9C safety, timeout, invalid-telemetry, cleanup/rollback, and configuration safeguards pass code audit and the 52-test offline regression suite. Live Stage 9C experiments and model training remain paused pending explicit pilot authorization.
