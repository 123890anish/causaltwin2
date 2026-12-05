# Stage 9C — Second Pre-Pilot Read-Only Safety Audit

**Audit Date:** `2026-12-03T23:29:00+05:30`  
**Scope Inspected:** [stage9c_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9c_runner.py), [stage9_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9_runner.py), [test_stage9c_intervention_pipeline.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9c_intervention_pipeline.py), [test_stage9_intervention_dataset.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9_intervention_dataset.py).

---

## 1. Reset and Rollback Correctness — **PASS**
- **Baseline replica, CPU, and memory restoration:** `reset_testbed()` (`stage9_runner.py:663–697`) scales `worker-service=1`, applies `--cpus=0.5 --memory=256m --memory-swap=256m`, refreshes `cids`, verifies `len(cids) == 1`, `cpu_limit == 0.5`, `mem_limit_mb == 256.0`, `limit_mismatch == False`, and `check_containers_healthy(cids)`. This restores both `combined_cpu_replica` and `memory_limit_adjustment` back to baseline.
- **Rollback failure visibility & campaign halt:** In `run_stage9c_campaign` (`stage9c_runner.py:605–618, 709–753, 828–829`), pre-experiment reset failure records `invalid_reset_failed` and `break`s immediately. Post-experiment `finally: rollback_ok, rollback_msg = reset_testbed(...)` overwrites `experiment_validity` to `invalid_rollback_failed` if `not rollback_ok` and `break`s so no subsequent experiment runs after failed cleanup.
- **Evidence:** `test_reset_testbed_command_failure_and_timeout`, `test_reset_testbed_post_reset_verification_failure`, `test_campaign_stops_on_reset_or_rollback_failure_and_inspects_before_reset`.

---

## 2. Timeout Coverage — **FAIL (1 Remaining Gap)**
- **Covered (`PASS`):** All 6 `subprocess.run` calls in `stage9c_runner.py` (`lines 297, 343, 354, 383, 397, 625`) and `reset_testbed` (`stage9_runner.py:665, 677`), `_get_worker_container_ids` (`stage9_runner.py:52`), and `check_containers_healthy` (`stage9_runner.py:72`) pass `timeout=timeout_s` and catch `subprocess.TimeoutExpired`.
- **Gap Found (`FAIL`):** `_collect_docker_stats` (`stage9_runner.py:170, 198`), which is called by `stage9c_runner.py` (`lines 334, 366, 390, 404, 667`) and `collect_telemetry_window`, calls `subprocess.run` for `docker stats --no-stream` and `docker inspect` **without `timeout=`** and without catching `subprocess.TimeoutExpired`.
  *(Legacy Stage 9A `apply_intervention` at `stage9_runner.py:712, 727, 735, 748` also lacks `timeout=`, though Stage 9C does not call it.)*

---

## 3. Intervention Failure Paths — **PASS**
- **No post-intervention workload on failure:** When `apply_stage9c_intervention` returns `iv_ok=False`, `collect_telemetry_window` for `post_intervention` is skipped (`stage9c_runner.py:694`).
- **Pre-reset inspection & fail-closed diagnostics:** `post_cids = _get_worker_container_ids()`, `inspect_oom_and_restarts(post_cids)`, and `check_containers_healthy(post_cids)` run (`stage9c_runner.py:692–707`) **before** `finally: reset_testbed()` destroys scaled replicas.
- **Inspection failures treated as failures:** `inspect_oom_and_restarts` returns `(-1, -1)` on non-zero exit or timeout (`stage9c_runner.py:304–307`), invalidating the run (`invalid_oom_inspect_failed`); `check_containers_healthy` rejects unhealthy/non-running containers (`invalid_unhealthy_service`); unexpected restarts invalidate (`invalid_unexpected_restart`).
- **Evidence:** `test_check_containers_healthy_detects_unhealthy`, `test_apply_intervention_docker_timeout_handled`, `test_campaign_stops_on_reset_or_rollback_failure_and_inspects_before_reset`.

---

## 4. Configuration Correctness — **PASS**
- **Stage 9B `r2` settings:** `VALIDATED_STAGE9B_THINK_TIME_S = 0.04`, `VALIDATED_STAGE9B_STEP_INTERVAL_S = 3.0`, `VALIDATED_STAGE9B_CPU_COL = "cpu_quota_util_interval_pct"` (`stage9c_runner.py:32–34`) match the approved Stage 9B `r2` baseline.
- **Pre-workload validation:** `run_stage9c_campaign` (`stage9c_runner.py:559–566`) raises `ValueError` on invalid `think_time_s`, `step_interval_s`, `cpu_col`, or `docker_timeout_s` with no silent fallback.
- **Bounded limits & durations:** `validate_experiment_config` bounds replicas/CPUs/memory/concurrency; `max_warmup_s=24` and `post_intervention` `duration_seconds=8` are bounded.
- **Evidence:** `test_campaign_forwards_stage9b_pacing_and_interval_cpu_settings`.

---

## 5. Host-Memory Safety — **PASS**
- `check_host_memory_safety` (`stage9c_runner.py:276–286`) fails closed (`(False, -1.0)`) on exceptions, `NaN`, `Inf`, or negative readings. Because `min_available_mb = 1024.0 > 0`, sentinel `-1.0` cannot pass.
- Failure at `stage9c_runner.py:586` records `invalid_host_memory_unsafe` and `break`s before any Docker intervention or workload execution.
- **Evidence:** `test_host_memory_safety_fails_closed_on_exception_and_missing`.

---

## 6. Test Quality & Regression Execution — **PASS**
- **Command:** `uv run --no-sync pytest tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py -v`
- **Result:** **`50 passed, 0 failed, 0 skipped`** in `12.65 s` (`task-2085`).
- **Assertion quality:** Tests verify actual campaign termination (`manifest["total_experiments"] == 1`), strict call ordering (`events.index("oom:c1,c2") < events.index("reset_2")`), absence of post-intervention workload (`assert post_called is False`), and exact parameter forwarding (`0.04`, `3.0`, `"cpu_quota_util_interval_pct"`).

---

## 7. Required Fix & Final Conclusion
- **Required Fix:** Add `timeout=DEFAULT_DOCKER_TIMEOUT_S` and `subprocess.TimeoutExpired` handling to `_collect_docker_stats` (`stage9_runner.py:170, 198`) and add an offline unit test for `_collect_docker_stats` timeout handling.
- **Final Conclusion:** **`NOT READY`** (until `_collect_docker_stats` timeout coverage is closed; live experiments and model training remain paused).
