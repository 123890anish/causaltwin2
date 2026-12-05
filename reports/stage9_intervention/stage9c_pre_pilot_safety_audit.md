# Stage 9C — Pre-Pilot Read-Only Safety Audit

**Audit Date:** `2026-12-03T23:20:00+05:30`  
**Scope Inspected:** [stage9c_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9c_runner.py), [stage9_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9_runner.py), [test_stage9c_intervention_pipeline.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9c_intervention_pipeline.py), [test_stage9_intervention_dataset.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9_intervention_dataset.py), and `reports/stage9_intervention/`.

---

## 1. Requirement-by-Requirement Audit

### 1. Readiness Gate — **PASS**
- `DEFAULT_STAGE9B_REPORT` (`stage9c_runner.py:85`) is anchored to `PROJECT_ROOT / "reports" / "stage9_intervention" / "stage9b_warmup_validation.md"` (CWD-independent).
- `check_stage9b_readiness_gate` (`stage9c_runner.py:108–150`) fails closed on missing files, missing required markers (`ContinuousWorkloadGenerator`, `Prometheus`, `Warm-Up`, `Automated`, `Decision`), historical `NO-GO` reports, casual prose `"GO"`, ambiguous (`GO` + `NO-GO`), and malformed decisions, accepting only an unambiguous final `GO` line.
- `run_stage9c_campaign` (`stage9c_runner.py:511–513`) calls `check_stage9b_readiness_gate` unconditionally with no bypass flag.

### 2. Intervention Safety — **FAIL**
- **Pre-intervention parameter validation (`PASS`):** `validate_experiment_config` (`stage9c_runner.py:153–204`) enforces allowlisted types and bounded ranges (`replicas` `[1,8]`, `cpus` `[0.1,4.0]`, `mem_mb` `[64,2048]`, `alloc_mb` `[1,32]`, `concurrency` `[1,64]`).
- **Rollback / reset verification (`FAIL`):** `reset_testbed()` (`stage9_runner.py:490–503`) uses `check=False` and returns `None` without verifying `returncode == 0`, `replica_count == 1`, `cpu_limit == 0.5`, `mem_limit_mb == 256.0`, or container health. `run_stage9c_campaign` (`stage9c_runner.py:550, 602`) calls `reset_testbed()` without checking whether reset succeeded or stopping on reset failure.
- **Partial failure & OOM inspection ordering (`FAIL`):** `run_stage9c_campaign` (`stage9c_runner.py:600–609`) runs `reset_testbed()` in `finally:` **before** calling `inspect_oom_and_restarts(cids)` on pre-scale `cids`, so scaled replicas (`worker-service-2`) are destroyed before their OOM/restart state is inspected.

### 3. Timeout and Failure Handling — **FAIL**
- **Docker subprocess timeouts (`FAIL`):** `apply_stage9c_intervention` (`stage9c_runner.py:321, 330, 353, 361`), `inspect_oom_and_restarts` (`stage9c_runner.py:285`), and `reset_testbed` (`stage9_runner.py:492, 499`) call `subprocess.run(...)` without `timeout=`, risking indefinite hangs if Docker stalls.
- **Workload-generator termination (`PASS`):** `ContinuousWorkloadGenerator` (`stage9_runner.py:190–255`) uses context manager `__exit__` -> `stop(timeout_s=6.0)` with `threading.Event` and `join()`, verified under normal exit and exceptions.
- **Service health & failed-intervention handling (`FAIL`):** Neither `reset_testbed` nor `apply_stage9c_intervention` verifies Docker `Health.Status == "healthy"`. If `apply_stage9c_intervention` returns `iv_ok=False`, `run_stage9c_campaign` (`stage9c_runner.py:593–599`) still executes the `post_intervention` load window before marking `invalid_intervention_failed`.

### 4. Experiment Isolation — **PASS**
- `build_randomized_experiment_plan` (`stage9c_runner.py:207–267`) shuffles scenario order and within-pair `["treatment", "control"]` assignment with deterministic `seed`, enforces unique `pair_id` and `experiment_id`, and keeps `no_action_control` parameters `{}` with identical `concurrency` and `query`.
- Outputs write to versioned `data/interventions/stage9c/` (`stage9c_runner.py:465, 506`), keeping original Stage 9 (`data/interventions/stage9/`) and Stage 9B (`stage9b_exploratory*`) datasets untouched.

### 5. Resource Protection — **FAIL**
- **Validated Stage 9B workload settings not wired into `run_stage9c_campaign` (`FAIL`):** `run_stage9c_campaign` (`stage9c_runner.py:563–599`) instantiates `ContinuousWorkloadGenerator(concurrency=conc, query=query)` without `think_time_s`, calls `run_warmup_stability_gate` without `step_interval_s=3.0` or `cpu_col="cpu_quota_util_interval_pct"`, and collects `post_df` with default `step_interval_s=1.0`.
- **Host memory safety (`PASS` with minor caveat):** `check_host_memory_safety` (`stage9c_runner.py:270–278`) enforces `min_available_mb=1024.0` via `psutil`, though its `except Exception:` returns `(True, -1.0)` (fail-open if `psutil` were unavailable).
- **Exception cleanup (`PASS`):** `try ... finally: reset_testbed()` and `with ContinuousWorkloadGenerator(...)` ensure cleanup runs on exceptions.

### 6. Automated Offline Tests — **PASS (with identified missing safety tests)**
- Executed `uv run --no-sync pytest tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py -v`: **`43 passed, 0 failed, 0 skipped`** (`task-2036`).
- **Missing safety tests identified:**
  1. `reset_testbed()` failure / post-reset verification stopping `run_stage9c_campaign`.
  2. Docker `subprocess.TimeoutExpired` handling in `apply_stage9c_intervention` / `reset_testbed`.
  3. OOM/restart inspection covering all scaled replicas *before* `reset_testbed()`.
  4. Forwarding `think_time_s`, `step_interval_s=3.0`, and `cpu_quota_util_interval_pct` in `run_stage9c_campaign`.

---

## 2. Required Fixes Before Pilot Authorization
1. Wire `think_time_s`, `step_interval_s=3.0`, and `cpu_col="cpu_quota_util_interval_pct"` through `run_warmup_stability_gate` and `run_stage9c_campaign`.
2. Make `reset_testbed()` return `(ok, reason)` verifying `returncode == 0`, `replica_count == 1`, `cpu_limit == 0.5`, `mem_limit_mb == 256.0`, and `Health.Status == "healthy"`, and abort `run_stage9c_campaign` explicitly if reset fails.
3. Add explicit `timeout=` arguments to all `subprocess.run` Docker/Compose calls and handle `subprocess.TimeoutExpired`.
4. Call `inspect_oom_and_restarts(_get_worker_container_ids())` **before** `reset_testbed()` in `run_stage9c_campaign`, and skip `post_intervention` load if `iv_ok is False`.
5. Add automated offline tests for all 4 fixes above.

---

## 4. Follow-Up Timeout Hardening Applied (`2026-12-03T23:37:00+05:30`)
- **`_collect_docker_stats` (`stage9_runner.py`):** Added `timeout=timeout_s` (`DEFAULT_DOCKER_TIMEOUT_S = 30.0`) and explicit `subprocess.TimeoutExpired` / non-zero exit handling to both `docker stats` and `docker inspect`. On timeout or failure, returns `NaN` metrics and `stats_error` (never fabricating `0.0`), which `collect_telemetry_window` logs in `collection_errors` and `validate_raw_telemetry` / `run_stage9c_campaign` reject (`invalid_telemetry` / `invalid_init_failed` / `invalid_reset_failed`) with cleanup and campaign halt on rollback failure.
- **Regression tests added (`test_stage9c_intervention_pipeline.py`):**
  - `test_collect_docker_stats_handles_stats_and_inspect_timeouts`
  - `test_telemetry_timeout_invalidates_campaign_and_triggers_cleanup`
- **Verification:** `uv run --no-sync pytest tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py -v` — **`52 passed, 0 failed, 0 skipped`** (`task-2145`).
- **Remaining limitation:** Offline tests use mocked Docker/subprocess calls; live Stage 9C pilot execution remains paused awaiting explicit authorization.

