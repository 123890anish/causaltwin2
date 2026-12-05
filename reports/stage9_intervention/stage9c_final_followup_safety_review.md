# CausalTwin AI — Final Stage 9C Follow-Up Safety Review

**Date:** 2026-12-04  
**Reference Fixes Report:** `reports/stage9_intervention/stage9c_followup_safety_fixes_report.md`  
**Mode:** Independent read-only final safety review  
**Final Recommendation:** **READY FOR FOLLOW-UP PREFLIGHT**

---

## 1. Bounded Docker I/O (`_read_container_cpu_counters`)

| Requirement | Status | Code Reference & Evidence |
|---|---|---|
| Windows named-pipe reads execute in a killable child process | **PASS** | `validation/stage9_runner.py:128-139` (`subprocess.run([sys.executable, "-c", _WIN_PIPE_COUNTER_SCRIPT, cid], ..., timeout=bounded_timeout)`). |
| Finite timeout terminates & reaps hung child process | **PASS** | `subprocess.run` kills and reaps child on `subprocess.TimeoutExpired`; verified by `test_11_genuine_blocked_child_process_terminated_within_deadline` (returns `None` in `< 1.5s` on a `10s`-sleeping child). |
| POSIX socket operations use bounded timeout | **PASS** | `validation/stage9_runner.py:145` (`sock.settimeout(bounded_timeout)`). |
| Incomplete or timed-out output cannot be parsed as valid | **PASS** | `validation/stage9_runner.py:137-139, 166-167` (`returncode != 0` or empty stdout or `TimeoutExpired` returns `None`). |

---

## 2. Shared Collection Deadline (`_collect_counters_concurrent`, `collect_telemetry_window`)

| Requirement | Status | Code Reference & Evidence |
|---|---|---|
| Single monotonic deadline governs entire step | **PASS** | `validation/stage9_runner.py:506, 550` (`deadline = _mono_now() + max(0.05, float(timeout_s))`). |
| Every operation receives only remaining time | **PASS** | `validation/stage9_runner.py:514, 518, 551, 554-583` (`deadline - _mono_now()`). |
| Non-blocking executor cleanup with independently bounded workers | **PASS** | `validation/stage9_runner.py:524, 587` (`pool.shutdown(wait=False, cancel_futures=True)` paired with bounded `subprocess.run`, socket timeouts, and `urllib` timeouts); verified by `test_12_shared_deadline_bounded_and_no_fabricated_zeros` (`< 1.2s` total when `_prom_instant` hangs `2.0s`). |
| No incomplete telemetry accepted / no fabricated zeros | **PASS** | `validation/stage9_runner.py:563-586` (`NaN` metrics, `stats_error="docker_collection_timeout:*"`, incremented `missing_samples`). |

---

## 3. Follow-Up Campaign Wiring (`run_stage9c_campaign`)

| Requirement | Status | Code Reference & Evidence |
|---|---|---|
| `followup_mode=True` invokes `build_stage9c_followup_plan()` (11 runs) | **PASS** | `validation/stage9c_runner.py:793-797`; verified by `test_13_followup_mode_executes_11_runs_and_enforces_exploratory_metadata`. |
| Output root `data/interventions/stage9c_followup_v1/` & `assert_output_root_safe()` | **PASS** | `validation/stage9c_runner.py:781-787` (defaults to `FOLLOWUP_V1_OUTPUT_ROOT`, blocks `PILOT_V1_OUTPUT_ROOT`). |
| `pilot_mode` and `followup_mode` mutually exclusive | **PASS** | `validation/stage9c_runner.py:765-766` (`ValueError`). |
| Exploratory metadata & `combined_intervention` separation preserved | **PASS** | `validation/stage9c_runner.py:1133-1143` (`campaign_profile="stage9c_followup_v1"`, `evidence_status="exploratory_pilot"`, `training_eligible=False`); rejected by `validate_dataset_for_training()`. |
| Memory calibration not auto-executed | **PASS** | `build_memory_calibration_plan()` is read-only and unreferenced by `run_stage9c_campaign()`. |

---

## 4. Campaign Safety & Recovery

| Requirement | Status | Evidence |
|---|---|---|
| Stage 9B readiness, host-memory check, Docker timeout invalidation, unhealthy/restart abort, workload generator cleanup, rollback-failure halt, no auto-resume, dataset overwrite protection | **PASS** | Verified in `validation/stage9c_runner.py` and `test_stage9c_intervention_pipeline.py` (36 tests passing) + `test_stage9c_followup_corrections.py` (11 tests passing). |

---

## 5. Offline Regression Test Results (`task-2653`)

**Command:**  
`.\.venv\Scripts\python.exe -m pytest tests/evaluation/test_stage9c_followup_corrections.py tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py tests/evaluation/test_stage10_validation.py tests/evaluation/test_chronos2_verification_gate.py -v`

- **Total tests collected:** `90`
- **Passed:** `90`
- **Failed:** `0`
- **Skipped:** `0`
- **Execution duration:** `21.64s`

---

## Remaining Limitations

- Live Docker Engine polling latency under 2 replicas with the new concurrent collector has not yet been measured on the live testbed (awaiting follow-up preflight and authorized execution).
- `stage9c_followup_v1` remains exploratory (`n = 2` pairs/category) and ineligible for model training.

**FINAL RECOMMENDATION: READY FOR FOLLOW-UP PREFLIGHT**
