# CausalTwin AI — Stage 9C Follow-Up Safety Fixes Report

**Date:** 2026-12-04  
**Reference Audit:** `reports/stage9_intervention/stage9c_followup_safety_audit.md`  
**Final Status:** **FOLLOW-UP SAFETY FIXES COMPLETE — AWAITING FINAL REVIEW**

---

## 1. Files Changed

- `validation/stage9_runner.py`
- `validation/stage9c_runner.py`
- `tests/evaluation/test_stage9c_followup_corrections.py`

---

## 2. Fix 1 — Eliminate Indefinitely Blocking Docker Telemetry Operations

- **Killable Child-Process Isolation (`_read_container_cpu_counters`):** On Windows (`os.name == "nt"`), reading `\\.\pipe\dockerDesktopLinuxEngine` is isolated inside a child process via `subprocess.run([sys.executable, "-c", _WIN_PIPE_COUNTER_SCRIPT, cid], timeout=bounded_timeout)`. On `subprocess.TimeoutExpired`, `subprocess.run` forcefully kills and reaps the child process and returns `None`. On POSIX, `sock.settimeout(bounded_timeout)` bounds the Unix socket.
- **Shared Monotonic Step Deadline (`_mono_now()`, `_collect_counters_concurrent()`, `collect_telemetry_window()`):** A single `deadline = _mono_now() + docker_timeout_s` governs the entire collection step. `_get_worker_container_ids`, `_collect_docker_stats`, `_prom_instant`, and `_read_container_cpu_counters` each receive `remaining = max(0.05, deadline - _mono_now())`, and `fut.result(timeout=max(0.01, deadline - _mono_now()))` enforces the shared budget.
- **Non-Blocking Executor Cleanup:** Replaced `with ThreadPoolExecutor(...) as pool:` (`wait=True`) with `try / finally: pool.shutdown(wait=False, cancel_futures=True)` around independently bounded I/O operations.
- **Fail-Closed Accounting:** Timeouts/errors record `docker_collection_timeout:*`, `NaN` metrics, and increment `missing_samples` without fabricating zeros.

---

## 3. Fix 2 — Wire Follow-Up Mode into `run_stage9c_campaign()`

- Added `followup_mode: bool = False` to `run_stage9c_campaign()` (`validation/stage9c_runner.py`).
- Enforced mutual exclusivity: `pilot_mode and followup_mode` raises `ValueError`.
- When `followup_mode=True`:
  - Defaults `output_root` to `data/interventions/stage9c_followup_v1/` and rejects `PILOT_V1_OUTPUT_ROOT` (`stage9c_pilot_v1`).
  - Validates `concurrency == 1` and executes the 11-run plan from `build_stage9c_followup_plan()`.
  - Runs `assert_output_root_safe()` before creating any output.
  - Persists `campaign_profile="stage9c_followup_v1"`, `evidence_status="exploratory_pilot"`, `training_eligible=False`, and `training_restriction="Insufficient independent intervention evidence for model training"` in `experiment_manifest.json` and Parquet/CSV exports.
  - Preserves `combined_cpu_replica` as `effect_scope="combined_intervention"`.
- `build_memory_calibration_plan()` remains separate and is never executed automatically.

---

## 4. Offline Verification Results (`task-2643`)

**Command:**  
`.\.venv\Scripts\python.exe -m pytest tests/evaluation/test_stage9c_followup_corrections.py tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py tests/evaluation/test_stage10_validation.py tests/evaluation/test_chronos2_verification_gate.py -v`

- **Total tests collected:** `90`
- **Passed:** `90`
- **Failed:** `0`
- **Skipped:** `0`
- **Execution duration:** `21.55s`

---

## 5. Data Preservation & Remaining Limitations

- `data/interventions/stage9c_pilot_v1/`, historical Stage 9/9B datasets, existing Stage 10 reports, and `worker_service.py` allocation limits remain untouched.
- No live Docker experiments, memory calibration, or model training occurred.
- Re-verification by the safety review is required before authorizing `stage9c_followup_v1` preflight.

**FINAL STATUS: FOLLOW-UP SAFETY FIXES COMPLETE — AWAITING FINAL REVIEW**
