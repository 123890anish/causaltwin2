# CausalTwin AI — Stage 9C Follow-Up Implementation Report

**Date:** 2026-12-04  
**Final Status:** **FOLLOW-UP IMPLEMENTATION COMPLETE — AWAITING SAFETY REVIEW**

---

## 1. Files Changed / Created

- Modified: `validation/stage9_runner.py` (`run_warmup_stability_gate()`, `collect_telemetry_window()`, `_collect_counters_concurrent()`)
- Modified: `validation/stage9c_runner.py` (`FOLLOWUP_V1_OUTPUT_ROOT`, `CALIBRATION_ALLOC_SEQUENCE_MB`, `MEMORY_CALIBRATION_STOP_THRESHOLDS`, `build_stage9c_followup_specs()`, `build_stage9c_followup_plan()`, `build_memory_calibration_plan()`, `run_stage9c_campaign()` warm-up budget)
- Created: `tests/evaluation/test_stage9c_followup_corrections.py`

---

## 2. Implemented Corrections & Verified Details

| Requirement | Verified Status | Details |
|---|---|---|
| Warm-up timing budget | **VERIFIED** | `initial_warmup_s=15`, `max_warmup_s=150`; `attempt_history` records attempt number, elapsed time, and reasons; timeout never falsely declares stability. |
| Stability thresholds | **VERIFIED** | `WARMUP_STABILITY_THRESHOLDS` preserved unchanged (`p50_slope<=25.0`, `p90_slope<=40.0`, `cpu_quota_slope<=5.0`, `rps_slope<=1.0`, `p50_rel<=0.15`, `p90_rel<=0.20`, `cpu_diff<=10.0`, `rps_rel<=0.15`). |
| Concurrent multi-replica collection | **VERIFIED** | `collect_telemetry_window()` deduplicates `cids` (`dict.fromkeys`), runs `_collect_docker_stats`, `_prom_instant`, and per-container `_read_container_cpu_counters` concurrently via `ThreadPoolExecutor` (`timeout=30.0s`), preserves actual UTC timestamps and interval CPU math, and fails closed (`NaN` + `missing_samples`) on timeouts or missing containers. |
| 11-run follow-up plan | **VERIFIED** | `build_stage9c_followup_plan()` generates 11 unique runs (`1` baseline + `2` CPU + `2` combined + `1` replica pairs) targeting `data/interventions/stage9c_followup_v1/` (`followup_dir_exists=False`). |
| Memory calibration safeguards | **VERIFIED** | `build_memory_calibration_plan()` defines `[12, 18, 24, 28] MB` (`worker_max_alloc_mb=32`, transient request-local allocation, stop at `mem_mb >= 86.0`, `error_pct > 0`, `ooms > 0`, `restarts > 0`). Not executed. |

---

## 3. Exact Offline Test Execution Results (`task-2564`)

**Command:**  
`.\.venv\Scripts\python.exe -m pytest tests/evaluation/test_stage9c_followup_corrections.py tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py tests/evaluation/test_stage10_validation.py tests/evaluation/test_chronos2_verification_gate.py -v`

- **Total tests collected:** `87`
- **Passed:** `87`
- **Failed:** `0`
- **Skipped:** `0`
- **Execution duration:** `25.71s`

---

## 4. Data Preservation & Restrictions Confirmation

- `data/interventions/stage9c_pilot_v1/`: **Untouched** (all 4 manifest SHA-256 hashes verified matching).
- Historical Stage 9 & Stage 9B datasets (`stage9`, `stage9b_exploratory`, `stage9b_exploratory_interval`, `stage9b_exploratory_interval_r2`): **All present and untouched**.
- `docker/stage9-testbed/services/worker_service.py`: **Unchanged** (`alloc_mb = min(max(int(params.get("alloc_mb", ["0"])[0]), 0), 32)`).
- **No live Docker experiments, memory calibration runs, dataset generation, or model training occurred.**

---

## 5. Remaining Limitations

- Follow-up experiments (`stage9c_followup_v1`) and memory calibration (`12 -> 18 -> 24 -> 28 MB`) are not yet authorized or executed.
- Even after completing the 11-run follow-up, `n = 2` pairs per category (`df = 1`) remains exploratory only and ineligible for model training without separate validation and approval.

**FINAL STATUS: FOLLOW-UP IMPLEMENTATION COMPLETE — AWAITING SAFETY REVIEW**
