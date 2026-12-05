# Stage 9C — Final Pilot Integration Review (`stage9c_pilot_v1`)

**Review Date:** `2026-12-04T12:19:00+05:30`  
**Mode:** Read-only inspection (no code changes, no Docker experiments, no dataset generation, no model training).  
**Scope:** [stage9c_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9c_runner.py), [stage9_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9_runner.py), [api_gateway.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/docker/stage9-testbed/services/api_gateway.py), [worker_service.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/docker/stage9-testbed/services/worker_service.py), [test_stage9c_intervention_pipeline.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_stage9c_intervention_pipeline.py), `chronous/train.py`, `NNR/train.py`, and `data/interventions/`.

---

## 1. Pilot Execution Correctness — **PASS**
- `build_stage9c_pilot_specs` (`stage9c_runner.py:287–300`) and `build_stage9c_pilot_plan` (`stage9c_runner.py:303–334`) generate `1` `baseline_observation` + `8` matched pairs (`2` pairs × `4` treatment categories: `replica_scaling`, `cpu_limit_adjustment`, `memory_limit_adjustment`, `combined_cpu_replica`) = **`17` runs**.
- Every run enforces `concurrency = 1` (`> 1` raises `ValueError`), `think_time_s = 0.04`, `step_interval_s = 3.0`, and `cpu_col = "cpu_quota_util_interval_pct"`.
- `run_stage9c_campaign(..., pilot_mode=True)` (`stage9c_runner.py:700–704`) validates `concurrency == 1` and executes `build_stage9c_pilot_plan` directly, preserving randomized order and unique `experiment_id`/`pair_id`.
- **Evidence:** `test_pilot_config_rejects_concurrency_gt_1`, `test_pilot_plan_has_17_runs_all_4_categories_and_matched_controls`.

---

## 2. Training-Data Protection — **PASS (Gate & Metadata) / NOT VERIFIED (No Stage 9C Trainer Exists)**
- **Gate & Export Preservation (`PASS`):** `build_stage9c_dataset` (`stage9c_runner.py:623–669`) writes `evidence_status = "exploratory_pilot"`, `training_eligible = False`, and `training_restriction = "Insufficient independent intervention evidence for model training"` into `experiment_manifest.json` and all 4 Parquet/CSV tables. `validate_dataset_for_training` (`stage9c_runner.py:597–611`) fails closed on `exploratory_pilot` or `training_eligible != True`.
- **Existing Trainers (`NOT VERIFIED` for future Stage 9C trainer):** Repository search found `chronous/train.py` and `NNR/train.py` (Stage 6–8 forecasting/NNR scripts), neither of which loads `data/interventions/stage9c*`. No Stage 9C intervention-model training entry point exists yet; any future trainer must call `validate_dataset_for_training()` before loading data.
- **Evidence:** `test_pilot_dataset_marked_training_ineligible_and_rejected_for_training`.

---

## 3. Output Protection — **PASS**
- `assert_output_root_safe` (`stage9c_runner.py:576–594`) is called at `run_stage9c_campaign` (`line 699`) before any directory creation/raw telemetry write and at `build_stage9c_dataset` (`line 624`, `check_raw=False`).
- Protects historical `data/interventions/stage9*` and `stage9b_exploratory*` prefixes (`ValueError`) and existing `experiment_manifest.json` / raw `.csv` files (`FileExistsError`), halting execution before overwriting.
- `data/interventions/` currently contains only `stage9`, `stage9b_exploratory`, `stage9b_exploratory_interval`, and `stage9b_exploratory_interval_r2` (`stage9c_pilot_v1` does not exist).
- **Evidence:** `test_historical_and_existing_outputs_protected_from_overwrite`.

---

## 4. Memory Intervention Validity — **PASS (Wiring & Units) / NOT VERIFIED (Live Effect at `concurrency=1`)**
- **Wiring & Units (`PASS`):** `pilot_mem_01`/`pilot_mem_02` configure `init_mem_mb = 96`, `target_mem_mb = 256`, `query = "?alloc_mb=6"` (`stage9c_runner.py:295–296`). `api_gateway.py:35–37` forwards `?alloc_mb=6` to `worker_service.py:53–58`, which allocates and touches a `6 MB` `bytearray` per request. `mem_mb` and `mem_limit_mb` are recorded consistently in MB (`_collect_docker_stats`), alongside `oom_events`, `restart_count`, and `error_rate_pct`.
- **Live Effect at `concurrency=1` (`NOT VERIFIED`):** Prior live memory-pressure verification ran at `concurrency=10` (`mean=63.61 MB`, `max=78.40 MB`). At `concurrency=1`, transient `alloc_mb=6` adds `~6 MB` per active request (~`26 MB` RSS vs `96 MB` limit), so measurable pressure at `concurrency=1` cannot be claimed without live pilot evidence.

---

## 5. Final Regression Verification — **PASS**
- **Command:** `uv run --no-sync pytest tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py -v`
- **Result:** **`57 passed, 0 failed, 0 skipped`** in `22.29 s` (`task-2229`).

---

## 6. Final Recommendation: **`READY FOR PILOT AUTHORIZATION`**
The `stage9c_pilot_v1` implementation passes all offline integration, output-protection, combined-effect separation, and training-ineligibility checks (`57 passed in 22.29 s`). Live pilot authorization will allow empirically measuring the 17-run `concurrency=1` behavior (including `?alloc_mb=6` memory pressure), while keeping `training_eligible=false` enforced.
