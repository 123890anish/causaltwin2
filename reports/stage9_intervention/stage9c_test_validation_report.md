# Stage 9C — Automated Test Validation Report

- **Command executed:** `uv run --no-sync pytest tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9_intervention_dataset.py -v`
- **Summary:** **`43 passed, 0 failed, 0 skipped`** in `13.26 s` (`22` Stage 9C tests + `21` Stage 9/9B tests).

| Test Suite / Function | Expected | Actual | Result |
| --- | --- | --- | --- |
| `test_stage9c_blocks_historical_continuous_nogo_report` | Raises `Stage9BReadinessError` on historical report | Blocked (`stage9b_status_is_NO_GO`) | **PASS** |
| `test_stage9c_accepts_verified_stage9b_final_go_report` | Accepts `stage9b_warmup_validation.md` | `ready=True, stage9b_GO_verified` | **PASS** |
| `test_stage9c_gate_is_cwd_independent` | Resolves `DEFAULT_STAGE9B_REPORT` from any CWD | `ready=True` after `chdir(tmp_path)` | **PASS** |
| `test_stage9c_blocks_missing_incomplete_and_ambiguous_decisions` | Rejects missing, incomplete, casual prose `GO`, ambiguous, malformed | All 5 cases rejected | **PASS** |
| `test_stage9c_permits_explicit_verified_go` | Returns `(True, stage9b_GO_verified)` | Explicit GO permitted | **PASS** |
| `test_experiment_configuration_validation` (10 cases) | Valid configs pass, unsafe/invalid fail | All 10 cases matched | **PASS** |
| `test_randomization_and_seed_reproducibility` | Deterministic seed, matched pairs, unique IDs | Verified exact equality | **PASS** |
| `test_continuous_workload_cleanup_on_exception` | Worker threads stop on exception | `is_running() == False` | **PASS** |
| `test_raw_telemetry_rejects_duplicates_and_nans` | Duplicate timestamps & NaNs rejected | Rejected with reasons | **PASS** |
| `test_intervention_failure_and_mismatch_detection` | Failed/mismatched intervention flagged | `ok=False`, `mismatch=True` | **PASS** |
| `test_oom_and_host_memory_safety` | OOM & restarts parsed, host RAM checked | `ooms=1, restarts=2` | **PASS** |
| `test_paired_did_calculation_and_invalid_exclusion` | DiD computed, invalid pairs excluded | `did_p50=-220.0, did_rps=6.5` | **PASS** |
| `test_dataset_manifest_hashes_and_leakage_free_splits` | SHA-256 manifest, disjoint splits, paired | 4 hashes, pairs intact | **PASS** |
| Stage 9 / 9B suite (`21` tests in `test_stage9_intervention_dataset.py`) | All dataset, pacing, interval-CPU & boundary checks pass | `21 / 21` passed | **PASS** |
