# CausalTwin AI — Stage 9C Manifest & Stage 10 Validation Reconciliation

**Date:** 2026-12-04  
**Affected Dataset:** `data/interventions/stage9c_pilot_v1/` (preserved untouched)  
**Final Status:** **STAGE 9C VALIDATION RECONCILED**

---

## 1. Exact Cause of the Discrepancy

- **Historical Manifest (`10 valid`, `7 invalid`, `2` paired effects):** During the original pilot (`task-2490`), `stage9c_runner.validate_raw_telemetry()` only checked emptiness, `phase` presence, timestamp monotonicity/duplicates, and `NaN`/`inf` values. It did **not** check inter-step timestamp gaps, `step_idx` gaps, `missing_samples`, physical bounds, or `limit_mismatch`. Consequently, `exp9c_015_pair_rep_01_treatment` (`replica_scaling`, `1 -> 2` replicas) was marked `valid` despite `post_intervention` step intervals of **`8.87–10.15 seconds`** (caused by sequential 2-replica Docker polling before the concurrent fix), and `pair_rep_01` was included alongside `pair_mem_02` in `paired_effects.parquet`.
- **Stage 10 (`9 passed`, `8 failed`):** `stage10_validator.validate_raw_telemetry_dataframe()` enforced the `8.0 s` (`max(2.5 * 3.0, 3.0 + 5.0)`) sampling-gap threshold and rejected `exp9c_015_pair_rep_01_treatment` with `sampling_time_gap_post_intervention`, even though `missing_samples=0` and `collection_errors` was empty.
- **Paired Analysis Gap:** Previously, `stage10_validator.compute_validated_paired_did()` only checked `outcomes_df["experiment_validity"] == "valid"` and matching window counts, so `pair_rep_01` was still included in Stage 10 paired DiD despite failing Stage 10.1 raw validation.

---

## 2. Correct Run Classification & Pair Eligibility (Unified Rule)

Under the unified validation definition (retaining the `8.0 s` threshold without weakening):
- **Original `stage9c_pilot_v1/`:**
  - `9` runs pass unified raw validation; `8` runs fail (`7` `invalid_warmup_timeout` + `1` `exp9c_015_pair_rep_01_treatment` with `sampling_time_gap_post_intervention`).
  - **Pair Eligibility:** `pair_mem_02` (`memory_limit_adjustment`) is **ELIGIBLE / VALID**; `pair_rep_01` (`replica_scaling`) is **REJECTED** from Stage 10 validated paired DiD due to `raw_telemetry_validation_failed:exp9c_015_pair_rep_01_treatment:sampling_time_gap_post_intervention`. (All `6` warm-up-incomplete pairs remain rejected.)
- **Follow-Up `stage9c_followup_v1/`:** `11 / 11` runs pass unified raw validation and `5 / 5` pairs (`pair_fu_cpu_01`, `pair_fu_cpu_02`, `pair_fu_comb_01`, `pair_fu_comb_02`, `pair_fu_rep_01`) are **ELIGIBLE / VALID**.

---

## 3. Changes Implemented

1. **Unified `stage9c_runner.validate_raw_telemetry()` (`validation/stage9c_runner.py`):** Added `expected_step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S`, enforcing the exact `8.0 s` (`max(2.5 * step_interval_s, step_interval_s + 5.0)`) `sampling_time_gap_{phase}` check, `sampling_step_gap_{phase}`, `nonzero_missing_samples`, physical bounds (`p90 < p50`, negative latency, `error_rate_pct` bounds), and `limit_mismatch`, and passed `expected_step_interval_s=step_interval_s` from `run_stage9c_campaign()`.
2. **Fail-Closed Paired DiD (`validation/stage10_validator.py`):** Updated `compute_validated_paired_did()` to run `validate_raw_telemetry_dataframe()` on both treatment and control raw CSVs when `raw_dfs` is supplied, rejecting any pair whose raw telemetry fails validation.
3. **Regression Tests (`tests/evaluation/test_stage10_validation.py`):** Added `test_11_unified_sampling_gap_rule_rejects_gt_8s_in_stage9c_and_stage10` and `test_12_paired_did_rejects_pair_with_raw_sampling_gap`.

---

## 4. Regression Test Results (`task-2757`)

**Command:**  
`.\.venv\Scripts\python.exe -m pytest tests/evaluation/test_stage10_validation.py tests/evaluation/test_stage9c_intervention_pipeline.py tests/evaluation/test_stage9c_followup_corrections.py tests/evaluation/test_stage9_intervention_dataset.py tests/evaluation/test_chronos2_verification_gate.py -v`

- **Total:** `92` | **Passed:** `92` | **Failed:** `0` | **Skipped:** `0` | **Duration:** `21.87s`

---

## 5. Data-Preservation Verification

- `data/interventions/stage9c_pilot_v1/` was **NOT** regenerated or modified; all 4 manifest SHA-256 hashes (`intervention_outcomes.parquet`, `intervention_outcomes.csv`, `intervention_metadata.parquet`, `paired_effects.parquet`) verified intact (`match=True`).
- Historical Stage 9/9B datasets, `stage9c_followup_v1/`, and `training_eligible=false` restrictions remain unchanged.

**STAGE 9C VALIDATION RECONCILED**
