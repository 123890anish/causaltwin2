# CausalTwin AI — Stage 9C Targeted Follow-Up Execution Report

**Date:** 2026-12-04  
**Campaign Task ID:** `task-2720`  
**Campaign Profile:** `stage9c_followup_v1`  
**Output Root:** `data/interventions/stage9c_followup_v1/`  
**Status:** **FOLLOW-UP COMPLETED — 11/11 VALID RUNS (5/5 MATCHED PAIRS)**

---

## 1. Execution Summary

- **Planned Runs:** `11` (`1` contemporaneous baseline + `5` matched pairs)
- **Completed / Valid Runs:** `11 / 11` (`invalid_experiments = 0`)
- **Complete Matched Pairs:** `5 / 5` (`cpu_limit_adjustment: 2`, `combined_cpu_replica: 2`, `replica_scaling: 1`)
- **Actual Execution Span:** `2026-12-04T13:16:37.267627+00:00` -> `2026-12-04T13:41:09.514714+00:00` (**`24.54 minutes`**)
- **Telemetry & Safety:** `missing_samples = 0` across all 11 runs, `oom_events = 0`, `restart_count = 0`, zero Docker timeouts, zero warm-up timeouts.
- **Metadata & Training Gate:** `evidence_status = "exploratory_pilot"`, `training_eligible = false`, `validate_dataset_for_training()` returns `(False, "training_rejected:Insufficient independent intervention evidence for model training")`.

---

## 2. Executed Runs & Configurations

| Run ID | Pair ID | Arm | Intervention | Scope | Replicas | Agg CPU | Validity | Missing |
|---|---|---|---|---|---:|---:|---|---:|
| `exp9c_fu_000_baseline_01` | `baseline_followup_01` | `baseline` | `baseline_observation` | `baseline` | `1 -> 1` | `0.5 -> 0.5` | `valid` | `0` |
| `exp9c_fu_001_pair_fu_comb_02_treatment` | `pair_fu_comb_02` | `treatment` | `combined_cpu_replica` | `combined_intervention` | `1 -> 2` | `0.25 -> 1.0` | `valid` | `0` |
| `exp9c_fu_002_pair_fu_comb_02_control` | `pair_fu_comb_02` | `control` | `no_action_control` | `control` | `1 -> 1` | `0.25 -> 0.25` | `valid` | `0` |
| `exp9c_fu_003_pair_fu_rep_01_control` | `pair_fu_rep_01` | `control` | `no_action_control` | `control` | `1 -> 1` | `0.5 -> 0.5` | `valid` | `0` |
| `exp9c_fu_004_pair_fu_rep_01_treatment` | `pair_fu_rep_01` | `treatment` | `replica_scaling` | `single_intervention` | `1 -> 2` | `0.5 -> 1.0` | `valid` | `0` |
| `exp9c_fu_005_pair_fu_cpu_02_treatment` | `pair_fu_cpu_02` | `treatment` | `cpu_limit_adjustment` | `single_intervention` | `1 -> 1` | `0.25 -> 0.75` | `valid` | `0` |
| `exp9c_fu_006_pair_fu_cpu_02_control` | `pair_fu_cpu_02` | `control` | `no_action_control` | `control` | `1 -> 1` | `0.25 -> 0.25` | `valid` | `0` |
| `exp9c_fu_007_pair_fu_comb_01_treatment` | `pair_fu_comb_01` | `treatment` | `combined_cpu_replica` | `combined_intervention` | `1 -> 2` | `0.25 -> 1.0` | `valid` | `0` |
| `exp9c_fu_008_pair_fu_comb_01_control` | `pair_fu_comb_01` | `control` | `no_action_control` | `control` | `1 -> 1` | `0.25 -> 0.25` | `valid` | `0` |
| `exp9c_fu_009_pair_fu_cpu_01_treatment` | `pair_fu_cpu_01` | `treatment` | `cpu_limit_adjustment` | `single_intervention` | `1 -> 1` | `0.25 -> 0.75` | `valid` | `0` |
| `exp9c_fu_010_pair_fu_cpu_01_control` | `pair_fu_cpu_01` | `control` | `no_action_control` | `control` | `1 -> 1` | `0.25 -> 0.25` | `valid` | `0` |

---

## 3. Post-Campaign Testbed & Data Preservation

- **Final Worker Replica:** `1` (`ef9d578b52ec51366d381257d63c95d03a5efbd3ed9970c5bee454f2c6dbf2f5`)
- **Final Resource Limits:** `cpu_limit = 0.5`, `mem_limit_mb = 256.0`, `limit_mismatch = False`
- **Final Health / Stability:** `check_containers_healthy()` = `(True, "all_healthy")`, `ooms = 0`, `restarts = 0`, `/work` = `HTTP 200`, Prometheus targets `api-gateway: up`, `worker-service: up`
- **Manifest Hashes (`stage9c_followup_v1/processed/experiment_manifest.json`):**
  - `intervention_outcomes.parquet`: `4d4549f32333981cdf810b8f3b9ad8b83f18484f554a1388770500850d3fff28`
  - `intervention_outcomes.csv`: `d2f0b59032d7d3e922f30939e880dbf3571bd88c4976e3fa40939156602f64bc`
  - `intervention_metadata.parquet`: `4d4549f32333981cdf810b8f3b9ad8b83f18484f554a1388770500850d3fff28`
  - `paired_effects.parquet`: `540452b0470b6af1f90b39d3e2ffa08d3df7e49be483f4cb30c6244acf8df893`
- **Data Preservation:** All 4 `stage9c_pilot_v1/` manifest SHA-256 hashes verified intact; historical Stage 9/9B datasets untouched.
