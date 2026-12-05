# Stage 9C — Live Pilot Execution Plan (Read-Only Proposal)

**Plan Date:** `2026-12-03T23:45:00+05:30`  
**Prerequisites Verified:** Stage 9B (`STAGE 9B: GO`), Stage 9C readiness gate (`stage9b_GO_verified`), Final pre-pilot safety audit (`READY FOR PILOT AUTHORIZATION REVIEW`), Offline regression suite (`52 passed, 0 failed, 0 skipped`).  
**Execution Status:** **NOT STARTED** — awaiting explicit owner authorization.

---

## 1. Supported Interventions & Pilot Arms (`STAGE9C_INTERVENTIONS`)

| Category | Treatment Parameters | Initial State (`init_cpus`, `init_mem_mb`, `replicas`) | Query / Workload | Intended Verification |
| --- | --- | --- | --- | --- |
| `replica_scaling` | `target_replicas = 2` | `0.50` CPU, `256 MB`, `1` | `""` | Both replicas receive `0.50` CPU / `256 MB`, `limit_mismatch=False`. |
| `cpu_limit_adjustment` | `target_cpus = 0.75` | `0.25` CPU, `256 MB`, `1` | `""` | Quota relief measured via `cpu_quota_util_interval_pct`. |
| `memory_limit_adjustment` | `target_mem_mb = 256`, `alloc_mb = 6` | `0.50` CPU, `96 MB`, `1` | `"?alloc_mb=6"` | Safe measurable RSS pressure (~64–78 MB) relieved to `256 MB`, `0` OOMs. |
| `combined_cpu_replica` | `target_replicas = 2`, `target_cpus = 0.50` | `0.25` CPU/replica (`0.25` aggregate), `256 MB`, `1` | `""` | Scales `1 -> 2` replicas and updates each replica `0.25 -> 0.50` CPU (`0.25 -> 1.00` aggregate CPU); `effect_scope = "combined_intervention"`. |
| `no_action_control` | `{}` | Matches paired treatment | Matches paired treatment | Verifies unchanged config, zero contamination, paired drift baseline. |

*(Note: Docker `--cpus` sets per-container quota, not aggregate cluster CPU. Both `initial_per_replica_cpus`/`final_per_replica_cpus` and `initial_aggregate_cpus`/`final_aggregate_cpus` are recorded.)*

---

## 2. Matched-Control Design, Randomization & Sample-Size Rationale
- **Baseline & Paired Design:** `1` standalone baseline observation run + `2` matched pairs per intervention category (`8` pairs = `16` controlled runs: `8` treatment, `8` control; `17` runs total).
- **Randomization (`build_randomized_experiment_plan`, `seed=9001`):**
  - Shuffles scenario execution order across all `8` specs.
  - Shuffles `["treatment", "control"]` independently within each `pair_id`, guaranteeing identical `concurrency`, `init_cpus`, `init_mem_mb`, and `query` between paired arms.
  - Records `seed`, `experiment_id`, `pair_id`, and assignment sequence deterministically.
- **Sample-Size Rationale:** `n = 2` pairs per category is the minimum pilot size needed to validate live end-to-end execution, telemetry completeness, multi-replica rollback, and paired DiD calculation across all 4 intervention types (~30–40 minutes total runtime). **No statistical power or causal significance is claimed from `n = 2` pairs.**

---

## 3. Resource, Workload, Timing & Safety Configuration
- **Validated Stage 9B Workload Settings (`stage9c_runner.py:32–34`):**
  - `think_time_s = 0.04` (`VALIDATED_STAGE9B_THINK_TIME_S`)
  - `step_interval_s = 3.0` (`VALIDATED_STAGE9B_STEP_INTERVAL_S`)
  - `cpu_col = "cpu_quota_util_interval_pct"` (`VALIDATED_STAGE9B_CPU_COL`)
  - `concurrency = 1` (approved Stage 9B `r2` baseline; see Section 8 for higher-concurrency option)
- **Window & Timeout Bounds:**
  - Warm-up gate (`run_warmup_stability_gate`): `initial_warmup_s = 8`, `window_steps = 4`, `max_warmup_s = 24`, `WARMUP_STABILITY_THRESHOLDS`.
  - Post-intervention observation: `duration_seconds = 8` steps.
  - Docker/Compose timeout (`docker_timeout_s`): `30.0 s` (`DEFAULT_DOCKER_TIMEOUT_S`) on all subprocess calls.
  - Host memory safety (`check_host_memory_safety`): `min_available_mb = 1024.0` (fail closed on exception/`NaN`/`Inf`/negative).

---

## 4. Mandatory Abort & Invalidation Conditions
- **Campaign-halting (`break` immediately):**
  1. Stage 9B readiness gate failure (`Stage9BReadinessError`).
  2. Host memory safety violation (`avail_mb < 1024.0` or `psutil` failure -> `invalid_host_memory_unsafe`).
  3. Pre-experiment `reset_testbed()` failure or timeout (`invalid_reset_failed`).
  4. Post-experiment `finally: reset_testbed()` rollback failure (`invalid_rollback_failed`).
- **Experiment-invalidating (skip post-workload or exclude from valid dataset, run verified rollback):**
  1. `apply_stage9c_intervention` failure or Docker timeout (`invalid_intervention_failed` / `invalid_intervention_timeout`).
  2. Unhealthy container (`check_containers_healthy` -> `invalid_unhealthy_service`).
  3. OOM event or unexpected restart (`inspect_oom_and_restarts` -> `invalid_oom_event` / `invalid_unexpected_restart` / `invalid_oom_inspect_failed`).
  4. Missing/`NaN`/duplicate telemetry or `_collect_docker_stats` timeout (`invalid_telemetry`).
  5. Resource `limit_mismatch == True` across replicas.
  6. Warm-up instability timeout (`invalid_warmup_timeout`).

---

## 5. Pre-, During-, and Post-Experiment Verification
- **Pre-Experiment:** Verify `check_stage9b_readiness_gate`, `check_host_memory_safety`, `reset_testbed()` (`1` healthy replica, `0.5` CPU, `256 MB`), apply initial quotas, verify `check_containers_healthy` and `_collect_docker_stats` (`stats_error == ""`).
- **During-Experiment:** Run `ContinuousWorkloadGenerator` (`think_time_s=0.04`), pass `run_warmup_stability_gate`, record `intervention_timestamp`, apply intervention with `timeout_s=30.0`, verify `iv_ok` before collecting `post_intervention` telemetry (`step_interval_s=3.0`), and inspect `inspect_oom_and_restarts` + `check_containers_healthy` on post-scale containers **before** `finally: reset_testbed()`.
- **Post-Experiment:** Verify `reset_testbed()` succeeds, validate raw CSV via `validate_raw_telemetry`, exclude invalid runs from `intervention_outcomes.parquet`, compute `paired_effects.parquet`, and verify SHA-256 hashes in `experiment_manifest.json`.

---

## 6. Versioned Output Directory & Preservation
- **Pilot Output Root:** `data/interventions/stage9c_pilot_v1/` (`raw/baseline/`, `raw/treatment/`, `raw/control/`, `processed/`).
- **Separation:** Kept strictly separate from historical `data/interventions/stage9/`, `data/interventions/stage9b_exploratory*`, and any future expanded `data/interventions/stage9c/` dataset.

---

## 7. Exploratory-Only Evidence & Training-Eligibility Restriction
- Pilot datasets are built with `evidence_status = "exploratory_pilot"`, `training_eligible = false`, and `training_restriction = "Insufficient independent intervention evidence for model training"` in `experiment_manifest.json` and all processed Parquet/CSV outputs.
- `validate_dataset_for_training()` rejects any `exploratory_pilot` or `training_eligible=false` dataset from being used for model training, while keeping `combined_cpu_replica` (`effect_scope = "combined_intervention"`) strictly separate from single-intervention categories.
- `assert_output_root_safe()` prevents overwriting existing `stage9c_pilot_v1` outputs or any historical Stage 9 / Stage 9B directory.

---

## 8. Approved Pilot Profile (`stage9c_pilot_v1`)
- [x] **Pilot Output Directory:** `data/interventions/stage9c_pilot_v1/`.
- [x] **Pilot Concurrency Enforced:** `concurrency = 1`, `think_time_s = 0.04`, `step_interval_s = 3.0`, `cpu_col = "cpu_quota_util_interval_pct"` (`> 1` rejected for `stage9c_pilot_v1`).
- [x] **Memory-Pressure Config:** `init_mem_mb = 96 -> target_mem_mb = 256` with `?alloc_mb=6`.
- [x] **Combined Intervention Config:** `1 -> 2` replicas, `0.25 -> 0.50` CPU per replica (`0.25 -> 1.00` aggregate).
- [ ] **Authorize Live Pilot Execution:** Pending explicit go-ahead to run the `17`-run Stage 9C pilot on the local Docker testbed (no model training).
