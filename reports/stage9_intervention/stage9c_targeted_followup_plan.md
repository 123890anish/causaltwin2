# CausalTwin AI — Stage 9C Targeted Follow-Up Experiment Plan

**Date:** 2026-12-04  
**Reference Audit:** `reports/stage9_intervention/stage9c_post_pilot_diagnostic_audit.md`  
**Mode:** Read-only design & planning (no experiments executed)  
**Final Status:** **FOLLOW-UP PLAN READY FOR REVIEW**

---

## 1. Root Causes Identified

1. **Unreachable Warm-Up Retries (`initial_warmup_s=8`, `max_warmup_s=24`, `step_interval_s=3.0`):**  
   With `~3.7 s/step` Docker collector overhead, `initial_warmup_s (8 s) + win1 (4 steps ≈ 26 s) + win2 (4 steps ≈ 26 s)` took **`~65–67 s`** on Attempt 1 alone—exceeding `max_warmup_s=24 s` before a second attempt could ever run. Any post-reset transient shift (`p50_rel_diff > 0.15` or `p90_rel_diff > 0.20`) aborted immediately as `invalid_warmup_timeout`.
2. **Duplicate Sequential Docker Stats Polling (`8.87–10.15 s/step` at 2 Replicas):**  
   `collect_telemetry_window()` currently calls `docker stats --no-stream` via `subprocess.run()` AND then calls `_read_container_cpu_counters(cid)` sequentially over the Docker Engine pipe for every container ID—querying `/containers/{cid}/stats?stream=false` **twice** per container per step. Scaling from 1 to 2 replicas doubled this sequential polling overhead, pushing post-intervention step intervals to `8.87–10.15 s` and tripping Stage 10's `8.0 s` gap check (`exp9c_015_pair_rep_01_treatment`) despite `missing_samples=0`.
3. **Transient Request-Local Memory Allocation (`alloc_mb=6`):**  
   In `docker/stage9-testbed/services/worker_service.py:56-60`, `alloc_mb` (clamped at `32 MB`) allocates a request-local `bytearray` that is freed as soon as the HTTP request finishes. At `concurrency=1`, at most one request is in flight (`~44 MB` base RSS + `6 MB` = `~51.5–59.1 MB` mean, `67.0 MB` max), leaving `~29 MB` headroom below the `96 MB` limit and producing zero memory pressure.

---

## 2. Required Implementation Corrections (Before Follow-Up Execution)

1. **Fix Warm-Up Timing Budget (Keep Stability Thresholds Unchanged):**
   - Separate `initial_warmup_s` (`15 s`) from `max_warmup_s` (`150 s`) so `run_warmup_stability_gate()` can execute up to **3–4** `win1`/`win2` stability checks without modifying `WARMUP_STABILITY_THRESHOLDS`.
   - Keep `concurrency=1`, `think_time_s=0.04`, `step_interval_s=3.0`, and `cpu_col="cpu_quota_util_interval_pct"`.
   - Include a fresh contemporaneous `baseline_observation` run (`baseline_followup_01`) rather than relying on historical Stage 9B r2 baselines.
2. **Consolidate & Parallelize Multi-Replica Telemetry Polling:**
   - Replace the redundant `docker stats --no-stream` + sequential `_read_container_cpu_counters()` pair with **one** concurrent `ThreadPoolExecutor` pass over `container_ids` calling `/containers/{cid}/stats?stream=false` (extracting both `memory_stats` RSS/limit and `cpu_stats` cumulative counters from the same response) plus one `docker inspect` call for `RestartCount` and `HostConfig` limits.
   - Preserve exact actual UTC timestamps and interval CPU math; do **not** fabricate uniform intervals or blindly raise Stage 10's gap threshold.

---

## 3. Minimum Additional Experiment Matrix

Follow-up results will be written to a new versioned directory: **`data/interventions/stage9c_followup_v1/`** (preserving `stage9c_pilot_v1/`, Stage 9, and Stage 9B untouched).

### Core Matrix (11 Runs: 1 Baseline + 5 Matched Pairs)
Already-valid pairs (`pair_rep_01`, `pair_mem_02`) are **not** repeated:

| Pair ID | Category | Treatment Params | Control | Runs |
|---|---|---|---|---:|
| `baseline_followup_01` | `baseline_observation` | *(none)* | — | 1 |
| `pair_fu_cpu_01` | `cpu_limit_adjustment` | `init_cpus=0.25 -> target_cpus=0.75` | `no_action_control` | 2 |
| `pair_fu_cpu_02` | `cpu_limit_adjustment` | `init_cpus=0.25 -> target_cpus=0.75` | `no_action_control` | 2 |
| `pair_fu_comb_01` | `combined_cpu_replica` | `init=(1 rep, 0.25 CPU) -> (2 rep, 0.5 CPU)` | `no_action_control` | 2 |
| `pair_fu_comb_02` | `combined_cpu_replica` | `init=(1 rep, 0.25 CPU) -> (2 rep, 0.5 CPU)` | `no_action_control` | 2 |
| `pair_fu_rep_01` | `replica_scaling` | `init=1 rep -> target_replicas=2` | `no_action_control` | 2 |

### Conditional Memory Pair (+2 Runs -> 13 Total)
- `pair_fu_mem_01` (`memory_limit_adjustment`, `96 MB -> 256 MB`) is added **only if** the bounded `alloc_mb` calibration below produces measurable RSS pressure (`>= 70–85%` of `96 MB`) without OOMs or errors.

---

## 4. Memory-Pressure Calibration Proposal (Not Yet Executed)

- **Mechanism:** `worker_service.py` allocates `alloc_mb` MB (`0 <= alloc_mb <= 32`) per request and frees it on response.
- **Gradual Bounded Sweep (`concurrency=1`, `96 MB` limit):** Probe short 4-step runs at `alloc_mb = 12 -> 18 -> 24 -> 28` MB (expecting `~56 -> 62 -> 68 -> 72 MB` mean RSS, accounting for `~10–15 MB` GC overlap margin).
- **Hard Stop Conditions:** Abort calibration immediately if `mem_mb >= 86.0 MB` (`~90%` of `96 MB`), `error_pct > 0`, `oom_events > 0`, or `restart_count > 0`.

---

## 5. Expected Execution Duration & Budget

- **Additional Runs:** `5` treatment + `5` control + `1` baseline = **11 runs** (or **13 runs** with 1 calibrated memory pair).
- **Per-Run Budget (with consolidated parallel polling, `~4.8 s/step`):**
  - `reset (10 s) + initial_warmup (15 s) + win1 (19 s) + win2 (19 s) + intervention (4 s) + post (38 s) + reset (10 s)` ≈ **`115 s` (~1.9 min/run)** expected; **`~155 s` (~2.6 min/run)** with retries.
- **Total Duration:**
  - **11-run core matrix:** **~21–24 minutes** expected (~29 minutes worst-case).
  - **13-run extended matrix:** **~25–28 minutes** expected (~34 minutes worst-case).
- **Risks:** Host background load on single-host Docker Desktop; keep laptop on AC power with sleep disabled.

---

## 6. Evaluation, Combining Rules & Statistical Limitations

- **Schema & Provenance Compatibility:** `stage9c_followup_v1/` will only be combined analytically with `pair_rep_01` and `pair_mem_02` from `stage9c_pilot_v1/` after Stage 10.1 (`validate_stage10_raw_telemetry`) verifies matching units, workload config, and schema.
- **Strict Separation:** `combined_cpu_replica` remains labeled `combined_intervention` and is never merged into `replica_scaling` or `cpu_limit_adjustment` effects.
- **Statistical Limitations & Training Gate:** Even at `n = 2` matched pairs per category (`df = 1`, `t_0.975 = 12.71`), evidence remains **exploratory only**—insufficient for statistical significance or generalization. `evidence_status = "exploratory_pilot"` and `training_eligible = False` remain enforced; no model training or held-out Chronos-2 gate passage is authorized from this dataset alone.

---

## 7. Required Approvals Before Execution

1. Approval to implement the two code fixes in `validation/stage9_runner.py` / `validation/stage9c_runner.py` (warm-up timeout budget + consolidated parallel Docker stats polling) and run offline regression tests.
2. Optional approval to run the bounded `alloc_mb` calibration sweep (`12 -> 18 -> 24 -> 28 MB`).
3. Explicit execution authorization for the 11-run (or 13-run) `stage9c_followup_v1` campaign.

**FINAL STATUS: FOLLOW-UP PLAN READY FOR REVIEW**
