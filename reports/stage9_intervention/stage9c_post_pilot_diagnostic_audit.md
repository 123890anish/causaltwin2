# CausalTwin AI — Stage 9C Post-Pilot Diagnostic Audit

**Date:** 2026-12-04  
**Pilot Root:** `data/interventions/stage9c_pilot_v1/`  
**Mode:** Read-only post-pilot audit  
**Final Recommendation:** **READY FOR TARGETED FOLLOW-UP EXPERIMENT DESIGN**

---

## 1. Pilot Execution Integrity & Duplicate-Launch Investigation

- **`task-2484`:** Failed immediately before starting (`TypeError: run_stage9c_campaign() missing 1 required positional argument: 'specs'`). Never touched `data/interventions/stage9c_pilot_v1/`.
- **`task-2490`:** Executed sequentially from `2026-12-04T10:11:51Z` (`15:41:51 IST`) to `2026-12-04T10:44:43Z` (`16:14:43 IST`), producing one coherent 17-run campaign (`exp9c_000_baseline_01` through `exp9c_016_pair_rep_01_control`).
- **Integrity Verification:** No concurrent access or overwriting occurred. All 4 SHA-256 hashes in `processed/experiment_manifest.json` match the persisted Parquet/CSV files byte-for-byte.

---

## 2. Diagnosis of the Seven `invalid_warmup_timeout` Failures

### Failed Runs Summary (`initial_warmup_s=8`, `window_steps=4`, `max_warmup_s=24`, `step_interval_s=3.0`)

| Run ID | Pair ID | Category | Arm | Start -> End (UTC) | Duration (s) | Gate Failure Reasons |
|---|---|---|---|---|---:|---|
| `exp9c_000_baseline_01` | `baseline_01` | `baseline_observation` | `baseline` | `10:11:51 -> 10:12:58` | `66.9` | `p50_rel_diff=0.171>0.15, p90_rel_diff=0.345>0.2, rps_rel_diff=0.162>0.15` |
| `exp9c_001_pair_rep_02_treatment` | `pair_rep_02` | `replica_scaling` | `treatment` | `10:13:11 -> 10:14:17` | `65.3` | `p50_rel_diff=0.181>0.15, p90_rel_diff=0.331>0.2, rps_rel_diff=0.181>0.15` |
| `exp9c_004_pair_mem_01_control` | `pair_mem_01` | `no_action_control` | `control` | `10:18:58 -> 10:20:05` | `67.4` | `p90_rel_diff=0.337>0.2` |
| `exp9c_005_pair_cpu_02_treatment` | `pair_cpu_02` | `cpu_limit_adjustment` | `treatment` | `10:20:18 -> 10:21:25` | `66.9` | `p50_slope=-29.21>25.0, p90_rel_diff=0.203>0.2` |
| `exp9c_009_pair_comb_02_treatment` | `pair_comb_02` | `combined_cpu_replica` | `treatment` | `10:28:30 -> 10:29:38` | `67.4` | `p50_slope=-30.97>25.0, p90_slope=-57.73>40.0, p50_rel_diff=0.261>0.15, rps_rel_diff=0.202>0.15` |
| `exp9c_012_pair_comb_01_treatment` | `pair_comb_01` | `combined_cpu_replica` | `treatment` | `10:34:33 -> 10:35:39` | `66.7` | `p50_rel_diff=0.262>0.15` |
| `exp9c_014_pair_cpu_01_control` | `pair_cpu_01` | `no_action_control` | `control` | `10:38:14 -> 10:39:21` | `66.3` | `p50_rel_diff=0.174>0.15` |

*Note:* When `run_warmup_stability_gate()` returns `False`, `run_stage9c_campaign()` skips intervention/post collection and does not write a raw CSV (`raw_telemetry_path=""`).

### Root Cause
1. **Timeout math prevents retries (`max_warmup_s=24` < single-attempt duration `~66s`):** With `step_interval_s=3.0` plus `~3.7s/step` collector overhead, `win1` (4 steps) + `win2` (4 steps) + `initial_warmup_s=8s` takes **`~65–67 seconds`** for **Attempt 1 alone**. Because `elapsed_s (~66s) >= max_warmup_s (24s)` on Attempt 1, `run_warmup_stability_gate()` **never gets a second attempt** to recover if `win1` captures post-reset transient jitter.
2. **Higher baseline latency vs. Stage 9B r2:** In Stage 9B r2, baseline `p50` was `~32–38 ms` (`CPU ~45%`), whereas in this live pilot `p50` was `~55–68 ms` (`CPU ~65–73%`, `db_response_ms ~33–46 ms`). Any transient post-reset `p50`/`p90` settling in `win1` immediately triggered `invalid_warmup_timeout` without a retry.
3. **Zero OOMs, zero restarts, zero Docker timeouts:** Service health remained `all_healthy` throughout.

---

## 3. Exact Stage 10 vs. Manifest Discrepancy (`8 failed` vs `7 invalid`)

- **Manifest (`10 valid`, `7 invalid`):** Counts the 7 `invalid_warmup_timeout` runs as `invalid`, and marks all 10 runs that completed pre/post collection as `valid` (because `stage9c_runner.validate_raw_telemetry()` checks monotonicity, duplicates, and `NaN`/`inf`, not inter-step time gaps).
- **Stage 10 (`9 passed`, `8 failed`):** Flags the same 7 `invalid_warmup_timeout` runs (`missing_raw_telemetry_csv`) **plus** `exp9c_015_pair_rep_01_treatment` (`pair_rep_01`, `replica_scaling`) with `['sampling_time_gap_post_intervention']`.
- **Cause of the 8th failure (`exp9c_015_pair_rep_01_treatment`):** Inspecting `raw/treatment/exp9c_015_pair_rep_01_treatment.csv` confirms `missing_samples=0` and no `collection_errors`. However, after scaling `worker-service` from 1 to 2 replicas, polling Docker stats + `/stats?stream=false` for **2 containers** increased actual step cadence from `6.66–7.43 s` (`pre_intervention`) to **`8.87–10.15 s`** (`post_intervention`), exceeding Stage 10's `max(2.5 * 3.0, 3.0 + 5.0) = 8.0 s` gap threshold.

---

## 4. Independent Paired DiD Verification (`pair_rep_01` & `pair_mem_02`)

Recalculated directly from raw `pre_intervention` (`n=4`) and `post_intervention` (`n=8`) windows; exact match to `paired_effects.parquet`:

- **`pair_rep_01` (`replica_scaling`, `concurrency=1`, `query=""`, `think_time_s=0.04`, `step_interval_s=3.0`):**
  - `p50_ms`: `T=(67.465->70.610, +3.145)` vs `C=(59.747->55.836, -3.911)` -> **`DiD = +7.0563 ms`**
  - `p90_ms`: `T=(121.936->125.695, +3.760)` vs `C=(81.994->108.722, +26.729)` -> **`DiD = -22.9692 ms`**
  - `cpu_quota_util_pct`: `T=(72.362->44.129, -28.233)` vs `C=(65.309->68.573, +3.264)` -> **`DiD = -31.4965 pp`**
  - `mem_mb`: `T=(44.570->63.145, +18.575)` vs `C=(44.073->43.455, -0.618)` -> **`DiD = +19.1925 MB`**
  - `error_pct`: **`DiD = 0.0000 %`**, `rps`: **`DiD = +0.1650 rps`**, `db_response_ms`: **`DiD = -2.3496 ms`**
- **`pair_mem_02` (`memory_limit_adjustment`, `concurrency=1`, `query="?alloc_mb=6"`, `think_time_s=0.04`, `step_interval_s=3.0`):**
  - `p50_ms`: `T=(68.294->70.983, +2.689)` vs `C=(55.170->67.347, +12.178)` -> **`DiD = -9.4890 ms`**
  - `p90_ms`: `T=(131.094->144.796, +13.703)` vs `C=(87.150->127.372, +40.222)` -> **`DiD = -26.5194 ms`**
  - `cpu_quota_util_pct`: `T=(72.587->74.648, +2.060)` vs `C=(65.102->72.384, +7.282)` -> **`DiD = -5.2215 pp`**
  - `mem_mb`: `T=(59.133->57.025, -2.107)` vs `C=(53.347->56.396, +3.049)` -> **`DiD = -5.1562 MB`**
  - `error_pct`: **`DiD = 0.0000 %`**, `rps`: **`DiD = +0.5823 rps`**, `db_response_ms`: **`DiD = -3.0520 ms`**

---

## 5. Treatment Coverage & Memory Pressure Assessment

| Category | Complete Pairs | Incomplete Pairs & Failed Arm |
|---|---|---|
| `replica_scaling` | `1 / 2` (`pair_rep_01`) | `pair_rep_02` (treatment `exp9c_001` failed warm-up) |
| `cpu_limit_adjustment` | `0 / 2` | `pair_cpu_01` (control `exp9c_014` failed warm-up), `pair_cpu_02` (treatment `exp9c_005` failed warm-up) |
| `memory_limit_adjustment` | `1 / 2` (`pair_mem_02`) | `pair_mem_01` (control `exp9c_004` failed warm-up) |
| `combined_cpu_replica` | `0 / 2` | `pair_comb_01` (treatment `exp9c_012` failed warm-up), `pair_comb_02` (treatment `exp9c_009` failed warm-up) |

- **Memory Pressure Assessment:** Across `exp9c_003`, `exp9c_007`, and `exp9c_008` (`?alloc_mb=6`), `mem_mb` stayed at **`51.5–59.1 MB` mean (`67.0 MB` max)** against the `96 MB` pre-limit and `256 MB` post-limit, with `0` OOMs and `0%` errors. **No measurable memory pressure occurred** under `alloc_mb=6, concurrency=1`.

---

## 6. Dataset Restrictions & Historical Integrity

- `evidence_status = "exploratory_pilot"`, `training_eligible = False`
- `validate_dataset_for_training(PILOT_V1_OUTPUT_ROOT)` returns `(False, "training_rejected:Insufficient independent intervention evidence for model training")`.
- Historical Stage 9 and Stage 9B datasets remain untouched.

---

## 7. Recommended Corrective Actions

1. **Fix warm-up gate timeout budget (without loosening stability thresholds):** Increase `initial_warmup_s` (e.g., `15–20s`) and set `max_warmup_s` (e.g., `120–150s`) to allow at least 2–3 `win1`/`win2` stability attempts given `~6.6s/step` actual cadence.
2. **Account for multi-replica polling cadence in Stage 10:** Scale `validate_stage10_raw_telemetry()`'s sampling-gap tolerance by `replica_count` (or parallelize per-container stats polling) so 2-replica runs (`8.8–10.2s/step`) are not falsely flagged when `missing_samples=0`.
3. **Redesign memory-pressure treatment:** Increase `alloc_mb` (or persistent working-set pressure) in a future targeted run so `96 MB` induces measurable memory pressure before scaling to `256 MB`.
4. **Additional experiments needed:** Yes — targeted follow-up pairs are required for `cpu_limit_adjustment` (`n=0`), `combined_cpu_replica` (`n=0`), and `replica_scaling` / `memory_limit_adjustment` (`n=1` each).

**FINAL RECOMMENDATION: READY FOR TARGETED FOLLOW-UP EXPERIMENT DESIGN**
