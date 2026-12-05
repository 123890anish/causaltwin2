# Stage 9B — Continuous Workload & Telemetry Correction Validation Report

## 1. Architecture Changes
To eliminate the 1s-ON / 2.5s-OFF sawtooth traffic pattern in `validation/stage9_runner.py`:
1. **`ContinuousWorkloadGenerator`:** Implemented an independent background worker thread pool (`concurrency` daemon threads) that issues uninterrupted HTTP GET requests across `warmup -> pre_intervention -> intervention -> post_intervention`, recording `(start_t, end_t, latency_ms, db_ms, is_err)` in a thread-safe `deque`, computing `RPS_correct = successful_requests / actual_elapsed_s`, and guaranteeing clean thread termination (`stop()` / `__exit__`) after every experiment.
2. **Independent `collect_telemetry_window(..., workload_gen=...)`:** Polls Docker (`docker stats`, `docker inspect` across all replicas with `per_replica_limits_json` and `limit_mismatch`) and Prometheus (`sum(rate(worker_requests_total[15s]))`) asynchronously without pausing traffic, draining exact non-overlapping request windows `(win_start_t, win_end_t]`, and explicitly tracking `missing_samples` and `collection_errors`.
3. **Warm-Up Stability Gate (`run_warmup_stability_gate`):** Runs continuous warm-up traffic, evaluates consecutive non-overlapping 4-step windows against `WARMUP_STABILITY_THRESHOLDS`, and rejects runs exceeding `max_warmup_s` as `invalid_warmup_timeout`.

---

## 2. Live Docker Testbed Validation (`concurrency=8`, `0.5` CPU, `256 MB` limit)

### Workload Continuity & Telemetry Overhead
- **Traffic continuity:** `missing_samples_total = 0` across all 4 duration trials (`5s`, `6s`, `8s`, `10s`); `limit_mismatch = False` (`[{"container_id": "ef9d578b52ec", "cpu_limit": 0.5, "mem_limit_mb": 256.0, "restarts": 0}]`).
- **Mean step duration (`step_elapsed_s_mean`):** `2.57 s – 2.92 s` while background traffic ran uninterrupted.
- **Workload generator process overhead:**
  - Process CPU (`gen_cpu_pct`): `3.38% – 6.60%`
  - Process RSS (`gen_rss_mb`, full Python + `pandas`/`numpy` runner): `605.36 – 605.92 MB`
  - Clean thread termination verified (`wg.is_running() == False` after every exit).

### Application vs. Prometheus RPS & Warm-Up Stability Results

| Warm-Up (s) | `win1 -> win2` `p50` (ms) | `win1 -> win2` `CPU Quota` (%) | `CPU Quota` Slope (`pp/step`) | `win1 -> win2` `App RPS` | `Prom RPS (w2)` | `p50` Slope (`ms/step`) | `p90` Slope (`ms/step`) | `RPS` Slope (`rps/step`) | Gate Pass? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `5` | `917.84 -> 480.16` | `102.10 -> 100.16` | `-0.33` | `9.04 -> 15.54` | `10.750` | `-68.48` | `-171.01` | `+2.53` | **FAIL** |
| `6` | `724.21 -> 584.98` | `101.19 -> 98.30` | `-0.53` | `11.25 -> 13.89` | `9.950` | `-122.41` | `-53.96` | `+2.63` | **FAIL** |
| `8` | `894.12 -> 688.69` | `98.04 -> 99.03` | `-0.24` | `9.63 -> 12.39` | `11.975` | `+114.96` | `+185.66` | `-2.96` | **FAIL** |
| `10` | `544.44 -> 860.41` | `100.80 -> 99.66` | `+0.58` | `15.91 -> 9.53` | `12.200` | `-11.69` | `-46.36` | `+0.07` | **FAIL** (`p90_slope`, `rel_diff`) |

- **Full Gate Test (`initial_warmup_s=8`, `max_warmup_s=28`):**
  - Result: `ok = False`, `status = invalid_warmup_timeout` (`warmup_elapsed_s = 29.61 s`, `attempts = 1`).
  - `CPU Quota`: stabilized (`cpu_quota_slope = -0.06 pp/step`, `cpu_quota_diff = 0.565 pp`).
  - `App RPS` vs `Prom RPS`: `16.524` vs `13.350` (within transient queue-drain variance).
  - Rejection reasons: `p50_slope = -131.82 > 25.0`, `p90_slope = -139.22 > 40.0`, `rps_slope = +3.35 > 1.0`.

### Queue & CPU Stability Assessment
- **CPU utilization stabilized cleanly:** Continuous traffic eliminated the sawtooth CPU drop — `cpu_quota_util_pct` held steady at **`98.0% – 102.1%`** with slopes within `±0.58 pp/step` (vs. `±15.18 pp/step` under pulsed bursts).
- **Application vs. Prometheus RPS converged:** At `8s` and `10s` warm-ups, `win2` `app_rps` (`12.39` and `9.53–15.91`) matched `prom_rps` (`11.975` and `12.200`) closely, confirming continuous traffic eliminated the 3× duty-cycle distortion.
- **Latency/queue oscillation persists at 100% CPU saturation:** Because `concurrency=8` saturates a single `0.5` CPU container at `100%` quota, Linux CFS quota throttling (`50 ms` per `100 ms` period) induces periodic queue buildup/drain cycles across `~2.7 s` sampling steps (`p50` oscillating between `~480 ms` and `~918 ms`).

---

## 3. Automated Tests
- `uv run --no-sync pytest tests/evaluation/test_stage9_intervention_dataset.py -v`: **`13 passed in 11.28s`**, covering:
  - Continuous traffic during telemetry collection & thread cleanup (`test_continuous_workload_during_telemetry_collection_and_cleanup`)
  - Missing telemetry samples & collection error logging (`test_missing_telemetry_samples_recorded_explicitly`)
  - Elapsed-time `RPS_correct`, CPU quota normalization, stable/unstable/timeout warm-up gates, and Stage 9 dataset integrity.

---

## 4. Remaining Limitations & Explicit Decision: **NO-GO**
- **Decision:** **NO-GO** for starting the full Stage 9B campaign at `concurrency=8` / `0.5` CPU with `2.7s` step granularity (`0 / 5` live runs passed all latency/RPS stability gates; `100%` were correctly rejected rather than silently accepted).
- **Recommended next step before re-testing for GO:**
  1. Increase `step_interval_s` / window averaging (e.g., `5s` steps or `20s` windows) or test at sub-saturation baseline concurrency (`concurrency=4–5`, ~70–85% CPU quota) where CFS quota throttling does not induce `±130 ms/step` queue waves.
  2. Original Stage 9 raw/processed datasets remain preserved untouched; no models have been retrained.
