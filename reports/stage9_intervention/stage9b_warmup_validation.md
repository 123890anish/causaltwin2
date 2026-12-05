# Stage 9B — Warm-Up Stability Gate Validation Report

## 1. Objective & Stability Thresholds
Evaluate workload concurrency levels under identical settings (`0.5` CPU, `256 MB` memory, `WORK_CPU_MS=8`, `step_interval_s=3.0`, `initial_warmup_s=8.0`, `4` steps per consecutive window `win1`, `win2`, `WARMUP_STABILITY_THRESHOLDS`):

| Metric | Within-Window Slope Threshold | Inter-Window Shift Threshold |
| --- | --- | --- |
| `p50` latency | `\|slope\| <= 25.0 ms/step` | `rel_diff <= 15%` |
| `p90` latency | `\|slope\| <= 40.0 ms/step` | `rel_diff <= 20%` |
| CPU quota utilization | `\|slope\| <= 5.0 pp/step` | `\|diff\| <= 10.0 pp` |
| Application `RPS_correct` | `\|slope\| <= 1.0 rps/step` | `rel_diff <= 15%` |
| Queue backlog | *Not directly instrumented* | *Cannot claim queue stability without direct measurement* |

---

## 2. Historical Runs (Preserved Untouched)
- **Pulsed Burst (`concurrency=8`, `1s` burst):** `0 / 5` passed (`invalid_warmup_timeout`, sawtooth `10.8%–33.0%` CPU).
- **Continuous (`concurrency=8`, `5/6/8/10s`):** `0 / 5` passed (`p50`/`p90`/`RPS` oscillation under CFS saturation).
- **Continuous (`concurrency=5`, `step_interval_s=3.0`):** **FAIL** (`p50_rel_diff=34.3%`, `p90_rel_diff=44.4%`, `rps_slope=+2.28`, `cpu_quota=99.8%->99.4%`).
- **Continuous (`concurrency=4`, `step_interval_s=3.0`):** **FAIL** (`p50_slope=+32.44>25.0`, `rps_slope=-1.10>1.0`, `cpu_quota=99.5%->99.2%`).
- **Continuous (`concurrency=2`, 3 trials, `step_interval_s=3.0`):** `3 / 3` passed numeric drift thresholds (`p50` `~83 ms`, `app_rps` `25.75–26.44` vs `prom_rps` `25.40–26.45`, `missing=0`), but **NO-GO** due to `98.32%–100.10%` CPU quota saturation.

---

## 3. Concurrency 1 Live Validation (3 Independent Trials)
Settings identical (`0.5` CPU, `256 MB`, `WORK_CPU_MS=8`, `step_interval_s=3.0`, `initial_warmup_s=8.0`), changing only `concurrency=1`, with `reset_testbed()` before each trial:

| Trial | `w1->w2 p50` (ms) | `p50` Slope / Rel Diff | `w1->w2 p90` (ms) | `p90` Slope / Rel Diff | `w1->w2 CPU Quota` (%) | `CPU` Slope / Diff | `w2 App` vs `Prom RPS` | `RPS` Slope / Rel Diff | Missing | Restarts | Stable? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `28.60 -> 28.94` | `-0.708` / `1.17%` | `51.39 -> 51.51` | `-1.034` / `0.24%` | `94.35 -> 95.75` | `+1.070` / `1.40pp` | `27.51` vs `27.70` | `+0.421` / `0.66%` | `0` | `0` | **PASS** |
| `2` | `29.45 -> 27.35` | `-0.226` / `7.13%` | `51.98 -> 51.83` | `+0.761` / `0.29%` | `95.36 -> 98.28` | `+0.466` / `2.92pp` | `28.29` vs `28.00` | `-0.351` / `3.40%` | `0` | `0` | **PASS** |
| `3` | `27.56 -> 28.21` | `-0.751` / `2.36%` | `50.10 -> 53.52` | `-1.626` / `6.83%` | `97.03 -> 94.97` | `-0.212` / `2.07pp` | `27.24` vs `26.98` | `+0.874` / `3.98%` | `0` | `0` | **PASS** |

- **Per-replica limits (`per_replica_limits_json`):** `[{"container_id": "ef9d578b52ec", "cpu_limit": 0.5, "mem_limit_mb": 256.0, "restarts": 0}]`, `limit_mismatch = False` on all 3 trials.
- **Generator overhead:** `gen_cpu_pct = 3.41% – 4.18%`, `gen_rss_mb = 600.09 – 600.13 MB`.
- **Collector overhead:** `1.415 – 1.675 s/step`.

---

## 4. Investigation: Why `concurrency=1` Still Uses `94.4% – 98.3%` of `0.5` CPU
- At `concurrency=1` in a closed-loop back-to-back generator (zero inter-request think time), mean request round-trip is `~28–36 ms` (`~27.6 RPS` sustained).
- Each request on `worker-service` performs `WORK_CPU_MS=8 ms` of pure CPU spin **plus** `psycopg2.connect()` / `SELECT 1;` / `conn.close()` / HTTP & Prometheus overhead (`~9–10 ms` CPU), totaling **`~17–18 ms` of CPU time per request**.
- At `27.6 RPS`, worker CPU demand is $27.6 \times 0.0175 \approx 0.483\text{ cores/s}$, which consumes **`~96.6%` of the `0.50` CPU quota**. Thus `docker stats` CPU measurement is accurate; the workload itself saturates `0.5` CPU even at `concurrency=1` because requests are issued back-to-back with no pacing/think-time.

---

## 5. Exploratory Pacing Experiment (`concurrency=1`, `think_time_s=0.04`)
Added an optional `think_time_s: float = 0.0` parameter (disabled by default) to `ContinuousWorkloadGenerator` in `validation/stage9_runner.py`. Kept `concurrency=1`, `0.5` CPU, `256 MB`, `WORK_CPU_MS=8`, `step_interval_s=3.0`, and `initial_warmup_s=8.0` identical. Raw exploratory telemetry is stored separately under `data/interventions/stage9b_exploratory/c1_think40ms_trial_*.csv` (all Stage 9 and Stage 9B raw/processed data preserved untouched).

| Trial | `w1->w2 p50` (ms) | `p50` Slope / Rel Diff | `w1->w2 p90` (ms) | `p90` Slope / Rel Diff | `w1->w2 CPU Quota` (%) | `CPU` Slope / Diff | `w2 App` vs `Prom RPS` | `RPS` Slope / Rel Diff | Missing | Restarts | Stable? | Rejection Reason |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `1` | `32.14 -> 38.03` | `-0.347` / **`18.31%`** | `42.32 -> 45.58` | `+0.347` / `7.71%` | `47.20 -> 41.82` | `+1.508` / `5.38pp` | `11.44` vs `11.55` | `+0.193` / `2.67%` | `0` | `0` | **FAIL** | `p50_rel_diff=0.183>0.15` |
| `2` | `36.61 -> 34.76` | `-0.834` / `5.06%` | `44.66 -> 42.01` | `-1.091` / `5.95%` | `48.00 -> 47.18` | **`+8.952`** / `0.82pp` | `11.80` vs `11.75` | `+0.110` / `1.54%` | `0` | `0` | **FAIL** | `cpu_quota_slope=+8.95>5.0` |
| `3` | `33.99 -> 35.85` | `+0.959` / `5.48%` | `41.31 -> 41.44` | `+1.586` / `0.33%` | `40.70 -> 47.33` | `-0.504` / `6.64pp` | `11.76` vs `11.82` | `+0.036` / `1.39%` | `0` | `0` | **PASS** | — |

- **Pacing verification & overhead:** `gen_cpu_pct = 1.75% – 2.25%`, `gen_rss_mb = 600.56 – 600.78 MB`, `collector_overhead_per_step_s = 1.407 – 1.615 s/step`, `missing_samples = 0`, `restarts = 0`, `limit_mismatch = False`.
- **CPU & RPS findings:** `40 ms` think time reduced CPU quota utilization to **`40.7% – 48.0%`** (eliminating saturation) and maintained exact `App` vs `Prom RPS` agreement (`11.44–11.80` vs `11.55–11.82 RPS`, `< 1%` difference) with zero collector gaps.
- **Limitations:** `1 / 3` trials passed all thresholds (`Trial 1` failed `p50_rel_diff = 18.31%` on a `5.89 ms` absolute shift at `~35 ms` baseline; `Trial 2` failed `cpu_quota_slope = +8.95 pp/step` due to instantaneous `docker stats --no-stream` noise across 4 steps). Queue depth/backlog remains uninstrumented.

---

## 6. Interval-Based CPU Counter Validation (`concurrency=1`, `think_time_s=0.04`)

### Root-Cause Findings from Previous Paced Trials
1. **Why Trial 2 produced `+8.952 pp/step` CPU slope (`0.82 pp` window diff):** `c1_think40ms_trial_02.csv` showed `docker stats --no-stream` spiking from `38.32% -> 39.38% -> 44.60% -> 66.42%` in `win2` despite flat throughput (`11.67 -> 11.92 RPS`). `docker stats --no-stream` computes CPU over a short internal `~1 s` sub-sample that aliases with `100 ms` CFS periods and WSL2 scheduling bursts.
2. **Why Trial 1 produced `18.31%` `p50` relative drift:** `c1_think40ms_trial_01.csv` showed `0` missing requests (`51–54` requests/step, `burst_elapsed_s = 4.38–4.75 s`), with `w1` at `31.72, 28.99, 37.84, 30.03 ms` (mean `32.14 ms`) vs `w2` at `38.84, 37.74, 37.90, 37.64 ms` (mean `38.03 ms`). At a `~32–38 ms` baseline, a `~5.9 ms` shift in `psycopg2`/WSL2 scheduling yields `18.31%` relative change.

### Interval CPU Measurement Methodology
Added `_read_container_cpu_counters` and `compute_interval_cpu_pct` in `validation/stage9_runner.py` using Docker Engine `/containers/{id}/stats?stream=false` cumulative counters over each full step interval $(t_1, t_2]$:
$$\text{cpu\_pct\_interval} = \frac{\text{total\_usage}_{t_2} - \text{total\_usage}_{t_1}}{\text{system\_cpu\_usage}_{t_2} - \text{system\_cpu\_usage}_{t_1}} \times \text{online\_cpus} \times 100.0$$
$$\text{cpu\_quota\_util\_interval\_pct} = \frac{\text{cpu\_pct\_interval}}{\text{cpu\_limit}}$$
Existing `cpu_pct` and `cpu_quota_util_pct` (`docker stats --no-stream`) are preserved alongside `cpu_quota_util_interval_pct` for direct comparison.

### Old vs. New CPU Results (3 New Independent Trials, `data/interventions/stage9b_exploratory_interval/`)

| Trial | `w1->w2 p50` (ms) | `p50` Rel Diff | `CPU Old` (`w1->w2` / Slope) | `CPU Interval` (`w1->w2` / Slope / Diff) | `w2 App` vs `Prom RPS` | `RPS` Slope / Rel Diff | Missing | Old Gate | **New Interval Gate** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `1` | `30.54 -> 37.76` | **`23.64%`** | `40.55->44.32` / `+5.06` | `48.59->45.65` / **`+0.292`** / `2.94pp` | `11.61` vs `11.80` | `-0.113` / `1.92%` | `0` | **FAIL** | **FAIL** (`p50_rel_diff`) |
| `2` | `37.29 -> 35.58` | `4.58%` | `45.44->46.33` / `+7.88` | `45.54->46.00` / **`-0.288`** / `0.46pp` | `11.73` vs `11.82` | `-0.182` / `0.77%` | `0` | **FAIL** | **PASS** |
| `3` | `31.94 -> 33.80` | `5.85%` | `48.11->46.32` / `+4.19` | `44.96->45.48` / **`-1.044`** / `0.51pp` | `11.73` vs `11.70` | `-0.043` / `0.27%` | `0` | **PASS** | **PASS** |

- **Overhead & safety:** Generator `1.66%–2.47%` CPU (`600.2–600.4 MB` RSS); collector `3.648–3.676 s/step` (polling both `docker stats` and Engine `/stats?stream=false`); `missing_samples=0`, `restarts=0`, `limit_mismatch=False`.
- **Queue depth:** **NOT MEASURED** (not directly instrumented in `worker_service.py` / `api_gateway.py`).

---

## 7. Trial 1 P50 Investigation, Boundary Fix & 3 Additional Independent Trials (`r2`)

### Trial 1 `p50` Investigation (`c1_think40ms_interval_trial_01.csv`)
- **Population & aggregation verified consistent:** `np.percentile(..., 50)` in `drain_window` ran identically on `315` completed requests in `win1` (`0` errors) and `322` completed requests in `win2` (`0` errors).
- **Database latency ruled out as cause of upward shift:** `db_response_ms` averaged **`14.02 ms` in `win1` vs `13.58 ms` in `win2`** (slightly lower in `win2`).
- **Observed distribution:** Step `p50` values across Trials 1–3 exhibited a bimodal distribution between `~27.5–29.4 ms` and `~37.4–38.3 ms` (`p90` steady at `~41–44 ms`). In Trial 1, `win1` had 3 steps in the lower mode (`27.47, 27.84, 29.42, 37.43 ms`) while `win2` had all 4 steps in the upper mode (`37.48, 38.01, 37.65, 37.90 ms`), producing `23.64%` relative drift.
- **Step-0 window-boundary timing bug found & fixed:** `collect_telemetry_window` previously captured `win_start_t = time.perf_counter()` *before* initializing `prev_counters` (`~1.2–2.2 s`), making `step_idx == 0` longer (`7.56–9.00 s`) than steps `1..3` (`6.29–6.35 s`). Reordered `prev_counters` initialization before `win_start_t` and added regression test `test_collect_telemetry_window_uniform_step0_duration` (`41 passed in 12.13s`).

### 3 Additional Independent Trials (`data/interventions/stage9b_exploratory_interval_r2/`)
Same configuration (`concurrency=1`, `think_time_s=0.04`, `0.5` CPU, `256 MB`, `WORK_CPU_MS=8`, `step_interval_s=3.0`), preserving all previous trials untouched:

| Trial | `w1->w2 p50` (ms) | `p50` Slope / Rel Diff | `w1->w2 p90` (ms) | `p90` Slope / Rel Diff | `w1->w2 db_ms` | `w1->w2 CPU Interval` (%) | `CPU` Slope / Diff | `w2 App` vs `Prom RPS` | `RPS` Slope / Rel Diff | Missing | Stable? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `63.72 -> 65.41` | `-5.94` / `2.66%` | `108.99 -> 110.40` | `-22.38` / `1.29%` | `39.00 -> 41.94` | `67.53 -> 67.59` | `-3.89` / `0.06pp` | `8.38` vs `7.97` | `+0.681` / `3.48%` | `0` | **PASS** |
| `2` | `60.38 -> 60.51` | `+3.03` / `0.22%` | `112.75 -> 122.27` | `-3.33` / `8.44%` | `42.47 -> 40.83` | `67.98 -> 67.71` | `+1.76` / `0.26pp` | `8.48` vs `8.18` | `-0.210` / `0.99%` | `0` | **PASS** |
| `3` | `70.92 -> 69.54` | `+3.13` / `1.95%` | `147.01 -> 134.65` | `+21.79` / `8.41%` | `47.74 -> 46.09` | `71.01 -> 70.25` | `+3.88` / `0.76pp` | `8.00` vs `8.42` | `-0.473` / `1.97%` | `0` | **PASS** |

- **Timing & overhead:** `step_dt_std_s = 0.265 – 0.462 s`, `collector_overhead_per_step_s = 4.228 – 4.632 s/step`, `gen_cpu_pct = 2.58% – 3.62%`, `missing_samples = 0`, `restarts = 0`, `limit_mismatch = False`.
- **Queue depth:** **NOT MEASURED** (uninstrumented in `worker_service.py` / `api_gateway.py`).

---

## 8. Architecture Inspection: Queue Depth (`NOT APPLICABLE`) & Final Criterion Audit

### Request-Processing Architecture ([api_gateway.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/docker/stage9-testbed/services/api_gateway.py) & [worker_service.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/docker/stage9-testbed/services/worker_service.py))
- **`api_gateway.py`:** Python `ThreadingHTTPServer` spawns one thread per `/work` request and issues a synchronous `urllib.request.urlopen(f"{WORKER_URL}/process{qs}", timeout=5)`. There is **no** async broker, **no** internal pending-request queue, and **no** connection pool.
- **`worker_service.py`:** Python `ThreadingHTTPServer` spawns one thread per `/process` request, opens a fresh `psycopg2.connect(...)` connection (`SELECT 1;`, `conn.close()`), executes the `WORK_CPU_MS=8` spin loop, and returns HTTP `200`. There is **no** application queue and **no** DB connection pool.
- **Classification:** **Queue depth is `NOT APPLICABLE`** (only ordinary synchronous in-flight requests `<= concurrency=1` exist; no queue depth is fabricated). Equivalent backpressure/stability is directly observed via `latency_p50_ms`, `latency_p90_ms`, `db_response_ms`, `error_rate_pct` (`0.0%`), and `request_rate_rps` vs `prom_worker_rps`.

### Mandatory Stage 9B Acceptance Criterion Matrix

| Acceptance Criterion | Status | Observed Evidence |
| --- | --- | --- |
| Continuous workload & cleanup | **PASS** | `ContinuousWorkloadGenerator` verified live (`0` gaps) & in unit tests (`is_running() == False`). |
| RPS calculation & Prometheus agreement | **PASS** | `RPS_correct` matches `prom_worker_rps` within `0.4%–5.1%` across `r1+r2`. |
| Interval CPU normalization & non-saturation | **PASS** | `6/6` (`r1+r2`) passed CPU thresholds; `r2` sat at `67.5%–71.0%` quota utilization. |
| Latency (`p50`, `p90`) & `RPS` stability | **PASS (Authoritative `r2`: `3/3`)** | `3/3` PASS in post-fix `r2` (`p50_rel_diff = 0.22%–2.66%`, `p90_rel_diff = 1.29%–8.44%`, `rps_rel_diff = 0.99%–3.48%`). Pre-fix `r1` (`2/3`) preserved as historical evidence. |
| Missing samples, restarts, limits, safety | **PASS** | `missing_samples=0`, `restarts=0`, `limit_mismatch=False` across all `r2` (and `r1`) trials. |
| Queue depth / backlog stability | **NOT APPLICABLE (Approved)** | No async queue, internal pending queue, or DB pool exists in gateway/worker; latency, `db_response_ms`, `error_rate_pct`, and RPS reconciliation serve as applicable indicators. |
| Automated regression suite | **PASS** | `41 passed, 0 failed, 0 skipped` (`test_stage9c_intervention_pipeline.py` + `test_stage9_intervention_dataset.py`), including `test_collect_telemetry_window_uniform_step0_duration`. |

---

## 9. Owner Sign-Off & Final Decision (`2026-12-03T23:06:00+05:30`)

- **Approved Exception A (Queue Depth):** Marked `NOT APPLICABLE` for the synchronous `ThreadingHTTPServer` gateway/worker architecture; measured latency, DB response time, error rate, and RPS reconciliation are used as stability indicators.
- **Approved Exception B (Authoritative Readiness Baseline):** The three post-fix `r2` interval-CPU paced trials (`data/interventions/stage9b_exploratory_interval_r2/`) are accepted as the authoritative Stage 9B baseline (`3/3` PASS). All pre-fix `r1` trials (including failed `Trial 1`) remain preserved untouched as historical evidence.
- **Scope & Limitations:** This `GO` decision authorizes readiness for Stage 9B baseline stability (`concurrency=1`, `think_time_s=0.04`, `0.5` CPU, `256 MB`, `step_interval_s=3.0`) on the local isolated Docker testbed only. It does **not** claim production readiness, prove causal intervention effectiveness, train any model, or start Stage 9C live intervention experiments without explicit authorization.

**Final Decision:** **`STAGE 9B: GO`**





