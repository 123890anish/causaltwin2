# Stage 9C — Pilot Duration Estimate (`stage9c_pilot_v1`, 17 Runs)

**Analysis Date:** `2026-12-04T00:12:00+05:30`  
**Mode:** Read-only code & empirical-timing analysis (no Docker experiments executed).  
**Sources Inspected:** [stage9c_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9c_runner.py), [stage9_runner.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/validation/stage9_runner.py), [stage9c_pilot_execution_plan.md](file:///C:/Users/DELL/Desktop/projects/CausalTwin/reports/stage9_intervention/stage9c_pilot_execution_plan.md), and Stage 9B `r2` measured timings (`task-1975`).

---

## 1. Per-Run Step Breakdown (Measured vs. Theoretical)

Configuration: `concurrency = 1`, `think_time_s = 0.04`, `step_interval_s = 3.0`, `cpu_col = "cpu_quota_util_interval_pct"`, `docker_timeout_s = 30.0`, `initial_warmup_s = 8`, `window_steps = 4`, `max_warmup_s = 24`, `post_intervention = 8` steps.

| Phase | Code Path | Basis | Best-Case (s) | Expected (s) | Worst-Case / Timeout (s) |
| --- | --- | --- | ---: | ---: | ---: |
| 1. Pre-experiment reset | `reset_testbed()` (`sleep(2.0)` + compose + update + health) | Code + `r2` | `3.0` | `4.5` | `30.0` (aborts campaign) |
| 2. Init limits & health/OOM | `docker update` + `check_containers_healthy` + `_collect_docker_stats` | Code + `r2` | `2.0` | `3.5` | `30.0` (skips run) |
| 3. Warm-up + `win1` + `win2` | `run_warmup_stability_gate(8s + 4 + 4 steps)` | **Measured (`r2` `gen_wall_s`: `66.93–67.55 s`)** | `52.0` | `67.2` | `~68.0` (`attempts=1` exceeds `max_warmup_s=24s`, no extra loop) |
| 4a. Intervention (1-replica) | `apply_stage9c_intervention` (`baseline`, `control`, `cpu`, `mem`) | Code estimate | `2.0` | `3.0` | `30.0` (skips post-load) |
| 4b. Intervention (2-replica) | `apply_stage9c_intervention` (`sleep(3.0)` + compose scale + update) | Code estimate | `5.0` | `8.5` | `60.0` (skips post-load) |
| 5. Post-intervention (`8` steps) | `collect_telemetry_window(duration_seconds=8, step_interval_s=3.0)` | Extrapolated from `r2` (`4.23–4.63 s/step` poll + `3.0 s` sleep) | `44.0` | `59.5` *(~62.0 on 2 replicas)* | `264.0` *(if all 8 steps hit `30s` stats timeout)* |
| 6. Pre-reset OOM & health | `inspect_oom_and_restarts` + `check_containers_healthy` | Code estimate | `0.5` | `1.0` | `60.0` |
| 7a. Rollback reset (`1 -> 1`) | `finally: reset_testbed()` | Code + `r2` | `3.0` | `4.5` | `30.0` (aborts campaign) |
| 7b. Rollback reset (`2 -> 1`) | `finally: reset_testbed()` (stops/removes 2nd replica) | Code estimate | `5.0` | `8.0` | `30.0` (aborts campaign) |

- **Expected single-run duration (1-replica / control / baseline):** **`143.2 s` (`~2.39 min`)** (best-case `106.5 s`).
- **Expected single-run duration (2-replica `replica_scaling` / `combined_cpu_replica`):** **`154.7 s` (`~2.58 min`)** (best-case `115.5 s`).

---

## 2. All 17 Runs Breakdown

| Run Group | Count | Best-Case Total (min) | Expected Per-Run (min) | Expected Group Total (min) |
| --- | ---: | ---: | ---: | ---: |
| Baseline observation (`baseline_observation`) | `1` | `1.78` | `2.39` | `2.39` |
| All matched controls (`no_action_control`) | `8` | `14.20` | `2.39` | `19.09` |
| `cpu_limit_adjustment` treatments | `2` | `3.55` | `2.39` | `4.77` |
| `memory_limit_adjustment` treatments | `2` | `3.55` | `2.39` | `4.77` |
| `replica_scaling` treatments (`1 -> 2`) | `2` | `3.85` | `2.58` | `5.16` |
| `combined_cpu_replica` treatments (`1 -> 2`) | `2` | `3.85` | `2.58` | `5.16` |
| Final dataset build & SHA-256 manifest | `1` | `0.02` | — | `0.02` |
| **Total (17 runs)** | **17** | **`30.8 min` (`0.51 hr`)** | — | **`41.4 min` (`0.69 hr`)** |

---

## 3. Worst-Case Scenarios & Longest Categories
- **Longest individual categories:** `replica_scaling` and `combined_cpu_replica` (~`2.58 min/run` expected) take longest per run due to `docker compose up --scale worker-service=2`, `time.sleep(3.0)`, dual-container `docker stats` / `docker inspect`, and `2 -> 1` teardown during rollback. By total share, the `8` matched `no_action_control` runs account for ~46% (`19.1 min`) of total pilot time.
- **Worst-case campaign duration:**
  1. **Early abort (`~0.5 – 4.0 min`):** If `reset_testbed()`, `check_host_memory_safety()`, or `finally: reset_testbed()` fails, `run_stage9c_campaign` halts immediately via `break`.
  2. **Slow polling across all 17 runs without abort (`~55 – 65 min`, `~1.0 hr`):** If Docker/Prometheus collector overhead rises to `~6 s/step` across all 17 runs without triggering a rollback abort.

---

## 4. Conclusion
- **Expected total execution duration:** **`~41.4 minutes` (`~0.69 hours`)** (best-case `~30.8 min`; slow-polling worst-case `~55–65 min`; fail-fast abort `< 4 min`).
- **Main sources of time:** Telemetry collection (`16` steps/run × `~7.4 s/step` = `~119 s/run`, where `4.2–4.6 s/step` is synchronous Docker + Engine API + Prometheus polling) plus `8 s` initial warm-up.
- **Key uncertainties:** Collector overhead on `2`-replica scaling (`worker-service-2` creation/healthcheck latency on Windows Docker Desktop) has not been timed inside `run_stage9c_campaign`, and `post_intervention` (`8` steps) is extrapolated from Stage 9B `r2`'s measured `4`-step windows.
- **Basis:** Hybrid of **directly measured Stage 9B `r2` timings** (`gen_wall_s = 66.9–67.6 s`, `collector_overhead = 4.23–4.63 s/step`) and **code-level calculations** for `8`-step post-windows and `2`-replica scaling/teardown.
