# Stage 9 — Baseline Telemetry Report (3 Independent Runs)

- Workload: `concurrency=6`, `duration=10s`, `1s` sampling, no faults or interventions.
- Raw files saved under `data/interventions/stage9/raw/baseline/`.

| experiment_id | start_time | end_time | rows | cpu_pct_mean | mem_mb_mean | p50_ms_mean | p90_ms_mean | rps_mean | error_rate_pct | restart_count_max | raw_file |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_run_01 | 2026-12-03T15:10:33.900508+00:00 | 2026-12-03T15:10:59.643722+00:00 | 10 | 7.07 | 18.38 | 206.25 | 260.24 | 29.4 | 0.0 | 0 | data/interventions/stage9/raw/baseline/baseline_run_01.csv |
| baseline_run_02 | 2026-12-03T15:11:02.374287+00:00 | 2026-12-03T15:11:30.693660+00:00 | 10 | 12.4 | 18.68 | 322.35 | 423.43 | 24.0 | 0.0 | 0 | data/interventions/stage9/raw/baseline/baseline_run_02.csv |
| baseline_run_03 | 2026-12-03T15:11:33.923615+00:00 | 2026-12-03T15:12:04.482534+00:00 | 10 | 12.52 | 18.75 | 407.18 | 535.5 | 20.4 | 0.0 | 0 | data/interventions/stage9/raw/baseline/baseline_run_03.csv |
