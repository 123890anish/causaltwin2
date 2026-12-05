# Stage 9 — Preliminary Intervention Effect Analysis (Historical)

> [!WARNING]
> **Measurement & Design Caveats:** Do **not** use `delta_rps` or `delta_cpu_pct` from this initial Stage 9 batch for causal conclusions or model training. `_burst_requests` used a fixed `1.0s` denominator while batches took `3.0–4.5s`, `cpu_pct` was not normalized by CPU quota (and was averaged across replicas), and several matched pairs exhibited divergent pre-intervention trends (`n=2` per type). Original data is preserved untouched as historical evidence; corrections are implemented in `validation/stage9_runner.py` for Stage 9B.

| intervention_type | control_or_treatment | n | delta_p50_ms | delta_p90_ms | delta_cpu_pct | delta_mem_mb | delta_error_pct | delta_rps | recovery_time_s | resource_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu_limit_adjustment | treatment | 2 | -865.26 | -999.254 | -2.828 | -0.6 | 0.0 | 8.875 | 1.0 | 0.75 |
| memory_limit_adjustment | treatment | 2 | 192.144 | 171.188 | 6.533 | 0.031 | 0.0 | -7.25 | 4.0 | 0.5 |
| no_action_control | control | 6 | 55.278 | 52.14 | 2.371 | 0.298 | 0.0 | -0.875 | 3.0 | 0.417 |
| replica_scaling | treatment | 2 | -524.382 | -422.949 | -3.266 | 19.578 | 0.0 | 5.5 | 1.0 | 1.0 |
