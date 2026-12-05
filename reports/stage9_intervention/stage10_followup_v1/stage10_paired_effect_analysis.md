# Stage 10.2 & 10.3 — Treatment/Control & Paired Difference-in-Differences Analysis

**Status:** **VERIFIED**  
**Formula:** `DiD = (Treatment after - Treatment before) - (Control after - Control before)`

> [!IMPORTANT]
> DiD = (Treatment_post - Treatment_pre) - (Control_post - Control_pre). Measures paired association in an exploratory pilot; does not prove causality.

## Category Summary

| Category | Effect Scope | Pairs | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD Mem (MB) | Mean DiD Error (%) | Mean DiD RPS | Mean DiD DB (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| replica_scaling | single_intervention | 1 | 23.01 | 42.845 | -8.073 | 17.363 | 0.0 | -2.39 | 21.8664 |
| cpu_limit_adjustment | single_intervention | 2 | -30.6535 | -134.578 | -46.193 | 1.5095 | 0.0 | 2.526 | -35.0768 |
| memory_limit_adjustment | single_intervention | 0 | None | None | None | None | None | None | None |
| combined_cpu_replica | combined_intervention | 2 | -16.2215 | -61.299 | -55.2285 | 16.488 | 0.0 | 1.8645 | -18.0388 |
