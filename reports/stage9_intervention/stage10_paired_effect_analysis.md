# Stage 10.2 & 10.3 — Treatment/Control & Paired Difference-in-Differences Analysis

**Status:** **VERIFIED**  
**Formula:** `DiD = (Treatment after - Treatment before) - (Control after - Control before)`

> [!IMPORTANT]
> DiD = (Treatment_post - Treatment_pre) - (Control_post - Control_pre). Measures paired association in an exploratory pilot; does not prove causality.

## Category Summary

| Category | Effect Scope | Pairs | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD Mem (MB) | Mean DiD Error (%) | Mean DiD RPS | Mean DiD DB (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| replica_scaling | single_intervention | 1 | 7.056 | -22.969 | -31.497 | 19.193 | 0.0 | 0.165 | -2.3496 |
| cpu_limit_adjustment | single_intervention | 0 | None | None | None | None | None | None | None |
| memory_limit_adjustment | single_intervention | 1 | -9.488 | -26.52 | -5.221 | -5.157 | 0.0 | 0.583 | -3.052 |
| combined_cpu_replica | combined_intervention | 0 | None | None | None | None | None | None | None |
