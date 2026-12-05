# Stage 10.5 — Intervention Comparison

**Status:** **VERIFIED**

- Individual treatments (`single_intervention`): `replica_scaling`, `cpu_limit_adjustment`, `memory_limit_adjustment`
- Combined treatment (`combined_intervention`): `combined_cpu_replica` (never attributed to individual treatments)

| Intervention | Scope | Pairs | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD RPS |
|---|---|---:|---:|---:|---:|---:|
| replica_scaling | single_intervention | 1 | 7.056 | -22.969 | -31.497 | 0.165 |
| cpu_limit_adjustment | single_intervention | 0 | None | None | None | None |
| memory_limit_adjustment | single_intervention | 1 | -9.488 | -26.52 | -5.221 | 0.583 |
| combined_cpu_replica | combined_intervention | 0 | None | None | None | None |
