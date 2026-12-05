# Stage 10.4 — Statistical Evaluation

**Status:** **VERIFIED**

> [!WARNING]
> Two matched pairs per category (df=1, t_0.975=12.71) provide exploratory evidence only; confidence intervals are extremely wide and cannot establish statistical significance or generalization.

## Category Metrics

### replica_scaling (`single_intervention`, n=1)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|
| p50_ms | 23.01 | 23.01 | None | None | positive | True | (23.01, 23.01) |
| p90_ms | 42.845 | 42.845 | None | None | positive | True | (42.845, 42.845) |
| cpu_quota_util_pct | -8.073 | -8.073 | None | None | negative | True | (-8.073, -8.073) |
| mem_mb | 17.363 | 17.363 | None | None | positive | True | (17.363, 17.363) |
| error_pct | 0.0 | 0.0 | None | None | zero | True | (0.0, 0.0) |
| rps | -2.39 | -2.39 | None | None | negative | True | (-2.39, -2.39) |
| db_response_ms | 21.8664 | 21.8664 | None | None | positive | True | (21.8664, 21.8664) |

### cpu_limit_adjustment (`single_intervention`, n=2)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|
| p50_ms | -30.6535 | -30.6535 | 8.9852 | (-111.3824, 50.0754) | negative | True | (-37.007, -24.3) |
| p90_ms | -134.578 | -134.578 | 27.6196 | (-382.7302, 113.5742) | negative | True | (-154.108, -115.048) |
| cpu_quota_util_pct | -46.193 | -46.193 | 1.9544 | (-63.753, -28.633) | negative | True | (-47.575, -44.811) |
| mem_mb | 1.5095 | 1.5095 | 1.149 | (-8.8143, 11.8333) | positive | True | (0.697, 2.322) |
| error_pct | 0.0 | 0.0 | 0.0 | (0.0, 0.0) | zero | True | (0.0, 0.0) |
| rps | 2.526 | 2.526 | 0.6053 | (-2.9123, 7.9643) | positive | True | (2.098, 2.954) |
| db_response_ms | -35.0768 | -35.0768 | 7.6697 | (-103.9864, 33.8328) | negative | True | (-40.5001, -29.6535) |

### memory_limit_adjustment (`N/A`, n=0)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|

### combined_cpu_replica (`combined_intervention`, n=2)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|
| p50_ms | -16.2215 | -16.2215 | 22.078 | (-214.5844, 182.1414) | negative | True | (-31.833, -0.61) |
| p90_ms | -61.299 | -61.299 | 47.2531 | (-485.8514, 363.2534) | negative | True | (-94.712, -27.886) |
| cpu_quota_util_pct | -55.2285 | -55.2285 | 0.7403 | (-61.8802, -48.5768) | negative | True | (-55.752, -54.705) |
| mem_mb | 16.488 | 16.488 | 2.2246 | (-3.4989, 36.4749) | positive | True | (14.915, 18.061) |
| error_pct | 0.0 | 0.0 | 0.0 | (0.0, 0.0) | zero | True | (0.0, 0.0) |
| rps | 1.8645 | 1.8645 | 0.5706 | (-3.2625, 6.9915) | positive | True | (1.461, 2.268) |
| db_response_ms | -18.0388 | -18.0388 | 16.9419 | (-170.2559, 134.1784) | negative | True | (-30.0185, -6.059) |

