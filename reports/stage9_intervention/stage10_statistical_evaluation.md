# Stage 10.4 — Statistical Evaluation

**Status:** **VERIFIED**

> [!WARNING]
> Two matched pairs per category (df=1, t_0.975=12.71) provide exploratory evidence only; confidence intervals are extremely wide and cannot establish statistical significance or generalization.

## Category Metrics

### replica_scaling (`single_intervention`, n=1)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|
| p50_ms | 7.056 | 7.056 | None | None | positive | True | (7.056, 7.056) |
| p90_ms | -22.969 | -22.969 | None | None | negative | True | (-22.969, -22.969) |
| cpu_quota_util_pct | -31.497 | -31.497 | None | None | negative | True | (-31.497, -31.497) |
| mem_mb | 19.193 | 19.193 | None | None | positive | True | (19.193, 19.193) |
| error_pct | 0.0 | 0.0 | None | None | zero | True | (0.0, 0.0) |
| rps | 0.165 | 0.165 | None | None | positive | True | (0.165, 0.165) |
| db_response_ms | -2.3496 | -2.3496 | None | None | negative | True | (-2.3496, -2.3496) |

### cpu_limit_adjustment (`N/A`, n=0)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|

### memory_limit_adjustment (`single_intervention`, n=1)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|
| p50_ms | -9.488 | -9.488 | None | None | negative | True | (-9.488, -9.488) |
| p90_ms | -26.52 | -26.52 | None | None | negative | True | (-26.52, -26.52) |
| cpu_quota_util_pct | -5.221 | -5.221 | None | None | negative | True | (-5.221, -5.221) |
| mem_mb | -5.157 | -5.157 | None | None | negative | True | (-5.157, -5.157) |
| error_pct | 0.0 | 0.0 | None | None | zero | True | (0.0, 0.0) |
| rps | 0.583 | 0.583 | None | None | positive | True | (0.583, 0.583) |
| db_response_ms | -3.052 | -3.052 | None | None | negative | True | (-3.052, -3.052) |

### combined_cpu_replica (`N/A`, n=0)

| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |
|---|---:|---:|---:|---|---|---|---:|

