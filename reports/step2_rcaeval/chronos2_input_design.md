# RCAEval Step 2A — Chronos-2 Input Schema Design (`chronos2_input_design.md`)

## 1. Existing Chronos-2 Format vs. Canonical Representation
- **Existing `chronous/windows.py` expectation:** Per-item dictionary `{"target": np.ndarray (C, ctx_len) or (ctx_len,), "past_covariates": {...}, "future_covariates": {...}}` built from a **wide** DataFrame grouped by `item_id`.
- **Canonical Normalized Representation (Long-Format Staging Table):**
  Every cleaned RCAEval observation maps to:
  - `timestamp` (UTC ISO-8601)
  - `scenario_id` (e.g., `re2ob_checkoutservice_cpu_1`)
  - `system_id` (`ob`, `ss`, `tt`)
  - `service_id` (e.g., `checkoutservice`)
  - `metric_name` (`cpu`, `mem`, `latency_p90`, `latency_p50`, `workload`, `error_count_or_rate`)
  - `metric_value` (`float64`)
  - `metric_unit` (`%`, `MB`, `ms`, `UNKNOWN`)
  - `benchmark` (`RE1`, `RE2`, `RE3`)
  - `fault_type` (`cpu`, `mem`, `delay`, `loss`, `disk`, `socket`, `f1`–`f5`) — **evaluation/splitting metadata only, NEVER fed as a model input.**

## 2. Chronos-2 Forecasting Specification (Step 2A Proposal)
- **Target telemetry columns (multivariate):** `cpu` (`%`), `mem` (`MB`), `latency_p90` (`ms`) (with `latency_p50` and `workload` as secondary/optional targets).
- **Historical covariates:** Past-only values ($t \le t_0$) of co-located service metrics (`workload`, `cpu`, `mem`).
- **Known-future covariates:** **None** in RCAEval (RCAEval has no scheduled interventions or future-known control knobs; **never** pass `fault_active` or `inject_time.txt` into `future_covariates`).
- **Sampling frequency:** `1s` (native RCAEval `1.0s` resolution) or `5s` downsampled mean (note: at `1s`, `ctx_len=256` = `4.27 min` history and `pred_len=12` = `12s` horizon; at `5s`, `ctx_len=192` = `16 min` requires $\ge 960\text{s}$, which exceeds `min_len=607\text{s}`). **Therefore `1s` native resolution (`ctx_len=256`, `pred_len=12`) fits all 735 cases (`min=607 >= 268`)!**
