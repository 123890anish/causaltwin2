# RCAEval Step 2A — Training Feasibility Report (`training_feasibility_report.md`)

## 1. Per-Metric Feasibility Across All 735 Incidents (`1.0s` Native Sampling)

| Proposed Target Metric | Original Column | Usable Incidents | Total Rows (Incident-Level) | Min Len | Median Len | Max Len | Unit Consistency | Proposed `ctx_len / pred_len` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`cpu`** | `_cpu` | **735 / 735** | `995,164` | `607` | `1,441` | `4,201` | Consistent (`%`) | `256` / `12` (`1s`) |
| **`mem`** | `_mem` | **735 / 735** | `995,164` | `607` | `1,441` | `4,201` | Consistent (`bytes` -> `MB`) | `256` / `12` (`1s`) |
| **`latency_p90`** | `latency-90` | **685 / 735** | `786,636` | `607` | `1,441` | `1,801` | Consistent (`s` -> `ms`) | `256` / `12` (`1s`) |
| **`latency_p50`** | `latency-50` | **685 / 735** | `786,636` | `607` | `1,441` | `1,801` | Consistent (`s` -> `ms`) | `256` / `12` (`1s`) |
| **`latency_raw`** *(separate)* | `_latency` | **50 / 735** | `208,528` | `2,679` | `4,201` | `4,201` | `s` -> `ms` (different agg from p90) | `256` / `12` (`1s`) |
| **`workload`** | `_workload` | **685 / 735** | `786,636` | `607` | `1,441` | `1,801` | `UNKNOWN` (rate unit) | `256` / `12` (`1s`) |
| **`load_raw`** *(separate)* | `_load` | **50 / 735** | `208,528` | `2,679` | `4,201` | `4,201` | `UNKNOWN` | `256` / `12` (`1s`) |
| **`error_count_or_rate`** | `_error` | **708 / 735** | `956,257` | `607` | `1,441` | `4,201` | `UNKNOWN` (mostly constant `0.0`) | Exclude if `std <= 1e-9` |

- **Missing-Value Rate Overall:** `1.413%` (`1,892,452 / 133,915,029` cells), concentrated in `202` all-empty columns across `79` cases and sparse service columns.
- **Sequence Length Sufficiency:** At native `1.0s` sampling, `min_len = 607` comfortably exceeds `ctx_len + pred_len = 256 + 12 = 268` across **100% of usable incidents** (`607 >= 268`).
- *(Warning: Current `chronous/schemas.py` `FREQ="5s", CTX_LEN=192, PRED_LEN=24` requires `192 * 5s = 960s` context, which drops all `607s`-long cases if resampled to `5s`! Native `1s` or `2s` sampling with `ctx_len=256, pred_len=12` avoids dropping shorter cases.)*
