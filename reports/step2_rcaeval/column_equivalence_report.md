# RCAEval Step 2A — Column Equivalence Report (`column_equivalence_report.md`)

## 1. Latency Columns: `_latency` vs `latency-90` vs `latency-50`
- **Coverage Split:** `50` cases (RE1-OB) have `_latency`; `685` cases (`325` RE1 + `270` RE2 + `90` RE3) have `latency-90` and `latency-50`. **0** cases contain both (`50 + 685 = 735`).
- **Empirical Distributions:**
  - `RE1 _latency`: median **`0.0867s`**, max **`0.2180s`**
  - `RE1 latency-90`: median **`0.0049s`**, max **`0.0082s`**
  - `RE2 latency-90`: median **`0.0054s`**, max **`0.0098s`**
  - `RE3 latency-90`: median **`0.0047s`**, max **`0.0085s`**
  - `RE1/RE2/RE3 latency-50`: median **`0.0031–0.0032s`**
- **Conclusion:**
  - `latency-90` across RE1, RE2, and RE3 is **equivalent** (90th-percentile service latency in seconds).
  - `latency-50` across RE1, RE2, and RE3 is **equivalent** (50th-percentile service latency in seconds).
  - `_latency` (50 RE1 cases) has a ~17× higher median (`0.0867s` vs `0.0049s`) and is **not** empirically equivalent to `latency-90` or `latency-50`. It must remain separate (`latency_raw`) unless exact aggregation metadata is verified.

## 2. Request / Volume Columns: `_load` vs `_workload`
- **Coverage Split:** `50` RE1 cases have `_load`; `685` cases (`325` RE1 + `270` RE2 + `90` RE3) have `_workload`.
- **Empirical Distributions:**
  - `RE1 _load`: median **`36.0`**, max **`155.0`**
  - `RE1 _workload`: median **`52.0`**, max **`128.0`**
  - `RE2 _workload`: median **`13.067`**, max **`15.467`** (fractional values indicate rate averaging)
  - `RE3 _workload`: median **`5.333`**, max **`6.9665`** (fractional values indicate rate averaging)
- **Conclusion:** `_workload` is consistent across RE2/RE3 (fractional rates) and RE1 (685 cases total), while `_load` appears only in the 50 RE1 cases. Because exact denominator intervals (`req/s` vs `req/window`) are `UNKNOWN`, `_load` and `_workload` should be mapped separately (`load_raw` vs `workload`) rather than assumed identical.

## 3. Resource Columns: `_cpu`, `_mem`, `_error`, `_socket`, `_diskio`
- `_cpu` (`735/735`) and `_mem` (`735/735`, bytes) are structurally equivalent across all 3 suites.
- `_socket` and `_diskio` exist only in RE2 & RE3 (`360` cases).
