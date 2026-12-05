# RCAEval Step 2A — Complete Schema Mapping (`schema_mapping.md`)

*Read-only validation across all 735 incident directories in `data/RCAEval/`. Units not empirically or officially verified are marked `UNKNOWN`.*

## 1. Independent Step 1 Verification
All Step 1 audit counts were **reproduced 100%**:
- Incidents: **`735`** (`RE1: 375`, `RE2: 270`, `RE3: 90`)
- Total metric rows: **`995,164`**; total cells: **`133,915,029`**
- Columns per file: min `50`, median `76`, max `377`
- Missing values: **`1,892,452` cells (`1.413%`)** across **`486 / 735` cases (`66.1%`)**
- Empty columns (100% `NaN`): **`202`** columns across **`79 / 735` cases**
- Constant columns: **`10,451`** columns across **`734 / 735` cases**
- Timestamp validity & sampling: `0` invalid, `0` duplicates, `100%` sorted, uniform **`1.0s`** median interval across all `735` cases.

## 2. Complete Column & Unit Mapping Table

| Original Column Pattern | Normalized Name | Benchmarks | Data Type | Unit | Conversion Required | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `time` | `timestamp` | RE1, RE2, RE3 | `int64` -> UTC `datetime64` | Unix `s` | Yes (`unit="s", utc=True`) | Uniform `1.0s` step |
| `<svc>_cpu` | `cpu` | RE1, RE2, RE3 (735) | `float64` | `%` | No | `med`: 4.22 (RE1), 0.74 (RE2), 0.53 (RE3) |
| `<svc>_mem` | `mem` | RE1, RE2, RE3 (735) | `float64` | `bytes` -> `MB` | Yes (`/ (1024 * 1024)`) | `med`: ~33.9M–40.6M bytes (~32–39 MB) |
| `<svc>_latency-90` | `latency_p90` | RE1 (325), RE2 (270), RE3 (90) | `float64` | `s` -> `ms` | Yes (`* 1000.0`) | `med`: 0.0047–0.0054s (4.7–5.4 ms) |
| `<svc>_latency-50` | `latency_p50` | RE1 (325), RE2 (270), RE3 (90) | `float64` | `s` -> `ms` | Yes (`* 1000.0`) | `med`: 0.0031–0.0032s (3.1–3.2 ms) |
| `<svc>_latency` | `latency_raw` | RE1 only (50 cases) | `float64` | `s` -> `ms` | Yes (`* 1000.0`) | `med`: 0.0867s (86.7 ms); **not** merged with `latency-90` |
| `<svc>_workload` | `workload` | RE1 (325), RE2 (270), RE3 (90) | `float64` | `UNKNOWN` | No (keep distinct) | `med`: 52.0 (RE1), 13.07 (RE2), 5.33 (RE3) |
| `<svc>_load` | `load_raw` | RE1 only (50 cases) | `float64` | `UNKNOWN` | No (keep distinct) | `med`: 36.0; disjoint 50 RE1 cases |
| `<svc>_error` | `error_count_or_rate` | RE1, RE2, RE3 (708) | `float64` | `UNKNOWN` | No | Often `0.0` outside fault windows |
| `<svc>_socket` | `socket_count` | RE2, RE3 (360) | `int64`/`float64` | `count` | No | `med`: `4.0`; absent in RE1 |
| `<svc>_diskio` | `diskio` | RE2, RE3 (360) | `float64` | `UNKNOWN` | No | Absent in RE1 |
