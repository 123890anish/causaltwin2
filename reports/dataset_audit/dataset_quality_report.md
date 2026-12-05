# CausalTwin AI — Data Quality Verification Report (`Step 1`)

*All checks executed read-only on unmodified local datasets.*

## 1. RCAEval (`data/RCAEval/` — 735 `metrics.parquet` files, `995,164` rows, `133,915,029` cells)

| # | Quality Check | Observed Result |
| :-: | :--- | :--- |
| 1 | **Missing values (`NaN`)** | **`486 / 735` cases (`66.1%`)** contain `NaN`s; **`1,892,452 / 133,915,029` cells (`1.413%`)** missing. |
| 2 | **Duplicate rows** | **`0 / 735`** cases. |
| 3 | **Duplicate timestamps** | **`0 / 735`** cases. |
| 4 | **Irregular sampling intervals** | **`0 / 735`** cases (`diffs != median` was `False` across all 735 files). |
| 5 | **Invalid timestamps** | **`0 / 735`** cases. |
| 6 | **Infinite numeric values (`inf`/`-inf`)** | **`0 / 735`** cases. |
| 7 | **Constant-valued columns** | **`734 / 735` cases** contain at least one constant column (**`10,451`** constant columns total). |
| 8 | **Entirely empty columns (100% `NaN`)** | **`79 / 735` cases** contain completely empty columns (**`202`** empty columns total). |
| 9 | **Negative values where invalid** | **`0 / 735`** cases. |
| 10 | **Inconsistent units** | **Yes:** memory in bytes vs MB; latency in seconds vs ms across suites. |
| 11 | **Inconsistent column names** | **Yes:** `RE1` mixes `_latency`/`_load` with `latency-50`/`latency-90`/`workload`; `RE2` & `RE3` use `latency-50`/`latency-90`/`workload`/`socket`/`diskio` exclusively. |
| 12 | **Unsorted timestamps** | **`0 / 735`** cases (all monotonically increasing). |
| 13 | **Different sampling intervals between files** | **`0` variation** — all `735` files have median $\Delta t = 1.0\text{s}$. |

### `inject_time.txt` Alignment (`735` cases)
- Out-of-range `inject_time`: **`0 / 735`**
- Cases with `< 60` pre-inject (normal) rows: **`0 / 735`**
- Cases with `< 60` post-inject (faulty) rows: **`0 / 735`**

---

## 2. Alibaba Cloud Replica Traces (`C:\Users\DELL\Downloads\dataset-replica-mcr-mt.csv` — `44,903` rows × `7` cols)

| # | Quality Check | Observed Result |
| :-: | :--- | :--- |
| 1 | **Missing values (`NaN`)** | **`0`** (`0.0%`). |
| 2 | **Duplicate rows** | **`49` duplicate rows** (`0.109%`). |
| 3 | **Duplicate timestamps** | Expected across microservices/containers (`390` unique Col 1 buckets across `44,903` rows). |
| 4 | **Irregular sampling intervals** | Sorted unique Col 1 buckets have uniform **`60,000 ms` (`60s`)** diffs. |
| 5 | **Invalid timestamps** | **`0`** (`Col 0`: `3,758`–`15,894,572`; `Col 1`: `0`–`25,140,000`). |
| 6 | **Infinite numeric values** | **`0`**. |
| 7–8 | **Constant / Empty columns** | **`0`**. |
| 9 | **Negative values** | **`0`** across all numeric columns (`0, 1, 4, 5, 6`). |
| 10–11 | **Units / Column names** | **Headerless CSV**; Col 5 (`0.2667`–`11,642.0`) and Col 6 (`2.5`–`133,197.0`) units need confirmation from Zenodo `14245634`. |
| 12 | **Unsorted timestamps** | **Yes:** `Col 0` and `Col 1` are **not** globally monotonically sorted (`False`). |
| 13 | **Cross-file interval differences** | Single CSV file (`60,000 ms` Col 1 grid). |

---

## 3. OpenRCA, Lemma-RCA & Online Boutique
- **OpenRCA (local):** `0` telemetry rows (code repository only; `anon-ops/ops-lite` not downloaded).
- **Online Boutique:** `0` telemetry rows (application source code & manifests only).
- **Lemma-RCA (`data/Cloud_Computing_Original/20240215.zip`):** When sampled via `chronous/dataset.py` (`max_gz_files=30`), `latency_p95` and `error_rate` exhibited `std=0.0` (constant zero).
