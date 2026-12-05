# RCAEval Step 2A — Data Cleaning Rules (`data_cleaning_rules.md`)

*Design specification only — not yet applied to `data/RCAEval/`.*

## 1. Constant-Column Taxonomy (Issue 2 Resolution — `10,451` Constant Columns)
Measured breakdown across all 735 `metrics.parquet` files:
- **`_socket` (`4,835` cols: `4,817` non-zero constant, `18` zero):** Retain as **static metadata / historical context**, not a forecasting target.
- **`_error` (`2,951` cols: `2,951` all-zero):** Exclude from forecasting targets; optionally keep as metadata/inactive indicator.
- **`_diskio` (`1,336` cols: `1,336` all-zero):** Exclude from forecasting targets.
- **`_mem` (`826` non-zero constant), `_workload` (`133`), `latency-50` (`66`), `_load` (`51`), `latency-90` (`51`):** Exclude from **forecasting targets** when `std <= 1e-9`, while retaining non-empty constant columns as optional metadata.

## 2. Empirical Missing-Value Structure (Issue 3 Resolution — `1,892,452` NaNs)
- Column NaN-fraction distribution across the `5,997` columns with NaNs:
  - `(0%, 5%]`: **`3,551`** columns
  - `(5%, 30%]`: **`753`** columns
  - `(30%, 99.9%]`: **`1,491`** columns
  - `100%` empty: **`202`** columns
- Contiguity by metric:
  - `_cpu` (`0.07%` NaN): `med_max_contig_run = 2` (tiny short gaps)
  - `_workload` (`0.14%` NaN): `med_max_contig_run = 36`
  - `latency-90` / `latency-50` (`5.41%` NaN): `med_max_contig_run = 80`, `med_num_runs = 2` (long contiguous blackout blocks)
  - `_mem` (`0.30%` NaN): `med_max_contig_run = 1,341` (nearly whole-series missing when absent)

## 3. Explicit Cleaning Rules

| # | Issue | Proposed Rule | Impact on Chronos-2 Training |
| :-: | :--- | :--- | :--- |
| 1 | **Short vs. long NaN gaps** | Interpolate only short gaps (`max_contig_gap <= 5` steps, causal/interior only). For long contiguous NaN blocks (`> 5` steps, e.g., 80s latency blackouts), **slice contiguous valid segments** ($\ge 268$ rows) instead of blind interpolation or a blind 30% cutoff. | Preserves critical service latency series without fabricating 80s of fake values. |
| 2 | **Entirely empty columns** (`202` cols) | Always drop `100%`-NaN columns. | Removes zero-information series. |
| 3 | **Constant columns** (`10,451` cols) | Separate targets from metadata: exclude constant series from **forecasting targets**, but retain meaningful constant covariates/metadata (e.g., `_socket`). | Prevents `MAE = 0.0` target inflation without discarding system metadata. |
| 4 | **Duplicate / irregular timestamps** | Assert unique, monotonic `1.0s` grid (`0` duplicates/irregularities observed). | Ensures uniform patch alignment. |
| 5 | **Invalid numeric values** | Coerce non-numeric to `NaN` and reject `±inf` (`0` observed). | Prevents `NaN`/`inf` gradients. |
| 6 | **Unit normalization** | `_mem`: `bytes -> MB` (`/ 1048576`); `latency-90`/`latency-50`/`_latency`: `s -> ms` (`* 1000`). Keep `UNKNOWN`-unit `_workload`/`_load` separate. | Balances multi-target loss scales. |
| 7 | **Sequence length & unusable incidents** | Require valid contiguous segment length $\ge 268$ (`ctx_len=256 + pred_len=12` at `1s`). Exclude an incident only if zero valid target series remain. | Maximizes clean observational coverage. |
