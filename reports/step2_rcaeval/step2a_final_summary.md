# CausalTwin AI — Step 2A Final Summary (`step2a_final_summary.md`)

1. **Step 1 Reproduction:** All Step 1 statistics (`735` dirs, `995,164` rows, `1.413%` NaNs, `202` empty cols, `10,451` constant cols, `1.0s` sampling) were **100% reproduced**.
2. **Column Equivalence:** `latency-90` (`685` cases), `latency-50` (`685`), `_cpu` (`735`), `_mem` (`735`), and `_workload` (`685`) are consistent across `RE1/RE2/RE3`; the `50` RE1-OB cases using `_latency` and `_load` are kept separate (`latency_raw`, `load_raw`).
3. **Unknown Units:** `_workload`, `_load`, `_error`, and `_diskio` have `UNKNOWN` exact units.
4. **Constant-Column & Missingness Refinements:**
   - Constant columns (`10,451`) are separated into non-target metadata (e.g., `_socket`: `4,835`, mostly non-zero constant) vs excluded constant targets (`_error`: `2,951` all-zero, `_diskio`: `1,336` all-zero).
   - Missingness occurs in **contiguous blocks** (`med_max_contig_run = 2` for `_cpu`, `80` for `latency-90`/`latency-50`, `1,341` for `_mem`), so short gaps (`<= 5` steps) are interpolated and longer gaps are handled by **contiguous segment slicing** ($\ge 268$ rows) rather than a blind 30% drop threshold.
5. **Leakage-Free Cross-Benchmark Split:** `65 / 127` `(system | root_cause_service | fault_type)` families span multiple suites (`RE1/RE2/RE3`). Grouping by `system | root_cause_service | fault_type` (`127` families) yields Train `88` (`526`), Val `19` (`95`), Test `20` (`114`) with **`0` cross-split family overlap**.
6. **Intervention Distinction:** RCAEval provides **observational fault telemetry only**—not measured `before -> action -> after` remediation outcomes.
7. **Readiness:** **RCAEval is READY FOR PREPROCESSING IMPLEMENTATION.**

**STEP 2A STATUS:** Complete (validation & design refined with cross-benchmark grouping, constant-column taxonomy, and contiguous-NaN analysis; no models trained, no existing files modified). Safe to proceed to **Step 2B** or preprocessing implementation when directed.
