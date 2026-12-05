# CausalTwin-CloudLSTM-Attention — Phase 1 Dataset Discovery & Suitability Audit

**Date:** 2026-12-04  
**Mode:** Read-only local dataset discovery and schema verification

---

## 1. Dataset Suitability Decision Table

| Dataset | Available | Valid features | Episodes | Training suitability |
|---|---|---|---|---|
| `RCAEval` (`data/RCAEval/` & `data/processed/rcaeval/`) | **Yes** | `cpu` (`%`), `mem` (`MB`), `latency_p50` (`ms`), `latency_p90` (`ms`) | **735** (`526` train / `95` val / `114` test) | **SUITABLE** |
| `Cloud_Computing_Original` (`data/Cloud_Computing_Original/20240215.zip`) | **Yes** | `pod_usage.csv` has 3/3 constant metrics; rest are raw `.gz` logs | N/A | **NOT SUITABLE** |
| `OpenRCA 2.0` (`anon-ops/ops-lite`) | **No** | None locally | 0 | **NOT AVAILABLE** |
| `Alibaba microservice replica traces` | **No** | None locally | 0 | **NOT AVAILABLE** |
| `stage9c_pilot_v1` / `stage9c_followup_v1` | **Yes** (excluded) | Intervention experiments (`training_eligible=false`) | Excluded | **NOT SUITABLE** |

---

## 2. Detailed Findings

### A. `RCAEval` (`data/RCAEval/` & `data/processed/rcaeval/`) — **SUITABLE**
- **Source & Provenance:** `RE1` (375), `RE2` (270), `RE3` (90) across 3 microservice systems (`ob`: 245, `ss`: 245, `tt`: 245), 95 unique services, 735 total incident directories.
- **Preprocessed Partitions (`rcaeval_step2b_v1`):**
  - `train_timeseries.parquet`: `56,892,564` rows, `526` scenarios, `0` nulls.
  - `validation_timeseries.parquet`: `11,949,284` rows, `95` scenarios, `0` nulls.
  - `test_timeseries.parquet`: `9,823,856` rows, `114` scenarios, `0` nulls.
- **Splitting:** Group-disjoint by `family_key = system_id|root_cause_service|fault_type` (`split_manifest.csv`).
- **Metrics & Units:** `cpu` (`%`), `mem` (`MB`), `latency_p50` (`ms`), `latency_p90` (`ms`). Channels not present (`rps`, `error_rate`, `replicas`, `db_latency`) are **not fabricated**.

### B. `Cloud_Computing_Original` (`data/Cloud_Computing_Original/20240215.zip`) — **NOT SUITABLE**
- **File:** `672,237,705` B, SHA-256 `4137ba1dde704173d8c6ef25a1966238b860b5b5634528d997f8c041a1d80212`.
- **Finding:** Contains `5,662` archive entries (`2,748` data entries), of which only **1** file is a KPI CSV (`AIOps_data_20240215/KPI/ClouodCost/pod_usage.csv`). All 3 metric columns (`Total vCPU usage(vCPU)=16`, `Total memory usage(GB)=36`, `Total cost per hour(USD)=0.302412`) are **completely constant**; the remaining data files are raw `.gz` node logs.

### C. `OpenRCA 2.0` & `Alibaba` — **NOT AVAILABLE**
- Neither dataset is present anywhere in `C:\Users\DELL\Desktop\projects\CausalTwin`.
