# CausalTwin AI — Step 1 Final Audit Summary

*Audit completed strictly read-only on 2026-12-03. No training, preprocessing, or checkpoint modifications were performed.*

## Dataset Inventory Summary

| Dataset | Downloaded | Verified | Schema Valid | Chronos-2 Compatible | Intervention Evidence | Status |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **RCAEval** (`data/RCAEval/`) | **Yes** (`735` cases, `3.44 GB` in HF) | **Yes** | **Partial** (`RE2`/`RE3` naming diffs) | **Yes** (observational only) | Fault observations only | **`READY FOR PREPROCESSING`** (schema unification + group split needed) |
| **Alibaba Replica Traces** (`dataset-replica-mcr-mt.csv`) | **Yes** (`44,903` rows, `8.18 MB`) | **Yes** | **Partial** (headerless, unsorted, `49` dups) | **Yes** (subset: `replicas`, `ms_time`, `call_rate`) | Configuration observations only | **`READY FOR SCHEMA VALIDATION`** (confirm Col 5/6 units & Col 1 `60s` grid) |
| **Cloud Computing / Lemma-RCA** (`20240215.zip`) | **Yes** (`641.1 MB`) | **Partial** | **No** (`latency_p95`/`error_rate` `std=0` in current parser) | **Partial** | Fault observations only | **`DOCUMENTATION REQUIRED`** |
| **OpenRCA 2.0** (`anon-ops/ops-lite`) | **No** (local `OpenRCA/` is 1.0 repo) | **No** (remote `6,374` files accessible) | **Unknown** | **Pending download** | Insufficient | **`ACCESS REQUIRED`** |
| **Google Online Boutique** (`microservices-demo`) | **Yes** (`364` source files, `12.75 MB`) | **Yes** | **N/A** (source code, `0` telemetry rows) | **No** (not telemetry) | Insufficient (until deployed) | **`NOT SUITABLE FOR THIS PURPOSE`** *(as a ready-made dataset; use as Stage 10 telemetry-generation testbed)* |

## Status Rationale
- **`READY FOR PREPROCESSING` (RCAEval):** All 735 cases, timestamps (`1.0s`), `inject_time.txt`, and `NaN`/constant-column counts are verified; next step is unifying `latency-90`/`workload` mapping and `(benchmark, service, fault)` group splitting.
- **`READY FOR SCHEMA VALIDATION` (Alibaba CSV):** All 44,903 rows and 7 columns match the Zenodo structure with 0 NaNs; next step is confirming exact Col 5/6 units and sorting/deduplicating.
- **`DOCUMENTATION REQUIRED` (Lemma-RCA):** Existing 30-file `.gz` parser yields zero-variance `latency_p95`/`error_rate`; full archive metric schema must be documented first.
- **`ACCESS REQUIRED` (OpenRCA 2.0):** `anon-ops/ops-lite` must be downloaded from Hugging Face; local `OpenRCA/` is only the 1.0 code repository.
- **`NOT SUITABLE FOR THIS PURPOSE` (Google Online Boutique):** Application source code and K8s/Docker manifests only—must be deployed and instrumented in Stage 10 to generate telemetry.

**STEP 1 COMPLETION STATUS:** Complete. It is safe to proceed to **Step 2: Schema Validation and Preprocessing Design** for **RCAEval** and **Alibaba CSV** (while downloading `anon-ops/ops-lite` in parallel if desired).
