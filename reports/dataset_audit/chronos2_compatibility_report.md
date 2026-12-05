# CausalTwin AI — Chronos-2 Compatibility Report (`Step 1`)

## 1. Installed Chronos-2 Stack & CausalTwin Configuration
- Package: `chronos-forecasting >= 2.1` (`amazon/chronos-2`, 120M-parameter encoder-only Transformer with quantile regression head `[0.1, 0.5, 0.9]`).
- Current CausalTwin defaults (`chronous/schemas.py`): `TARGETS = ["cpu", "mem", "latency_p95", "error_rate", "rps"]`, `ACTIONS = ["replicas", "cpu_limit", "mem_limit", "fault_active"]`, `CTX_LEN = 192`, `PRED_LEN = 24`, `FREQ = "5s"`, `MIN_LEN = 256`.

## 2. Dataset-by-Dataset Chronos-2 Assessment

| Dataset | Forecastable Numerical Columns | Historical Covariates | Alignment & Sampling | Context & Horizon Sufficiency | Leakage Risks | Intended Roles |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RCAEval** (`735` cases) | `cpu`, `mem`, `latency-90`/`latency-50`/`_latency`, `workload`/`_load`, `error`, `socket`, `diskio` | Past-only service metrics (never `fault_active` in live forecasting!) | Aligned on `time` at **`1.0s`** (`0` duplicate/unsorted timestamps) | `607`–`4,201` rows per case ($\ge 60$ pre-inject, $\ge 60$ post-inject); sufficient for `ctx=256, pred=12` | 1. `fault_active = (time >= inject_ts)` leaks future fault timing if placed in `future_covariates`. 2. Trial-repetition leakage across splits (`192` groups vs `735` trials). | **Forecasting training (observational), Forecasting evaluation, Root-cause evaluation, Historical observational telemetry** |
| **Alibaba CSV** (`dataset-replica-mcr-mt.csv`) | `ms_time` (Col 5), `call_rate` (Col 6), `replicas` (Col 4) | Historical `replicas` and `call_rate` (after sorting & deduplicating `49` rows) | `390` unique `60,000 ms` (`60s`) buckets across `381` MS IDs | Long series up to `390` buckets; needs per-MS length check for `ctx=256, pred=12` | Unsorted raw rows must be sorted by timestamp per `microservice_id` before windowing | **Forecasting training (subset targets), Forecasting evaluation, Historical observational telemetry** |
| **OpenRCA 2.0** (`anon-ops/ops-lite`) | *Pending download* (`normal_metrics`, `abnormal_metrics`) | *Pending download* | *Pending download* | *Pending download* | Must exclude `label.json`, `injection.json`, `causal_graph.json` from inputs | **Forecasting evaluation, Root-cause evaluation, Historical observational telemetry** (once downloaded) |
| **Lemma-RCA** (`20240215.zip`) | `cpu`, `mem`, `rps` (only partial in current 30-file parse) | `cpu`, `mem` | `60s` bucketed | Partial | `latency_p95` and `error_rate` constant `0.0` in current parser | **DOCUMENTATION REQUIRED** before full use |
| **Google Online Boutique** | None (`0` collected rows) | None | N/A | N/A | N/A | **New telemetry generation testbed** |

## 3. Current Covariate Handling Audit
- `chronous/windows.py` builds `past_covariates` and `future_covariates` from `ACTIONS`.
- **Hazard:** On RCAEval, `replicas`, `cpu_limit`, `mem_limit` are constant placeholders (`1.0`, `1.0`, `512.0`), while `fault_active` is derived from `inject_time.txt`. Therefore, RCAEval **cannot** teach Chronos-2 how real remediation actions (`replicas`, `cpu_limit`, `mem_limit`) affect recovery—it only provides **observational** fault trajectories.
