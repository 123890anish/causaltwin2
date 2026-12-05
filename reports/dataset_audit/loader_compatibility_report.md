# CausalTwin AI — Existing Loader Compatibility Audit (`Step 1`)

*Inspected without modifying any loader code.*

## 1. `backend/causal_engine/rcaeval.py`
- **Correctly loaded:** Discovers all **`735 / 735`** directories (`discover_rcaeval_incidents`).
- **Ignored / missed columns:** `load_incident_window` only checks `_latency`, `_cpu`, `_mem` suffixes, missing `latency-90` / `latency-50` and `workload` across all **270 `RE2`**, **90 `RE3`**, and most **`RE1`** cases.
- **Ignored files:** `logs.parquet` (`359` files) and `traces.parquet` (`240` files) are completely ignored.
- **Hardcoded limits:** `train_and_evaluate` defaults to `train_limit=6, eval_limit=6` (`12 / 735` cases).
- **Data leakage in splitting:** Splits `trial <= 3` into train and `trial >= 4` into eval, leaking repetitions of the exact same `(benchmark, root_cause_service, fault_type)` scenario across train and eval.

## 2. `chronous/dataset.py` — `load_rcaeval_dataset` & `split_by_episode`
- **Hardcoded limits:** Defaults to `max_incidents=30` (`20` in recent run) and keeps at most `4` services per episode.
- **Ignored / discarded cases:** Requires `f"{svc}_latency"`, silently skipping all `RE2`, `RE3`, and `RE1` cases that use `latency-90` / `latency-50`.
- **Future-data leakage risk:** Sets `fault_active = (time >= inject_ts)` as an action covariate.
- **Repetition leakage:** `split_by_episode` splits by `episode_id` (trial directory), allowing trials `_1`, `_2`, `_3` of the same scenario into separate splits.
- **Silent imputation:** `clean_and_resample` runs `interpolate(limit=3)` on targets and `ffill()` on actions without recording missingness masks.

## 3. `chronous/dataset.py` — `load_cloud_computing_dataset` (`20240215.zip`)
- **Hardcoded archive member limit:** `_parse_cloudwatch_gz_members` reads only `[:30]` `.gz` files under `/Metrics/pod/` (`max_gz_files=30`), leaving `latency_p95` and `error_rate` constant (`0.0`).

## 4. Alibaba CSV, OpenRCA 2.0 & Online Boutique
- **Alibaba CSV (`dataset-replica-mcr-mt.csv`):** **No loader exists** in CausalTwin.
- **OpenRCA 2.0 (`anon-ops/ops-lite`):** **No loader exists** (and dataset is not downloaded locally).
- **Online Boutique (`microservices-demo`):** **No telemetry collector/loader exists** (source code only).
