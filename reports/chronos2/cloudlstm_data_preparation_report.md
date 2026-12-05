# CausalTwin-CloudLSTM-Attention — Data Preparation Report

**Date:** 2026-12-04  
**Package:** `causaltwin/cloudlstm/` (`schema.py`, `preprocessing.py`, `splitting.py`, `normalization.py`, `windows.py`, `loaders.py`, `dataset.py`)

---

## 1. Canonical Telemetry Schema & Leakage Controls (`schema.py`)

- **RCAEval Target Channels (`RCAEVAL_TARGET_FEATURES`):** `("cpu", "mem", "latency_p50", "latency_p90")` with units `{"cpu": "%", "mem": "MB", "latency_p50": "ms", "latency_p90": "ms"}`.
- Unavailable channels (`rps`, `error_rate`, `replicas`, `db_latency`) are **not fabricated**.
- `check_missing_feature_leakage()` rejects future-derived or label columns (`inject_time`, `fault_type`, `root_cause_service`, `root_cause_label`, `fault_active`, `is_fault_window`, `eval_verified`, `post_intervention_label`).

## 2. Timestamp, Missingness, Splitting, Normalization & Windows

- **Timestamp Validation (`preprocessing.py`):** `validate_timestamps_and_sampling()` checks UTC parsing, monotonic ordering, duplicates, and sampling gaps without fabricating timestamps.
- **Missing Values (`preprocessing.py`):** `handle_missing_values()` records `obs_mask` (`0` for non-finite, `1` for finite), never imputes entire missing episodes, and never uses future observations to fill past inputs.
- **Episode-Aware Splitting (`splitting.py`):** `split_episodes_disjoint()` splits strictly by episode/family group, fails closed if `< 3` independent groups exist, and verifies zero overlap across train/val/test.
- **Training-Only Normalization (`normalization.py`):** `TrainOnlyStandardScaler` fits `mean`, `std`, and `iqr` strictly on masked training observations (`fitted_on_train_only=True`).
- **Window Generation (`windows.py`):** `generate_episode_windows()` generates `(X, Y, X_mask, Y_mask)` strictly within single episodes (`context_length=256`, `prediction_horizon=12`, `stride=12`), recording `episode_id`, `service_id`, and window timestamps.
- **RCAEval Run Counts (`loaders.py`):** `120` train series (`4,560` windows), `40` validation series (`1,520` windows), `40` test series (`1,520` windows across `5` held-out test episodes).
