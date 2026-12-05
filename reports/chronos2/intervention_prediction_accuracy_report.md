# CausalTwin AI — Intervention Prediction Accuracy Evaluation Report

**Date:** 2026-12-04  
**Models Evaluated:** `models/causaltwin_chronos2_lora_v1` (LoRA fine-tuned), `amazon/chronos-2` (pretrained), `naive_persistence`  
**Final Status:** **NOT VERIFIED — INSUFFICIENT INTERVENTION DATA**

---

## 1. Model & Schema Assessment

- **Action Conditioning:** Chronos-2 (`chronous/train.py`, `chronous/schemas.py`) accepts `past_covariates` and `future_covariates` (`replicas`, `cpu_limit`, `mem_limit`, `fault_active`) and generates distinct counterfactual predictions for `treatment` vs `control` future covariates.
- **Schema & Window Mismatch:** `models/causaltwin_chronos2_lora_v1` was trained on observational `Cloud_Computing_Original` with `ctx_len=192`, `pred_len=24`, and `targets=["cpu", "mem", "latency_p95", "error_rate", "rps"]`. Stage 9C measured episodes have `4` pre-intervention steps, `8` post-intervention steps, `cpu_quota_util_interval_pct`, and `latency_p50_ms`/`latency_p90_ms` (approximated onto the `latency_p95` channel for inference; `error_pct` was `0.0%` across all 6 pairs).

---

## 2. Valid Measured Intervention Episodes Used

Only reconciled valid matched pairs from `stage9c_pilot_v1/` (`1` pair) and `stage9c_followup_v1/` (`5` pairs) were evaluated (`6` pairs total; `pair_rep_01` excluded due to `sampling_time_gap_post_intervention`):

| Category | Effect Scope | Valid Independent Pairs | Gate Requirement (`>= 3`) | Verification Status |
|---|---|---:|---:|---|
| `replica_scaling` (`1 -> 2`) | `single_intervention` | `1` (`pair_fu_rep_01`) | `3` | **NOT VERIFIED** |
| `replica_scaling` (`2 -> 4`) | `single_intervention` | `0` | `3` | **NOT VERIFIED** |
| `cpu_limit_adjustment` (`0.25 -> 0.75`) | `single_intervention` | `2` (`pair_fu_cpu_01`, `pair_fu_cpu_02`) | `3` | **NOT VERIFIED** |
| `memory_limit_adjustment` (`96 -> 256 MB`) | `single_intervention` | `1` (`pair_mem_02`) | `3` | **NOT VERIFIED** |
| `combined_cpu_replica` (`(1, 0.25) -> (2, 0.5)`) | `combined_intervention` | `2` (`pair_fu_comb_01`, `pair_fu_comb_02`) | `3` | **NOT VERIFIED** |

---

## 3. Baseline Comparison: Post-Intervention Forecasting vs. Intervention-Effect Prediction

Evaluated on identical `n = 6` held-out episodes (`pre_intervention` `n=4` context -> `post_intervention` `n=8` horizon):

### Aggregate Across All 6 Valid Pairs

| Model | Mean Post-Intervention `macro_nmae_std` | Mean CPU Effect Error (`pp`) | Mean Latency Effect Error (`ms`) | Mean RPS Effect Error (`rps`) | CPU Dir. Acc. | Latency Dir. Acc. |
|---|---:|---:|---:|---:|---:|---:|
| `fine_tuned_chronos2` | `0.7300` | `22.80` | `258.25` | `4.73` | `1.00` (`6/6`) | `0.83` (`5/6`) |
| `pretrained_chronos2` | `0.7375` | `22.79` | `260.31` | `4.71` | `1.00` (`6/6`) | `0.83` (`5/6`) |
| `naive_persistence` | **`0.3342`** | `36.02` | **`76.85`** | **`1.96`** | `0.00` (`0/6`) | `0.00` (`0/6`) |

### Per-Episode Predicted vs. Actual Intervention Effects

`predicted_effect = predicted_treatment_post - predicted_control_post`  
`actual_effect = (treatment_post - treatment_pre) - (control_post - control_pre)`

| Pair ID | Category (`effect_scope`) | Model | `macro_nmae_std` | CPU Pred / Act / Err (`pp`) | Latency Pred / Act / Err (`ms`) | RPS Pred / Act / Err |
|---|---|---|---:|---:|---:|---:|
| `pair_fu_rep_01` | `replica_scaling` (`single_intervention`) | `fine_tuned_chronos2` | `0.1930` | `-5.31 / -8.07 / 2.76` | `-27.96 / +42.84 / 70.80` | `-0.95 / -2.39 / 1.44` |
| `pair_fu_rep_01` | `replica_scaling` (`single_intervention`) | `pretrained_chronos2` | `0.1946` | `-5.20 / -8.07 / 2.87` | `-28.58 / +42.84 / 71.43` | `-0.94 / -2.39 / 1.45` |
| `pair_fu_rep_01` | `replica_scaling` (`single_intervention`) | `naive_persistence` | `0.1281` | `0.00 / -8.07 / 8.07` | `0.00 / +42.84 / 42.84` | `0.00 / -2.39 / 2.39` |
| `pair_fu_cpu_01` | `cpu_limit_adjustment` (`single_intervention`) | `fine_tuned_chronos2` | `0.8521` | `-17.17 / -47.58 / 30.40` | `-430.35 / -154.11 / 276.24` | `-2.61 / +2.95 / 5.57` |
| `pair_fu_cpu_01` | `cpu_limit_adjustment` (`single_intervention`) | `pretrained_chronos2` | `0.8655` | `-16.84 / -47.58 / 30.74` | `-432.47 / -154.11 / 278.36` | `-2.60 / +2.95 / 5.56` |
| `pair_fu_cpu_01` | `cpu_limit_adjustment` (`single_intervention`) | `naive_persistence` | `0.4767` | `0.00 / -47.58 / 47.58` | `0.00 / -154.11 / 154.11` | `0.00 / +2.95 / 2.95` |
| `pair_fu_cpu_02` | `cpu_limit_adjustment` (`single_intervention`) | `fine_tuned_chronos2` | `0.9222` | `-3.43 / -44.81 / 41.39` | `-289.21 / -115.05 / 174.16` | `-4.81 / +2.10 / 6.91` |
| `pair_fu_cpu_02` | `cpu_limit_adjustment` (`single_intervention`) | `pretrained_chronos2` | `0.9352` | `-3.34 / -44.81 / 41.47` | `-292.29 / -115.05 / 177.24` | `-4.65 / +2.10 / 6.75` |
| `pair_fu_cpu_02` | `cpu_limit_adjustment` (`single_intervention`) | `naive_persistence` | `0.5598` | `0.00 / -44.81 / 44.81` | `0.00 / -115.05 / 115.05` | `0.00 / +2.10 / 2.10` |
| `pair_mem_02` | `memory_limit_adjustment` (`single_intervention`) | `fine_tuned_chronos2` | `0.4884` | `-6.27 / -5.22 / 1.05` | `-121.56 / -26.52 / 95.04` | `-1.13 / +0.58 / 1.71` |
| `pair_mem_02` | `memory_limit_adjustment` (`single_intervention`) | `pretrained_chronos2` | `0.4961` | `-6.23 / -5.22 / 1.01` | `-122.20 / -26.52 / 95.68` | `-1.14 / +0.58 / 1.72` |
| `pair_mem_02` | `memory_limit_adjustment` (`single_intervention`) | `naive_persistence` | `0.0540` | `0.00 / -5.22 / 5.22` | `0.00 / -26.52 / 26.52` | `0.00 / +0.58 / 0.58` |
| `pair_fu_comb_01` | `combined_cpu_replica` (`combined_intervention`) | `fine_tuned_chronos2` | `1.4878` | `-18.10 / -54.70 / 36.60` | `-856.31 / -94.71 / 761.60` | `-4.97 / +2.27 / 7.24` |
| `pair_fu_comb_01` | `combined_cpu_replica` (`combined_intervention`) | `pretrained_chronos2` | `1.4973` | `-18.49 / -54.70 / 36.21` | `-865.07 / -94.71 / 770.36` | `-5.03 / +2.27 / 7.30` |
| `pair_fu_comb_01` | `combined_cpu_replica` (`combined_intervention`) | `naive_persistence` | `0.4003` | `0.00 / -54.70 / 54.70` | `0.00 / -94.71 / 94.71` | `0.00 / +2.27 / 2.27` |
| `pair_fu_comb_02` | `combined_cpu_replica` (`combined_intervention`) | `fine_tuned_chronos2` | `0.4366` | `-31.14 / -55.75 / 24.61` | `-199.56 / -27.89 / 171.68` | `-4.05 / +1.46 / 5.51` |
| `pair_fu_comb_02` | `combined_cpu_replica` (`combined_intervention`) | `pretrained_chronos2` | `0.4366` | `-31.28 / -55.75 / 24.47` | `-196.65 / -27.89 / 168.77` | `-3.99 / +1.46 / 5.45` |
| `pair_fu_comb_02` | `combined_cpu_replica` (`combined_intervention`) | `naive_persistence` | `0.3865` | `0.00 / -55.75 / 55.75` | `0.00 / -27.89 / 27.89` | `0.00 / +1.46 / 1.46` |

---

## 4. Key Findings & Statistical Limitations

1. **Ordinary vs. Intervention Prediction:** While `fine_tuned_chronos2` and `pretrained_chronos2` capture the **direction** of CPU utilization relief (`100%` directional accuracy, `22.80 pp` vs `36.02 pp` effect error for `naive_persistence`), they **fail to beat `naive_persistence`** on post-intervention `macro_nmae_std` (`0.7300` vs `0.3342`), latency effect error (`258.25 ms` vs `76.85 ms`, severely over-predicting latency drops), and RPS effect error (`4.73 rps` vs `1.96 rps`).
2. **LoRA Checkpoint vs. Pretrained:** `models/causaltwin_chronos2_lora_v1` (fine-tuned only on observational `Cloud_Computing_Original` data) performs virtually identically to `amazon/chronos-2` (`0.7300` vs `0.7375` macro NMAE).
3. **Insufficient Sample Size:** With `n <= 2` independent pairs per category (`df <= 1`), confidence intervals cannot establish statistical significance or generalization, and `eval_verified` must remain `False`.

**FINAL STATUS: NOT VERIFIED — INSUFFICIENT INTERVENTION DATA**
