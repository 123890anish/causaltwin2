# CausalTwin-CloudLSTM-Attention — Held-Out Evaluation Report

**Date:** 2026-12-04  
**Checkpoint:** `models/causaltwin_cloudlstm_v1/`  
**Evaluation Gate:** `eval_verified: false` (**NOT APPROVED** — did not beat Naive Persistence)

---

## 1. Held-Out Test Configuration

- **Test Set:** `1,520` windows across `5` held-out `RCAEval` test episodes (`18,240` valid observations per metric), evaluated on identical intersected finite masks (`device=cpu`, inference latency `0.7792 s` for `1,520` windows).

## 2. Per-Metric Comparison (CloudLSTM vs. Naive Persistence)

| Metric | Model | MAE | RMSE | NMAE (std) | NMAE (IQR) | sMAPE (%) | Valid Count |
|---|---|---:|---:|---:|---:|---:|---:|
| `cpu` (%) | CloudLSTM | `1.424888` | `2.885340` | `0.252170` | `0.214515` | `44.3065` | `18,240` |
| `cpu` (%) | **Naive Persistence** | **`0.150334`** | **`0.393915`** | **`0.026605`** | **`0.022633`** | **`5.1141`** | `18,240` |
| `mem` (MB) | CloudLSTM | `5.259642` | `9.621566` | `0.207456` | `0.155950` | `20.2140` | `18,240` |
| `mem` (MB) | **Naive Persistence** | **`0.107336`** | **`0.399737`** | **`0.004234`** | **`0.003183`** | **`0.4032`** | `18,240` |
| `latency_p50` (ms) | CloudLSTM | `125.262849` | `364.380435` | `4.335620` | `40.824531` | `82.5367` | `18,240` |
| `latency_p50` (ms) | **Naive Persistence** | **`2.090053`** | **`8.488147`** | **`0.072341`** | **`0.681171`** | **`2.2738`** | `18,240` |
| `latency_p90` (ms) | CloudLSTM | `268.543509` | `673.387590` | `3.722995` | `19.793376` | `56.7887` | `18,240` |
| `latency_p90` (ms) | **Naive Persistence** | **`9.548219`** | **`32.564261`** | **`0.132373`** | **`0.703765`** | **`3.1925`** | `18,240` |

- **Macro Normalized Scores:**
  - `CloudLSTM`: `macro_nmae_std = 2.129560`, `macro_nmae_iqr = 15.247093`
  - `Naive Persistence`: `macro_nmae_std = 0.058888`, `macro_nmae_iqr = 0.352688`
- **Chronos-2 Note:** `verify_chronos_model_artifact()` remains `eval_verified=false`; Chronos-2 weights were not modified.

## 3. Gate Decision & Diagnosis

- `verify_cloudlstm_checkpoint()` returned **`eval_verified: false`** (`"CloudLSTM macro_nmae_std did not beat or match naive_persistence"`).
- **Root Cause:** Global training-set standardization (`TrainOnlyStandardScaler`) without per-window/last-value baseline centering (`RevIN` / residual-from-last-value prediction) causes `latency_p50`/`latency_p90` scale shifts across held-out services to dominate error.
