# CausalTwin AI — LSTM/RNN Implementation & External Checkpoint Compatibility Audit

**Date:** 2026-12-05  
**Mode:** Read-only diagnostic & compatibility audit  
**Final Conclusion:** **CLOUDLSTM IMPLEMENTATION PRESENT (`causaltwin/cloudlstm/`); EXTERNAL `DataSynthis_ML_JobTask` CHECKPOINT REJECTED; CURRENT `v1`/`v2` CHECKPOINTS UNVERIFIED (`beats_naive_persistence=false`)**

---

## 1. Repository CloudLSTM Implementation (`causaltwin/cloudlstm/`) — **PRESENT**

> **Correction to earlier pre-implementation audit:** The repository **does** contain a complete CloudLSTM implementation under `causaltwin/cloudlstm/`:
- `causaltwin/cloudlstm/model.py`: `CloudLSTMWithAttention` (2-layer LSTM + masked temporal self-attention + horizon projection head for `cpu`, `mem`, `latency_p50`, `latency_p90`).
- `causaltwin/cloudlstm/normalization.py`: `TrainOnlyStandardScaler`, `TrainOnlyRobustScaler`, `Log1pStandardScaler`, and `ReversibleInstanceNorm` (`RevIN` with `min_std=0.05` floor).
- `causaltwin/cloudlstm/train.py`, `evaluate.py`, `validation.py`, `windows.py`, `splitting.py`, `schema.py`: End-to-end window generation, disjoint episode splitting, 7-stage numerical preprocessing audit, per-metric/per-service evaluation against naive persistence, and fail-closed checkpoint verification.
- Committed checkpoints exist at `models/causaltwin_cloudlstm_v1/` and `models/causaltwin_cloudlstm_v2/`, both correctly marked `"eval_verified": false` because held-out `macro_nmae_std` (`0.021349` in v2) does not beat naive persistence (`0.015960`).

---

## 2. External `DataSynthis_ML_JobTask` Checkpoint — **REJECTED (Incompatible Domain & Schema)**

- As documented in [pretrained_lstm_checkpoint_audit.md](file:///C:/Users/DELL/Desktop/projects/CausalTwin/reports/chronos2/pretrained_lstm_checkpoint_audit.md), the external `anish0809/project/DataSynthis_ML_JobTask/` checkpoint (`pytorch_model.bin`, `669,893` parameters) is a **Tesla (`TSLA`) stock-price prediction model** expecting:
  1. **10 financial input features** (`Open`, `High`, `Low`, `Close`, `Volume`, and technical indicators).
  2. **60 historical time steps** (`seq_length=60`).
  3. **1 scalar stock-price prediction** (`(batch, 1)` `Close` price).
- It is **incompatible** with CausalTwin cloud telemetry forecasting (`4` physical telemetry features across a `12`-step horizon) and is explicitly blocked by `validate_cloudlstm_checkpoint_compatibility()` in `causaltwin/cloudlstm/train.py` and `verify_cloudlstm_checkpoint()` in `causaltwin/cloudlstm/evaluate.py`.

---

## 3. CloudLSTM v2 Diagnostic Summary (`models/causaltwin_cloudlstm_v2/`)

| Metric | CloudLSTM v2 MAE | Persistence MAE | MAE Ratio | CloudLSTM v2 RMSE | Persistence RMSE | RMSE Ratio | Beats Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu` | `0.258151` | `0.244181` | `1.0572x` | `0.803901` | `0.896025` | `0.8972x` | **No** |
| `mem` | `0.672720` | `0.490196` | `1.3723x` | `9.660880` | `9.450211` | `1.0223x` | **No** |
| `latency_p50` | `9.420519` | `5.311832` | `1.7735x` | `810.133218` | `214.887545` | `3.7700x` | **No** |
| `latency_p90` | `31.107166` | `18.996119` | `1.6376x` | `526.942998` | `303.953228` | `1.7336x` | **No** |
| **Macro NMAE (std)** | **`0.021349`** | **`0.015960`** | **`1.3377x`** | — | — | — | **No (`eval_verified=false`)** |

### Isolated Root Causes in v2
1. **RevIN near-zero standard deviation division during v2 training:** Quiescent context windows divided target deltas by `1e-3`, producing `train_loss = 1,449,983`, `val_loss = 2,261,138`, and `grad_norm_max = 49,098` in Epoch 1.
2. **Log-space inverse-scaling tail amplification:** Under `log1p_standard`, small residual prediction errors in log space are exponentiated via `expm1`, causing severe physical-unit RMSE spikes on high-baseline latency services (`latency_p50` RMSE `810.13 ms` vs `214.89 ms` for persistence).
