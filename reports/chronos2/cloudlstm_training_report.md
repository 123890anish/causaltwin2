# CausalTwin-CloudLSTM-Attention — Training Report

**Date:** 2026-12-04  
**Checkpoint:** `models/causaltwin_cloudlstm_v1/` (`SHA-256: 16ec3af7cdb95eb84ffe0587aafeed9b35e097c7d0e53d375fab762073bbc4e1`)

---

## 1. Training Configuration & Provenance

- **Dataset:** `RCAEval (rcaeval_step2b_v1)` (`train_timeseries.parquet`, `validation_timeseries.parquet`, `test_timeseries.parquet`)
- **Excluded Datasets:** `Cloud_Computing_Original`, `stage9c_pilot_v1`, `stage9c_followup_v1`
- **Hyperparameters:** `context_length=256`, `prediction_horizon=12`, `stride=12`, `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `batch_size=4`, `lr=0.001` (`AdamW`, `weight_decay=1e-4`), `ReduceLROnPlateau`, `grad_clip=1.0`, `patience=3`, `seed=42`, `device=cuda` (`Quadro T1000`).
- **Peak GPU VRAM:** `45.48 MiB`

## 2. Epoch-by-Epoch Training & Validation Loss

| Epoch | Train Loss | Val Loss | Grad Norm (Mean / Max) | Val Pred Std | LR | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.202726` | `0.214887` | `0.694421` / `21.612537` | `0.815542` | `0.0010` | `15.216` |
| 2 | `0.089182` | `0.220152` | `0.501419` / `14.521392` | `0.786717` | `0.0010` | `13.528` |
| **3 (Best)** | `0.075398` | **`0.206006`** | `0.445316` / `11.297325` | `0.796226` | `0.0010` | `13.741` |
| 4 | `0.066543` | `0.278798` | `0.406941` / `17.119251` | `0.850207` | `0.0010` | `14.368` |
| 5 | `0.062808` | `0.229306` | `0.365770` / `12.967775` | `0.776252` | `0.0010` | `13.643` |
| 6 | `0.056965` | `0.261086` | `0.344386` / `22.047689` | `0.873718` | `0.0005` | `13.417` |

- **Diagnostics:** Zero vanishing gradients, zero exploding gradients, zero NaN losses, and zero constant predictions. Training loss dropped steadily (`0.2027` -> `0.0570`) while validation loss plateaued after epoch 3 (`0.2060` -> `0.2611`), triggering early stopping at epoch 6 (indicating cross-episode scale overfitting under global standardization).
