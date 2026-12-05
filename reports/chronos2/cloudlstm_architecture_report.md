# CausalTwin-CloudLSTM-Attention — Architecture Report

**Date:** 2026-12-04  
**Implementation:** [model.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/causaltwin/cloudlstm/model.py)

---

## 1. Model Specification

- **Model Name:** `CausalTwin-CloudLSTM-Attention`
- **Role:** Observational future telemetry forecaster `Y_hat(0)` (no intervention-effect claims)
- **Trainable Parameters:** `82,609`
- **Input Shape:** `(batch, 256, 4)` (`cpu`, `mem`, `latency_p50`, `latency_p90`)
- **Output Shape:** `(batch, 12, 4)` (multi-horizon, multi-target forecast)

## 2. Layer Structure

1. **Feature Projection:** `Linear(4, 64)` -> `LayerNorm(64)` -> `GELU()` -> `Dropout(0.2)`
2. **LSTM Encoder:** `nn.LSTM(input_size=64, hidden_size=64, num_layers=2, dropout=0.2, bidirectional=False, batch_first=True)`
3. **Masked Temporal Attention:** `Linear(64, 64)` -> `Tanh()` -> `Linear(64, 1)` with `-1e9` masking on unobserved timesteps (`x_mask.sum(-1) == 0`) prior to `softmax(dim=-1)`. Attention weights are model internals and are **not** treated as causal explanations.
4. **Multi-Horizon Decoder:** Concatenates attention context `(B, 64)` + final hidden state `(B, 64)` -> `Linear(128, 64)` -> `GELU()` -> `Dropout(0.2)` -> `Linear(64, 48)` reshaped to `(B, 12, 4)`.

## 3. Hardware Compatibility

- Designed for 4 GB VRAM (`NVIDIA Quadro T1000`): peak training VRAM observed at **`45.48 MiB`** with `batch_size=4`, plus full CPU fallback.
