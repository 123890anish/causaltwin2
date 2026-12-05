# CausalTwin AI — Pretrained Multivariate LSTM Checkpoint Audit

**Date:** 2026-12-04  
**Bucket Location:** `anish0809/project/DataSynthis_ML_JobTask/`  
**Mode:** Read-only inspection (no training, weight modification, or production integration)  
**Final Conclusion:** **CHECKPOINT NOT SUITABLE**

---

## 1. Artifact & Hash Verification

All 6 artifacts match between local staging and `anish0809/project/DataSynthis_ML_JobTask/` in size:

| File | Local Size (B) | Bucket Size (B) | Size Match | Local SHA-256 |
|---|---:|---:|---|---|
| `.gitattributes` | `1519` | `1519` | `True` | `11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361` |
| `README.md` | `732` | `732` | `True` | `6de97176c97e50c93d34db7e3b93d7ed71e8950502635f26c266636ec12d6c2c` |
| `config.json` | `370` | `370` | `True` | `b1e551749b18d8d8bae524f7fbb983a270ea2654cbc551e6caf8f8f84e527673` |
| `preprocessing.json` | `1573` | `1573` | `True` | `e02d2993f0a6cef8678a94f8ea0fcfde0c077ac23c063cb55f1b44972f0c4e88` |
| `pytorch_model.bin` | `2690907` | `2690907` | `True` | `11758aa85bc9f15771a1ec3cc5137e3147a69a40cd5bf1ac8269a9e29651a790` |
| `training_stats.json` | `2160` | `2160` | `True` | `71424fe562a4cc84260c3cf78dbaa7b605147ca31b456473502827d91cace91e` |

---

## 2. Model Architecture & Safe Loading

- **Safe Load (`torch.load(..., map_location="cpu", weights_only=True)`):** Succeeded cleanly (`OrderedDict`, **43** tensors, **`669,893` parameters**, `float32`/`int64`).
- **Observed Layer Shapes:**
  - `feature_layer`: `Linear(10, 64)` + `feature_bn`: `BatchNorm1d(64)`
  - `lstm`: **2-layer Bidirectional LSTM** (`input_size=64`, `hidden_size=128`, `bidirectional=True` -> output dim `256`; `dropout=0.2`)
  - `attention`: `Sequential(0: Linear(256, 128), 1: <activation>, 2: Linear(128, 1))` over `seq_length=60`
  - `fc1`: `Linear(256, 128)` + `bn1`: `BatchNorm1d(128)`
  - `fc2`: `Linear(128, 64)` + `bn2`: `BatchNorm1d(64)`
  - `fc3`: `Linear(64, 1)` -> **scalar 1-step output** `(batch, 1)`
- **Dummy Tensor Check:** A shape-matched `nn.Module` loaded with `strict=True` and produced `output_shape=(2, 1)` for dummy input `(2, 60, 10)`.
- **Missing Notebook Caveat:** `config.json` omits `bidirectional=True`, `feature_layer`, `bn1/bn2`, and `attention` details, and lists only 5 of the 10 `feature_columns`. Exact activation functions (`ReLU`/`Tanh`/`GELU`) and `BatchNorm1d` axis ordering cannot be verified without the missing original notebook.

---

## 3. Preprocessing Inspection (`preprocessing.json`)

- **Scaler:** `MinMaxScaler(feature_range=(0, 1))`, `n_features_in_=10`
- **Features (in order):** `["Open", "High", "Low", "Close", "Volume", "Returns", "MA_5", "MA_20", "Volatility", "Price_Range"]`
- **Domain:** Tesla (`TSLA`) stock prices (`Close` min `9.578`, max `409.97`; `Volume` min `10.62M`, max `914.08M`).
- **Transform / Inverse:** `X_scaled = X * scale_ + min_`, `X = (X_scaled - min_) / scale_`. Missing-value handling and rolling-window definitions (`MA_5`, `MA_20`, `Volatility`) are not specified in `preprocessing.json` (only in the missing notebook).

---

## 4. Compatibility with CausalTwin ($Y^{(0)}$)

| CausalTwin Requirement | Checkpoint Capability | Compatible? |
|---|---|---|
| Input features (`cpu`, `mem`, `p50/p90`, `rps`, `error_rate`, `replicas`) | `10` TSLA stock OHLCV + financial technicals (`MinMaxScaler` fitted on stock prices) | **NO** |
| Output targets & horizon (`5` telemetry metrics $\times$ `H=24` steps) | `1` scalar (`Close` price) $\times$ `1` step (`(batch, 1)`) | **NO** |
| Architecture reproducibility | Exact activations/normalization wiring absent (notebook missing) | **PARTIAL / UNVERIFIED** |

---

## 5. Recommendation

- **Not suitable as $Y^{(0)}$ in `chronous/counterfactual_effect.py`.** Keep Chronos-2 frozen as the observational baseline $Y^{(0)}$ alongside $\Delta Y_{\text{mech}}$ and the pluggable $\hat{\tau}_{\text{residual}}$ interface.
- If a Multivariate LSTM with Attention is desired later as a lightweight local $Y^{(0)}$ baseline, train a fresh CausalTwin-native architecture directly on CausalTwin cloud telemetry (`Cloud_Computing_Original` / `RCAEval`) with multi-metric, multi-horizon outputs.

**FINAL CONCLUSION: CHECKPOINT NOT SUITABLE**
