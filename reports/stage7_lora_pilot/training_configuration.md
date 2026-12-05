# Stage 7 — Chronos-2 LoRA Pilot Configuration

- Base Model: `amazon/chronos-2` (`chronos-forecasting 2.3.2`)
- Mode: `LoRA` (`r=16, lora_alpha=32, lora_dropout=0.05`)
- Batch Size: `1`, LR: `1e-05`, Steps: `100`
- Context Length: `256`, Prediction Length: `12`, Sampling: `1s`
- Train Windows: `1200` (from `train_timeseries.parquet` only)
- Validation Windows: `1800` (test partition untouched)
