# Chronos-2 Per-Metric Normalized Evaluation

**Status:** **NOT VERIFIED (existing checkpoint lacks training-only normalized eval & naive persistence)**

## Methodology

- Normalization stats (`std`, `iqr`) are computed exclusively from the training split via `compute_training_normalization_stats()`.
- Reports per-target `MAE`, `RMSE`, `NMAE (std)`, `NMAE (IQR)`, `sMAPE` (with explicit near-zero handling), and `n_samples`.
- Macro-averages (`macro_nmae_std`, `macro_nmae_iqr`, `macro_smape`) prevent large-unit metrics like `rps` from dominating.
- Constant/near-constant targets (e.g. `error_rate` with `std <= 1e-9` or `mae = 0.0`) are documented rather than divided by zero.
- Compares directly against `naive_persistence` on identical windows.

## Legacy Checkpoint Unnormalized Metrics (Reference Only — Fails New Gate)

| Target | Legacy MAE | Legacy RMSE | Legacy All-Split Std |
|---|---:|---:|---:|
| cpu | 3.754794 | 4.628401 | 29.973466 |
| mem | 0.960988 | 1.137054 | 197.1243 |
| latency_p95 | 1.062006 | 1.791032 | 206.0579 |
| error_rate | 0.0 | 0.0 | 0.005626 |
| rps | 15.5662 | 17.564238 | 110.488272 |
