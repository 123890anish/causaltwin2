# Stage 8 Final Holdout Summary

| metric_name | unit | model | n_windows | mae | rmse | quantile_loss |
| --- | --- | --- | --- | --- | --- | --- |
| cpu | % | lora_bs2_steps500_seed42_fp32 | 450 | 0.2029 | 0.2685 | 0.0749 |
| cpu | % | naive_last_value | 450 | 0.2152 | 0.2839 | 0.2152 |
| cpu | % | pretrained_chronos2_fp32 | 450 | 0.2038 | 0.2694 | 0.0752 |
| latency_p50 | ms | naive_last_value | 450 | 0.9906 | 1.2057 | 0.9906 |
| latency_p50 | ms | pretrained_chronos2_fp32 | 450 | 1.1138 | 1.2832 | 0.4012 |
| latency_p90 | ms | naive_last_value | 450 | 2.4582 | 3.0733 | 2.4582 |
| latency_p90 | ms | pretrained_chronos2_fp32 | 450 | 3.2941 | 3.9019 | 1.2519 |
| mem | MB | lora_bs2_steps500_seed42_fp32 | 450 | 0.0967 | 0.1248 | 0.0384 |
| mem | MB | naive_last_value | 450 | 0.0768 | 0.1116 | 0.0768 |
| mem | MB | pretrained_chronos2_fp32 | 450 | 0.098 | 0.1259 | 0.0389 |

**Note:** `test_timeseries.parquet` was previously accessed during Stage 6.

**STAGE 8 STATUS:** `COMPLETED_WITH_LIMITATIONS`
