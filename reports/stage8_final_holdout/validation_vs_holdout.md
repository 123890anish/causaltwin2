# Stage 8 — Holdout Overall & Family Uncertainty Results

## Overall Holdout Metrics (Stage 6 Window Protocol, `float32`)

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

## Scenario-Family Uncertainty on Holdout

| metric_name | model | n_families | family_mean_mae | family_std_mae | family_median_mae |
| --- | --- | --- | --- | --- | --- |
| cpu | lora_bs2_steps500_seed42_fp32 | 9 | 0.2395 | 0.1203 | 0.3124 |
| cpu | naive_last_value | 9 | 0.254 | 0.1463 | 0.2686 |
| cpu | pretrained_chronos2_fp32 | 9 | 0.2402 | 0.1197 | 0.3131 |
| latency_p50 | naive_last_value | 8 | 0.9904 | 0.7588 | 0.627 |
| latency_p50 | pretrained_chronos2_fp32 | 8 | 1.1326 | 0.8373 | 0.7881 |
| latency_p90 | naive_last_value | 8 | 2.2184 | 2.167 | 1.5091 |
| latency_p90 | pretrained_chronos2_fp32 | 8 | 2.8183 | 2.9962 | 1.7832 |
| mem | lora_bs2_steps500_seed42_fp32 | 9 | 0.0929 | 0.0278 | 0.0977 |
| mem | naive_last_value | 9 | 0.0758 | 0.0292 | 0.0747 |
| mem | pretrained_chronos2_fp32 | 9 | 0.0941 | 0.0279 | 0.0998 |
