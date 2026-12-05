# Stage 6 — Pretrained Chronos-2 Baseline Metrics

- Model: `amazon/chronos-2` (`chronos-forecasting 2.3.2`)
- Device: `Quadro T1000` (`CUDA=True`), Peak VRAM: `245.2 MB` / `4095.7 MB`
- Total Test Windows Evaluated: `1800` (`ctx_len=256, pred_len=12, stride=12`)

## Per-Metric Results (Separate Units — Never Pooled)

| metric_name | unit | n_windows | chronos2_mae | chronos2_rmse | chronos2_mase | chronos2_quantile_loss | naive_mae | naive_rmse | naive_mase | beats_naive_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | % | 450 | 0.2039 | 0.2695 | 3.2876 | 0.0752 | 0.2152 | 0.2839 | 3.4059 | True |
| latency_p50 | ms | 450 | 1.1154 | 1.2854 | 31.0452 | 0.4016 | 0.9906 | 1.2057 | 30.3315 | False |
| latency_p90 | ms | 450 | 3.2949 | 3.9064 | 51.8183 | 1.2542 | 2.4582 | 3.0734 | 51.0877 | False |
| mem | MB | 450 | 0.0975 | 0.1255 | 10.5102 | 0.0388 | 0.0768 | 0.1116 | 9.4326 | False |

## Per-Benchmark Results (`RE1`, `RE2`, `RE3`)

| metric_name | benchmark | n_windows | chronos2_mae | chronos2_rmse | chronos2_mase | chronos2_quantile_loss | naive_mae | naive_rmse | naive_mase | beats_naive_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | RE1 | 150 | 0.1618 | 0.2273 | 2.225 | 0.0613 | 0.1785 | 0.2464 | 2.4952 | True |
| cpu | RE2 | 150 | 0.3711 | 0.4767 | 4.1366 | 0.1338 | 0.3926 | 0.5028 | 4.2378 | True |
| cpu | RE3 | 150 | 0.0788 | 0.1045 | 3.5013 | 0.0306 | 0.0746 | 0.1025 | 3.4848 | False |
| latency_p50 | RE1 | 150 | 0.7782 | 0.8683 | 3.5618 | 0.2417 | 0.7955 | 0.9015 | 3.1607 | True |
| latency_p50 | RE2 | 150 | 1.2596 | 1.4397 | 85.2235 | 0.4713 | 1.012 | 1.2094 | 84.2156 | False |
| latency_p50 | RE3 | 150 | 1.3083 | 1.5483 | 4.3503 | 0.4918 | 1.1643 | 1.5063 | 3.6183 | False |
| latency_p90 | RE1 | 150 | 2.5754 | 2.9913 | 3.5022 | 0.9478 | 2.396 | 2.7017 | 3.2225 | False |
| latency_p90 | RE2 | 150 | 1.7244 | 2.0636 | 147.3633 | 0.6708 | 1.29 | 1.6076 | 146.6261 | False |
| latency_p90 | RE3 | 150 | 5.585 | 6.6644 | 4.5893 | 2.1441 | 3.6887 | 4.9108 | 3.4146 | False |
| mem | RE1 | 150 | 0.1152 | 0.1539 | 6.9111 | 0.044 | 0.107 | 0.1549 | 5.8523 | False |
| mem | RE2 | 150 | 0.087 | 0.1075 | 20.377 | 0.0324 | 0.0683 | 0.0907 | 19.2456 | False |
| mem | RE3 | 150 | 0.0902 | 0.115 | 4.2424 | 0.04 | 0.0551 | 0.0891 | 3.1998 | False |
