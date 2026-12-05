# Stage 6 — Pretrained Chronos-2 vs. Naive Last-Value Baseline

| metric_name | unit | n_windows | chronos2_mae | naive_mae | chronos2_rmse | naive_rmse | beats_naive_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | % | 450 | 0.2039 | 0.2152 | 0.2695 | 0.2839 | True |
| latency_p50 | ms | 450 | 1.1154 | 0.9906 | 1.2854 | 1.2057 | False |
| latency_p90 | ms | 450 | 3.2949 | 2.4582 | 3.9064 | 3.0734 | False |
| mem | MB | 450 | 0.0975 | 0.0768 | 0.1255 | 0.1116 | False |
