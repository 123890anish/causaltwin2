# Stage 7 — Baseline vs. LoRA Pilot vs. Naive (Validation)

## Per-Metric Validation Comparison

| metric_name | unit | n_windows | baseline_mae | lora_mae | naive_mae | baseline_rmse | lora_rmse | naive_rmse | baseline_ql | lora_ql | lora_beats_baseline_mae | lora_beats_baseline_rmse | lora_beats_naive_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | % | 450 | 0.1663 | 0.1654 | 0.2017 | 0.2342 | 0.2331 | 0.2742 | 0.0618 | 0.0617 | True | True | True |
| latency_p50 | ms | 450 | 0.8185 | 0.8202 | 0.7835 | 1.0743 | 1.0791 | 1.1326 | 0.3001 | 0.3006 | False | False | False |
| latency_p90 | ms | 450 | 3.1624 | 3.1815 | 3.5015 | 4.0265 | 4.0406 | 4.4225 | 1.2497 | 1.2537 | False | False | True |
| mem | MB | 450 | 0.1349 | 0.1328 | 0.0838 | 0.1581 | 0.1544 | 0.1082 | 0.0687 | 0.0678 | True | True | False |

## Per-Benchmark Validation Comparison (`RE1`, `RE2`, `RE3`)

| metric_name | benchmark | n_windows | baseline_mae | lora_mae | naive_mae | lora_beats_baseline |
| --- | --- | --- | --- | --- | --- | --- |
| cpu | RE1 | 150 | 0.2143 | 0.213 | 0.2573 | True |
| cpu | RE2 | 150 | 0.2 | 0.1989 | 0.2651 | True |
| cpu | RE3 | 150 | 0.0847 | 0.0843 | 0.0828 | True |
| latency_p50 | RE1 | 150 | 0.1352 | 0.1358 | 0.1632 | False |
| latency_p50 | RE2 | 150 | 1.4547 | 1.4566 | 1.5423 | False |
| latency_p50 | RE3 | 150 | 0.8657 | 0.8681 | 0.6451 | False |
| latency_p90 | RE1 | 150 | 1.3782 | 1.3844 | 1.4852 | False |
| latency_p90 | RE2 | 150 | 4.084 | 4.0918 | 5.5001 | False |
| latency_p90 | RE3 | 150 | 4.0249 | 4.0684 | 3.5193 | False |
| mem | RE1 | 150 | 0.1482 | 0.149 | 0.1353 | False |
| mem | RE2 | 150 | 0.0682 | 0.0686 | 0.0511 | False |
| mem | RE3 | 150 | 0.1884 | 0.1809 | 0.0651 | True |
