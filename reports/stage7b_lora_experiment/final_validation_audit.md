# Stage 7B — Final Validation Audit (PeftModel Reload & Uncertainty)

- **500-Step Completion Verified:** `global_step = 500` (logged steps: `[100, 100, 200, 200, 300, 300, 400, 400, 500, 500]`).
- **Exact Validation Windows:** `1,800` windows logged in `validation_window_ids.csv`.
- **Why earlier BS2-100 differed from formal BS2-100:** Earlier `bs2_s100_seed42` trained on `2,000` family-balanced windows (`88/88` families), whereas formal `bs2_steps100_seed42` trained on the `1,200` Stage-7 sequential windows (`10/88` families).

## Overall MAE & Cross-Family Uncertainty (`mean ± std`, `median`)

| model | metric_name | n_families | overall_mae | family_mean_mae | family_std_mae | family_median_mae |
| --- | --- | --- | --- | --- | --- | --- |
| bs2_steps100_seed42_peft_reloaded | cpu | 10 | 0.1661 | 0.1615 | 0.0687 | 0.182 |
| bs2_steps100_seed42_peft_reloaded | latency_p50 | 11 | 0.823 | 1.0244 | 1.2741 | 0.3581 |
| bs2_steps100_seed42_peft_reloaded | latency_p90 | 11 | 3.1668 | 3.0654 | 3.6443 | 0.7763 |
| bs2_steps100_seed42_peft_reloaded | mem | 10 | 0.1345 | 0.1242 | 0.0726 | 0.1048 |
| bs2_steps250_seed42_peft_reloaded | cpu | 10 | 0.1657 | 0.1612 | 0.0686 | 0.1815 |
| bs2_steps250_seed42_peft_reloaded | latency_p50 | 11 | 0.8255 | 1.0323 | 1.2989 | 0.3565 |
| bs2_steps250_seed42_peft_reloaded | latency_p90 | 11 | 3.1634 | 3.0649 | 3.6423 | 0.8166 |
| bs2_steps250_seed42_peft_reloaded | mem | 10 | 0.1333 | 0.1235 | 0.0703 | 0.1043 |
| bs2_steps500_seed42_peft_reloaded | cpu | 10 | 0.1646 | 0.1599 | 0.0678 | 0.18 |
| bs2_steps500_seed42_peft_reloaded | latency_p50 | 11 | 0.8181 | 1.0203 | 1.2646 | 0.3538 |
| bs2_steps500_seed42_peft_reloaded | latency_p90 | 11 | 3.1621 | 3.0888 | 3.7181 | 0.8044 |
| bs2_steps500_seed42_peft_reloaded | mem | 10 | 0.1338 | 0.1237 | 0.0722 | 0.104 |
| pretrained_chronos2 | cpu | 10 | 0.1663 | 0.1619 | 0.069 | 0.1821 |
| pretrained_chronos2 | latency_p50 | 11 | 0.8185 | 1.0157 | 1.2524 | 0.361 |
| pretrained_chronos2 | latency_p90 | 11 | 3.1624 | 3.0581 | 3.6281 | 0.7746 |
| pretrained_chronos2 | mem | 10 | 0.1349 | 0.1248 | 0.0736 | 0.1045 |

## Per-Benchmark Validation MAE (`RE1`, `RE2`, `RE3`)

| model | metric_name | benchmark | mae | naive_mae | n_win |
| --- | --- | --- | --- | --- | --- |
| bs2_steps100_seed42_peft_reloaded | cpu | RE1 | 0.2141 | 0.2573 | 150 |
| bs2_steps100_seed42_peft_reloaded | cpu | RE2 | 0.1995 | 0.2651 | 150 |
| bs2_steps100_seed42_peft_reloaded | cpu | RE3 | 0.0846 | 0.0828 | 150 |
| bs2_steps100_seed42_peft_reloaded | latency_p50 | RE1 | 0.1354 | 0.1632 | 150 |
| bs2_steps100_seed42_peft_reloaded | latency_p50 | RE2 | 1.4659 | 1.5423 | 150 |
| bs2_steps100_seed42_peft_reloaded | latency_p50 | RE3 | 0.8677 | 0.6451 | 150 |
| bs2_steps100_seed42_peft_reloaded | latency_p90 | RE1 | 1.3808 | 1.4852 | 150 |
| bs2_steps100_seed42_peft_reloaded | latency_p90 | RE2 | 4.0977 | 5.5001 | 150 |
| bs2_steps100_seed42_peft_reloaded | latency_p90 | RE3 | 4.0218 | 3.5193 | 150 |
| bs2_steps100_seed42_peft_reloaded | mem | RE1 | 0.1487 | 0.1353 | 150 |
| bs2_steps100_seed42_peft_reloaded | mem | RE2 | 0.0686 | 0.0511 | 150 |
| bs2_steps100_seed42_peft_reloaded | mem | RE3 | 0.1862 | 0.0651 | 150 |
| bs2_steps250_seed42_peft_reloaded | cpu | RE1 | 0.2137 | 0.2573 | 150 |
| bs2_steps250_seed42_peft_reloaded | cpu | RE2 | 0.199 | 0.2651 | 150 |
| bs2_steps250_seed42_peft_reloaded | cpu | RE3 | 0.0845 | 0.0828 | 150 |
| bs2_steps250_seed42_peft_reloaded | latency_p50 | RE1 | 0.1351 | 0.1632 | 150 |
| bs2_steps250_seed42_peft_reloaded | latency_p50 | RE2 | 1.4793 | 1.5423 | 150 |
| bs2_steps250_seed42_peft_reloaded | latency_p50 | RE3 | 0.8622 | 0.6451 | 150 |
| bs2_steps250_seed42_peft_reloaded | latency_p90 | RE1 | 1.3813 | 1.4852 | 150 |
| bs2_steps250_seed42_peft_reloaded | latency_p90 | RE2 | 4.0948 | 5.5001 | 150 |
| bs2_steps250_seed42_peft_reloaded | latency_p90 | RE3 | 4.0143 | 3.5193 | 150 |
| bs2_steps250_seed42_peft_reloaded | mem | RE1 | 0.1487 | 0.1353 | 150 |
| bs2_steps250_seed42_peft_reloaded | mem | RE2 | 0.0679 | 0.0511 | 150 |
| bs2_steps250_seed42_peft_reloaded | mem | RE3 | 0.1834 | 0.0651 | 150 |
| bs2_steps500_seed42_peft_reloaded | cpu | RE1 | 0.2122 | 0.2573 | 150 |
| bs2_steps500_seed42_peft_reloaded | cpu | RE2 | 0.1972 | 0.2651 | 150 |
| bs2_steps500_seed42_peft_reloaded | cpu | RE3 | 0.0843 | 0.0828 | 150 |
| bs2_steps500_seed42_peft_reloaded | latency_p50 | RE1 | 0.1346 | 0.1632 | 150 |
| bs2_steps500_seed42_peft_reloaded | latency_p50 | RE2 | 1.4675 | 1.5423 | 150 |
| bs2_steps500_seed42_peft_reloaded | latency_p50 | RE3 | 0.8523 | 0.6451 | 150 |
| bs2_steps500_seed42_peft_reloaded | latency_p90 | RE1 | 1.3788 | 1.4852 | 150 |
| bs2_steps500_seed42_peft_reloaded | latency_p90 | RE2 | 4.1432 | 5.5001 | 150 |
| bs2_steps500_seed42_peft_reloaded | latency_p90 | RE3 | 3.9642 | 3.5193 | 150 |
| bs2_steps500_seed42_peft_reloaded | mem | RE1 | 0.1481 | 0.1353 | 150 |
| bs2_steps500_seed42_peft_reloaded | mem | RE2 | 0.0678 | 0.0511 | 150 |
| bs2_steps500_seed42_peft_reloaded | mem | RE3 | 0.1854 | 0.0651 | 150 |
| pretrained_chronos2 | cpu | RE1 | 0.2143 | 0.2573 | 150 |
| pretrained_chronos2 | cpu | RE2 | 0.2 | 0.2651 | 150 |
| pretrained_chronos2 | cpu | RE3 | 0.0847 | 0.0828 | 150 |
| pretrained_chronos2 | latency_p50 | RE1 | 0.1352 | 0.1632 | 150 |
| pretrained_chronos2 | latency_p50 | RE2 | 1.4547 | 1.5423 | 150 |
| pretrained_chronos2 | latency_p50 | RE3 | 0.8657 | 0.6451 | 150 |
| pretrained_chronos2 | latency_p90 | RE1 | 1.3782 | 1.4852 | 150 |
| pretrained_chronos2 | latency_p90 | RE2 | 4.084 | 5.5001 | 150 |
| pretrained_chronos2 | latency_p90 | RE3 | 4.0249 | 3.5193 | 150 |
| pretrained_chronos2 | mem | RE1 | 0.1482 | 0.1353 | 150 |
| pretrained_chronos2 | mem | RE2 | 0.0682 | 0.0511 | 150 |
| pretrained_chronos2 | mem | RE3 | 0.1884 | 0.0651 | 150 |
