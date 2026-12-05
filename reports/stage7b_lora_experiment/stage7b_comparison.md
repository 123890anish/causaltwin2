# Stage 7B — Model Comparison on Validation (1,800 Windows)

| model | metric_name | unit | n_windows | mae | rmse | quantile_loss | naive_mae | naive_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained_chronos2 | cpu | % | 450 | 0.1663 | 0.2342 | 0.0619 | 0.2017 | 0.2742 |
| pretrained_chronos2 | latency_p50 | ms | 450 | 0.8185 | 1.0743 | 0.3001 | 0.7835 | 1.1327 |
| pretrained_chronos2 | latency_p90 | ms | 450 | 3.1624 | 4.0265 | 1.2497 | 3.5015 | 4.4225 |
| pretrained_chronos2 | mem | MB | 450 | 0.1349 | 0.1581 | 0.0687 | 0.0838 | 0.1082 |
| stage7_pilot_reloaded | cpu | % | 450 | 0.1661 | 0.2338 | 0.0618 | 0.2017 | 0.2742 |
| stage7_pilot_reloaded | latency_p50 | ms | 450 | 0.8174 | 1.0753 | 0.2995 | 0.7835 | 1.1327 |
| stage7_pilot_reloaded | latency_p90 | ms | 450 | 3.1633 | 4.0246 | 1.2485 | 3.5015 | 4.4225 |
| stage7_pilot_reloaded | mem | MB | 450 | 0.1349 | 0.1583 | 0.0685 | 0.0838 | 0.1082 |
| bs1_steps100_seed42 | cpu | % | 450 | 0.1654 | 0.2331 | 0.0617 | 0.2017 | 0.2742 |
| bs1_steps100_seed42 | latency_p50 | ms | 450 | 0.8205 | 1.079 | 0.3006 | 0.7835 | 1.1327 |
| bs1_steps100_seed42 | latency_p90 | ms | 450 | 3.1816 | 4.041 | 1.2539 | 3.5015 | 4.4225 |
| bs1_steps100_seed42 | mem | MB | 450 | 0.133 | 0.1545 | 0.0678 | 0.0838 | 0.1082 |
| bs2_steps100_seed42 | cpu | % | 450 | 0.1656 | 0.2334 | 0.0617 | 0.2017 | 0.2742 |
| bs2_steps100_seed42 | latency_p50 | ms | 450 | 0.8249 | 1.0807 | 0.3018 | 0.7835 | 1.1327 |
| bs2_steps100_seed42 | latency_p90 | ms | 450 | 3.1768 | 4.0361 | 1.253 | 3.5015 | 4.4225 |
| bs2_steps100_seed42 | mem | MB | 450 | 0.1338 | 0.1552 | 0.0682 | 0.0838 | 0.1082 |
| bs2_steps250_seed42 | cpu | % | 450 | 0.1651 | 0.2329 | 0.0617 | 0.2017 | 0.2742 |
| bs2_steps250_seed42 | latency_p50 | ms | 450 | 0.8259 | 1.0814 | 0.3017 | 0.7835 | 1.1327 |
| bs2_steps250_seed42 | latency_p90 | ms | 450 | 3.1789 | 4.0367 | 1.2528 | 3.5015 | 4.4225 |
| bs2_steps250_seed42 | mem | MB | 450 | 0.1329 | 0.1543 | 0.0676 | 0.0838 | 0.1082 |
| bs2_steps500_seed42 | cpu | % | 450 | 0.1639 | 0.2314 | 0.0615 | 0.2017 | 0.2742 |
| bs2_steps500_seed42 | latency_p50 | ms | 450 | 0.8239 | 1.0809 | 0.3006 | 0.7835 | 1.1327 |
| bs2_steps500_seed42 | latency_p90 | ms | 450 | 3.1766 | 4.0336 | 1.2511 | 3.5015 | 4.4225 |
| bs2_steps500_seed42 | mem | MB | 450 | 0.1309 | 0.1526 | 0.0665 | 0.0838 | 0.1082 |
