# Stage 7B — Checkpoint Verification (`causaltwin_chronos2_lora_pilot`)

- Adapter tensors: `96` total, `84` non-zero
- `lora_B` tensors differing from 0 initialization: **`36 / 48`**
- Reloaded validation metrics vs Stage 7 in-memory report:

| model | metric_name | unit | n_windows | mae | rmse | quantile_loss | naive_mae | naive_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stage7_pilot_reloaded | cpu | % | 450 | 0.1661 | 0.2338 | 0.0618 | 0.2017 | 0.2742 |
| stage7_pilot_reloaded | latency_p50 | ms | 450 | 0.8174 | 1.0753 | 0.2995 | 0.7835 | 1.1327 |
| stage7_pilot_reloaded | latency_p90 | ms | 450 | 3.1633 | 4.0246 | 1.2485 | 3.5015 | 4.4225 |
| stage7_pilot_reloaded | mem | MB | 450 | 0.1349 | 0.1583 | 0.0685 | 0.0838 | 0.1082 |

- Minor differences (`±0.001–0.018`) vs Stage 7 in-memory evaluation reflect `bfloat16` weight serialization/reload.
