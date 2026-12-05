# Stage 7B — Controlled LoRA Experiment Report

- **Family-Balanced Training Windows:** `2000` covering **`88 / 88`** training scenario families (`100%` family coverage vs `10 / 88` in initial pilot).
- **Baseline Pretrained Validation MAE:** `{'cpu': 0.1663, 'latency_p50': 0.8185, 'latency_p90': 3.1624, 'mem': 0.1349}`

| Run | Seed | Batch Size | Steps | Peak VRAM (MB) | Train (s) | OOM | `cpu` MAE | `mem` MAE | `latency_p50` MAE | `latency_p90` MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bs1_s100_seed42 | 42 | 1 | 100 | 956.0 | 21.71 | False | 0.1649 | 0.1758 | 0.8998 | 3.5832 |
| bs1_s100_seed123 | 123 | 1 | 100 | 956.4 | 18.26 | False | 0.1649 | 0.1761 | 0.9 | 3.5819 |
| bs2_s100_seed42 | 42 | 2 | 100 | 970.1 | 20.24 | False | 0.1616 | 0.1476 | 0.8059 | 3.8077 |
| bs4_s100_seed42 | 42 | 4 | 100 | 997.5 | 19.64 | False | 0.1668 | 0.2036 | 0.8346 | 3.3112 |
| bs4_s250_seed42 | 42 | 4 | 250 | 997.5 | 45.11 | False | 0.1701 | 0.2112 | 0.9136 | 3.5001 |
