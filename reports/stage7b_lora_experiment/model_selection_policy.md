# Stage 7B — Provisional Metric-Specific Model Selection Policy (Corrected)

*Established strictly from the formal Stage 7B `1,800`-window validation set (`validation_window_ids.csv`) with `PeftModel.from_pretrained` reload. Earlier `2,000`-window family-balanced results (`0.8059`, `3.8077`) are excluded from this comparison.*

| Target Metric | Unit | Current Preferred Candidate | Validation MAE | Pretrained `amazon/chronos-2` MAE | Naive Last-Value MAE |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`cpu`** | `%` | **LoRA `bs2_steps500_seed42`** (`PeftModel` reloaded) | **`0.1646`** | `0.1663` | `0.2017` |
| **`mem`** | `MB` | **LoRA `bs2_steps500_seed42`** *(or Naive `0.0838`)* | **`0.1338`** | `0.1349` | **`0.0838`** |
| **`latency_p50`** | `ms` | **Pretrained `amazon/chronos-2`** | **`0.8185`** | `0.8185` | `0.7835` |
| **`latency_p90`** | `ms` | **Pretrained `amazon/chronos-2`** | **`3.1624`** | `3.1624` | `3.5015` |

## Notes
- These are **provisional validation choices** prior to the single sealed **Stage 8** test evaluation (`test_timeseries.parquet`).
- Naive last-value persistence remains a benchmark candidate for `mem` (`0.0838 MB`) and `latency_p50` (`0.7835 ms`).
