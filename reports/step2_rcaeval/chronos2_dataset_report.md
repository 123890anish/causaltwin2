# RCAEval Step 2B — Chronos-2 Dataset Report

- Context length: `256`, Prediction length: `12`, Sampling: `1s`
- Usable segments per partition: `{"train": {"cpu": 16960, "mem": 16343, "latency_p50": 7581, "latency_p90": 7581}, "validation": {"cpu": 3193, "mem": 3083, "latency_p50": 1424, "latency_p90": 1424}, "test": {"cpu": 2542, "mem": 2461, "latency_p50": 1288, "latency_p90": 1288}}`
- Usable forecasting windows (`stride=12`): `{"train": {"cpu": 1350199, "mem": 1310565, "latency_p50": 505351, "latency_p90": 505351}, "validation": {"cpu": 301054, "mem": 291294, "latency_p50": 101068, "latency_p90": 101068}, "test": {"cpu": 243808, "mem": 238233, "latency_p50": 84691, "latency_p90": 84691}}`
- Future-derived `fault_active`, `inject_time`, `fault_type`, and `root_cause_service` are **excluded** from model inputs.
