# RCAEval Step 2B — Unit Conversion Report

- `_cpu` -> `cpu` (`%`, scale `1.0`)
- `_mem` -> `mem` (`MB`, scale `1 / 1048576.0`)
- `latency-50` -> `latency_p50` (`ms`, scale `1000.0`)
- `latency-90` -> `latency_p90` (`ms`, scale `1000.0`)
- `_latency` (`latency_raw`), `_load` (`load_raw`), `_workload`, `_error`, `_diskio` kept separate; unknown units stored as `UNKNOWN`.
