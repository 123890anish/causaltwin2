# Stage 9C — Controlled Experiment Protocol

## 1. Dependency Gate
- `check_stage9b_readiness_gate` reads `reports/stage9_intervention/stage9b_continuous_workload_validation.md` unconditionally before any live Docker execution.
- Current status: **BLOCKED (`stage9b_status_is_NO_GO`)**.

## 2. Supported Intervention Categories
1. `replica_scaling`: `target_replicas` in `[1, 8]` (with per-replica quota re-applied via `docker update`).
2. `cpu_limit_adjustment`: `target_cpus` in `[0.1, 4.0]`.
3. `memory_limit_adjustment`: `target_mem_mb` in `[64, 2048]` under safe bounded memory pressure (`alloc_mb` in `[1, 32]`).
4. `combined_cpu_replica`: simultaneous `target_replicas` and `target_cpus`.
5. `no_action_control`: matched pair control (`{}`).

## 3. Randomization & Execution Design
- `build_randomized_experiment_plan(specs, seed=...)` shuffles scenario order across scenarios and shuffles `["treatment", "control"]` within each `pair_id`, recording `seed`, `experiment_id`, `pair_id`, and `workload_configuration`.
- Continuous workload (`ContinuousWorkloadGenerator`) runs uninterrupted across `warmup -> pre_intervention -> intervention -> post_intervention`, with `run_warmup_stability_gate` rejecting unstable baselines (`invalid_warmup_timeout`).
- Difference-in-differences (`compute_paired_effects`) computes `(T_post - T_pre) - (C_post - C_pre)` per matched `pair_id`. Sign conventions: negative `delta_p50_ms`, `delta_p90_ms`, `delta_error_pct`, `delta_cpu_quota_util_pct` indicate reduction/improvement; positive `delta_rps` indicates throughput gain.
