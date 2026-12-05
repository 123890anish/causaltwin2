# Stage 9 — Experiment Execution Report

- Total controlled experiments executed: `12` (`6` treatment, `6` control)
- Valid experiments: `12` / `12`

| experiment_id | control_or_treatment | intervention_type | action_verified | intervention_execution_status | experiment_validity |
| --- | --- | --- | --- | --- | --- |
| exp_001_replica_scaling_control | control | no_action_control | True | control_no_action | valid |
| exp_002_replica_scaling_treatment | treatment | replica_scaling | True | scaled_replicas=2_expected=2 | valid |
| exp_003_replica_scaling_control | control | no_action_control | True | control_no_action | valid |
| exp_004_replica_scaling_treatment | treatment | replica_scaling | True | scaled_replicas=2_expected=2 | valid |
| exp_005_cpu_limit_adjustment_treatment | treatment | cpu_limit_adjustment | True | cpu_limit=0.75_expected=0.75 | valid |
| exp_006_cpu_limit_adjustment_control | control | no_action_control | True | control_no_action | valid |
| exp_007_cpu_limit_adjustment_control | control | no_action_control | True | control_no_action | valid |
| exp_008_cpu_limit_adjustment_treatment | treatment | cpu_limit_adjustment | True | cpu_limit=0.75_expected=0.75 | valid |
| exp_009_memory_limit_adjustment_control | control | no_action_control | True | control_no_action | valid |
| exp_010_memory_limit_adjustment_treatment | treatment | memory_limit_adjustment | True | mem_limit_mb=256.0_expected=256 | valid |
| exp_011_memory_limit_adjustment_control | control | no_action_control | True | control_no_action | valid |
| exp_012_memory_limit_adjustment_treatment | treatment | memory_limit_adjustment | True | mem_limit_mb=256.0_expected=256 | valid |
