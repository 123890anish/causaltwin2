# Stage 9 — Progress Report (Revised)

- Baseline and intervention execution: **completed** (`3` baseline runs, `6` treatment experiments, `6` control experiments — preserved untouched as historical evidence).
- Initial dataset validation: **completed** (`0` invalid runs; `6/6` dataset integrity tests passing).
- CPU measurement interpretation: **requires correction** (`docker stats` host-core % was not quota-normalized and was averaged across replicas; fixed in `validation/stage9_runner.py` for Stage 9B).
- RPS measurement: **requires correction** (`_burst_requests` used a fixed `1.0s` denominator instead of actual elapsed burst duration; fixed in `validation/stage9_runner.py` for Stage 9B).
- DiD causal interpretation: **not established** (divergent pre-intervention trends and small sample size `n=2` per intervention type).
- Intervention-model training: **not ready** (requires Stage 9B with corrected telemetry, larger `n`, randomized scenario order, and binding memory pressure).
