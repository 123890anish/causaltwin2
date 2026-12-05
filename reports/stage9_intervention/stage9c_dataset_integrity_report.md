# Stage 9C — Dataset Integrity Report

- **Schema & Pipeline Verification (Offline/Synthetic):**
  - `build_stage9c_dataset` produces `intervention_outcomes.parquet`, `intervention_outcomes.csv`, `intervention_metadata.parquet`, `paired_effects.parquet`, and `experiment_manifest.json` with SHA-256 byte-content hashes.
  - `validate_raw_telemetry` rejects empty frames, missing phases, non-monotonic or duplicate timestamps, and NaN/Inf telemetry.
  - `split_stage9c_dataset` groups by `scenario_id` so matched `pair_id` treatment/control runs never split across `train`/`val`/`test`.
  - `MODEL_INPUT_FEATURES` and `OUTCOME_TARGETS` are verified disjoint (`set(MODEL_INPUT_FEATURES).isdisjoint(set(OUTCOME_TARGETS))`).
- **Original Data Preservation:** Original Stage 9 (`data/interventions/stage9/`) and Stage 9B artifacts remain untouched.
- **Live Stage 9C Dataset Status:** Not yet collected (blocked by Stage 9B `NO-GO` gate).
