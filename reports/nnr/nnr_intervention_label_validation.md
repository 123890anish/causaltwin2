# NNR Intervention-Label Validation

**Date:** 2026-12-04
**Scope:** Offline implementation of label validation. No labels were generated from production data, no training was run.

---

## 1. Where labels came from before

`NNR/train.py::build_intervention_training_groups` (old L147–243) generated 80 synthetic scenarios per call and assigned utilities from hardcoded multipliers (`0.72`, `0.85`, `1.15`, …) via `realized_utility`. Two of the four branches were dead because of the legacy/canonical enum mismatch (audit P1). No file under `data/interventions/` was read by any NNR module. Observational DoWhy effects (`backend/causal_engine/service.py::evaluate_proposed_effect`) were never reconciled into NNR labels.

## 2. Corrected label source policy

`NNR/labeling.py` now builds a label **only** from a matched treatment/control pair with validated measured outcomes. Order of preference and hard requirements:

1. Validated matched-pair DiD outcomes (Stage 10 `compute_validated_paired_did` semantics).
2. Both arms must be `experiment_validity == "valid"` with `evidence_status == "validated_campaign"`. Exploratory pilots and observational records are rejected.
3. `pair_id` must match; exactly one treatment and one control per pair.
4. Treatment must be a treatment category and control must be `no_action_control`/`baseline_observation`.
5. Treatment/control intervention timestamps must lie inside their windows, and pre/post window durations must agree within 0.5 s.
6. Sampling gap must be present and `<= 8.0 s` (`MAX_SAMPLING_GAP_S`).
7. All pre/post telemetry must be finite; duplicate records and mismatched pair IDs are rejected.
8. Combined intervention must carry `effect_scope="combined_intervention"` and is never attributed to an individual intervention.
9. Metric effects are `did = (post_treatment - pre_treatment) - (post_control - pre_control)` with documented units and directions (`p50_ms`, `p90_ms`, `error_pct`, `cpu_quota_util_pct`: lower is better; `rps`: higher is better; `mem_mb`: footprint, not benefit).
10. Normalization uses only training-fitted statistics passed in by the caller. Without them the label is `UNAVAILABLE` with `utility_score=None`; no fabricated normalization is performed.

## 3. Documented utility-label schema

Defined in `NNR/labeling.py::UTILITY_LABEL_SCHEMA`:

| Field | Meaning |
|---|---|
| `label_id` | stable id from `pair_id` + canonical intervention |
| `episode_id` | independent fault-injection episode / experiment id |
| `pair_id` | matched treatment/control pair id |
| `intervention` | canonical intervention identifier |
| `action_id` | mandatory action identifier (never fabricated) |
| `predicted_improvement` | weighted sum of normalized, direction-corrected measured DiD effects |
| `resource_consumption` | measured memory/footprint change |
| `intervention_cost` | documented applied intervention cost |
| `operational_risk` | documented risk in [0, 1] |
| `configuration_feasibility` | whether applied configuration was feasible |
| `utility_score` | relative label; `None` when evidence is insufficient |
| `status` | `available` / `unavailable` / `invalid` |
| `evidence_status` | provenance of the underlying outcomes |

A positive label is never assigned merely because a heuristic says an action is useful: `build_utility_label` returns `UNAVAILABLE`/`INVALID` with `utility_score=None` before the utility arithmetic when any validation rule fails.

## 4. Actual training-eligible evidence inspected

`NNR/data_eligibility.py::inspect_intervention_datasets()` reads every `data/interventions/*/processed/experiment_manifest.json` without modifying files:

| Dataset | evidence_status | training_eligible | pairs | Result |
|---|---|---|---|---|
| `stage9c_pilot_v1` | `exploratory_pilot` | `false` | 2 recorded (1 rejected by Stage 10: `exp9c_015_pair_rep_01_treatment`, sampling gap 8.87–10.15 s) | ineligible |
| `stage9c_followup_v1` | `exploratory_pilot` | `false` | 5 | ineligible |
| historical `stage9*`, `stage9b*` | no manifest | n/a | n/a | ineligible |

Stage 10 paired DiD p50 values (documented sign convention: negative = latency improvement): pilot `pair_mem_02 = -9.488`, `pair_rep_01 = +7.056` (rejected by Stage 10); follow-up `pair_fu_cpu_01 = -24.300`, `pair_fu_cpu_02 = -37.007`, `pair_fu_comb_01 = -31.833`, `pair_fu_comb_02 = -0.610`, `pair_fu_rep_01 = +23.010`. The replicated scaling evidence therefore does not support a "scaling always helps" prior.

Current gate result: `NNR_TRAINING_BLOCKED_INSUFFICIENT_INTERVENTION_EVIDENCE`.

## 5. Tests

`tests/nnr/test_nnr_safety_regression.py` covers: canonical mapping, legacy aliases, unknown/misspelled name rejection, alias collisions, missing action id, canonical storage in new records, combined separation, available/unavailable labels, incomplete pairs, mismatched pair IDs, invalid telemetry, sampling gaps, combined-effect misattribution and observational rejection. 44 tests in that file pass.

## 6. Remaining data dependencies

Validated, training-eligible matched-pair outcomes with at least three independent episodes are required before any label can be used for training. No arbitrary sample-size minimum is imposed; further evidence or a statistical justification must accompany any future training request.
