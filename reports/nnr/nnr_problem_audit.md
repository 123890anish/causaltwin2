# CausalTwin AI — NNR Problem Audit

**Date:** 2026-12-04
**Scope:** Offline audit of the Neural Network Ranker (NNR) subsystem. No training, fine-tuning, Docker execution or dataset mutation was performed.

---

## 1. Audit method

Searched the whole repository for `NNR`, `UtilityMLP`, `utility_score`, `pairwise`, intervention enums/aliases, fallback scoring, checkpoint loading, recommendation ranking, `eval_verified`, training labels and candidate-action generation. Inspected `NNR/*`, `optimization/*`, `explanation/*`, `validation/feedback.py`, `data_pipeline/workflow.py`, `chronous/evaluate.py`, `chronous/counterfactual_effect.py`, Stage 9/9C/Stage 10 interfaces, `models/causaltwin_nnr_v1/` and all datasets under `data/interventions/`.

Existing fixes were confirmed and **not duplicated**:

* `chronous/evaluate.py::verify_chronos_model_artifact` already fails closed and ignores manually assigned `eval_verified`/`validation_passed` flags (test `tests/evaluation/test_chronos2_verification_gate.py`).
* `chronous/evaluate.py::validate_forecast_evaluation`, `chronous/dataset.py::split_by_episode` / `audit_group_split` / `persist_split_manifest`, and `chronous/counterfactual_effect.py::ZeroResidualEffectModel` were already implemented and left intact.
* `validation/stage10_validator.py::compute_validated_paired_did` already does fail-closed matched-pair DiD with raw-telemetry validation.
* `data_pipeline/workflow.py` already applied feasibility *before* NNR scoring; that ordering was preserved.

---

## 2. Identified problems

| # | Problem | Source file | Function / exact reference (pre-fix) | Evidence | Status |
|---|---|---|---|---|---|
| P1 | Legacy/canonical enum mismatch made two effect branches unreachable. `iv.type` holds canonical values `replica_scaling`/`traffic_shifting`, but branches compared against `scale_replicas`/`traffic_shift`. | `NNR/train.py` | `build_intervention_training_groups`, lines 199, 207 | `InterventionType.REPLICA_SCALING == "scale_replicas"` is `False`; multipliers `0.72/0.75/0.70/0.78` and `0.82/0.80/0.78` never fired. | Fixed |
| P2 | Two competing intervention vocabularies: NNR canonical enum vs optimizer legacy action-type strings (`scale_replicas`, `rate_limit`, `traffic_shift`). Also adapter emitted `rate_limit` while config allow-list used `rate_limiting`. | `NNR/schema.py`, `optimization/adapter.py`, `optimization/config.py`, `optimization/constraints.py` | `InterventionType` L12–16; `_TYPE` L13–18; default `allowed_actions` L93–97; `action_type` comparisons L62, 64, 103 | Legacy names travelled through `CandidateAction.action_type`. | Fixed |
| P3 | Training labels came from hardcoded heuristic multipliers on synthetic scenarios, not measured outcomes; no NNR code read `data/interventions/*` or checked `training_eligible`. | `NNR/train.py` | `build_intervention_training_groups` L147–243; `realized_utility` L14–31 | L233 `utils.append(realized_utility(...))`; multipliers L198–210. | Fixed (gated) |
| P4 | No silent-fallback rejection: unknown action name produced no validation error. | `NNR/schema.py`, `NNR/candidates.py` | `Intervention` had no validation; `__init__.py` exports only schema types | Unknown names would flow into scoring. | Fixed |
| P5 | Checkpoint loader returned a fresh untrained `UtilityMLP` when checkpoint missing. | `NNR/train.py` | `load_nnr_checkpoint` L134–144 | Docstring: "otherwise return fresh UtilityMLP"; `model = UtilityMLP()` then optional `torch.load`. | Fixed |
| P6 | Checkpoint metadata had no architecture version, feature schema, enum version, provenance, split manifest, hash or evaluation report. | `models/causaltwin_nnr_v1/metadata.json` | whole file | Only `{"metrics": {"ndcg_at_3": 0.9992, "top1_accuracy": 0.9, "mean_regret": 0.0008}}`. | Remains unverified (file preserved) |
| P7 | Pairwise ranking objective is shift-invariant but downstream code treated `utility_score > 0` as evidence of benefit. `util is None` even passed the "positive" test. | `explanation/report_builder.py`, `explanation/human_translator.py`, `explanation/rationale_generator.py`, `optimization/optimizer.py` | report_builder L28–42; translator L36–43, 201–205, 264–285; rationale L126–135; optimizer L20, 58–60, 108 | `has_positive_utility` allowed `None`; `execution_status="auto_executed_with_safety_controls"`. | Fixed |
| P8 | NDCG gains were derived by shifting measured utilities by their minimum, mixing relative scores with physical units. | `NNR/train.py` | `evaluate_ranking` L93–102 | `gains = y_np - y_np.min()`. | Fixed |
| P9 | Split was a deterministic sequential slice, not episode/pair grouped; no manifest, no leakage audit. | `NNR/train.py` | `build_intervention_training_groups` L242–243 | `groups[:split], groups[split:]`. | Fixed |
| P10 | Queue-depth feature was fabricated with a hardcoded `0.05` multiplier for 5-row Chronos forecasts. | `NNR/service.py` | `adapt_chronos_forecasts_to_metrics` L69–71 | `q_depth = 0.05 * arr[4:5] * (arr[2:3] / 100)`. | Fixed |
| P11 | No feature-dimension check between extractor, model and evaluation. | `NNR/model.py`, `NNR/service.py` | `UtilityMLP.forward` L36–37 | Any 2-D tensor was accepted if the first Linear layer coincidentally matched. | Fixed |
| P12 | No hard feasibility filter on the direct NNR ranking API path; ranker could score infeasible actions. | `NNR/api.py`, `NNR/service.py` | `RankInterventionsView.post` L99–110; `rank_interventions` L27–58 | No feasibility call before `model(X)`. | Fixed |
| P13 | Recommendations were labelled for automatic execution. | `optimization/optimizer.py`, `explanation/report_builder.py`, `explanation/human_translator.py` | optimizer L108; report_builder L38–42; translator L11, 16 | `approved_for_automated_execution`, `auto_executed_with_safety_controls`, "Ready for automatic execution". | Fixed |
| P14 | Feedback loop unconditionally reported `ready_for_nnr_finetuning=True`. | `validation/feedback.py` | `apply_validation_feedback` L36–37 | No eligibility check. | Fixed |
| P15 | Feasibility was a score penalty in the rule-based decision-layer ranker, so benefit could override it. | `chronous/evaluate.py` | `rank_interventions_for_decision_layer` L300–302 | `score = ... + (1000.0 if not feasible else 0.0)`. | Fixed |
| P16 | Synthetic "checkpoint generalizes" test measured an unverified model and reported it as NNR performance. | `tests/evaluation/test_multicloud_generalization.py` | `test_nnr_checkpoint_generalizes_to_unseen_scenarios` L201–206 | Used `load_nnr_checkpoint()` on seed-999 synthetic groups with `>=0.90` threshold. | Fixed (renamed, threshold removed) |
| P17 | Existing tests called `train_ranker` directly, bypassing any authorization gate. | `NNR/test_nnr.py`, `tests/intervention_prediction/test_prediction_layer.py` | L63, L125 | No authorization parameter existed. | Fixed (explicit test helper) |
| P18 | Caller-supplied `eval_verified` in the explanation API can mark forecast evidence available without invoking the real gate. | `explanation/views.py`, `explanation/evidence_collector.py`, `data_pipeline/workflow.py` | views L33/L113; collector L41–49; workflow L57/L364 | Outside NNR module scope; flagged as remaining risk. | Not changed (documented) |
| P19 | Workflow passes an empty `ActionHistory`, so cooldown is never evaluated. | `data_pipeline/workflow.py` | L253, L279, L296 | Outside NNR checkpoint/label scope; flagged. | Not changed (documented) |
| P20 | Historical `validation/stage9c_runner.py::split_stage9c_dataset` exists but is unused and not persisted in a manifest. | `validation/stage9c_runner.py` | L652–673 | NNR now implements its own persisted group-aware manifest. | Mitigated for NNR |

---

## 3. Data-preservation confirmation

No files under `data/interventions/stage9c_pilot_v1/`, `data/interventions/stage9c_followup_v1/`, historical Stage 9/9B datasets, Chronos-2 checkpoints, or the existing NNR checkpoint were modified. `models/causaltwin_nnr_v1/utility_mlp.pt` and its `metadata.json` remain byte-identical; `training_eligible=false` was not changed anywhere.
